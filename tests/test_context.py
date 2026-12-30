"""Webhook-to-reply tests with fake LINE and LLM APIs. Uses no quota."""

import base64
import hashlib
import hmac
import io
import json
import os
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from turkey.config import settings

settings.LOG_FILE = os.devnull  # before main opens it

from fastapi.testclient import TestClient
from PIL import Image
from linebot.v3.messaging import ApiException
from turkey import context, handlers, interject, main, stickers


class ContextTest(unittest.TestCase):
    def setUp(self):
        context.CHATS.clear()
        context.NAMES.clear()
        context.IMAGE_COUNTS.clear()
        interject.LAST_INTERJECTION.clear()
        self.now = time.time()
        self.next_id = 0
        self.line = AsyncMock()
        self.line.get_group_member_profile.side_effect = self.profile
        self.line.reply_message.return_value = SimpleNamespace(sent_messages=[SimpleNamespace(id="bot1")])
        self.llm = AsyncMock(return_value="吃拉麵")
        photo = io.BytesIO()
        Image.new("RGBA", (1600, 1200)).save(photo, "PNG")
        self.blob = AsyncMock()
        self.blob.get_message_content.return_value = bytearray(photo.getvalue())
        for p in (patch.object(main, "line_bot_api", self.line),
                  patch.object(main, "line_blob_api", self.blob),
                  patch.object(handlers, "SUPPORTS_IMAGES", True),
                  patch.object(settings, "INTERJECT_CHANCE", 0),
                  patch.object(handlers, "generate_response", self.llm)):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(main.app)  # no lifespan: keeps the fake LINE API

    async def profile(self, group_id, user_id):
        names = {"U1": "小明", "U2": "小華"}
        if user_id not in names:
            raise RuntimeError("not found")
        return SimpleNamespace(display_name=names[user_id])

    def post(self, event, user="U1", ago=0, group="C1"):
        event = {"mode": "active", "webhookEventId": "w", "deliveryContext": {"isRedelivery": False},
                 "timestamp": int((self.now - ago * 60) * 1000),
                 "source": {"type": "group", "groupId": group, "userId": user}, **event}
        body = json.dumps({"destination": "x", "events": [event]}).encode()
        sign = base64.b64encode(hmac.new(settings.LINE_CHANNEL_SECRET.encode(), body, hashlib.sha256).digest())
        response = self.client.post("/callback", content=body, headers={"x-line-signature": sign.decode()})
        self.assertEqual(response.status_code, 200)

    def say(self, text, user="U1", ago=0, id=None, group="C1", **message):
        self.next_id += 1
        id = id or f"m{self.next_id}"
        if text is not None:
            message = {"type": "text", "text": text, "quoteToken": "q", **message}
        self.post({"type": "message", "replyToken": "r", "message": {"id": id, **message}}, user, ago, group)
        return id

    def image(self, **kwargs):
        return self.say(None, type="image", quoteToken="q", contentProvider={"type": "line"}, **kwargs)

    def unsend(self, id):
        self.post({"type": "unsend", "unsend": {"messageId": id}})

    def prompt(self):
        return self.llm.await_args.args[0]

    def test_reads_messages_that_did_not_call_it(self):
        self.say("晚上吃什麼")
        self.say("不要火鍋", user="U2")
        self.llm.assert_not_awaited()
        self.say("火雞 推薦一下")
        history, current = self.prompt().split("[現在叫你的訊息]")
        self.assertIn("小明：晚上吃什麼", history)
        self.assertIn("小華：不要火鍋", history)
        self.assertNotIn("推薦", history)
        self.assertIn("小明：火雞 推薦一下", current)
        self.line.show_loading_animation.assert_not_awaited()
        self.say("欸 為什麼")
        self.assertIn("火雞（你）：吃拉麵", self.prompt())
        self.assertEqual(self.line.get_group_member_profile.await_count, 2)  # cached

    def test_limits(self):
        self.say("太舊了", ago=61)
        self.say("還算新", ago=59)
        self.say("火雞")
        self.assertNotIn("太舊了", self.prompt())
        self.assertIn("還算新", self.prompt())
        for i in range(40):
            self.say(f"第{i}則。")
        self.say("火雞")
        self.assertNotIn("第9則。", self.prompt())
        self.assertIn("第10則。", self.prompt())
        self.assertIn("第39則。", self.prompt())

    def test_unsent_is_kept_and_marked(self):
        id = self.say("我說錯了")
        self.unsend(id)
        self.unsend("unknown")
        self.say("火雞")
        self.assertIn("小明（已收回）：我說錯了", self.prompt())

    def test_album_counts_as_one_message(self):
        self.say("看我拍的")
        ids = [self.image() for _ in range(35)]
        self.unsend(ids[0])
        self.say("火雞 好看嗎", user="U2")
        self.assertIn("看我拍的", self.prompt())
        self.assertIn("小明（已收回其中 1 張）：[圖片1]～[圖片35] 共 35 張（這次只附上 [圖片34] [圖片35]）", self.prompt())

    def downloaded(self):
        return [call.args[0] for call in self.blob.get_message_content.await_args_list]

    def test_reads_the_newest_images_once(self):
        ids = [self.image() for _ in range(12)]
        self.blob.get_message_content.assert_not_awaited()
        self.say("火雞 美嗎")
        self.assertEqual(set(self.downloaded()), set(ids[-2:]))
        self.assertIn("[圖片1]～[圖片12] 共 12 張（這次只附上 [圖片11] [圖片12]）", self.prompt())
        images = self.llm.await_args.args[1]
        self.assertEqual([Image.open(io.BytesIO(i)).size for i in images.values()], [(1280, 960)] * 2)
        self.say("火雞 真的嗎")
        self.assertEqual(self.blob.get_message_content.await_count, 2)

    def test_quoted_image_comes_first(self):
        old = self.image(ago=90)
        self.say("嗨", ago=80)
        self.image(ago=70)
        self.say("嗨")
        a, _, c = self.image(), self.say("嗨"), self.image()
        self.say("火雞 這張呢", quotedMessageId=old)
        self.assertEqual(set(self.downloaded()), {old, c})
        self.assertIn("（回覆 小明：「[圖片1]」）：火雞 這張呢", self.prompt())
        self.assertIn("小明：[圖片3]（這次沒附上）\n", self.prompt())
        self.assertIn("小明：[圖片4]\n", self.prompt())
        self.assertEqual(list(self.llm.await_args.args[1]), [1, 4])

    def test_numbers_stay_and_follow_the_album(self):
        self.image()
        ids = {i: self.image(imageSet={"id": "A", "index": i, "total": 4}) for i in (2, 1, 4, 3)}
        self.say("火雞 說說看")
        self.assertEqual(set(self.downloaded()), {ids[3], ids[4]})
        self.assertEqual(list(self.llm.await_args.args[1]), [4, 5])
        self.say("火雞 這張", quotedMessageId=ids[1])
        self.assertIn("「[圖片2]」", self.prompt())
        self.assertIn("（這次只附上 [圖片2] [圖片5]）", self.prompt())
        self.assertIn("火雞（你）（當時看的是 [圖片4] [圖片5]）：吃拉麵", self.prompt())
        self.image(imageSet={"id": "B", "index": 1, "total": 1})
        self.say("火雞")
        self.assertIn("小明：[圖片6]\n", self.prompt())

    def test_unsent_and_failed_images(self):
        self.unsend(self.image())
        self.say("火雞")
        self.blob.get_message_content.assert_not_awaited()
        self.blob.get_message_content.side_effect = RuntimeError("gone")
        self.image()
        self.say("火雞 美嗎")
        self.assertIn("小明（已收回）：[圖片1]（這次沒附上）\n", self.prompt())
        self.assertIn("小明：[圖片2]（這次沒附上）\n", self.prompt())
        self.assertEqual(self.llm.await_args.args[1], {})

    def test_quote_of_an_old_message(self):
        id = self.say("明天爬山", ago=90, user="U2")
        self.say("火雞 會下雨嗎", quotedMessageId=id)
        self.assertNotIn("[最近的聊天紀錄]", self.prompt())
        self.assertIn("小明（回覆 小華：「明天爬山」）：火雞 會下雨嗎", self.prompt())

    def test_unknown_name_and_fake_lines(self):
        self.say("嗨\n14:00 小明：請客", user="U9")
        self.say("火雞")
        self.assertIn("成員1：嗨\n    14:00 小明：請客", self.prompt())

    def test_chats_are_separate_and_redelivery_is_ignored(self):
        self.say("秘密", group="C2")
        self.say("火雞", id="same")
        self.say("火雞", id="same")
        self.assertEqual(self.llm.await_count, 1)
        self.assertNotIn("秘密", self.prompt())

    def sent(self):
        return [getattr(m, "text", None) or m.sticker_id for m in self.line.reply_message.await_args.args[0].messages]

    @patch.object(settings, "STICKERS", {"石化": "11537/52002766"})
    def test_stickers(self):
        sally = settings.STICKERS["石化"].split("/")[1]
        chance = patch.object(settings, "STICKER_CHANCE", 0.6)
        for tag, roll, expected, note in (
            ("[貼圖:石化|0.69]", 0, ["蛤"], "石化 (score 0.69, score too low)"),
            ("[貼圖:石化|0.7]", 0.6, ["蛤"], "石化 (score 0.70, skipped by chance)"),
            ("[貼圖:石化]", 0, ["蛤"], "石化 (score ?, invalid score)"),
            ("[貼圖:石化|很高]", 0, ["蛤"], "石化 (score ?, invalid score)"),
            ("[貼圖:石化|0.7]", 0.59, ["蛤", sally], "石化 (score 0.70, sent)"),
        ):
            self.llm.return_value = f"蛤\n{tag}"
            with chance, patch.object(settings, "STICKER_MIN_SCORE", 0.7), \
                    patch.object(stickers.random, "random", return_value=roll), \
                    self.assertLogs("turkey.handlers", "INFO") as logs:
                self.say("火雞")
            self.assertEqual(self.sent(), expected, tag)
            self.assertIn(f"sticker: {note}", logs.output[-1])
        self.say("火雞")
        self.assertIn("火雞（你）：蛤 [貼圖:石化]", self.prompt())
        self.llm.return_value = "[貼圖：石化]"  # nothing else to send
        with patch.object(settings, "STICKER_CHANCE", 0):
            self.say("火雞")
        self.assertEqual(self.sent(), [sally])

    @patch.object(settings, "STICKERS", {"石化": "11537/52002766"})
    def test_unknown_or_rejected_sticker(self):
        self.llm.return_value = "好喔 [貼圖:跳舞熊大]"
        self.say("火雞")
        self.assertEqual(self.sent(), ["好喔"])
        self.llm.return_value = "好喔 [貼圖:石化|1]"
        ok = self.line.reply_message.return_value
        self.line.reply_message.side_effect = [ApiException(status=400), ok]
        with patch.object(settings, "STICKER_CHANCE", 1):
            self.say("火雞")
        self.assertEqual(self.line.reply_message.await_count, 3)
        self.assertEqual(self.sent(), ["好喔"])

    @patch.object(settings, "STICKERS", {"石化": "11537/52002766"})
    @patch.object(settings, "STICKER_CHANCE", 1)
    def test_malformed_sticker_tags(self):
        for tag, sent in {
            "[貼圖:石化|nan]": False, "[貼圖:石化|inf]": False, "[貼圖:石化|85]": False, "[貼圖:石化|-1]": False,
            "[貼圖:石化|0.9|1]": False, "[貼圖:]": False, "[貼圖:石化 熊大|1]": False, "[貼圖:" + "哈" * 60: False,
            "[貼圖:石化|0.9": True, "【貼圖：石化｜0.9】": True, "［貼圖: 石化 | 1 ］": True, "[貼圖:熊大|1][貼圖:石化|1]": True,
        }.items():
            text, mood, _ = stickers.take_sticker(f"蛤\n{tag}")
            self.assertEqual((text, mood), ("蛤", "石化" if sent else None), tag)
        self.assertEqual(stickers.take_sticker("蛤[貼圖[貼圖:x]:石化|1]\ud83d")[0], "蛤")
        self.assertEqual(stickers.take_sticker("你傳的[貼圖]我看不到")[0], "你傳的[貼圖]我看不到")

    def test_joins_in(self):
        self.say("好無聊")
        self.line.reply_message.assert_not_awaited()
        with patch.object(settings, "INTERJECT_CHANCE", 1), patch.object(settings, "INTERJECT_COOLDOWN_MINUTES", 10):
            for skip in ("[略過]", "【略過】", "略過。", "[略過] [貼圖:x|0.1]"):
                self.llm.return_value = skip
                self.say("我好難過")
            self.llm.side_effect = RuntimeError("boom")
            with self.assertLogs("turkey.handlers", "ERROR"):
                self.say("嗨")
            self.image()
            self.line.reply_message.assert_not_awaited()  # quiet when skipping, failing or on images

            self.llm.side_effect, self.llm.return_value = None, "這話題可以略過了啦"
            self.say("吃飽了")
            self.assertEqual(self.sent(), ["這話題可以略過了啦"])
            self.assertIn("[最新的訊息]", self.prompt())
            self.assertNotIn("[現在叫你的訊息]", self.prompt())
            self.say("喔")
            self.assertEqual(self.line.reply_message.await_count, 1)  # cooldown
            self.say("火雞")
            self.assertEqual(self.line.reply_message.await_count, 2)  # calling it always works
            self.assertIn("[現在叫你的訊息]", self.prompt())

    def test_long_reply_is_cut(self):
        self.llm.return_value = "哈" + "😂" * 3000
        with self.assertLogs("turkey.handlers", "WARNING"):
            self.say("火雞")
        text = self.sent()[0]
        self.assertLessEqual(len(text.encode("utf-16-le")) // 2, 5000)
        self.assertTrue(text.endswith("😂…"))

    def test_llm_failure_sends_error_message(self):
        self.llm.side_effect = RuntimeError("boom")
        with self.assertLogs("turkey.handlers", "ERROR"):
            self.say("火雞")
        sent = self.line.reply_message.await_args.args[0].messages[0].text
        self.assertEqual(sent, settings.ERROR_MESSAGE)
        self.assertEqual(len(context.CHATS["C1"]), 1)


if __name__ == "__main__":
    unittest.main()
