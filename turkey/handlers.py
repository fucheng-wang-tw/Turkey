"""LINE message event handlers."""

import logging
import time
from typing import List, Optional

from linebot.v3.messaging import (
    AsyncMessagingApi,
    AsyncMessagingApiBlob,
    ApiException,
    ReplyMessageRequest,
    StickerMessage,
    TextMessage,
    ShowLoadingAnimationRequest
)
from linebot.v3.webhooks import MessageEvent

from .config import settings
from .context import ChatMessage, build_prompt, get_conversation_id, load_images, record_reply
from .interject import cancel_interjection, is_skip
from .llm import SUPPORTS_IMAGES, generate_response
from .stickers import take_sticker

logger = logging.getLogger(__name__)


# LINE rejects longer messages. It counts UTF-16 units, so most emoji are 2
MAX_REPLY_UNITS = 5000


def shorten_reply(text: str) -> str:
    """Cut a reply that is too long for one LINE message."""
    data = text.encode("utf-16-le")
    if len(data) <= MAX_REPLY_UNITS * 2:
        return text
    logger.warning(f"Reply of {len(data) // 2} characters was cut to {MAX_REPLY_UNITS}")
    # "ignore" drops an emoji that was cut in half
    return data[:(MAX_REPLY_UNITS - 1) * 2].decode("utf-16-le", "ignore") + "…"


def is_calling_bot(message: ChatMessage) -> bool:
    """Whether a message starts with any keyword."""
    return message.kind == "text" and message.text.startswith(tuple(settings.KEYWORDS))


async def send_reply(api: AsyncMessagingApi, reply_token: str, text: str, mood: Optional[str]) -> List[str]:
    """Reply with text, a sticker or both. Returns the IDs of the sent messages."""
    messages = [TextMessage(text=text)] if text else []
    if mood:
        package_id, sticker_id = settings.STICKERS[mood].split("/")
        messages.append(StickerMessage(package_id=package_id, sticker_id=sticker_id))
    try:
        response = await api.reply_message(ReplyMessageRequest(reply_token=reply_token, messages=messages))
    except ApiException as e:
        # LINE rejects the whole reply over a bad sticker, so try the text alone
        if e.status != 400 or len(messages) < 2:
            raise
        logger.warning(f"LINE rejected the reply with sticker {mood}, sending only the text: {e.body}")
        response = await api.reply_message(ReplyMessageRequest(reply_token=reply_token, messages=messages[:1]))
    return [message.id for message in response.sent_messages]


async def handle_message_event(event: MessageEvent, message: ChatMessage,
                               before: List[ChatMessage], line_bot_api: AsyncMessagingApi,
                               line_blob_api: AsyncMessagingApiBlob, called: bool = True) -> None:
    """
    Answer a LINE message that calls the bot, or join in if `called` is False.
    `before` is the conversation up to that message.
    """
    try:
        conversation_id = get_conversation_id(event)
        start_time = time.perf_counter()

        # Show loading animation (LINE only supports it in one-on-one chats)
        if event.source.type == "user":
            try:
                await line_bot_api.show_loading_animation(
                    ShowLoadingAnimationRequest(chat_id=conversation_id, loading_seconds=5)
                )
            except Exception as e:
                logger.warning(f"Could not show loading animation: {e}")

        answered = False
        images = {}
        mood = None
        sticker_note = "none"
        try:
            if SUPPORTS_IMAGES:
                images = await load_images(message, before, line_blob_api)
            prompt = await build_prompt(event, message, before, list(images), line_bot_api, called)
            reply_text = await generate_response(prompt, images)
            if not called and is_skip(reply_text):
                cancel_interjection(conversation_id)
                logger.info(f"Chose not to join in {conversation_id}")
                return
            reply_text, mood, sticker_note = take_sticker(reply_text)
            reply_text = shorten_reply(reply_text)
            if not reply_text and not mood:
                raise ValueError("the reply was empty or had only an unknown sticker")
            answered = True
        except Exception as e:
            logger.error(f"LLM Error: {e}", exc_info=True)
            if not called:
                cancel_interjection(conversation_id)
                return  # nobody is waiting for an answer
            reply_text = settings.ERROR_MESSAGE

        # Reply to LINE
        sent_ids = await send_reply(line_bot_api, event.reply_token, reply_text, mood)
        if mood:
            # So that it knows which stickers it used
            reply_text = f"{reply_text} [貼圖:{mood}]".strip()
        if answered:
            record_reply(conversation_id, sent_ids, reply_text, list(images))

        elapsed = time.perf_counter() - start_time
        logger.debug(f"[{conversation_id}] -> ({elapsed:.2f}s) {reply_text}")
        logger.info(
            f"Replied to {conversation_id} in {elapsed:.2f}s "
            f"({'keyword match' if called else 'joined in'} -> LINE reply API), sticker: {sticker_note}"
        )

    except Exception as e:
        logger.error(f"Error handling event: {e}", exc_info=True)
