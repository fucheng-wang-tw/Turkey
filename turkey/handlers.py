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
from .llm import SUPPORTS_IMAGES, generate_response
from .stickers import take_sticker

logger = logging.getLogger(__name__)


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
                               line_blob_api: AsyncMessagingApiBlob) -> None:
    """
    Answer a LINE message that calls the bot.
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
        try:
            if SUPPORTS_IMAGES:
                images = await load_images(message, before, line_blob_api)
            prompt = await build_prompt(event, message, before, list(images), line_bot_api)
            reply_text, mood = take_sticker(await generate_response(prompt, images))
            if not reply_text and not mood:
                raise ValueError("the reply had only an unknown sticker")
            answered = True
        except Exception as e:
            logger.error(f"LLM Error: {e}", exc_info=True)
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
            "(keyword match -> LINE reply API)"
        )

    except Exception as e:
        logger.error(f"Error handling event: {e}", exc_info=True)
