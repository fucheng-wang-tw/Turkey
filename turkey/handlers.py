"""LINE message event handlers."""

import logging
import time
from typing import List

from linebot.v3.messaging import (
    AsyncMessagingApi,
    AsyncMessagingApiBlob,
    ReplyMessageRequest,
    TextMessage,
    ShowLoadingAnimationRequest
)
from linebot.v3.webhooks import MessageEvent

from .config import settings
from .context import ChatMessage, build_prompt, get_conversation_id, load_images, record_reply
from .llm import SUPPORTS_IMAGES, generate_response

logger = logging.getLogger(__name__)


def is_calling_bot(message: ChatMessage) -> bool:
    """Whether a message starts with any keyword."""
    return message.kind == "text" and message.text.startswith(tuple(settings.KEYWORDS))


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
        try:
            if SUPPORTS_IMAGES:
                images = await load_images(message, before, line_blob_api)
            prompt = await build_prompt(event, message, before, list(images), line_bot_api)
            reply_text = await generate_response(prompt, images)
            answered = True
        except Exception as e:
            logger.error(f"LLM Error: {e}", exc_info=True)
            reply_text = settings.ERROR_MESSAGE

        # Reply to LINE
        response = await line_bot_api.reply_message(
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=[TextMessage(text=reply_text)]
            )
        )
        if answered:
            record_reply(conversation_id, response.sent_messages[0].id, reply_text, list(images))

        elapsed = time.perf_counter() - start_time
        logger.debug(f"[{conversation_id}] -> ({elapsed:.2f}s) {reply_text}")
        logger.info(
            f"Replied to {conversation_id} in {elapsed:.2f}s "
            "(keyword match -> LINE reply API)"
        )

    except Exception as e:
        logger.error(f"Error handling event: {e}", exc_info=True)
