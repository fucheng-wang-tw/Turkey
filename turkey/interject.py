"""Decides when the bot joins a group conversation without being called."""

import random
import re
import time
from typing import Dict

from linebot.v3.webhooks import MessageEvent

from .config import settings
from .context import ChatMessage, get_conversation_id

# What the LLM answers when it has nothing worth saying. Loose on purpose: a
# reply that mentions it in any form is not sent
SKIP = re.compile(r"[\[［【(（]\s*略過|^\W*略過\W*$")

# Conversation ID -> when the bot last joined in
LAST_INTERJECTION: Dict[str, float] = {}


def should_interject(event: MessageEvent, message: ChatMessage) -> bool:
    """Whether to join in on a message that didn't call the bot. Starts the cooldown if so."""
    if message.kind != "text" or event.source.type == "user":
        return False
    conversation_id = get_conversation_id(event)
    now = time.time()
    if now - LAST_INTERJECTION.get(conversation_id, 0) < settings.INTERJECT_COOLDOWN_MINUTES * 60:
        return False
    if random.random() >= settings.INTERJECT_CHANCE:
        return False
    LAST_INTERJECTION[conversation_id] = now
    return True


def is_skip(reply: str) -> bool:
    """Whether the LLM chose to stay quiet."""
    return SKIP.search(reply) is not None


def cancel_interjection(conversation_id: str) -> None:
    """Nothing was sent, so don't make the next chance wait."""
    LAST_INTERJECTION.pop(conversation_id, None)
