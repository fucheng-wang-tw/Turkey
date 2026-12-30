"""Lets the LLM add a LINE sticker by mood. It can only pick from config.yaml."""

import logging
import random
import re
from typing import Optional, Tuple

from .config import settings

logger = logging.getLogger(__name__)

TAG = re.compile(r"\s*\[貼圖[:：]\s*([^\[\]]*?)\s*\]")


def take_sticker(reply: str) -> Tuple[str, Optional[str]]:
    """
    Remove the [貼圖:mood] tags from a reply. Returns the text, and the mood to
    send or None. The LLM picks one every time; chance decides whether it is sent.
    """
    picked = TAG.findall(reply)
    mood = next((m for m in picked if m in settings.STICKERS), None)
    text = TAG.sub("", reply).strip()
    # A reply that is only a sticker is always sent, or there would be no answer
    send = mood is not None and (not text or random.random() < settings.STICKER_CHANCE)
    logger.debug(f"Sticker picked: {picked}, sent: {send}")
    return text, mood if send else None
