"""Lets the LLM add a LINE sticker by mood. It can only pick from config.yaml."""

import random
import re
from typing import Optional, Tuple

from .config import settings

# [貼圖:mood|0.8], where the number is how well a sticker suits the reply. This also
# matches broken tags (other brackets, no closing one), so that none reach the chat
TAG = re.compile(r"\s*[\[［【]\s*貼圖\s*[:：]([^\[\]［］【】\n]{0,60})[\]］】]?")


def _parse_tag(content: str) -> Tuple[str, Optional[float]]:
    """The mood and score in a tag. The score is None unless it is a number from 0 to 1."""
    mood, _, score = content.replace("｜", "|").partition("|")
    try:
        value = float(score)
    except ValueError:
        value = -1
    # Also rejects nan, which fails every comparison
    return mood.strip(), value if 0 <= value <= 1 else None


def take_sticker(reply: str) -> Tuple[str, Optional[str], str]:
    """
    Remove the sticker tags from a reply. Returns the text, the mood to send or
    None, and a note for the log. The LLM picks and scores a sticker every time;
    it is sent if the score is high enough and chance allows it.
    """
    text = reply.encode("utf-8", "ignore").decode()  # drops broken characters
    picked = [_parse_tag(content) for content in TAG.findall(text)]
    # Repeated, because removing a tag can join the text around it into another one
    while TAG.search(text):
        text = TAG.sub("", text)
    text = text.strip()
    mood, score = next(((m, s) for m, s in picked if m in settings.STICKERS), (None, None))
    if mood is None:
        return text, None, f"unknown {picked[0][0]!r}" if picked else "none"

    if not text:
        result = "sent, no text"  # always sent, or there would be no answer
    elif score is None:
        result = "invalid score"
    elif score < settings.STICKER_MIN_SCORE:
        result = "score too low"
    elif random.random() >= settings.STICKER_CHANCE:
        result = "skipped by chance"
    else:
        result = "sent"
    shown = "?" if score is None else f"{score:.2f}"
    return text, mood if result.startswith("sent") else None, f"{mood} (score {shown}, {result})"
