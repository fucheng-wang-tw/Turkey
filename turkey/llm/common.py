"""Shared by every LLM provider."""

from datetime import datetime

from ..config import settings

WEEKDAYS_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def build_system_prompt(tools_prompt: str) -> str:
    """System prompt with the provider's tool rules and the host's current time appended.

    The time goes at the end so the static prefix stays cacheable.
    """
    now = datetime.now().astimezone()
    return (
        f"{settings.SYSTEM_PROMPT.rstrip()}\n\n"
        f"{tools_prompt.rstrip()}\n\n"
        f"現在時間：{now.strftime('%Y-%m-%d %H:%M')} {WEEKDAYS_ZH[now.weekday()]}（{now.tzname()}, UTC{now.strftime('%z')}）"
    )
