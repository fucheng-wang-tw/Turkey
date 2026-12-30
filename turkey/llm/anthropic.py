"""Anthropic Messages API (or a compatible endpoint), with its built-in web tools."""

import asyncio
import base64
import logging
import time
from typing import Dict, Optional

from anthropic import AsyncAnthropic

from ..config import settings
from .common import build_system_prompt

logger = logging.getLogger(__name__)

# Output cap per request (thinking counts towards it), and how many
# requests one reply may take when the API pauses a long turn
MAX_TOKENS = 16000
MAX_REQUESTS = 3

# Built-in tools that run on the API side; our own tools are not sent to Claude
TOOLS = [
    {"type": "web_search_20260318", "name": "web_search", "max_uses": 1},
    {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 1},
]

client = AsyncAnthropic(
    api_key=settings.ANTHROPIC_API_KEY,
    base_url=settings.ANTHROPIC_BASE_URL,
    max_retries=1,
)
logger.info(f"Initialized Anthropic client at {settings.ANTHROPIC_BASE_URL} with models: {settings.ANTHROPIC_MODELS}")


async def _ask_anthropic(model: str, messages: list, system_prompt: str) -> str:
    """Ask Claude, with the API's built-in web tools, and return the reply text."""
    messages = list(messages)
    content = []
    for _ in range(MAX_REQUESTS):
        started = time.perf_counter()
        # No temperature: the current API rejects sampling parameters
        response = await client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=messages,
            tools=TOOLS,
            output_config={"effort": settings.ANTHROPIC_EFFORT},
        )
        content += response.content
        logger.debug(
            f"Anthropic response: model={response.model} stop={response.stop_reason} "
            f"time={time.perf_counter() - started:.2f}s "
            f"blocks={[block.type for block in response.content]} usage={response.usage.to_dict()}"
        )
        if response.stop_reason != "pause_turn":
            break
        # Send the paused turn back as-is and the API continues it
        messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason not in ("end_turn", "max_tokens"):
        raise RuntimeError(f"stopped early: {response.stop_reason}")

    # Keep only what follows the last tool block, dropping "let me look that up"
    reply = []
    for block in content:
        if block.type == "text":
            reply.append(block.text)
        elif block.type == "server_tool_use" or block.type.endswith("_tool_result"):
            logger.debug(f"Anthropic built-in tool: {block.type} {getattr(block, 'input', '')}")
            reply.clear()
    return "".join(reply).strip()


async def generate_response(prompt: str, images: Optional[Dict[int, bytes]] = None) -> str:
    """
    Call the Anthropic Messages API (or a compatible endpoint) with the
    system prompt. Tries models in order until one succeeds.
    """
    # Images go before the text, as the API docs recommend
    content = []
    for number, image in (images or {}).items():
        source = {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(image).decode()}
        content += [{"type": "text", "text": f"[圖片{number}]"}, {"type": "image", "source": source}]
    messages = [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]
    system_prompt = build_system_prompt(settings.ANTHROPIC_TOOLS_PROMPT)

    errors = []
    try:
        # One deadline for all models and tool calls: the LINE reply token expires
        async with asyncio.timeout(settings.ANTHROPIC_TIMEOUT):
            for model in settings.ANTHROPIC_MODELS:
                try:
                    logger.debug(f"Trying Anthropic model: {model}")
                    reply_text = await _ask_anthropic(model, messages, system_prompt)
                    if reply_text:
                        return reply_text
                    logger.warning(f"Anthropic model {model} returned empty text")
                    errors.append(f"{model}: empty text")
                except Exception as e:
                    logger.warning(f"Anthropic model {model} failed: {e}")
                    errors.append(f"{model}: {e}")
    except TimeoutError:
        errors.append(f"no answer within {settings.ANTHROPIC_TIMEOUT}s")

    raise Exception("All Anthropic models failed: " + "; ".join(errors))
