"""OpenAI-compatible APIs."""

import logging
from typing import Deque

from openai import OpenAI

from ..config import settings

logger = logging.getLogger(__name__)

client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
logger.info(f"Initialized OpenAI client at {settings.OPENAI_BASE_URL} with models: {settings.OPENAI_MODELS}")


async def generate_response(history_queue: Deque[dict], user_text: str) -> str:
    """
    Call OpenAI-compatible API with history and system prompt.
    Tries models in order until one succeeds.
    """
    # Build messages in OpenAI format
    messages = [{"role": "system", "content": f"{settings.SYSTEM_PROMPT.rstrip()}\n\n{settings.CUSTOM_TOOLS_PROMPT}"}]

    # Add historical messages (convert 'model' role to 'assistant' for OpenAI)
    for entry in history_queue:
        role = "assistant" if entry["role"] == "model" else entry["role"]
        messages.append({"role": role, "content": entry["text"]})

    # Add current user message
    messages.append({"role": "user", "content": user_text})

    errors = []
    for model in settings.OPENAI_MODELS:
        try:
            logger.debug(f"Trying OpenAI model: {model}")
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=settings.TEMPERATURE
            )

            reply_text = response.choices[0].message.content

            if not reply_text:
                logger.warning(f"OpenAI model {model} returned empty text")
                errors.append(f"{model}: empty text")
                continue

            return reply_text.strip()

        except Exception as e:
            logger.warning(f"OpenAI model {model} failed: {e}")
            errors.append(f"{model}: {e}")
            continue

    raise Exception("All OpenAI models failed: " + "; ".join(errors))
