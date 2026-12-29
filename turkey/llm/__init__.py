"""LLM providers, one module each. Only the one set by API_FORMAT is loaded.

Every provider module has the same entry point:
    async def generate_response(history_queue: Deque[dict], user_text: str) -> str
"""

from ..config import settings

if settings.API_FORMAT == "gemini":
    from .gemini import generate_response
elif settings.API_FORMAT == "anthropic":
    from .anthropic import generate_response
else:  # settings.validate() rejects anything other than "openai" at startup
    from .openai import generate_response

__all__ = ["generate_response"]
