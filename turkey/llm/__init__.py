"""LLM providers, one module each. Only the one set by API_FORMAT is loaded.

Every provider module has the same entry point:
    async def generate_response(prompt: str, images: Optional[Dict[int, bytes]] = None) -> str

The prompt already contains the recent conversation (see context.py). Images are
JPEG data by image number: 3 is called [圖片3] in the prompt. Only Anthropic gets any.
"""

from ..config import settings

if settings.API_FORMAT == "gemini":
    from .gemini import generate_response
elif settings.API_FORMAT == "anthropic":
    from .anthropic import generate_response
else:  # settings.validate() rejects anything other than "openai" at startup
    from .openai import generate_response

SUPPORTS_IMAGES = settings.API_FORMAT == "anthropic"

__all__ = ["SUPPORTS_IMAGES", "generate_response"]
