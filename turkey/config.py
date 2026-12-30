"""Configuration management for Turkey bot."""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, List

import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Determine project root (parent of turkey package)
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Load application config from YAML
if not CONFIG_PATH.exists():
    print(f"Error: config.yaml not found at {CONFIG_PATH}")
    sys.exit(1)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    _config = yaml.safe_load(f)


class Settings:
    """Application settings loaded from environment and config file."""

    # LINE credentials (from .env)
    LINE_CHANNEL_ACCESS_TOKEN: str = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
    LINE_CHANNEL_SECRET: str = os.getenv("LINE_CHANNEL_SECRET", "")

    # API format: "gemini", "openai" or "anthropic"
    API_FORMAT: str = os.getenv("API_FORMAT", "gemini").lower()

    # Gemini configuration
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODELS: List[str] = _config.get("gemini_models", ["gemini-2.5-flash-lite"])
    GEMINI_THINKING_LEVEL: str = str(_config.get("gemini_thinking_level", "low")).upper()

    # OpenAI configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv(
        "OPENAI_BASE_URL",
        _config.get("openai_base_url", "https://api.openai.com/v1")
    )
    OPENAI_MODELS: List[str] = _config.get("openai_models", ["gpt-4o-mini"])

    # Anthropic configuration (official API or a compatible endpoint)
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_BASE_URL: str = os.getenv(
        "ANTHROPIC_BASE_URL",
        _config.get("anthropic_base_url", "https://api.anthropic.com")
    )
    ANTHROPIC_MODELS: List[str] = _config.get("anthropic_models", ["claude-sonnet-5-6"])
    ANTHROPIC_EFFORT: str = str(_config.get("anthropic_effort", "medium")).lower()
    ANTHROPIC_TIMEOUT: float = _config.get("anthropic_timeout", 50)

    # Tavily web search (optional; enables the web_search tool for Gemini)
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # Application settings (from config.yaml)
    SYSTEM_PROMPT: str = _config.get("system_prompt", "You are a helpful assistant.")
    # Stickers the bot may send: mood -> "package ID/sticker ID"
    STICKERS: Dict[str, str] = {str(k): str(v) for k, v in (_config.get("stickers") or {}).items()}
    STICKER_MIN_SCORE: float = _config.get("sticker_min_score", 0.7)
    STICKER_CHANCE: float = _config.get("sticker_chance", 0.25)
    if STICKERS:
        SYSTEM_PROMPT = (
            f"{SYSTEM_PROMPT.rstrip()}\n\n{_config.get('sticker_prompt', '').rstrip()}\n"
            f"可用的貼圖：{'、'.join(STICKERS)}\n"
        )
    # Joining a group conversation without being called
    INTERJECT_CHANCE: float = _config.get("interject_chance", 0)
    INTERJECT_COOLDOWN_MINUTES: float = _config.get("interject_cooldown_minutes", 10)
    INTERJECT_PROMPT: str = _config.get("interject_prompt", "")
    # Tool rules added to the system prompt: our own tools, or Claude's built-in ones
    CUSTOM_TOOLS_PROMPT: str = _config.get("custom_tools_prompt", "")
    ANTHROPIC_TOOLS_PROMPT: str = _config.get("anthropic_tools_prompt", "")
    # Chat context: how much of the recent conversation the bot reads
    CONTEXT_MAX_MESSAGES: int = _config.get("context_max_messages", 30)
    CONTEXT_MAX_MINUTES: float = _config.get("context_max_minutes", 60)
    CONTEXT_MAX_IMAGES: int = _config.get("context_max_images", 2)
    CONTEXT_IMAGE_SIZE: int = _config.get("context_image_size", 1280)
    KEYWORDS: List[str] = _config.get("keywords", ["欸", "火雞"])
    ERROR_MESSAGE: str = _config.get(
        "error_message",
        "Sorry, I'm having trouble thinking right now. Please try again later."
    )
    TEMPERATURE: float = _config.get("temperature", 0.7)

    # Logging
    LOG_LEVEL_NAME: str = os.getenv("LOG_LEVEL", str(_config.get("log_level", "warning"))).upper()
    LOG_LEVEL: int = logging.getLevelName(LOG_LEVEL_NAME) if LOG_LEVEL_NAME in ("DEBUG", "INFO", "WARNING", "ERROR") else logging.WARNING
    # Third-party libraries (httpx, google_genai, uvicorn...) never go below WARNING
    THIRD_PARTY_LOG_LEVEL: int = max(LOG_LEVEL, logging.WARNING)
    # The LOG_FILE environment variable wins over config.yaml; empty means stderr only
    LOG_FILE: str = os.getenv("LOG_FILE", _config.get("log_file", "/var/log/turkey.log"))

    @classmethod
    def validate(cls) -> None:
        """Validate required settings."""
        if not cls.LINE_CHANNEL_ACCESS_TOKEN or not cls.LINE_CHANNEL_SECRET:
            logging.error("LINE_CHANNEL_ACCESS_TOKEN and LINE_CHANNEL_SECRET must be set.")
            sys.exit(1)

        if cls.API_FORMAT == "gemini" and not cls.GEMINI_API_KEY:
            logging.error("GEMINI_API_KEY must be set when using Gemini format.")
            sys.exit(1)

        if cls.API_FORMAT == "openai" and not cls.OPENAI_API_KEY:
            logging.error("OPENAI_API_KEY must be set when using OpenAI format.")
            sys.exit(1)

        if cls.API_FORMAT == "anthropic" and not cls.ANTHROPIC_API_KEY:
            logging.error("ANTHROPIC_API_KEY must be set when using Anthropic format.")
            sys.exit(1)

        for name in ("CONTEXT_MAX_MESSAGES", "CONTEXT_MAX_MINUTES", "CONTEXT_MAX_IMAGES", "CONTEXT_IMAGE_SIZE",
                     "INTERJECT_COOLDOWN_MINUTES"):
            value = getattr(cls, name)
            if type(value) not in ((int, float) if name.endswith("_MINUTES") else (int,)) or value < 0:
                logging.error(f"{name.lower()} must be a number, 0 or higher (whole, except for minutes).")
                sys.exit(1)

        for name in ("STICKER_MIN_SCORE", "STICKER_CHANCE", "INTERJECT_CHANCE"):
            value = getattr(cls, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                logging.error(f"{name.lower()} must be a number from 0 to 1.")
                sys.exit(1)

        for mood, sticker in cls.STICKERS.items():
            package_id, _, sticker_id = sticker.partition("/")
            if not (package_id.isdecimal() and sticker_id.isdecimal()):
                logging.error(f"Sticker '{mood}' must be 'package ID/sticker ID', not '{sticker}'.")
                sys.exit(1)

        if cls.ANTHROPIC_EFFORT not in ("low", "medium", "high", "xhigh", "max"):
            logging.error(
                f"Unknown anthropic_effort '{cls.ANTHROPIC_EFFORT}'. "
                "Must be one of: low, medium, high, xhigh, max."
            )
            sys.exit(1)

        if cls.GEMINI_THINKING_LEVEL not in ("MINIMAL", "LOW", "MEDIUM", "HIGH"):
            logging.error(
                f"Unknown gemini_thinking_level '{cls.GEMINI_THINKING_LEVEL.lower()}'. "
                "Must be one of: minimal, low, medium, high."
            )
            sys.exit(1)

        if cls.LOG_LEVEL_NAME not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            logging.error(
                f"Unknown log_level '{cls.LOG_LEVEL_NAME.lower()}'. "
                "Must be one of: debug, info, warning, error."
            )
            sys.exit(1)

        if cls.API_FORMAT not in ("gemini", "openai", "anthropic"):
            logging.error(f"Unknown API_FORMAT '{cls.API_FORMAT}'. Must be 'gemini', 'openai' or 'anthropic'.")
            sys.exit(1)


settings = Settings()
