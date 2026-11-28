#!/usr/bin/env python3
"""Entry point for Turkey bot."""

import logging

import uvicorn

from turkey.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "turkey.main:app",
        host="0.0.0.0",
        port=7777,
        reload=False,
        log_level=logging.getLevelName(settings.THIRD_PARTY_LOG_LEVEL).lower(),
    )
