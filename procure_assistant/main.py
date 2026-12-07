"""Entry point: `uv run procure-assistant`."""

from __future__ import annotations

import logging

import uvicorn

from . import telemetry
from .api import create_app
from .config import get_settings


def configure_logging(level: str, fmt: str = "text") -> None:
    # Every record carries the request id and passes through the secret-masking filter.
    telemetry.configure_logging(level, fmt)
    # Request URLs and model payloads can carry project data; keep client logs quiet.
    for noisy in ("httpx", "httpcore", "openai", "langchain", "langgraph"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def app_factory():
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    return create_app(settings)


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "procure_assistant.main:app_factory", factory=True, host=settings.host, port=settings.port,
        log_level=settings.log_level.lower(), access_log=False, server_header=False,
    )


if __name__ == "__main__":
    main()
