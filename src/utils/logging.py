"""Consistent application logging configuration."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure one concise timestamped console handler if none exists."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
