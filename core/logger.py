"""Logging system with secret scrubbing and dual trace outputs."""

import logging
import re
import sys
from pathlib import Path
from typing import Optional


class SecretScrubbingFormatter(logging.Formatter):
    """Formatter that scrubs API keys and sensitive tokens from log outputs."""

    SECRET_PATTERNS = [
        re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
        re.compile(r"nvapi-[A-Za-z0-9_-]{20,}"),
        re.compile(r"gsk_[A-Za-z0-9_-]{20,}"),
        re.compile(r"hf_[A-Za-z0-9_-]{20,}"),
        re.compile(r"bearer\s+[A-Za-z0-9_\-\.]{20,}", re.IGNORECASE),
    ]

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        for pattern in self.SECRET_PATTERNS:
            formatted = pattern.sub("[REDACTED_SECRET]", formatted)
        return formatted


def _default_trace_file() -> str:
    # Under the data root (gitignored), not the repo root: the trace grew to megabytes there
    from core.paths import data_path
    return str(data_path("logs", "peter_trace.log"))


def setup_logger(log_level: str = "INFO", trace_file: Optional[str] = None) -> logging.Logger:
    trace_file = trace_file or _default_trace_file()
    logger = logging.getLogger("peter")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Console Handler (INFO+)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    console_fmt = SecretScrubbingFormatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # File Trace Handler (DEBUG+)
    try:
        from logging.handlers import RotatingFileHandler
        Path(trace_file).parent.mkdir(parents=True, exist_ok=True)
        # 5 MB per file, 3 old files kept
        file_handler = RotatingFileHandler(trace_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = SecretScrubbingFormatter(
            "%(asctime)s [%(levelname)s] [%(name)s:%(filename)s:%(lineno)d] %(message)s"
        )
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)
    except Exception as e:
        sys.stderr.write(f"Warning: Could not initialize log file {trace_file}: {e}\n")

    return logger


logger = setup_logger()
