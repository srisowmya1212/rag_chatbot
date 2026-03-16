"""
Logging configuration using Loguru.

- Coloured console output (stdout)
- Rotating file log  → logs/app.log    (all INFO+, 10 MB rotation, 30-day retention)
- Rotating error log → logs/error.log  (ERROR+ only)
- InterceptHandler redirects stdlib logging (uvicorn, fastapi) into Loguru
"""
import logging
import sys
from pathlib import Path

from loguru import logger

from app.config import get_settings

settings = get_settings()


class InterceptHandler(logging.Handler):
    """Bridge: redirect stdlib logging records into Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Walk up the call stack to find the real caller
        frame, depth = sys._getframe(6), 6
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def setup_logging() -> None:
    """Configure all Loguru sinks. Call once at application startup."""
    log_dir = Path(settings.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # ── Console ──────────────────────────────────────────────────────────
    logger.add(
        sys.stdout,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        level=settings.LOG_LEVEL,
        colorize=True,
        enqueue=True,
    )

    # ── App log (INFO+) ───────────────────────────────────────────────────
    logger.add(
        str(log_dir / "app.log"),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
        level="INFO",
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        enqueue=True,
    )

    # ── Error log (ERROR+) ────────────────────────────────────────────────
    logger.add(
        str(log_dir / "error.log"),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}\n{exception}",
        level="ERROR",
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        backtrace=True,
        diagnose=True,
        enqueue=True,
    )

    # ── Intercept stdlib logging (uvicorn, fastapi) ───────────────────────
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error", "fastapi"):
        logging.getLogger(name).handlers = [InterceptHandler()]
        logging.getLogger(name).propagate = False


def get_logger(name: str):
    """Return a Loguru logger bound with the caller's module name."""
    return logger.bind(name=name)
