import logging
from pathlib import Path

from config import settings


def setup_logging() -> None:
    """
    Call once at app startup. Configures a file-only logger at
    ./logs/repomate.log — nothing is printed to the console.

    Log level is controlled by LOG_LEVEL in .env (defaults to INFO).
    Set LOG_LEVEL=DEBUG to see per-chunk detail during ingestion.
    """
    log_level = getattr(settings, "log_level", "INFO").upper()

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_dir / "repomate.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)

    # Quiet down noisy third-party loggers unless we're specifically debugging them
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("git").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
