"""
Common logger configuration for the audio-gen module.

This module provides a centralized logger configuration that can be used
across all files in the audio-gen package.
"""

import inspect
import logging
import sys
from pathlib import Path
from typing import ClassVar, Optional, Union

# Common logger name for all audio-gen modules
LOGGER_NAME = "audio_gen"

# Default log level - change this to affect all modules
DEFAULT_LOG_LEVEL = logging.INFO


# ANSI color codes for terminal output
class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for different log levels."""

    # ANSI escape codes
    RESET = "\033[0m"
    BOLD = "\033[1m"

    # Colors
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    GRAY = "\033[90m"

    # Format for each log level
    FORMATS: ClassVar[dict[int, str]] = {
        logging.DEBUG: GRAY
        + "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        + RESET,
        logging.INFO: "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        logging.WARNING: YELLOW
        + BOLD
        + "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        + RESET,
        logging.ERROR: RED
        + BOLD
        + "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        + RESET,
        logging.CRITICAL: RED
        + BOLD
        + "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        + RESET,
    }

    def __init__(self) -> None:
        super().__init__(datefmt="%Y-%m-%d %H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        # Check if message contains specific emojis/markers for custom coloring
        message = str(record.msg)

        # Green for voiceover generation messages
        if "🎙️" in message or "Generating voiceover" in message:
            log_fmt = (
                self.GREEN
                + "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                + self.RESET
            )
        # Blue for success/completion messages
        elif "✅" in message or "Generated" in message or "Completed" in message:
            log_fmt = (
                self.BLUE
                + "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                + self.RESET
            )
        else:
            log_fmt = self.FORMATS.get(record.levelno, self.FORMATS[logging.INFO])

        formatter = logging.Formatter(log_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        return formatter.format(record)


def get_logger(module_name: Optional[str] = None) -> logging.Logger:
    """
    Get a configured logger for the audio-gen package.

    Args:
        module_name: Optional module name for more specific logging.
                    If provided, creates logger named "audio_gen.module_name"

    Returns:
        Configured logger instance
    """
    logger_name = f"{LOGGER_NAME}.{module_name}" if module_name else LOGGER_NAME

    logger = logging.getLogger(logger_name)

    # Only configure if not already configured
    if not logger.handlers:
        _configure_logger(logger)

    return logger


def _configure_logger(logger: logging.Logger) -> None:
    """Configure the logger with handlers and formatters."""
    logger.setLevel(DEFAULT_LOG_LEVEL)

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(DEFAULT_LOG_LEVEL)

    # Create colored formatter
    formatter = ColoredFormatter()
    console_handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(console_handler)

    # Prevent propagation to avoid duplicate logs
    logger.propagate = False


def set_log_level(level: Union[int, str]) -> None:
    """
    Set the log level for all audio-gen loggers.

    Args:
        level: Log level (e.g., logging.DEBUG, logging.INFO, "DEBUG", "INFO")
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper())

    # Update the main logger and all its children
    main_logger = logging.getLogger(LOGGER_NAME)
    main_logger.setLevel(level)

    # Update all handlers
    for handler in main_logger.handlers:
        handler.setLevel(level)

    # Update child loggers
    for name, child_logger in logging.getLogger().manager.loggerDict.items():
        if isinstance(child_logger, logging.Logger) and name.startswith(LOGGER_NAME):
            child_logger.setLevel(level)
            for handler in child_logger.handlers:
                handler.setLevel(level)


# Convenience function to get logger with current module name
def get_module_logger() -> logging.Logger:
    """
    Get a logger for the calling module.

    This automatically determines the module name from the call stack.
    """
    frame = inspect.currentframe()
    if frame and frame.f_back:
        module_name = Path(frame.f_back.f_globals.get("__file__", "")).stem
        return get_logger(module_name)
    return get_logger()
