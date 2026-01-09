"""
SSML break processing utilities.

This module provides utilities for parsing and processing SSML break tags
in text input for TTS systems.
"""

import json
import re
from typing import Any, Optional

from .logger_config import get_module_logger

logger = get_module_logger()

# SSML tag patterns
SSML_BREAK_PATTERN = r'<break\s+time\s*=\s*["\'“”‘’]?([0-9.]+)s["\'“”‘’]?\s*/?>'
SSML_TAGS_PATTERN = r"<[^>]+>"

# Break duration thresholds for pause descriptions
SHORT_PAUSE_THRESHOLD = 0.5  # seconds
LONG_PAUSE_THRESHOLD = 2.0  # seconds


def _convert_to_timing_instructions(text: str) -> str:
    """
    Convert text with break tags to explicit timing instructions.

    Args:
        text: Text containing break tags

    Returns:
        Text with timing instructions like 'Say "X", wait Y seconds, then say "Z"'
    """
    if not re.search(SSML_BREAK_PATTERN, text):
        # No break tags, return as-is
        return text.strip()

    # Split text by break tags while keeping the break information
    parts = re.split(SSML_BREAK_PATTERN, text)

    if len(parts) == 1:
        # No breaks found
        return text.strip()

    instructions = []

    for i in range(0, len(parts)):
        if i % 2 == 0:  # Text part
            text_part = parts[i].strip()
            if text_part:
                if i == 0:
                    instructions.append(f'Say "{text_part}"')
                else:
                    instructions.append(f'"{text_part}"')
        else:  # Duration part (from the regex group)
            instructions.append("take a short pause, and then say")

    return ", ".join(instructions) + "."


class BreakProcessingError(Exception):
    """Exception raised when SSML break processing fails."""


def extract_break_info(text: str, tts_provider: str) -> dict[str, Any]:
    """
    Extract break information and clean text from input.

    Args:
        text: Input text potentially containing <break> tags
        tts_provider: Name of the TTS provider (e.g., "gemini") to determine text processing

    Returns:
        Dict containing:
            - clean_text: Text with break tags processed based on TTS provider
            - breaks: List of dicts with break info (position, duration, context, word_position)

    Raises:
        BreakProcessingError: If break processing fails
    """
    if not text or not isinstance(text, str):
        raise BreakProcessingError("Invalid text input")

    logger.debug(f"Extracting breaks from text of length: {len(text)}")
    breaks = []

    try:
        # Maximum reasonable break duration (seconds)
        # Cap at 4s to prevent excessively long pauses in educational content
        max_break_duration = 4.0

        # Find all break tags with their positions
        for match in re.finditer(SSML_BREAK_PATTERN, text):
            duration = float(match.group(1))

            # Validate break duration
            if duration > max_break_duration:
                logger.warning(
                    f"Break duration {duration}s exceeds maximum recommended {max_break_duration}s. "
                    f"Capping to {max_break_duration}s to prevent excessive silence."
                )
                duration = max_break_duration
            elif duration <= 0:
                logger.warning(
                    f"Invalid break duration {duration}s, skipping this break."
                )
                continue

            position = match.start()

            # Get surrounding context (up to 50 chars before and after)
            context_start = max(0, position - 50)
            context_end = min(len(text), position + 50)
            context = text[context_start:context_end]

            # Get the text before this break to count words
            text_before = text[:position]
            # Remove any previous break tags for accurate word count
            text_before_clean = re.sub(SSML_BREAK_PATTERN, " ", text_before)
            word_position = len(re.findall(r"\b\w+\b", text_before_clean))

            breaks.append(
                {
                    "duration": duration,
                    "position": position,
                    "word_position": word_position,
                    "context": context,
                }
            )

            logger.debug(
                f"Break found - duration: {duration}s, "
                f"after word #{word_position}, position: {position}"
            )

        # Process text based on TTS provider
        # NOTE: Instruction wrapping for Gemini was causing excessive pauses (20-30s instead of 1-2s)
        # Simply removing break tags works better - we add precise silences later via audio processing

        # IMPROVED: Ensure natural flow when removing breaks
        # Replace breaks with appropriate punctuation-aware spacing
        clean_text = text

        # Pattern: break after punctuation (?, !, .) - remove break, keep natural pause
        # The punctuation already signals a pause, so TTS will finish breath naturally
        clean_text = re.sub(
            r"([.!?])\s*" + SSML_BREAK_PATTERN + r"\s*", r"\1 ", clean_text
        )

        # Pattern: break after comma - replace with period for complete sentence boundary
        # This prevents TTS from trying to continue the sentence across the break point
        clean_text = re.sub(r"(,)\s*" + SSML_BREAK_PATTERN + r"\s*", r". ", clean_text)

        # Pattern: break in middle of sentence (no punctuation) - add period before break
        # This creates a natural sentence boundary so TTS completes the breath
        clean_text = re.sub(
            r"([a-zA-Z0-9])\s*" + SSML_BREAK_PATTERN + r"\s*", r"\1. ", clean_text
        )

        # Remove any remaining break tags (shouldn't be any, but just in case)
        clean_text = re.sub(SSML_BREAK_PATTERN, " ", clean_text)

        # Normalize spacing: no double spaces, no space before punctuation
        clean_text = re.sub(
            r"\s+([.!?,;:])", r"\1", clean_text
        )  # Remove space before punctuation
        clean_text = re.sub(r"[ \t]+", " ", clean_text)  # Collapse multiple spaces
        clean_text = clean_text.strip()

        word_count = len(re.findall(r"\b\w+\b", clean_text))
        logger.debug(
            f"Extracted {len(breaks)} breaks, "
            f"clean text length: {len(clean_text)} chars, "
            f"word count: {word_count}, "
            f"clean text: {clean_text}"
        )

        break_info: dict[str, Any] = {"clean_text": clean_text, "breaks": breaks}
        logger.debug(f"Break info: {json.dumps(break_info, indent=2)}")
        return break_info

    except Exception as e:
        raise BreakProcessingError(f"Failed to extract break info: {e}") from e


def strip_trailing_breaks(text: str) -> tuple[str, Optional[float]]:
    """
    Strip any trailing break tags from the text.

    It doesn't make sense to have break times after the audio ends,
    so we remove any break tags that appear at the end of the text.

    Args:
        text: Input text that may contain trailing break tags

    Returns:
        Tuple of (text with trailing breaks removed, duration of trailing break or None)

    Raises:
        BreakProcessingError: If processing fails
    """
    if not text:
        return text, None

    try:
        # Remove any trailing whitespace first
        text = text.rstrip()
        trailing_break_duration: Optional[float] = None

        # Keep removing trailing break tags until there are none left
        while True:
            # Find all break tag matches
            matches = list(re.finditer(SSML_BREAK_PATTERN, text))

            if not matches:
                # No break tags found
                break

            # Check if the last match is at the end of the text
            last_match = matches[-1]
            if last_match.end() == len(text):
                # Capture the duration of the trailing break (only the first one we encounter)
                if trailing_break_duration is None:
                    trailing_break_duration = float(last_match.group(1))

                # Remove this trailing break tag
                text = text[: last_match.start()].rstrip()
                logger.debug(
                    f"Removed trailing break tag with duration: {last_match.group(1)}s"
                )
            else:
                # Last break tag is not at the end, we're done
                break

        return text, trailing_break_duration

    except Exception as e:
        raise BreakProcessingError(f"Failed to strip trailing breaks: {e}") from e
