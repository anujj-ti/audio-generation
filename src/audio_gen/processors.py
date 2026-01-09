"""
Audio processing components.

This module provides high-level processors for audio generation and review.
"""

from .llm import OpenAIReviewer
from .utils.break_speech_processor import BreakSpeechProcessor

__all__ = [
    "BreakSpeechProcessor",
    "OpenAIReviewer",
]

