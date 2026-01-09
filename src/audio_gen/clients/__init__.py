"""
TTS clients package.

This package provides a factory pattern implementation for different
Text-to-Speech providers with a consistent interface.
"""

import contextlib

from .base import BaseTTSClient
from .factory import TTSClientFactory

# Import specific clients (optional, for direct access)
with contextlib.suppress(ImportError):
    from .deepgram_client import DeepgramClient

with contextlib.suppress(ImportError):
    from .elevenlabs_client import ElevenLabsClient

with contextlib.suppress(ImportError):
    from .openai_client import OpenAIClient

with contextlib.suppress(ImportError):
    from .gemini_client import GeminiClient

__all__ = [
    "BaseTTSClient",
    "DeepgramClient",
    "ElevenLabsClient",
    "GeminiClient",
    "OpenAIClient",
    "TTSClientFactory",
]
