"""
Audio generation library for creating voiceovers with multiple TTS providers.

This library provides a clean API for generating audio from text using various
TTS providers (ElevenLabs, OpenAI, Gemini) and transcription services.

High-level API:
    from audio_gen import run_pipeline, AudioConfig

Processors:
    from audio_gen.processors import BreakSpeechProcessor, OpenAIReviewer

Clients:
    from audio_gen.clients import TTSClientFactory, BaseTTSClient

Models:
    from audio_gen.models import WordTimestamp, TranscriptionResult
"""

# High-level API - simple functions for common use cases
from .index import AudioConfig, run_pipeline

__version__ = "0.1.0"

__all__ = [
    "AudioConfig",
    "__version__",
    "run_pipeline",
]
