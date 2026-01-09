"""
Abstract base class for TTS (Text-to-Speech) clients.

This module defines the interface that all TTS client implementations must follow.
"""

import logging
import re
from abc import ABC, abstractmethod
from typing import Optional

import librosa

from audio_gen.models import TranscriptionResult
from audio_gen.utils.logger_config import get_logger


class BaseTTSClient(ABC):
    """
    Abstract base class for Text-to-Speech clients.

    All TTS client implementations must inherit from this class and implement
    the required abstract methods.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize the TTS client.

        Args:
            api_key (str, optional): API key for the TTS service. If not provided,
                implementations should look for appropriate environment variables.
            logger (logging.Logger, optional): Custom logger. If not provided,
                implementations should create a default logger.
        """
        self.api_key = api_key
        self.logger = logger or self._setup_default_logger()

    @abstractmethod
    def generate_speech(self, text: str, output_dir: str, file_name: str) -> Optional[str]:
        """
        Generate speech for the given text and save to the specified output path.

        Args:
            text (str): Text to convert to speech
            output_dir (str): Directory where the audio file will be saved
            file_name (str): Base name for the output file (without extension)

        Returns:
            str | None: Path to the generated audio file, or None if failed
        """
        pass

    def _normalize_text(self, text: str) -> str:
        """
        Normalize text for better speech synthesis.

        This implementation is shared across all TTS clients.

        Args:
            text (str): The text to normalize

        Returns:
            str: Normalized text

        Example:
            >>> client._normalize_text("Hello...  world!!!   How are you??")
            'Hello... world!!! How are you??'
            >>> client._normalize_text("Hi there.Next sentence starts here.")
            'Hi there. Next sentence starts here.'
        """
        if not text or not isinstance(text, str):
            self.logger.warning(f"Invalid text provided: {text}")
            return ""

        # Apply normalization similar to the index.js implementation
        text = re.sub(r"\.+$", ".", text)  # Replace trailing dots with single dot
        text = re.sub(r"\s+", " ", text)  # Replace multiple spaces with single space
        text = re.sub(
            r"([.!?])\s*(?=[A-Z])", r"\1 ", text
        )  # Ensure space after punctuation before capital letter
        text = re.sub(r"\s+([.,!?])", r"\1", text)  # Remove spaces before punctuation

        return text.strip()

    def _setup_default_logger(self) -> logging.Logger:
        """
        Set up and return a default logger using common configuration.

        This uses the centralized logger configuration for consistency
        across all TTS clients.

        Returns:
            logging.Logger: Configured logger instance
        """
        return get_logger(self.__class__.__name__)

    def get_audio_duration(self, audio_path: str) -> float:
        """
        Get the duration of an audio file using librosa.

        Args:
            audio_path (str): Path to the audio file

        Returns:
            float: Duration in seconds

        Raises:
            Exception: If librosa fails to read the file or other errors occur
        """
        try:
            duration = float(librosa.get_duration(path=audio_path))
            self.logger.debug(
                f"Audio duration for {audio_path}: {duration:.2f} seconds"
            )
            return duration
        except Exception as e:
            self.logger.error(f"Failed to get audio duration for {audio_path}: {e}")
            raise

    @abstractmethod
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to extract word-level timestamps.

        Args:
            audio_path (str): Path to the audio file to transcribe

        Returns:
            TranscriptionResult: Transcription with word-level timestamps
        """
        pass

    @abstractmethod
    def get_client_info(self) -> dict[str, str]:
        """
        Get information about the TTS client.

        Returns:
            dict[str, str]: Dictionary containing client information such as
                provider name, model, voice, etc.
        """
        pass
