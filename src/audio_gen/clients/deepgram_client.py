"""
Deepgram TTS client implementation.

This module provides the Deepgram implementation of the BaseTTSClient interface.
Note: Deepgram is used for transcription only, not for speech generation.
"""

import logging
import os
from typing import Any, Optional

from deepgram import DeepgramClient as DeepgramSDKClient  # type: ignore[import-untyped]

from audio_gen.clients.base import BaseTTSClient
from audio_gen.models import TranscriptionResult, WordTimestamp
from audio_gen.utils.concurrency_utils import concurrency_slots
from audio_gen.utils.retry_utils import api_retry


class DeepgramClient(BaseTTSClient):
    """
    Deepgram client implementation.

    This client handles audio transcription using Deepgram's Nova-3 model.
    Note: Deepgram is used for transcription only. Speech generation is not supported.
    """

    # Default settings
    DEFAULT_MODEL = "nova-3"
    FALLBACK_MODEL = "nova-2"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs: Any,
    ):
        """
        Initialize the Deepgram client.

        Args:
            api_key (str, optional): Deepgram API key. If not provided, will look for
                DEEPGRAM_API_KEY environment variable.
            model (str, optional): Deepgram model to use for transcription.
                Defaults to 'nova-3'.
            logger (logging.Logger, optional): Custom logger.
            **kwargs: Additional settings.
        """
        super().__init__(api_key, logger)

        # Set API key
        self.api_key = api_key or os.environ.get("DEEPGRAM_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Deepgram API key must be provided either through the constructor "
                "or as an environment variable DEEPGRAM_API_KEY"
            )

        self.model = model or self.DEFAULT_MODEL

        # Initialize Deepgram client
        self.deepgram_client = DeepgramSDKClient(api_key=self.api_key)

    def generate_speech(self, text: str, output_dir: str, file_name: str) -> Optional[str]:
        """
        Generate speech for the given text.

        Note: Deepgram does not support speech generation. This method is not implemented.

        Args:
            text (str): Text to convert to speech
            output_dir (str): Directory where the audio file will be saved
            file_name (str): Base name for the output file (without extension)

        Returns:
            None: Deepgram does not support speech generation

        Raises:
            NotImplementedError: This method is not supported for Deepgram
        """
        self.logger.error("Deepgram does not support speech generation")
        raise NotImplementedError(
            "Deepgram is a transcription-only service. "
            "Use OpenAI, Gemini, or ElevenLabs for speech generation."
        )

    @concurrency_slots(slots=3, lock_name="transcribe_deepgram")
    @api_retry(max_attempts=3)
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to extract word-level timestamps using Deepgram.

        Args:
            audio_path (str): Path to the audio file to transcribe

        Returns:
            TranscriptionResult: Transcription with word-level timestamps

        Raises:
            RuntimeError: If transcription fails
        """
        self.logger.info(f"Starting Deepgram transcription for file: {audio_path}")

        # Get audio duration for logging
        try:
            audio_duration = self.get_audio_duration(audio_path)
            self.logger.debug(f"Audio file duration: {audio_duration:.2f} seconds")
        except Exception as e:
            self.logger.error(f"Failed to determine audio duration: {e}")
            raise RuntimeError(
                f"Cannot process audio file - duration analysis failed: {e}"
            ) from e

        try:
            # Read audio file
            with open(audio_path, "rb") as audio_file:
                buffer_data = audio_file.read()

            self.logger.info(
                f"Making Deepgram API call - Model: {self.model}, "
                f"Smart Format: True"
            )

            # Call Deepgram API
            response = self.deepgram_client.listen.v1.media.transcribe_file(
                request=buffer_data,
                model=self.model,
                smart_format=True,
                punctuate=True,
                utterances=False,
                diarize=False,
                language="en",
            )

            self.logger.debug("Deepgram transcription API call completed")

            # Extract results
            result = response.results.channels[0].alternatives[0]

            # Process words with timestamps
            self.logger.debug(
                f"Processing {len(result.words)} words from Deepgram response"
            )
            word_timestamps = []

            for i, word in enumerate(result.words):
                # Use punctuated_word if available, otherwise use word
                word_text = word.punctuated_word or word.word

                # Limit timestamps to 3 decimal places
                start_time = round(word.start, 3)
                end_time = round(word.end, 3)

                word_timestamps.append(
                    WordTimestamp(
                        word=word_text,
                        start_time=start_time,
                        end_time=end_time,
                    )
                )

                # Log all words for debugging
                self.logger.debug(
                    f"Word {i + 1}: '{word_text}' ({start_time:.2f}s - {end_time:.2f}s)"
                )

            total_duration = word_timestamps[-1].end_time if word_timestamps else 0
            self.logger.info(
                f"Deepgram transcription completed - Words: {len(word_timestamps)}, "
                f"Duration: {total_duration:.2f}s"
            )

            return TranscriptionResult(words=word_timestamps)

        except Exception as e:
            self.logger.error(f"Deepgram transcription failed: {e!s}")
            raise

    def get_client_info(self) -> dict[str, str]:
        """
        Get information about the Deepgram client.

        Returns:
            dict[str, str]: Dictionary containing client information
        """
        return {
            "provider": "deepgram",
            "model": self.model,
            "supports_generation": "false",
            "supports_transcription": "true",
        }

