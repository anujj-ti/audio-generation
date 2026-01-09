"""
OpenAI TTS client implementation.

This module provides the OpenAI implementation of the BaseTTSClient interface.
"""

import logging
import os
from typing import Any, Optional

from openai import OpenAI

from audio_gen.clients.base import BaseTTSClient
from audio_gen.models import TranscriptionResult, WordTimestamp
from audio_gen.utils.concurrency_utils import concurrency_slots
from audio_gen.utils.retry_utils import api_retry, tts_retry


class OpenAIClient(BaseTTSClient):
    """
    OpenAI TTS client implementation.

    This client handles voice generation using OpenAI's Text-to-Speech API.
    """

    # Default voice settings
    DEFAULT_VOICE = "nova"
    DEFAULT_MODEL = "tts-1"
    TRANSCRIPTION_MODEL = "whisper-1"

    def __init__(
        self,
        api_key: Optional[str] = None,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs: Any,
    ):
        """
        Initialize the OpenAI TTS client.

        Args:
            api_key (str, optional): OpenAI API key. If not provided, will look for
                OPENAI_API_KEY environment variable.
            voice (str, optional): OpenAI voice to use for synthesis.
            model (str, optional): OpenAI model to use for synthesis.
            logger (logging.Logger, optional): Custom logger.
            **kwargs: Additional settings.
        """
        super().__init__(api_key, logger)

        # Set API key
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key must be provided either through the constructor "
                "or as an environment variable OPENAI_API_KEY"
            )

        self.voice = voice or self.DEFAULT_VOICE
        self.model = model or self.DEFAULT_MODEL

        # Initialize OpenAI client for transcription
        self.openai_client = OpenAI(api_key=self.api_key)

    @concurrency_slots(slots=3, lock_name="tts_openai")
    @tts_retry(max_attempts=3)
    def generate_speech(self, text: str, output_dir: str, file_name: str) -> str:
        """
        Generate speech for the given text and save to the specified output path.

        IMPORTANT: Generates consistent MP3 output format for compatibility across all TTS providers.
        This ensures seamless interoperability with BreakSpeechProcessor and other audio workflows.

        Args:
            text (str): Text to convert to speech
            output_dir (str): Directory where the audio file will be saved
            file_name (str): Base name for the output file (without extension)

        Returns:
            str: Path to the generated MP3 audio file

        Raises:
            ValueError: If text is invalid or empty
            RuntimeError: If speech generation fails
        """
        self.logger.info(f"Starting OpenAI speech generation for file: {file_name}")
        self.logger.debug(f"Input text length: {len(text)} characters")

        # Normalize text (inherited from base)
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            self.logger.error("Text normalization resulted in empty text")
            raise ValueError("Invalid or empty text provided for speech generation")

        self.logger.debug(f"Normalized text: '{normalized_text}'")

        try:
            # Create output directory if it doesn't exist
            output_path = os.path.join(output_dir, f"{file_name}.mp3")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            self.logger.debug(f"Output path: {output_path}")

            # API call logging
            self.logger.info(
                f"Making OpenAI TTS API call - Model: {self.model}, "
                f"Voice: {self.voice}, Format: mp3"
            )

            # Use OpenAI client to generate speech with streaming
            with self.openai_client.audio.speech.with_streaming_response.create(
                model=self.model,
                voice=self.voice,
                input=normalized_text,
                response_format="mp3",
            ) as response:
                self.logger.debug("Streaming audio data to file")
                response.stream_to_file(output_path)

            # Get file size for logging
            file_size = os.path.getsize(output_path)
            self.logger.info(
                f"OpenAI speech generation completed - File: {output_path}, "
                f"Size: {file_size:,} bytes"
            )

            return output_path

        except Exception as e:
            self.logger.error(f"OpenAI speech generation failed: {e!s}")
            raise RuntimeError(f"Speech generation failed: {e}") from e

    @concurrency_slots(slots=3, lock_name="transcribe_openai")
    @api_retry(max_attempts=3)
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to extract word-level timestamps using OpenAI Whisper.

        Args:
            audio_path (str): Path to the audio file to transcribe

        Returns:
            TranscriptionResult: Transcription with word-level timestamps
        """
        self.logger.info(f"Starting OpenAI transcription for file: {audio_path}")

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
            with open(audio_path, "rb") as audio_file:
                self.logger.info(
                    f"Making OpenAI Whisper API call - Model: {self.TRANSCRIPTION_MODEL}, "
                    "Format: verbose_json, Granularity: word"
                )

                transcription = self.openai_client.audio.transcriptions.create(
                    prompt="""Transcribe the audio exactly as spoken.
- Include breathing sounds as "[breath]".
- Use " " (a single space inside quotes) only to mark absolute silence.
- Ensure each word's start and end times capture the complete word (not cut off).
- The gap between one word's end time and the next word's start time should represent pure silence only.""",
                    file=audio_file,
                    model=self.TRANSCRIPTION_MODEL,
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                )
                self.logger.debug("OpenAI transcription API call completed")

            transcription_words = transcription.words

            if transcription_words is None:
                self.logger.error("No words found in OpenAI transcription response")
                raise ValueError("No words found in the transcription")

            self.logger.debug(
                f"Processing {len(transcription_words)} words from OpenAI response"
            )

            # Convert to our standard format
            word_timestamps = []
            for i, word in enumerate(transcription_words):
                word_timestamps.append(
                    WordTimestamp(
                        word=word.word,
                        start_time=round(word.start, 3),
                        end_time=round(word.end, 3),
                    )
                )

                # Log all words for debugging
                self.logger.debug(
                    f"Word {i + 1}: '{word.word}' ({word.start:.2f}s - {word.end:.2f}s)"
                )

            total_duration = word_timestamps[-1].end_time if word_timestamps else 0
            self.logger.info(
                f"OpenAI transcription completed - Words: {len(word_timestamps)}, "
                f"Duration: {total_duration:.2f}s"
            )

            return TranscriptionResult(words=word_timestamps)

        except Exception as e:
            self.logger.error(f"OpenAI transcription failed: {e!s}")
            raise

    def get_client_info(self) -> dict[str, str]:
        """
        Get information about the OpenAI TTS client.

        Returns:
            dict[str, str]: Dictionary containing client information
        """
        return {
            "provider": "openai",
            "model": self.model,
            "voice": self.voice,
        }
