"""
ElevenLabs TTS client implementation.

This module provides the ElevenLabs implementation of the BaseTTSClient interface.
"""

import logging
import os
from typing import Any, Optional

from elevenlabs import ElevenLabs, VoiceSettings

from audio_gen.clients.base import BaseTTSClient
from audio_gen.models import TranscriptionResult, WordTimestamp
from audio_gen.utils.concurrency_utils import concurrency_slots
from audio_gen.utils.retry_utils import api_retry, tts_retry


class ElevenLabsClient(BaseTTSClient):
    """
    ElevenLabs TTS client implementation.

    This client handles voice generation using the ElevenLabs API with optimal
    settings for educational content.
    """

    # Default voice settings - optimized for educational content
    DEFAULT_VOICE_NAME = "Carl"  # Default voice
    DEFAULT_MODEL_ID = "eleven_v3"  # Updated to v3 for better quality
    DEFAULT_VOICE_ID = "z9fAnlkpzviPz146aGWa"  # Primary optimized voice
    TRANSCRIPTION_MODEL = "scribe_v1"

    def __init__(
        self,
        api_key: Optional[str] = None,
        voice_id: Optional[str] = None,
        model_id: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs: Any,
    ):
        """
        Initialize the ElevenLabs TTS client.

        Args:
            api_key (str, optional): ElevenLabs API key. If not provided, will look for
                ELEVENLABS_API_KEY environment variable.
            voice_id (str, optional): ElevenLabs voice ID to use for synthesis.
            model_id (str, optional): ElevenLabs model ID to use for synthesis.
            logger (logging.Logger, optional): Custom logger.
            **kwargs: Additional settings (voice_settings, output_format, etc.)
        """
        super().__init__(api_key, logger)

        # Set API key
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ElevenLabs API key must be provided either through the constructor "
                "or as an environment variable ELEVENLABS_API_KEY"
            )

        self.voice_id = voice_id or self.DEFAULT_VOICE_ID
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        # Set voice settings with proper type
        voice_settings_input = kwargs.get("voice_settings")
        if isinstance(voice_settings_input, VoiceSettings):
            self.voice_settings = voice_settings_input
        else:
            self.voice_settings = VoiceSettings(
                stability=1.0,  # Clean, artifact-free audio
                similarity_boost=0.2,  # Natural enthusiasm without over-emphasis
                style=0.2,  # Professional yet engaging delivery
                use_speaker_boost=False,  # Clean output
                speed=0.7,  # Comfortable pace for educational content
            )
        self.output_format = kwargs.get("output_format") or "mp3_44100_192"

        # Initialize ElevenLabs client for transcription
        self.elevenlabs_client = ElevenLabs(api_key=self.api_key)

    @concurrency_slots(slots=3, lock_name="tts_elevenlabs")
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
        self.logger.info(f"Starting ElevenLabs speech generation for file: {file_name}")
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
                f"Making ElevenLabs TTS API call - Model: {self.model_id}, "
                f"Voice: {self.voice_id}, Format: {self.output_format}"
            )

            # Use ElevenLabs client to generate speech with optimal settings
            audio_generator = self.elevenlabs_client.text_to_speech.convert(
                voice_id=self.voice_id,
                output_format=self.output_format,
                text=normalized_text,
                model_id=self.model_id,
                voice_settings=self.voice_settings,
            )

            # Write the audio file
            self.logger.debug("Writing audio data to file")
            chunk_count = 0
            total_bytes = 0
            with open(output_path, "wb") as f:
                for chunk in audio_generator:
                    f.write(chunk)
                    chunk_count += 1
                    total_bytes += len(chunk)

            self.logger.info(
                f"ElevenLabs speech generation completed - File: {output_path}, "
                f"Size: {total_bytes:,} bytes, Chunks: {chunk_count}"
            )

            return output_path

        except Exception as e:
            self.logger.error(f"ElevenLabs speech generation failed: {e!s}")
            raise RuntimeError(f"Speech generation failed: {e}") from e

    @concurrency_slots(slots=3, lock_name="transcribe_elevenlabs")
    @api_retry(max_attempts=3)
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to extract word-level timestamps using ElevenLabs.

        Args:
            audio_path (str): Path to the audio file to transcribe

        Returns:
            TranscriptionResult: Transcription with word-level timestamps
        """
        self.logger.info(f"Starting ElevenLabs transcription for file: {audio_path}")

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
                    f"Making ElevenLabs Speech-to-Text API call - "
                    f"Model: {self.TRANSCRIPTION_MODEL}, Language: eng"
                )

                response = self.elevenlabs_client.speech_to_text.convert(
                    model_id=self.TRANSCRIPTION_MODEL,
                    file=audio_file,
                    tag_audio_events=False,
                    language_code="eng",
                    diarize=False,
                )
                self.logger.debug("ElevenLabs transcription API call completed")

            # Convert to our standard format
            self.logger.debug(
                f"Processing {len(response.words)} words from ElevenLabs response"
            )
            word_timestamps = []

            for i, word in enumerate(response.words):
                if word.start is None or word.end is None:
                    self.logger.error(
                        f"Invalid word data at index {i}: '{word.text}' has "
                        f"None start or end time"
                    )
                    raise ValueError(
                        f"Invalid word data: {word.text} has None start or end time"
                    )

                word_timestamps.append(
                    WordTimestamp(
                        word=word.text,
                        start_time=round(word.start, 3),
                        end_time=round(word.end, 3),
                    )
                )

                # Log all words for debugging
                self.logger.debug(
                    f"Word {i + 1}: '{word.text}' ({word.start:.2f}s - {word.end:.2f}s)"
                )

            total_duration = word_timestamps[-1].end_time if word_timestamps else 0
            self.logger.info(
                f"ElevenLabs transcription completed - Words: {len(word_timestamps)}, "
                f"Duration: {total_duration:.2f}s"
            )

            return TranscriptionResult(words=word_timestamps)

        except Exception as e:
            self.logger.error(f"ElevenLabs transcription failed: {e!s}")
            raise

    def get_client_info(self) -> dict[str, str]:
        """
        Get information about the ElevenLabs TTS client.

        Returns:
            dict[str, str]: Dictionary containing client information
        """
        return {
            "provider": "elevenlabs",
            "model": self.model_id,
            "voice_id": self.voice_id,
            "output_format": self.output_format,
            "stability": str(self.voice_settings.stability),
            "similarity_boost": str(self.voice_settings.similarity_boost),
            "style": str(self.voice_settings.style),
        }
