"""
Gemini TTS client implementation.

This module provides the Google Gemini implementation of the BaseTTSClient interface.
"""

import json
import logging
import os
import subprocess
import wave
from typing import Any, Optional, cast

from google import genai
from google.genai import types

from audio_gen.clients.base import BaseTTSClient
from audio_gen.models import TranscriptionResult, WordTimestamp
from audio_gen.utils.concurrency_utils import concurrency_slots
from audio_gen.utils.retry_utils import api_retry, tts_retry

# Constants
CLOSE_TIMESTAMP_THRESHOLD = 0.3  # 300ms threshold for timestamp adjustment


class GeminiClient(BaseTTSClient):
    """
    Gemini TTS client implementation.

    This client handles voice generation using Google's Gemini Text-to-Speech API.
    """

    # Default voice settings
    DEFAULT_MODEL = "gemini-2.5-flash-preview-tts"
    FALLBACK_MODEL = "gemini-2.5-pro-preview-tts"
    DEFAULT_VOICE_NAME = "Zephyr"  # Google's default voice
    DEFAULT_ANALYSIS_MODEL = "gemini-2.5-pro"  # Model for audio analysis

    def __init__(
        self,
        api_key: Optional[str] = None,
        voice_name: Optional[str] = None,
        model: Optional[str] = None,
        analysis_model: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs: Any,
    ):
        """
        Initialize the Gemini TTS client.

        Args:
            api_key (str, optional): Gemini API key. If not provided, will look for
                GEMINI_API_KEY environment variable.
            voice_name (str, optional): Google Gemini voice name to use for synthesis.
            model (str, optional): Google Gemini model to use for synthesis.
            analysis_model (str, optional): Google Gemini model for audio analysis.
            logger (logging.Logger, optional): Custom logger.
            **kwargs: Additional settings.
        """
        super().__init__(api_key, logger)

        # Set API key
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key must be provided either through the constructor "
                "or as an environment variable GEMINI_API_KEY"
            )

        self.voice_name = voice_name or self.DEFAULT_VOICE_NAME
        self.model = model or self.DEFAULT_MODEL
        self.analysis_model = analysis_model or self.DEFAULT_ANALYSIS_MODEL

        # Initialize Gemini client and types
        self.client = genai.Client(api_key=self.api_key)
        self.types = types

    def _write_wav_file(
        self,
        filename: str,
        pcm_data: bytes,
        channels: int = 1,
        rate: int = 24000,
        sample_width: int = 2,
    ) -> None:
        """Write PCM data to a WAV file using Python's wave module."""
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(rate)
            wf.writeframes(pcm_data)

    @concurrency_slots(slots=3, lock_name="tts_gemini")
    @tts_retry(max_attempts=3)
    def generate_speech(self, text: str, output_dir: str, file_name: str) -> str:
        """
        Generate speech for the given text and save to the specified output path.

        IMPORTANT: Generates consistent MP3 output format for compatibility across all TTS providers.
        This ensures seamless interoperability with BreakSpeechProcessor and other audio workflows.
        Audio is generated as WAV from Gemini API, then converted to MP3 for consistency.

        Args:
            text (str): Text to convert to speech
            output_dir (str): Directory where the audio file will be saved
            file_name (str): Base name for the output file (without extension)

        Returns:
            str: Path to the generated MP3 audio file

        Raises:
            ValueError: If text is invalid or empty
            RuntimeError: If speech generation or MP3 conversion fails
        """
        self.logger.debug(f"Starting Gemini speech generation for file: {file_name}")
        self.logger.debug(f"Input text length: {len(text)} characters")

        # Normalize and prepare text
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            self.logger.error("Text normalization resulted in empty text")
            raise ValueError("Invalid or empty text provided for speech generation")

        self.logger.debug(f"Normalized text: '{normalized_text}'")

        # Add instruction text for better TTS quality
        instructed_text = self._prepend_instruction_text(normalized_text)
        self.logger.debug(f"Instructed text: {instructed_text}")

        try:
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
            self.logger.debug(f"Output directory prepared: {output_dir}")

            # API call logging
            self.logger.debug(
                f"Making Gemini TTS API call - Model: {self.model}, "
                f"Voice: {self.voice_name}, Temperature: 0.7"
            )

            # Generate content using simplified approach
            response = self.client.models.generate_content(
                model=self.model,
                contents=instructed_text,
                config=self.types.GenerateContentConfig(
                    temperature=0.7,
                    response_modalities=["AUDIO"],
                    speech_config=self.types.SpeechConfig(
                        voice_config=self.types.VoiceConfig(
                            prebuilt_voice_config=self.types.PrebuiltVoiceConfig(
                                voice_name=self.voice_name
                            )
                        )
                    ),
                ),
            )

            # Extract audio data directly
            if not (
                response.candidates
                and response.candidates[0].content
                and response.candidates[0].content.parts
                and response.candidates[0].content.parts[0].inline_data
                and response.candidates[0].content.parts[0].inline_data.data
            ):
                self.logger.error("No audio data received from Gemini API")
                raise RuntimeError("No audio data received from Gemini API")

            audio_data = response.candidates[0].content.parts[0].inline_data.data
            if not audio_data:
                self.logger.error("Empty audio data received from Gemini API")
                raise RuntimeError("Empty audio data received from Gemini API")

            total_bytes = len(audio_data)
            self.logger.debug(f"Received audio data: {total_bytes:,} bytes")

            # Save as WAV file first
            wav_path = os.path.join(output_dir, f"{file_name}.wav")
            self.logger.debug(f"Saving audio as WAV: {wav_path}")
            self._write_wav_file(wav_path, audio_data)

            # Convert to MP3 (required for consistency)
            mp3_path = os.path.join(output_dir, f"{file_name}.mp3")
            self.logger.debug(f"Converting to MP3: {mp3_path}")
            if not self.convert_to_mp3(wav_path, mp3_path):
                self.logger.error("Failed to convert WAV to MP3 format")
                raise RuntimeError("Failed to convert WAV to MP3 format")

            # Clean up intermediate WAV file after successful conversion
            try:
                os.remove(wav_path)
                self.logger.debug(f"Cleaned up intermediate WAV file: {wav_path}")
            except Exception as e:
                self.logger.warning(f"Failed to clean up WAV file {wav_path}: {e}")

            # Get final file size
            final_size = os.path.getsize(mp3_path)
            self.logger.debug(
                f"Gemini speech generation completed - File: {mp3_path}, "
                f"Size: {final_size:,} bytes"
            )

            return mp3_path

        except Exception as e:
            self.logger.error(f"Gemini speech generation failed: {e}")
            raise RuntimeError(f"Speech generation failed: {e}") from e

    def _prepend_instruction_text(self, text: str) -> str:
        """Prepend instruction text to improve TTS quality."""
        if text.startswith("Read the following text out loud:") or text.startswith(
            "Read this educational content"
        ):
            return text
        return (
            f"Read this educational content in a friendly manner, but not overly peppy. "
            f"Speak continuously and smoothly - do not add extra pauses between sentences. "
            f"Keep a steady pace throughout:\n{text}"
        )

    def convert_to_mp3(self, wav_path: str, mp3_path: str) -> bool:
        """Convert WAV to MP3 using ffmpeg."""
        try:
            cmd = [
                "ffmpeg",
                "-i",
                wav_path,
                "-codec:a",
                "mp3",
                "-b:a",
                "192k",
                "-y",
                mp3_path,
            ]

            _ = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return os.path.exists(mp3_path)

        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            self.logger.error(f"MP3 conversion failed: {e}")
            return False

    def _get_transcription_prompt(self, audio_duration: float) -> str:
        """
        Generate the prompt for Gemini transcription API.

        Args:
            audio_duration: Duration of the audio file in seconds

        Returns:
            str: The prompt for transcription
        """
        return (
            "You are an AI specializing in precise audio analysis. I need "
            "extremely accurate word-level timestamps for the attached audio file. "
            "Your task is critical for proper synchronization with "
            "visual elements.\n\n"
            f"The audio file is exactly {audio_duration:.2f} seconds "
            f"long.\n\n"
            "For each word in the audio, determine the EXACT start time and "
            "end time in seconds. Be extremely precise.\n"
            "Requirements:\n"
            "1. The first word MUST start at 0 seconds or very close to it\n"
            f"2. The last word's end time MUST NOT exceed the total "
            f"audio duration of {audio_duration:.2f} seconds\n"
            "3. All timestamps must be accurate to the millisecond\n"
            "4. There should be no gaps or overlaps between words\n"
            "5. Return ONLY a valid JSON object with this exact structure:\n"
            "```json\n"
            "{'words': [{'word': 'w1', 'start_time': 0.0, 'end_time': 0.4}, ...]}\n"
            "```"
        )

    def _call_gemini_transcription_api(
        self, audio_path: str, audio_duration: float
    ) -> dict[str, Any]:
        """
        Call Gemini API for transcription and return parsed response.

        Args:
            audio_path: Path to the audio file
            audio_duration: Duration of the audio file in seconds

        Returns:
            dict: Parsed transcription data with validated structure
        """
        # Get prompt
        prompt = self._get_transcription_prompt(audio_duration)

        # Upload the audio as a file object
        self.logger.debug("Uploading audio file to Gemini")
        audio_file = self.client.files.upload(file=audio_path)
        self.logger.debug(f"Audio file uploaded with URI: {audio_file.uri}")

        # Create content with the text prompt and the file reference
        self.logger.debug(
            f"Making Gemini analysis API call - Model: {self.analysis_model}, "
            f"Temperature: 0.1"
        )
        response = self.client.models.generate_content(
            model=self.analysis_model,
            contents=cast(
                "Any",
                [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt},
                            {
                                "file_data": {
                                    "file_uri": audio_file.uri,
                                    "mime_type": "audio/wav",
                                }
                            },
                        ],
                    }
                ],
            ),
            config=self.types.GenerateContentConfig(temperature=0.1),
        )
        self.logger.debug("Gemini analysis API call completed")

        if not response.text:
            self.logger.error(
                "No text response received from Gemini for timestamp analysis"
            )
            raise ValueError(
                "No text response received from Gemini for timestamp analysis"
            )

        self.logger.debug(
            f"Received response from Gemini - Length: {len(response.text)} characters"
        )

        # Parse the JSON response
        json_text = response.text
        self.logger.debug("Parsing JSON response from Gemini")
        if "```json" in json_text:
            json_text = json_text.split("```json")[1].split("```")[0].strip()
            self.logger.debug("Extracted JSON from markdown code block")
        elif "```" in json_text:
            json_text = json_text.split("```")[1].split("```")[0].strip()
            self.logger.debug("Extracted JSON from generic code block")

        try:
            timestamps_data = json.loads(json_text)
            self.logger.debug("Successfully parsed JSON response")
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse timestamps JSON: {e}")
            self.logger.error(f"Raw response: {json_text}")
            raise ValueError("Invalid JSON returned from Gemini") from e

        # Validate the structure
        if not (
            "words" in timestamps_data and isinstance(timestamps_data["words"], list)
        ):
            self.logger.error(
                "Invalid timestamps data structure: 'words' list not found"
            )
            raise ValueError(
                "Invalid timestamps data structure: 'words' list not found"
            )

        raw_word_count = len(timestamps_data["words"])
        self.logger.debug(f"Found {raw_word_count} words in Gemini response")

        # Check if each word has required fields
        for i, word_data in enumerate(timestamps_data["words"]):
            required_fields = ["word", "start_time", "end_time"]
            if not all(field in word_data for field in required_fields):
                self.logger.error(
                    f"Missing required fields in word data at index {i}: {word_data}"
                )
                raise ValueError(f"Missing required fields in word data: {word_data}")

        return cast("dict[str, Any]", timestamps_data)

    @concurrency_slots(slots=3, lock_name="transcribe_gemini")
    @api_retry(max_attempts=5)
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to extract word-level timestamps using Gemini.

        Args:
            audio_path (str): Path to the audio file to transcribe

        Returns:
            TranscriptionResult: Transcription with word-level timestamps
        """
        self.logger.debug(f"Starting Gemini transcription for file: {audio_path}")

        # Get audio duration for validation (must succeed before proceeding)
        try:
            audio_duration = self.get_audio_duration(audio_path)
            self.logger.debug(f"Audio file duration: {audio_duration:.2f} seconds")
        except Exception as e:
            self.logger.error(f"Failed to determine audio duration: {e}")
            raise RuntimeError(
                f"Cannot process audio file - duration analysis failed: {e}"
            ) from e

        try:
            # Get transcription data from API
            timestamps_data = self._call_gemini_transcription_api(
                audio_path, audio_duration
            )

            # Process and validate timestamps
            self.logger.debug("Processing and validating timestamps")
            word_timestamps = []
            for i, word_data in enumerate(timestamps_data["words"]):
                # Ensure timestamps don't exceed audio duration
                end_time = word_data["end_time"]
                if end_time > audio_duration:
                    self.logger.warning(
                        f"Timestamp for word '{word_data['word']}' exceeds "
                        f"audio duration ({end_time:.2f}s > {audio_duration:.2f}s)"
                    )
                    end_time = min(end_time, audio_duration)

                # Limit timestamps to 3 decimal places
                start_time = round(word_data["start_time"], 3)
                end_time = round(end_time, 3)

                # Bug 1 fix: Detect and fix identical start/end times (Gemini API bug)
                if start_time == end_time:
                    # Estimate reasonable word duration based on word length
                    word_text = word_data["word"]
                    # Average: ~0.15s per character for normal speech
                    estimated_duration = max(0.05, len(word_text) * 0.15)
                    end_time = round(start_time + estimated_duration, 3)
                    self.logger.warning(
                        f"Fixed identical timestamps for '{word_text}': "
                        f"{start_time}s-{start_time}s → {start_time}s-{end_time}s"
                    )

                word_timestamps.append(
                    WordTimestamp(
                        word=word_data["word"],
                        start_time=start_time,
                        end_time=end_time,
                    )
                )

                # Log all words for debugging
                self.logger.debug(
                    f"Word {i + 1}: '{word_data['word']}' "
                    f"({start_time:.2f}s - {end_time:.2f}s)"
                )

            # Set last word's end time to exact audio duration if it's close
            if word_timestamps:
                last_word = word_timestamps[-1]
                if abs(last_word.end_time - audio_duration) < CLOSE_TIMESTAMP_THRESHOLD:
                    # Within 300ms - adjust to exact duration
                    self.logger.debug(
                        f"Adjusting last word end time from "
                        f"{last_word.end_time:.2f}s to {audio_duration:.2f}s "
                        f"(within threshold)"
                    )
                    word_timestamps[-1] = WordTimestamp(
                        word=last_word.word,
                        start_time=last_word.start_time,
                        end_time=round(audio_duration, 3),
                    )

            total_duration = word_timestamps[-1].end_time if word_timestamps else 0
            self.logger.debug(
                f"Gemini transcription completed - Words: "
                f"{len(word_timestamps)}, Duration: {total_duration:.2f}s"
            )

            return TranscriptionResult(words=word_timestamps)

        except Exception as e:
            self.logger.error(f"Gemini transcription failed: {e!s}")
            raise

    def get_client_info(self) -> dict[str, str]:
        """
        Get information about the Gemini TTS client.

        Returns:
            dict[str, str]: Dictionary containing client information
        """
        return {
            "provider": "gemini",
            "model": self.model,
            "voice_name": self.voice_name,
            "analysis_model": self.analysis_model,
        }
