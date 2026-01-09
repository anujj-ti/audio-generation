#!/usr/bin/env python3
"""
Break Speech Processor - A composition-based approach for generating speech with SSML break support.

This module provides a flexible way to generate speech with break times by allowing
users to choose different TTS and transcription providers independently.
"""

import json
import os
from typing import Optional

from audio_gen.clients.base import BaseTTSClient
from audio_gen.clients.factory import TTSClientFactory
from audio_gen.models import (
    BreakMapping,
    TranscriptionResult,
    WordTimestamp,
)
from audio_gen.utils import audio_utils, break_utils
from audio_gen.utils.llm_utils import (
    map_breaks_to_timestamps,
    resolve_word_break_conflict,
)
from audio_gen.utils.logger_config import get_module_logger

# Final transcription provider configuration
# If None, uses the regular transcription_provider
# If set to a provider name (e.g., "deepgram"), uses that for final transcription
# Note: Deepgram provides the most accurate transcription for educational content,
# with superior word coverage and silence detection compared to other providers.
FINAL_TRANSCRIPTION_PROVIDER: Optional[str] = "deepgram"  # Changed from "elevenlabs" to "deepgram"


class BreakSpeechProcessor:
    """
    Processor for generating speech with SSML break tag support.

    This class uses composition to allow different TTS and transcription providers,
    providing flexibility to mix and match services based on your needs.
    """

    def __init__(
        self, tts_provider: BaseTTSClient, transcription_provider: BaseTTSClient
    ):
        """
        Initialize the processor.

        Args:
            tts_provider: The TTS provider to use for speech generation
            transcription_provider: The transcription provider to use for word-level timestamps
        """
        self.tts_provider = tts_provider
        self.transcription_provider = transcription_provider
        self.logger = get_module_logger()

        # Initialize final transcription provider if configured
        self.final_transcription_provider: Optional[BaseTTSClient] = None
        if FINAL_TRANSCRIPTION_PROVIDER:
            try:
                self.final_transcription_provider = TTSClientFactory.create_client(
                    FINAL_TRANSCRIPTION_PROVIDER
                )
                self.logger.info(
                    f"Using {FINAL_TRANSCRIPTION_PROVIDER} for final transcription"
                )
            except Exception as e:
                self.logger.warning(
                    f"Failed to initialize final transcription provider "
                    f"'{FINAL_TRANSCRIPTION_PROVIDER}': {e}. "
                    f"Falling back to regular transcription provider."
                )
                self.final_transcription_provider = None

    def generate_speech_with_breaks(
        self,
        text: str,
        output_dir: str,
        file_name: str,
        save_timestamps: bool = True,
        use_deterministic_timestamps: bool = True,
    ) -> str:
        """
        Generate speech with SSML break tag support.

        This method implements a clean workflow for handling SSML break tags:
        1. Extract break info from text
        2. Generate continuous MP3 audio without breaks
        3. Get word-level timestamps from transcription provider
        4. Map breaks to timestamps using LLM
        5. Insert silences at mapped positions (MP3 → MP3)
        6. Generate final timestamps (deterministic calculation OR re-transcription)
        7. Save timestamps (optional)

        Args:
            text: Text to convert to speech (may contain <break> tags)
            output_dir: Directory where the audio file will be saved
            file_name: Base name for the output file (without extension)
            save_timestamps: Whether to save timestamp files
            use_deterministic_timestamps: If True, calculate final timestamps mathematically
                instead of re-transcribing. Faster and more accurate. Defaults to True.

        Returns:
            str: Path to the generated audio file

        Raises:
            ValueError: If text is invalid
            RuntimeError: If speech generation fails at any step
        """
        self.logger.info(
            f"Starting speech generation with break times for: {file_name}"
        )
        self.logger.debug(f"Input text: {text}")

        try:
            # Create output directory
            os.makedirs(output_dir, exist_ok=True)

            # Step 1: Process text and extract break information
            self.logger.debug("Processing text and extracting break information")
            text, trailing_break_duration = break_utils.strip_trailing_breaks(text)
            tts_provider_name = self.tts_provider.get_client_info()["provider"]
            break_info = break_utils.extract_break_info(text, tts_provider_name)

            clean_text = break_info["clean_text"]
            breaks = break_info["breaks"]

            self.logger.info(f"Found {len(breaks)} break(s) in the text")
            if trailing_break_duration:
                self.logger.info(f"Trailing break duration: {trailing_break_duration}s")

            # Step 2: Generate continuous audio without breaks
            self.logger.debug("Generating continuous audio without breaks")
            continuous_audio_path = self._generate_continuous_audio(
                clean_text, output_dir, f"{file_name}_continuous"
            )

            # Step 2.5: EARLY VALIDATION - Check if continuous audio duration is reasonable
            # This prevents wasting API calls on obviously broken audio
            continuous_duration = audio_utils.get_audio_duration(continuous_audio_path)
            word_count = len(clean_text.split())

            # Reasonable speech rate: 100-200 words per minute (0.3-0.6 seconds per word)
            # Max expected: 0.8s/word to account for slow, educational speech
            max_reasonable_duration = word_count * 0.8

            if continuous_duration > max_reasonable_duration * 2:
                # Audio is MORE THAN 2x what it should be - this is clearly wrong
                self.logger.error(
                    f"❌ CONTINUOUS audio duration ({continuous_duration:.1f}s) is excessively long!\n"
                    f"   Word count: {word_count}, Expected: ~{max_reasonable_duration:.1f}s max\n"
                    f"   This indicates TTS provider inserted unwanted pauses.\n"
                    f"   Raising error to trigger retry."
                )
                # Clean up the bad audio file
                if os.path.exists(continuous_audio_path):
                    os.unlink(continuous_audio_path)
                raise RuntimeError(
                    f"Continuous audio duration ({continuous_duration:.1f}s) exceeds reasonable "
                    f"maximum ({max_reasonable_duration:.1f}s) for {word_count} words"
                )
            elif continuous_duration > max_reasonable_duration * 1.5:
                self.logger.warning(
                    f"⚠️  Continuous audio duration ({continuous_duration:.1f}s) is longer than expected\n"
                    f"   Word count: {word_count}, Expected: ~{max_reasonable_duration:.1f}s max\n"
                    f"   Continuing but this may indicate TTS issues"
                )
            else:
                self.logger.debug(
                    f"✓ Continuous audio duration OK: {continuous_duration:.1f}s for {word_count} words"
                )

            # Step 3: Get word-level timestamps for the continuous audio
            self.logger.debug("Analyzing timestamps for continuous audio")
            continuous_timestamps_result = self.transcription_provider.transcribe(
                continuous_audio_path
            )

            # Convert to dict format for break mapping (legacy compatibility)
            timestamps_dict = {
                "words": [
                    {
                        "word": word.word,
                        "start_time": word.start_time,
                        "end_time": word.end_time,
                    }
                    for word in continuous_timestamps_result.words
                ]
            }

            self.logger.debug(
                f"Found {len(timestamps_dict['words'])} words with timestamps: "
                f"timestamps_dict: {timestamps_dict}"
            )

            # Step 4: Map break positions to audio timestamps
            self.logger.debug("Mapping break positions to audio timestamps")
            audio_duration = audio_utils.get_audio_duration(continuous_audio_path)

            break_mappings = map_breaks_to_timestamps(
                text,
                clean_text,
                breaks,
                timestamps_dict,
                audio_duration,
                continuous_audio_path,
            )

            # Step 5: Insert silences at mapped timestamps
            self.logger.info(f"Inserting {len(break_mappings)} silence(s) into audio")
            final_mp3_path = os.path.join(output_dir, f"{file_name}.mp3")

            # Convert BreakMapping objects to dict format for audio_utils
            break_mappings_dict = [
                {
                    "timestamp": mapping.timestamp,
                    "duration": mapping.adjusted_duration,  # Use the adjusted duration for actual silence insertion
                }
                for mapping in break_mappings
            ]

            audio_utils.insert_silences_at_timestamps(
                input_path=continuous_audio_path,
                output_path=final_mp3_path,
                break_mappings=break_mappings_dict,
                trailing_silence_duration=trailing_break_duration,
            )

            # Step 6: Generate final timestamps
            if save_timestamps:
                if use_deterministic_timestamps:
                    self.logger.debug("Calculating final timestamps deterministically")
                    # Use deterministic calculation based on silence insertion
                    final_timestamps = self._generate_deterministic_timestamps(
                        continuous_timestamps_result,
                        break_mappings,
                        text,
                        trailing_break_duration or 0.0,
                    )
                else:
                    self.logger.debug(
                        "Re-transcribing final audio with inserted silences"
                    )
                    # Use final transcription provider if available, otherwise use regular provider
                    transcriber = (
                        self.final_transcription_provider
                        if self.final_transcription_provider
                        else self.transcription_provider
                    )
                    final_timestamps = transcriber.transcribe(final_mp3_path)

                # Step 7: Save timestamps and return final MP3 path
                return self._save_timestamps_and_finalize(
                    final_mp3_path, output_dir, file_name, final_timestamps
                )
            else:
                # Return the final MP3 file directly
                return final_mp3_path

        except Exception as e:
            self.logger.error(f"Error in speech generation with break times: {e}")
            raise RuntimeError(f"Speech generation with break times failed: {e}") from e

    def _generate_continuous_audio(
        self, text: str, output_dir: str, file_name: str
    ) -> str:
        """
        Generate continuous audio without break tags.

        Args:
            text: Clean text without break tags
            output_dir: Output directory
            file_name: Base filename

        Returns:
            Path to the generated MP3 audio file
        """
        # Use the TTS provider to generate speech (returns MP3)
        audio_path = self.tts_provider.generate_speech(text, output_dir, file_name)
        if not audio_path:
            raise RuntimeError("Continuous audio generation failed")

        return audio_path

    def _save_timestamps_and_finalize(
        self,
        mp3_path: str,
        output_dir: str,
        file_name: str,
        timestamps: TranscriptionResult,
    ) -> str:
        """
        Save timestamps for the final MP3 audio file.

        Args:
            mp3_path: Path to the final MP3 file
            output_dir: Output directory
            file_name: Base filename
            timestamps: Timestamp data to save

        Returns:
            Path to the final MP3 audio file
        """
        try:
            self.logger.debug("Saving timestamps for final audio")

            # Save timestamps
            timestamps_path = os.path.join(output_dir, f"{file_name}_timestamps.json")
            timestamps_dict = {
                "words": [
                    {
                        "word": word.word,
                        "start_time": word.start_time,
                        "end_time": word.end_time,
                    }
                    for word in timestamps.words
                ]
            }

            with open(timestamps_path, "w", encoding="utf-8") as f:
                json.dump(timestamps_dict, f, indent=2)

            self.logger.info(f"Timestamps saved to: {timestamps_path}")

            # Clean up intermediate continuous file if it exists
            continuous_mp3 = os.path.join(
                output_dir, f"{file_name.replace('_continuous', '')}_continuous.mp3"
            )
            if os.path.exists(continuous_mp3) and continuous_mp3 != mp3_path:
                try:
                    os.remove(continuous_mp3)
                    self.logger.debug("Cleaned up intermediate continuous audio file")
                except Exception as e:
                    self.logger.warning(f"Failed to clean up intermediate file: {e}")

            # Log final result
            final_duration = audio_utils.get_audio_duration(mp3_path)
            self.logger.info(
                f"Speech generation completed - file: {mp3_path}, "
                f"duration: {final_duration:.2f}s, "
                f"words: {len(timestamps.words)}"
            )

            return mp3_path

        except Exception as e:
            raise RuntimeError(f"Failed to finalize audio: {e}") from e

    def _generate_deterministic_timestamps(
        self,
        original_transcription: TranscriptionResult,
        break_mappings: list[BreakMapping],
        original_text: str,
        trailing_silence_duration: float = 0.0,
    ) -> TranscriptionResult:
        """
        Generate final timestamps using deterministic calculation instead of re-transcription.

        This method calculates the adjusted timestamps mathematically based on the
        silence insertion positions, eliminating the need for re-transcription.

        Args:
            original_transcription: Original TranscriptionResult from continuous audio
            break_mappings: List of break mappings with silence insertion details
            original_text: Original text with break tags (required for conflict resolution)
            trailing_silence_duration: Duration of trailing silence (default: 0.0)

        Returns:
            TranscriptionResult with adjusted timestamps

        Raises:
            RuntimeError: If timestamp calculation fails
        """
        if not original_transcription.words:
            self.logger.info(
                "No words found in original transcription, returning empty result"
            )
            return TranscriptionResult(words=[])

        trailing_silence_duration = trailing_silence_duration or 0.0

        if not break_mappings and trailing_silence_duration == 0.0:
            # No adjustments needed
            self.logger.debug(
                "No break mappings or trailing silence, returning original transcription"
            )
            return original_transcription

        try:
            self.logger.debug(
                f"Generating deterministic timestamps from {original_transcription.get_word_count()} words "
                f"with {len(break_mappings)} breaks"
            )

            # Sort break mappings by timestamp to ensure correct cumulative calculation
            sorted_breaks = sorted(break_mappings, key=lambda x: x.timestamp)

            # Calculate adjusted timestamps for each word
            adjusted_words = []
            conflicts_detected = 0

            for word_idx, word in enumerate(original_transcription.words):
                start_time = word.start_time
                end_time = word.end_time
                # Calculate cumulative time shift for start and end times
                start_shift = self._calculate_cumulative_shift(
                    start_time, sorted_breaks
                )
                end_shift = self._calculate_cumulative_shift(end_time, sorted_breaks)

                # Detect conflict: break landed inside word boundaries
                if start_shift != end_shift:
                    conflicts_detected += 1
                    self.logger.warning(
                        f"Conflict detected: '{word.word}' at {start_time:.2f}s-{end_time:.2f}s "
                        f"spans a break (start_shift={start_shift:.2f}s, end_shift={end_shift:.2f}s)"
                    )

                    # Resolve: does word belong BEFORE or AFTER the break?
                    word_before_break = resolve_word_break_conflict(
                        conflicting_word=word.word,
                        word_index_in_transcript=word_idx,
                        original_transcription=original_transcription,
                        original_text_with_breaks=original_text,
                    )

                    # Apply the resolved shift
                    resolved_shift = start_shift if word_before_break else end_shift
                    start_shift = resolved_shift
                    end_shift = resolved_shift

                adjusted_words.append(
                    WordTimestamp(
                        word=word.word,
                        start_time=round(start_time + start_shift, 3),
                        end_time=round(end_time + end_shift, 3),
                    )
                )

            if conflicts_detected > 0:
                self.logger.info(
                    f"Resolved {conflicts_detected} word-break conflict(s)"
                )

            final_timestamps = TranscriptionResult(words=adjusted_words)

            self.logger.debug(f"Final timestamps: {final_timestamps}")

            self.logger.info(
                f"Deterministic timestamps generated - "
                f"words: {final_timestamps.get_word_count()}, "
                f"duration: {final_timestamps.get_total_duration():.2f}s"
            )

            return final_timestamps

        except Exception as e:
            self.logger.error(f"Failed to generate deterministic timestamps: {e}")
            raise RuntimeError(f"Deterministic timestamp generation failed: {e}") from e

    def _calculate_cumulative_shift(
        self, timestamp: float, sorted_breaks: list[BreakMapping]
    ) -> float:
        """
        Calculate the cumulative time shift for a given timestamp.

        Args:
            timestamp: The original timestamp to calculate shift for
            sorted_breaks: List of break mappings sorted by timestamp

        Returns:
            Total time shift in seconds
        """
        cumulative_shift = 0.0

        for break_mapping in sorted_breaks:
            # Only add shift if the break was inserted before this timestamp
            if break_mapping.timestamp <= timestamp:
                cumulative_shift += break_mapping.adjusted_duration
            else:
                # Breaks are sorted, so we can stop early
                break

        return cumulative_shift
