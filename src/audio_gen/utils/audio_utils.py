"""
Audio processing utilities using ffmpeg.

This module provides clean utility functions for audio processing operations
that are shared across all TTS clients.
"""

import os
import shutil
import subprocess
import tempfile
from typing import Optional

import librosa

from .logger_config import get_module_logger

logger = get_module_logger()

# Constants
DEFAULT_SAMPLE_RATE = 24000
DURATION_TOLERANCE_SECONDS = 0.1  # 100ms tolerance for duration verification


class AudioProcessingError(Exception):
    """Exception raised when audio processing operations fail."""


def get_audio_duration(audio_path: str) -> float:
    """
    Get the duration of an audio file in seconds using librosa.

    Args:
        audio_path: Path to the audio file

    Returns:
        float: Duration in seconds

    Raises:
        AudioProcessingError: If duration cannot be determined
    """
    try:
        duration = float(librosa.get_duration(path=audio_path))
        logger.debug(f"Audio duration for {audio_path}: {duration:.2f} seconds")
        return duration
    except Exception as e:
        raise AudioProcessingError(
            f"Failed to determine audio duration for {audio_path}: {e}"
        ) from e


def get_audio_sample_rate(audio_path: str) -> int:
    """
    Get the sample rate of an audio file using librosa.

    Args:
        audio_path: Path to the audio file

    Returns:
        int: Sample rate in Hz

    Raises:
        AudioProcessingError: If sample rate cannot be determined
    """
    try:
        # Load audio with original sample rate preserved
        _, sample_rate = librosa.load(audio_path, sr=None)
        logger.debug(f"Detected sample rate for {audio_path}: {sample_rate}Hz")
        return int(sample_rate)
    except Exception as e:
        logger.warning(
            f"Failed to detect sample rate for {audio_path}: {e}, using default"
        )
        return DEFAULT_SAMPLE_RATE


def generate_silence(
    duration: float, output_path: str, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> None:
    """
    Generate a silent audio file of specified duration using ffmpeg.

    Args:
        duration: Duration of silence in seconds
        output_path: Path where the silent audio file will be saved
        sample_rate: Sample rate for the audio (default: 24000 Hz)

    Raises:
        AudioProcessingError: If silence generation fails
    """
    if duration <= 0:
        logger.warning(
            f"Skipping silence generation: duration must be positive (got {duration}s)"
        )
        return

    logger.debug(f"Generating {duration}s of silence at {sample_rate}Hz")

    try:
        # Use ffmpeg to generate silence
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output file if exists
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sample_rate}:cl=mono",
            "-t",
            str(duration),
            "-acodec",
            "pcm_s16le",
            output_path,
        ]

        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)

        # Verify the file was created
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise AudioProcessingError("Generated silence file is empty or missing")

        logger.debug(f"Successfully generated silence file: {output_path}")

    except subprocess.CalledProcessError as e:
        raise AudioProcessingError(f"Failed to generate silence: {e.stderr}") from e
    except subprocess.TimeoutExpired as e:
        raise AudioProcessingError(
            f"Timeout generating {duration}s silence after 60 seconds"
        ) from e


def extract_audio_segment(
    input_path: str, output_path: str, start_time: float, end_time: Optional[float] = None
) -> None:
    """
    Extract a segment of audio using ffmpeg.

    Args:
        input_path: Path to the input audio file
        output_path: Path for the output segment
        start_time: Start time in seconds
        end_time: End time in seconds (None for end of file)

    Raises:
        AudioProcessingError: If extraction fails
    """
    if start_time < 0:
        raise AudioProcessingError("Start time must be non-negative")

    if end_time is not None and end_time <= start_time:
        raise AudioProcessingError("End time must be greater than start time")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-ss",
        str(start_time),
    ]

    if end_time is not None:
        cmd.extend(["-to", str(end_time)])

    cmd.extend(["-c", "copy", output_path])

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)

        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise AudioProcessingError("Extracted segment is empty or missing")

        logger.debug(f"Extracted segment: {start_time}s to {end_time or 'end'}")

    except subprocess.CalledProcessError as e:
        raise AudioProcessingError(f"Failed to extract segment: {e.stderr}") from e
    except subprocess.TimeoutExpired as e:
        raise AudioProcessingError(
            "Timeout extracting audio segment after 60 seconds"
        ) from e


def concatenate_audio_files(audio_files: list[str], output_path: str) -> None:
    """
    Concatenate multiple audio files using ffmpeg.

    Args:
        audio_files: List of audio file paths to concatenate in order
        output_path: Path where the concatenated audio will be saved

    Raises:
        AudioProcessingError: If concatenation fails
    """
    if not audio_files:
        raise AudioProcessingError("No audio files provided for concatenation")

    logger.debug(f"Concatenating {len(audio_files)} audio files")

    # Create a temporary file listing all audio files for concat
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        concat_list_path = f.name
        for audio_file in audio_files:
            if not os.path.exists(audio_file):
                raise AudioProcessingError(f"Input file does not exist: {audio_file}")

            # Convert to absolute path and escape single quotes
            abs_path = os.path.abspath(audio_file)
            escaped_path = abs_path.replace("'", "'\\''")
            f.write(f"file '{escaped_path}'\n")
            logger.debug(f"Added to concat list: {abs_path}")

    try:
        # Use ffmpeg concat demuxer for efficient concatenation
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output file
            "-f",
            "concat",  # Use concat demuxer
            "-safe",
            "0",  # Allow absolute paths
            "-i",
            concat_list_path,  # Input from file list
            "-c",
            "copy",  # Copy streams without re-encoding (fast)
            output_path,
        ]

        _ = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)

        # Verify the output file
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise AudioProcessingError("Concatenated file is empty or missing")

        total_duration = get_audio_duration(output_path)
        logger.debug(
            f"Successfully concatenated audio files. "
            f"Output: {output_path} (duration: {total_duration:.2f}s)"
        )

    except subprocess.CalledProcessError as e:
        raise AudioProcessingError(
            f"Failed to concatenate audio files: {e.stderr}"
        ) from e
    except subprocess.TimeoutExpired as e:
        raise AudioProcessingError(
            f"Timeout concatenating {len(audio_files)} audio files after 120 seconds"
        ) from e
    finally:
        # Clean up the concat list file
        try:
            os.unlink(concat_list_path)
        except Exception:
            logger.warning(f"Failed to clean up concat list file: {concat_list_path}")


def convert_to_mp3(input_path: str, output_path: str) -> None:
    """
    Convert audio file to MP3 format using ffmpeg.

    Args:
        input_path: Path to input audio file
        output_path: Path to output MP3 file

    Raises:
        AudioProcessingError: If conversion fails
    """
    if not os.path.exists(input_path):
        raise AudioProcessingError(f"Input file does not exist: {input_path}")

    logger.debug(f"Converting {input_path} to MP3 using ffmpeg")

    try:
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output files
            "-i",
            input_path,  # Input file
            "-acodec",
            "libmp3lame",  # MP3 codec
            "-ab",
            "192k",  # Bitrate
            "-ac",
            "1",  # Mono audio
            "-ar",
            "44100",  # Sample rate
            output_path,  # Output file
        ]

        _ = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)

        # Check if output file exists and has content
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise AudioProcessingError("MP3 conversion produced empty or missing file")

        logger.debug(f"Successfully converted to MP3: {output_path}")

    except subprocess.CalledProcessError as e:
        raise AudioProcessingError(f"MP3 conversion failed: {e.stderr}") from e
    except subprocess.TimeoutExpired as e:
        raise AudioProcessingError("Timeout during MP3 conversion") from e


def insert_silences_at_timestamps(
    input_path: str,
    output_path: str,
    break_mappings: list[dict[str, float]],
    trailing_silence_duration: Optional[float] = None,
) -> None:
    """
    Insert multiple silences into an audio file at specified timestamps.
    Converts MP3 to WAV for processing, then back to MP3 if needed.

    Args:
        input_path: Path to the input audio file
        output_path: Path for the output audio file
        break_mappings: List of dicts with 'timestamp' and 'duration' keys
        trailing_silence_duration: Optional duration for trailing silence

    Raises:
        AudioProcessingError: If silence insertion fails
    """
    if not os.path.exists(input_path):
        raise AudioProcessingError(f"Input file does not exist: {input_path}")

    logger.debug(
        f"Inserting silences - input: {os.path.basename(input_path)}, "
        f"mappings: {len(break_mappings)}"
    )

    if not break_mappings and not trailing_silence_duration:
        # No silences to insert, just copy the file
        shutil.copy2(input_path, output_path)
        return

    # Check if we need to convert MP3 to WAV for processing
    input_is_mp3 = input_path.lower().endswith(".mp3")
    output_is_mp3 = output_path.lower().endswith(".mp3")

    with tempfile.TemporaryDirectory() as temp_dir:
        # Step 1: Convert input to WAV if it's MP3
        if input_is_mp3:
            logger.debug(
                f"Converting MP3 input to WAV for processing: {os.path.basename(input_path)}"
            )
            wav_input_path = os.path.join(temp_dir, "input.wav")
            # Use ffmpeg to convert MP3 to WAV
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                input_path,
                "-acodec",
                "pcm_s16le",
                wav_input_path,
            ]
            try:
                subprocess.run(
                    cmd, capture_output=True, text=True, check=True, timeout=120
                )
                if (
                    not os.path.exists(wav_input_path)
                    or os.path.getsize(wav_input_path) == 0
                ):
                    raise AudioProcessingError("Failed to convert MP3 to WAV")
                logger.debug(f"Successfully converted to WAV: {wav_input_path}")
            except subprocess.CalledProcessError as e:
                raise AudioProcessingError(
                    f"Failed to convert MP3 to WAV: {e.stderr}"
                ) from e
            except subprocess.TimeoutExpired as e:
                raise AudioProcessingError("Timeout converting MP3 to WAV") from e
        else:
            wav_input_path = input_path

        # Step 2: Process as WAV (existing logic)
        if output_is_mp3:
            # Output to temporary WAV first, then convert to MP3
            wav_output_path = os.path.join(temp_dir, "output.wav")
        else:
            wav_output_path = output_path

        # Step 3: Process WAV with silences (existing logic)
        # Sort mappings by timestamp
        sorted_mappings = sorted(break_mappings, key=lambda x: x["timestamp"])

        # Log the silence insertion plan
        total_silence_duration = sum(m["duration"] for m in sorted_mappings)
        if trailing_silence_duration:
            total_silence_duration += trailing_silence_duration
        logger.debug(f"Total silence to add: {total_silence_duration:.2f}s")

        # Detect input audio sample rate for matching silence generation
        input_sample_rate = get_audio_sample_rate(wav_input_path)
        logger.debug(f"Using sample rate: {input_sample_rate}Hz for silence generation")

        # Create temporary directory for intermediate files
        processing_temp_dir = os.path.join(temp_dir, "processing")
        os.makedirs(processing_temp_dir)

        try:
            # Create segments and silence files with matching sample rate
            segments = _create_segments_with_silences(
                wav_input_path,
                processing_temp_dir,
                sorted_mappings,
                trailing_silence_duration,
                input_sample_rate,
            )

            # Concatenate all segments as WAV
            concatenate_audio_files(segments, wav_output_path)

            # Step 4: Convert back to MP3 if needed
            if output_is_mp3:
                logger.debug(
                    f"Converting final WAV to MP3: {wav_output_path} -> {output_path}"
                )
                convert_to_mp3(wav_output_path, output_path)

            # Verify output
            _verify_silence_insertion(
                input_path, output_path, sorted_mappings, trailing_silence_duration
            )

        except Exception as e:
            raise AudioProcessingError(f"Failed to insert silences: {e}") from e


def _create_segments_with_silences(
    input_path: str,
    temp_dir: str,
    sorted_mappings: list[dict[str, float]],
    trailing_silence_duration: Optional[float] = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[str]:
    """
    Create audio segments and silence files for insertion.

    Args:
        input_path: Path to the input audio file
        temp_dir: Temporary directory for intermediate files
        sorted_mappings: Sorted list of break mappings
        trailing_silence_duration: Optional trailing silence duration
        sample_rate: Sample rate to use for silence generation (matches input audio)

    Returns:
        List of segment file paths

    Raises:
        AudioProcessingError: If segment creation fails
    """
    segments = []
    last_end = 0.0

    for i, mapping in enumerate(sorted_mappings):
        timestamp = mapping["timestamp"]
        duration = mapping["duration"]

        logger.debug(
            f"Processing break {i + 1}/{len(sorted_mappings)} - "
            f"timestamp: {timestamp:.2f}s, duration: {duration}s"
        )

        # Extract segment before this break
        segment_path = os.path.join(temp_dir, f"segment_{i:03d}.wav")
        extract_audio_segment(input_path, segment_path, last_end, timestamp)
        segments.append(segment_path)

        # Create silence with matching sample rate
        silence_path = os.path.join(temp_dir, f"silence_{i:03d}.wav")
        generate_silence(duration, silence_path, sample_rate)
        # Only add silence to segments if it was actually created
        if os.path.exists(silence_path):
            segments.append(silence_path)

        last_end = timestamp

    # Extract final segment (after last break)
    final_segment_path = os.path.join(temp_dir, "segment_final.wav")
    extract_audio_segment(input_path, final_segment_path, last_end, None)
    segments.append(final_segment_path)

    # Add trailing silence if requested
    if trailing_silence_duration and trailing_silence_duration > 0:
        trailing_silence_path = os.path.join(temp_dir, "silence_trailing.wav")
        generate_silence(trailing_silence_duration, trailing_silence_path, sample_rate)
        # Only add trailing silence to segments if it was actually created
        if os.path.exists(trailing_silence_path):
            segments.append(trailing_silence_path)
            logger.debug(f"Added trailing silence: {trailing_silence_duration}s")

    logger.debug(f"Created {len(segments)} segments for concatenation")
    return segments


def _verify_silence_insertion(
    input_path: str,
    output_path: str,
    sorted_mappings: list[dict[str, float]],
    trailing_silence_duration: Optional[float] = None,
) -> None:
    """
    Verify that the silence insertion was successful.

    Args:
        input_path: Original input file
        output_path: Output file with silences
        sorted_mappings: List of break mappings
        trailing_silence_duration: Optional trailing silence duration

    Raises:
        AudioProcessingError: If verification fails
    """
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise AudioProcessingError("Output file not created or is empty")

    try:
        new_duration = get_audio_duration(output_path)
        original_duration = get_audio_duration(input_path)

        total_silence = sum(m["duration"] for m in sorted_mappings)
        if trailing_silence_duration:
            total_silence += trailing_silence_duration

        expected_duration = original_duration + total_silence

        # Allow for small rounding differences
        duration_diff = abs(new_duration - expected_duration)
        if duration_diff > DURATION_TOLERANCE_SECONDS:
            logger.critical(
                f"Duration mismatch: expected ~{expected_duration:.2f}s, "
                f"got {new_duration:.2f}s (diff: {duration_diff:.2f}s)"
            )

        logger.info(
            f"Successfully inserted {len(sorted_mappings)} silence(s). "
            f"Original: {original_duration:.2f}s, New: {new_duration:.2f}s"
        )

    except Exception as e:
        raise AudioProcessingError(f"Failed to verify silence insertion: {e}") from e
