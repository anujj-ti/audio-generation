"""
LLM utilities for break mapping operations.

This module provides utilities for using LLMs to map SSML break positions
to audio timestamps.
"""

import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from anthropic import Anthropic
from anthropic.types import TextBlock
from numpy.typing import NDArray
from openai import OpenAI

from audio_gen.models import (
    BreakMapping,
    ConflictDecision,
    ConflictResolutionResponse,
    LLMBreakMapping,
    TranscriptionResult,
)

from .logger_config import get_module_logger
from .retry_utils import api_retry

logger = get_module_logger()

# Model constants
CLAUDE_MODEL = "claude-sonnet-4-5"
GPT_MODEL = "gpt-5"

# Silence detection constants
SILENCE_SEARCH_START_OFFSET = 0.25  # seconds to extend search window backwards
SILENCE_SEARCH_END_OFFSET = 0.25  # seconds to extend search window forwards
SILENCE_ANALYSIS_WINDOW_SIZE = 0.05  # 50ms windows for silence analysis
SILENCE_THRESHOLD_INTENSITY = 0.5  # intensity below this is considered silence


class BreakMappingError(Exception):
    """Exception raised when break mapping operations fail."""


class WordBreakConflictError(Exception):
    """Exception raised when word-break conflict resolution fails."""


def map_breaks_to_timestamps(  # noqa: PLR0913
    original_text: str,
    clean_text: str,
    breaks: list[dict[str, Any]],
    timestamps: dict[str, list[dict[str, Any]]],
    audio_duration: float,
    audio_path: str,
) -> list[BreakMapping]:
    """
    Map break positions from original text to audio timestamps using hybrid LLM + deterministic approach.

    Process:
    1. Use LLM (Claude + GPT) to get initial break timestamp estimates
    2. If audio_path provided, refine timestamps using silence detection
    3. Return optimized timestamps combining LLM context with audio analysis

    Args:
        original_text: Original text with break tags
        clean_text: Text without break tags
        breaks: List of break information
        timestamps: Word-level timestamps from the generated audio
        audio_duration: Total duration of the audio
        audio_path: Path to audio file for deterministic refinement

    Returns:
        List of BreakMapping objects with timestamp, duration, and metadata for each break

    Raises:
        BreakMappingError: If mapping fails
    """
    if not breaks:
        logger.debug("No breaks to map")
        return []

    if audio_duration <= 0:
        raise BreakMappingError("Invalid audio duration")

    if not timestamps.get("words"):
        raise BreakMappingError("No word timestamps available")

    try:
        logger.debug(
            f"Starting break mapping - {len(breaks)} breaks to map, "
            f"audio duration: {audio_duration:.2f}s"
        )

        # Create the prompt for break mapping
        prompt = _create_break_mapping_prompt(
            original_text, clean_text, breaks, timestamps, audio_duration
        )

        # Step 1: Get Claude analysis
        claude_response = _get_claude_analysis(prompt)

        # Step 2: Validate JSON with GPT and parse into LLMBreakMapping objects
        initial_mappings = _validate_json_with_gpt(claude_response, audio_duration)

        # Step 3: Apply deterministic refinement with silence detection
        final_mappings = _refine_timestamps_with_silence_detection(
            initial_mappings, audio_path, audio_duration
        )

        logger.debug(
            f"Final mappings: {json.dumps([mapping.model_dump() for mapping in final_mappings], indent=2)}"
        )

        return final_mappings

    except Exception as e:
        raise BreakMappingError(f"Error mapping breaks to timestamps: {e}") from e


def _refine_timestamps_with_silence_detection(
    initial_mappings: list[LLMBreakMapping], audio_path: str, audio_duration: float
) -> list[BreakMapping]:
    """
    Refine LLM-generated timestamps using deterministic silence detection.

    Uses word boundaries identified by LLM (previous_word_end_time, next_word_start_time)
    as the search range and finds optimal silence placement within that range.
    Calculates existing silence and adjusted duration.

    Args:
        initial_mappings: List of LLMBreakMapping objects from LLM analysis
        audio_path: Path to audio file for silence detection
        audio_duration: Total audio duration

    Returns:
        List of BreakMapping objects with refined timestamps and calculated durations
    """
    logger.debug(
        f"Refining {len(initial_mappings)} LLM word boundaries with silence detection"
    )

    refined_mappings = []

    for i, llm_mapping in enumerate(initial_mappings):
        desired_duration = llm_mapping.duration

        # Extract word boundary times from LLM output
        prev_word_end = llm_mapping.previous_word_end_time
        next_word_start = llm_mapping.next_word_start_time
        original_timestamp = llm_mapping.timestamp  # For logging only

        if prev_word_end < 0 or next_word_start < 0 or prev_word_end > next_word_start:
            raise BreakMappingError(
                f"Break {i + 1}: Invalid word boundary times - "
                f"previous_word_end_time: {prev_word_end:.3f}s, next_word_start_time: {next_word_start:.3f}s"
            )

        # Calculate existing silence from transcript
        existing_silence = next_word_start - prev_word_end

        # CRITICAL: Validate that LLM didn't provide absurdly wrong word boundaries
        # Max reasonable gap is 10 seconds (no natural pause should be longer)
        max_reasonable_gap = 10.0
        if existing_silence > max_reasonable_gap:
            logger.error(
                f"Break {i + 1}: INVALID word boundaries - gap of {existing_silence:.2f}s "
                f"exceeds maximum reasonable pause of {max_reasonable_gap}s. "
                f"This indicates LLM mapping error. Capping to desired duration."
            )
            # Adjust boundaries to be more reasonable - assume the desired duration
            # Keep prev_word_end, adjust next_word_start to be just after desired duration
            next_word_start = prev_word_end + min(
                desired_duration * 1.5, max_reasonable_gap
            )
            existing_silence = next_word_start - prev_word_end
            logger.info(
                f"Break {i + 1}: Corrected word boundaries to {prev_word_end:.3f}s - {next_word_start:.3f}s "
                f"(existing silence now: {existing_silence:.2f}s)"
            )

        # Apply smart duration adjustment
        excess_threshold = max(desired_duration * 0.25, 0.5)  # 25% or 0.5s
        is_excessive = existing_silence > (desired_duration + excess_threshold)

        if is_excessive:
            logger.critical(
                f"Break {i + 1}: Existing silence ({existing_silence:.2f}s) significantly "
                f"exceeds desired ({desired_duration:.2f}s) by {existing_silence - desired_duration:.2f}s"
            )
            adjusted_duration = 0.0  # Don't add more silence
        else:
            calculated_duration = desired_duration - existing_silence
            if calculated_duration < 0:
                logger.debug(
                    f"Break {i + 1}: Existing silence ({existing_silence:.2f}s) already exceeds "
                    f"desired ({desired_duration:.2f}s) but within acceptable threshold "
                    f"({excess_threshold:.2f}s). No additional silence needed."
                )
                adjusted_duration = 0.0
            else:
                adjusted_duration = calculated_duration
                logger.debug(
                    f"Break {i + 1}: Existing silence: {existing_silence:.2f}s, "
                    f"desired: {desired_duration:.2f}s, will add: {adjusted_duration:.2f}s"
                )

        logger.debug(
            f"Break {i + 1}: Word boundaries = {prev_word_end:.3f}s - {next_word_start:.3f}s "
            f"(LLM suggested: {original_timestamp:.3f}s)"
        )

        try:
            # Use word boundaries as search range for silence detection
            optimal_timestamp = find_silence_midpoint(
                start_time=prev_word_end,
                end_time=next_word_start,
                audio_path=audio_path,
                audio_duration=audio_duration,
            )

            # Calculate adjustments for logging
            llm_adjustment = optimal_timestamp - original_timestamp
            range_size = next_word_start - prev_word_end

            logger.debug(
                f"Break {i + 1}: Optimal timestamp = {optimal_timestamp:.3f}s "
                f"(vs LLM: {llm_adjustment:+.3f}s, range: {range_size:.3f}s)"
            )

            refined_mappings.append(
                BreakMapping(
                    timestamp=optimal_timestamp,
                    original_duration=desired_duration,
                    existing_silence=existing_silence,
                    adjusted_duration=adjusted_duration,
                    previous_word_end_time=prev_word_end,
                    next_word_start_time=next_word_start,
                )
            )

        except Exception as e:
            logger.critical(
                f"Failed to find silence in word boundary range for break {i + 1}: {e}"
            )
            raise BreakMappingError(
                f"Silence detection failed for break {i + 1} at word boundaries "
                f"{prev_word_end:.3f}s - {next_word_start:.3f}s: {e}"
            ) from e

    # Log summary
    total_llm_adjustments = sum(
        abs(refined.timestamp - original.timestamp)
        for refined, original in zip(refined_mappings, initial_mappings, strict=True)
    )
    avg_llm_adjustment = (
        total_llm_adjustments / len(initial_mappings) if initial_mappings else 0
    )

    logger.info(
        f"Refinement complete: {len(refined_mappings)} breaks processed, "
        f"average adjustment from LLM timestamps: {avg_llm_adjustment:.3f}s"
    )

    # Return BreakMapping objects directly
    return refined_mappings


def _get_claude_analysis(prompt: str) -> str:
    """Get analysis from Claude for break mapping."""
    anthropic_client = Anthropic()
    claude_response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8192,
        temperature=0,
        system="You are an expert at analyzing audio timestamps and text alignment.",
        messages=[
            {"role": "user", "content": prompt},
        ],
    )

    content = claude_response.content[0]
    if not isinstance(content, TextBlock):
        raise BreakMappingError("No response from Claude")

    logger.debug(f"Claude response length: {len(content.text)} chars")
    return content.text


def _validate_json_with_gpt(
    claude_response: str, audio_duration: float
) -> list[LLMBreakMapping]:
    """Validate and clean JSON response using GPT, then parse into LLMBreakMapping objects."""
    openai_client = OpenAI()
    gpt_response = openai_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {
                "role": "system",
                "content": """The user will provide a broken JSON response that GPT provided earlier.
1. You will respond only with the corrected format of that same exact JSON Object.
2. Ensure that python json.loads() will accept this JSON string as a dict.
3. If the JSON is already in corrected format then respond with that corrected JSON, never respond in any other format other than JSON.
4. If the previous response contains the JSON with some text explanation before or after the JSON, you should only respond with the JSON part. Don't make any changes or apply any logic to the JSON itself.""",
            },
            {"role": "user", "content": claude_response},
        ],
        response_format={"type": "json_object"},
    )

    parsed_output = gpt_response.choices[0].message.content
    if parsed_output is None:
        raise BreakMappingError(f"No response from {GPT_MODEL}")

    # Clean up any remaining markdown
    parsed_output = parsed_output.replace("```json", "").replace("```", "").strip()
    logger.debug(f"GPT cleaned response: {parsed_output}")

    # Parse JSON and create BreakMapping objects
    try:
        mappings_data = json.loads(parsed_output)
        logger.debug(
            f"{GPT_MODEL} returned {len(mappings_data['break_mappings'])} mappings"
        )

        # Create LLMBreakMapping objects
        initial_mappings = []
        for i, mapping_data in enumerate(mappings_data["break_mappings"]):
            llm_mapping = LLMBreakMapping(**mapping_data)

            # Basic timestamp validation
            if llm_mapping.timestamp >= audio_duration:
                raise BreakMappingError(
                    f"Mapping {i + 1}: timestamp ({llm_mapping.timestamp:.2f}s) "
                    f"exceeds audio duration ({audio_duration:.2f}s)"
                )

            initial_mappings.append(llm_mapping)

        logger.debug(f"Created {len(initial_mappings)} initial LLMBreakMapping objects")
        return initial_mappings

    except json.JSONDecodeError as e:
        raise BreakMappingError(f"Failed to parse JSON from LLM response: {e}") from e
    except KeyError as e:
        raise BreakMappingError(f"Missing required field in LLM response: {e}") from e


def _create_break_mapping_prompt(
    original_text: str,
    clean_text: str,
    breaks: list[dict[str, Any]],
    timestamps: dict[str, list[dict[str, Any]]],
    audio_duration: float,
) -> str:
    """
    Create the prompt for LLMs to map breaks to timestamps.

    Args:
        original_text: Original text with break tags
        clean_text: Text without break tags
        breaks: List of break information
        timestamps: Word-level timestamps
        audio_duration: Total audio duration

    Returns:
        Formatted prompt string
    """
    # Format timestamps for readability
    timestamp_lines = []
    for word_data in timestamps.get("words", []):
        word = word_data["word"]
        start = word_data["start_time"]
        end = word_data["end_time"]
        timestamp_lines.append(f"{word} [{start:.2f}-{end:.2f}]")

    # Format break information
    break_lines = []
    for i, brk in enumerate(breaks):
        break_lines.append(
            f"Break {i + 1}: Duration={brk['duration']}s, "
            f"After word #{brk['word_position']}, "
            f"Context: ...{brk['context']}..."
        )

    # Log break details
    break_summary = []
    for i, b in enumerate(breaks):
        break_summary.append(f"Break{i + 1}@word{b['word_position']}={b['duration']}s")
    logger.debug(f"Break details: {', '.join(break_summary)}")

    formatted_break_lines = "\n".join(break_lines)

    prompt = f"""You are analyzing a voiceover audio file to determine where to insert silence breaks.

The original script had {len(breaks)} break(s) marked with <break time="X.Xs" /> tags.
The audio was generated WITHOUT these breaks, creating continuous speech.
Your task is to determine the EXACT timestamp in the audio where each break should be inserted.

Original text with breaks:
{original_text}

Clean text (what was actually spoken):
{clean_text}

Audio duration: {audio_duration:.2f} seconds

Word-level timestamps from the audio:
{" ".join(timestamp_lines)}

Break information:
{formatted_break_lines}

For each break, determine the EXACT timestamp (in seconds) where the silence should be inserted.
This should be between the END of the word that comes before the break and the START of the word that comes after the break in the original text, such that neither the word before the break nor the word after the break is cut off.

Return a JSON object with this structure:
{{
    "break_mappings": [
        {{
            "break_index": 0,
            "previous_word": "word",  // The word just before this break
            "previous_word_end_time": 3.30, // The end time of the word just before this break
            "next_word": "word",  // The word just after this break
            "next_word_start_time": 3.60, // The start time of the word just after this break
            "timestamp": 3.45,  // Choose middle time of the previous word's end time and the next word's start time
            "duration": 1.00,    // Duration from original break tag
            "confidence": "high"  // high, medium, or low
        }}
    ]
}}

Important:
- Timestamps must be between 0 and {audio_duration:.2f} seconds
- If a break position is ambiguous, use your best judgment based on the context
- Maintain the original break durations"""

    return prompt


def find_silence_midpoint(
    start_time: float,
    end_time: float,
    audio_path: str,
    audio_duration: float,
) -> float:
    """
    Find optimal silence midpoint between timestamps using audio analysis.

    Logic:
    1. Expand search window by offsets: [start-0.25s, end+0.25s]
    2. Analyze audio intensity in 50ms windows
    3. Find silence regions (intensity < 0.5)
    4. If silence found:
       - Log all silence segments found
       - If multiple segments: warn and choose longest segment
       - Return midpoint of selected silence segment
    5. If no silence found:
       - Warn and find region with lowest voice intensity
       - Return midpoint of lowest voice region

    Args:
        start_time: Start timestamp (may be same as end_time)
        end_time: End timestamp (may be same as start_time)
        audio_path: Path to the audio file
        audio_duration: Total duration of the audio file

    Returns:
        Optimal midpoint timestamp for break placement

    Raises:
        BreakMappingError: If audio analysis fails
    """
    if not Path(audio_path).exists():
        raise BreakMappingError(f"Audio file not found: {audio_path}")

    # Calculate search window with offsets
    search_start = max(0, start_time - SILENCE_SEARCH_START_OFFSET)
    search_end = min(audio_duration, end_time + SILENCE_SEARCH_END_OFFSET)

    if search_start >= search_end:
        raise BreakMappingError(
            f"Invalid search window: start={search_start:.3f}s >= end={search_end:.3f}s "
            f"(original: {start_time:.3f}s - {end_time:.3f}s)"
        )

    logger.debug(
        f"Analyzing audio segment {search_start:.3f}s - {search_end:.3f}s "
        f"(original: {start_time:.3f}s - {end_time:.3f}s)"
    )

    try:
        # Analyze audio segment
        times, intensity = _analyze_audio_segment(audio_path, search_start, search_end)

        # Find silence regions
        silence_regions = _find_silence_regions(times, intensity)

        if silence_regions:
            return _select_optimal_silence_midpoint(silence_regions)
        else:
            logger.warning(
                f"No silence found in range {search_start:.3f}s - {search_end:.3f}s"
            )
            return _find_lowest_voice_midpoint(times, intensity, start_time, end_time)

    except Exception as e:
        logger.warning(f"Audio analysis failed: {e}")
        return (start_time + end_time) / 2


def _analyze_audio_segment(
    audio_path: str, search_start: float, search_end: float
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """
    Analyze audio segment and return timestamps with intensity values.

    Args:
        audio_path: Path to audio file
        search_start: Start time of analysis window
        search_end: End time of analysis window

    Returns:
        Tuple of (timestamps, intensity_values) arrays

    Raises:
        BreakMappingError: If audio loading fails
    """
    try:
        # Load audio file
        y, sr = librosa.load(audio_path, sr=None)

        # Convert time window to sample indices
        start_sample = int(search_start * sr)
        end_sample = int(search_end * sr)

        # Extract audio segment
        audio_segment = y[start_sample:end_sample]

        if len(audio_segment) == 0:
            raise BreakMappingError("No audio data in specified range")

        # Calculate RMS energy in windows
        hop_length = int(SILENCE_ANALYSIS_WINDOW_SIZE * sr)
        rms = librosa.feature.rms(y=audio_segment, hop_length=hop_length)[0]

        # Create absolute timestamps
        segment_times = librosa.frames_to_time(
            np.arange(len(rms)), sr=sr, hop_length=hop_length
        )
        absolute_times = segment_times + search_start

        # Convert RMS to 0-10 intensity scale
        silence_threshold = np.percentile(rms[rms > 0], 5) if np.any(rms > 0) else 1e-6
        rms_db = np.where(rms > silence_threshold, 20 * np.log10(rms + 1e-6), -60)
        min_db, max_db = -50, -5
        intensity = np.clip((rms_db - min_db) / (max_db - min_db) * 10, 0, 10)

        return absolute_times, intensity

    except Exception as e:
        raise BreakMappingError(f"Failed to analyze audio segment: {e}") from e


def _find_silence_regions(
    times: NDArray[np.floating[Any]], intensity: NDArray[np.floating[Any]]
) -> list[dict[str, float]]:
    """
    Identify continuous silence regions from intensity data.

    Args:
        times: Array of timestamps
        intensity: Array of intensity values (0-10 scale)

    Returns:
        List of silence regions with start, end, and duration
    """
    if len(times) == 0 or len(intensity) == 0:
        return []

    # Create silence mask
    silence_mask = intensity < SILENCE_THRESHOLD_INTENSITY

    if not np.any(silence_mask):
        return []

    # Find silence region transitions
    silence_diff = np.diff(np.concatenate(([False], silence_mask, [False])).astype(int))
    silence_starts = np.where(silence_diff == 1)[0]
    silence_ends = np.where(silence_diff == -1)[0]

    regions = []
    for start_idx, end_idx in zip(silence_starts, silence_ends, strict=True):
        # Ensure valid indices
        valid_start_idx = min(start_idx.item(), len(times) - 1)
        valid_end_idx = min(end_idx.item() - 1, len(times) - 1)

        if valid_start_idx < valid_end_idx:
            start_time = times[valid_start_idx]
            end_time = times[valid_end_idx]
            duration = end_time - start_time

            # Only include meaningful duration regions
            if duration > SILENCE_ANALYSIS_WINDOW_SIZE:
                regions.append(
                    {"start": start_time, "end": end_time, "duration": duration}
                )

    return regions


def _select_optimal_silence_midpoint(silence_regions: list[dict[str, float]]) -> float:
    """
    Select the optimal silence region and return its midpoint.

    Args:
        silence_regions: List of silence regions with start, end, duration

    Returns:
        Midpoint of the selected silence region
    """
    # Log all found silence segments
    logger.debug(f"Found {len(silence_regions)} silence segment(s):")
    for i, region in enumerate(silence_regions):
        logger.debug(
            f"  Segment {i + 1}: {region['start']:.3f}s - {region['end']:.3f}s "
            f"(duration: {region['duration']:.3f}s)"
        )

    # Handle multiple segments
    if len(silence_regions) > 1:
        logger.warning(
            f"Multiple silence segments found ({len(silence_regions)}), "
            "choosing longest segment"
        )

    # Choose the longest silence region
    selected_region = max(silence_regions, key=lambda x: x["duration"])
    midpoint = (selected_region["start"] + selected_region["end"]) / 2

    logger.debug(
        f"Selected silence: {selected_region['start']:.3f}s - {selected_region['end']:.3f}s, "
        f"midpoint: {midpoint:.3f}s"
    )

    return midpoint


def _find_lowest_voice_midpoint(
    times: NDArray[np.floating[Any]],
    intensity: NDArray[np.floating[Any]],
    start_time: float,
    end_time: float,
) -> float:
    """
    Find the region with lowest voice intensity as fallback.

    Args:
        times: Array of timestamps
        intensity: Array of intensity values
        start_time: Original start time
        end_time: Original end time

    Returns:
        Midpoint of the lowest voice region
    """
    if len(times) == 0 or len(intensity) == 0:
        return (start_time + end_time) / 2

    # Find the window with minimum intensity
    min_idx = np.argmin(intensity)
    min_intensity = float(intensity[min_idx])
    min_time = float(times[min_idx])

    logger.warning(
        f"Using lowest voice region: time={min_time:.3f}s, "
        f"intensity={min_intensity:.2f}"
    )

    return min_time


@api_retry(max_attempts=3, min_wait=1.0, max_wait=30.0)
def _call_llm_for_conflict_resolution(prompt: str) -> ConflictResolutionResponse:
    """
    Call LLM to resolve word-break conflict with retry logic.

    Args:
        prompt: The prompt to send to the LLM

    Returns:
        Validated ConflictResolutionResponse with decision and reason

    Raises:
        WordBreakConflictError: If LLM call fails or validation fails
    """
    openai_client = OpenAI()
    response = openai_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You analyze text structure and respond with JSON containing decision and reason.",
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    if not content:
        raise WordBreakConflictError(f"No response from {GPT_MODEL}")

    try:
        data = json.loads(content)
        return ConflictResolutionResponse(**data)
    except Exception as e:
        raise WordBreakConflictError(f"Failed to validate LLM response: {e}") from e


def resolve_word_break_conflict(
    conflicting_word: str,
    word_index_in_transcript: int,
    original_transcription: TranscriptionResult,
    original_text_with_breaks: str,
) -> bool:
    """
    Determine if a conflicting word belongs before or after the break.

    Args:
        conflicting_word: The word that has the break inside its timespan
        word_index_in_transcript: Index of conflicting word in the transcript
        original_transcription: Complete transcription result with all words
        original_text_with_breaks: Original text with <break> tags for full context

    Returns:
        True if word belongs BEFORE the break, False if AFTER

    Raises:
        WordBreakConflictError: If resolution fails
    """
    # Get 5 words before and after with timestamps
    start_idx = max(0, word_index_in_transcript - 5)
    end_idx = min(len(original_transcription.words), word_index_in_transcript + 6)

    words_before = original_transcription.words[start_idx:word_index_in_transcript]
    words_after = original_transcription.words[word_index_in_transcript + 1 : end_idx]
    current_word = original_transcription.words[word_index_in_transcript]

    context_before = (
        " ".join(
            [f"{w.word}({w.start_time:.2f}-{w.end_time:.2f}s)" for w in words_before]
        )
        or "[start]"
    )
    context_after = (
        " ".join(
            [f"{w.word}({w.start_time:.2f}-{w.end_time:.2f}s)" for w in words_after]
        )
        or "[end]"
    )

    prompt = f"""A break (pause) was inserted during the word "{conflicting_word}" in the audio.

ORIGINAL SCRIPT WITH BREAKS:
{original_text_with_breaks}

TRANSCRIPT CONTEXT (with timestamps):
Previous words: {context_before}
Conflicting word: [{conflicting_word}]({current_word.start_time:.2f}-{current_word.end_time:.2f}s)
Next words: {context_after}

Based on the timing and meaning, does "{conflicting_word}" belong BEFORE or AFTER the break?

Respond with JSON:
{{
    "decision": "BEFORE" or "AFTER",
    "reason": "brief explanation"
}}
"""

    try:
        result = _call_llm_for_conflict_resolution(prompt)

        if result.decision == ConflictDecision.BEFORE:
            logger.info(f"Word '{conflicting_word}' placed BEFORE the break")
            logger.debug(f"Reason: {result.reason}")
            return True
        else:  # ConflictDecision.AFTER
            logger.info(f"Word '{conflicting_word}' placed AFTER the break")
            logger.debug(f"Reason: {result.reason}")
            return False

    except Exception as e:
        raise WordBreakConflictError(
            f"Failed to resolve conflict for word '{conflicting_word}': {e}"
        ) from e
