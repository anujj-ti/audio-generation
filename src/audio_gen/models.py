"""
Pydantic models for audio generation and transcription.

This module contains the data models used across the audio generation system.
"""

from enum import Enum

from pydantic import BaseModel, Field


class ConflictDecision(str, Enum):
    """Enum for word-break conflict resolution decisions."""

    BEFORE = "BEFORE"
    AFTER = "AFTER"


class WordTimestamp(BaseModel):
    """
    Model for a single word with its timing information.
    """

    word: str = Field(..., description="The spoken word")
    start_time: float = Field(..., ge=0, description="Start time in seconds")
    end_time: float = Field(..., ge=0, description="End time in seconds")


class LLMBreakMapping(BaseModel):
    """
    Model for initial break mapping as returned by LLM analysis.
    """

    break_index: int = Field(
        ..., ge=0, description="Index of the break in the sequence"
    )
    previous_word: str = Field(..., description="The word just before this break")
    previous_word_end_time: float = Field(
        ..., ge=0, description="End time of the word before this break"
    )
    next_word: str = Field(..., description="The word just after this break")
    next_word_start_time: float = Field(
        ..., ge=0, description="Start time of the word after this break"
    )
    timestamp: float = Field(
        ..., ge=0, description="LLM suggested timestamp for break insertion"
    )
    duration: float = Field(
        ..., ge=0, description="Original requested break duration in seconds"
    )
    confidence: str = Field(
        ..., description="LLM confidence level: high, medium, or low"
    )


class BreakMapping(BaseModel):
    """
    Model for final break mapping with calculated silence information.
    """

    timestamp: float = Field(
        ...,
        ge=0,
        description="Optimal timestamp where break should be inserted in seconds",
    )
    original_duration: float = Field(
        ..., ge=0, description="Original requested break duration in seconds"
    )
    existing_silence: float = Field(
        ...,
        ge=0,
        description="Duration of existing silence at this location in seconds",
    )
    adjusted_duration: float = Field(
        ..., ge=0, description="Actual duration of silence to be added in seconds"
    )

    # LLM analysis fields needed for silence detection
    previous_word_end_time: float = Field(
        ..., ge=0, description="End time of the word before this break"
    )
    next_word_start_time: float = Field(
        ..., ge=0, description="Start time of the word after this break"
    )


class TranscriptionResult(BaseModel):
    """
    Model for transcription results containing word-level timestamps.
    """

    words: list[WordTimestamp] = Field(
        default_factory=list, description="List of words with timing information"
    )

    def get_total_duration(self) -> float:
        """
        Get the total duration of the transcription.

        Returns:
            float: Total duration in seconds
        """
        if not self.words:
            return 0.0
        return max(word.end_time for word in self.words)

    def get_word_count(self) -> int:
        """
        Get the total number of words in the transcription.

        Returns:
            int: Number of words
        """
        return len(self.words)


class ConflictResolutionResponse(BaseModel):
    """
    Model for LLM response when resolving word-break conflicts.
    """

    decision: ConflictDecision = Field(
        ..., description="Whether the word belongs BEFORE or AFTER the break"
    )
    reason: str = Field(..., description="Brief explanation for the decision")


__all__ = [
    "BreakMapping",
    "ConflictDecision",
    "ConflictResolutionResponse",
    "LLMBreakMapping",
    "TranscriptionResult",
    "WordTimestamp",
]
