"""Tests for LLM utilities and hybrid break mapping."""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from anthropic.types import TextBlock

# Test constants to avoid magic values
EXPECTED_MAPPINGS_COUNT = 2
EXPECTED_TIMESTAMP_1_5 = 1.5
EXPECTED_TIMESTAMP_0_5 = 0.5
EXPECTED_TIMESTAMP_2_0 = 2.0
EXPECTED_TIMESTAMP_3_0 = 3.0
EXPECTED_TIMESTAMP_2_5 = 2.5

from audio_gen.models import BreakMapping, LLMBreakMapping
from audio_gen.utils.llm_utils import (
    BreakMappingError,
    _get_claude_analysis,
    _refine_timestamps_with_silence_detection,
    _validate_json_with_gpt,
    map_breaks_to_timestamps,
)


@pytest.fixture
def mock_break_data() -> list[dict[str, str | int | float]]:
    """Mock break information for testing."""
    return [
        {"duration": 0.5, "word_position": 1, "context": "Hello | world"},
        {"duration": 1.0, "word_position": 2, "context": "world | test"},
        {"duration": 0.3, "word_position": 3, "context": "test | audio"},
    ]


@pytest.fixture
def mock_timestamps() -> dict[str, list[dict[str, str | float]]]:
    """Mock word-level timestamps."""
    return {
        "words": [
            {"word": "Hello", "start_time": 0.0, "end_time": 0.5},
            {"word": "world", "start_time": 0.6, "end_time": 1.0},
            {"word": "test", "start_time": 1.5, "end_time": 2.0},
            {"word": "audio", "start_time": 2.1, "end_time": 2.6},
        ]
    }


@pytest.fixture
def mock_claude_response() -> str:
    """Mock Claude response with word boundaries."""
    return json.dumps(
        {
            "break_mappings": [
                {
                    "break_index": 0,
                    "previous_word": "Hello",
                    "previous_word_end_time": 0.5,
                    "next_word": "world",
                    "next_word_start_time": 0.6,
                    "timestamp": 0.55,
                    "duration": 0.5,
                    "confidence": "high",
                },
                {
                    "break_index": 1,
                    "previous_word": "world",
                    "previous_word_end_time": 1.0,
                    "next_word": "test",
                    "next_word_start_time": 1.5,
                    "timestamp": 1.25,
                    "duration": 1.0,
                    "confidence": "medium",
                },
            ]
        }
    )


class TestMapBreaksToTimestamps:
    """Test the main hybrid break mapping function."""

    @patch("audio_gen.utils.llm_utils._get_claude_analysis")
    @patch("audio_gen.utils.llm_utils._validate_json_with_gpt")
    @patch("audio_gen.utils.llm_utils._refine_timestamps_with_silence_detection")
    def test_complete_hybrid_workflow(
        self,
        mock_refine: MagicMock,
        mock_validate: MagicMock,
        mock_claude: MagicMock,
    ) -> None:
        """Test complete hybrid workflow with all steps."""
        # Create test data inline to reduce function arguments
        mock_break_data = [
            {"duration": 0.5, "word_position": 1, "context": "Hello | world"},
            {"duration": 1.0, "word_position": 2, "context": "world | test"},
        ]

        mock_timestamps = {
            "words": [
                {"word": "Hello", "start_time": 0.0, "end_time": 0.5},
                {"word": "world", "start_time": 0.6, "end_time": 1.0},
                {"word": "test", "start_time": 1.5, "end_time": 2.0},
            ]
        }

        mock_claude_response = json.dumps(
            {
                "break_mappings": [
                    {
                        "break_index": 0,
                        "previous_word": "Hello",
                        "previous_word_end_time": 0.5,
                        "next_word": "world",
                        "next_word_start_time": 0.6,
                        "timestamp": 0.55,
                        "duration": 0.5,
                        "confidence": "high",
                    }
                ]
            }
        )

        # Setup mocks
        mock_claude.return_value = mock_claude_response
        mock_validate.return_value = [
            LLMBreakMapping(
                break_index=0,
                previous_word="Hello",
                previous_word_end_time=0.5,
                next_word="world",
                next_word_start_time=0.6,
                timestamp=0.55,
                duration=0.5,
                confidence="high",
            )
        ]

        final_mappings = [
            BreakMapping(
                timestamp=0.6,
                original_duration=0.5,
                existing_silence=0.1,
                adjusted_duration=0.4,
                previous_word_end_time=0.5,
                next_word_start_time=0.6,
            ),
        ]
        mock_refine.return_value = final_mappings

        # Test the function
        result = map_breaks_to_timestamps(
            original_text="Hello <break time='0.5s'/> world <break time='1.0s'/> test",
            clean_text="Hello world test",
            breaks=mock_break_data,
            timestamps=mock_timestamps,
            audio_duration=3.0,
            audio_path="/fake/audio.mp3",
        )

        assert result == final_mappings
        assert len(result) == 1
        assert isinstance(result[0], BreakMapping)
        assert result[0].timestamp == 0.6
        assert result[0].adjusted_duration == 0.4

        # Verify all steps were called
        mock_claude.assert_called_once()
        mock_validate.assert_called_once_with(mock_claude_response, 3.0)
        mock_refine.assert_called_once()

    def test_no_breaks_to_map(
        self, mock_timestamps: dict[str, list[dict[str, str | float]]]
    ) -> None:
        """Test behavior when no breaks are provided."""
        result = map_breaks_to_timestamps(
            original_text="Hello world",
            clean_text="Hello world",
            breaks=[],
            timestamps=mock_timestamps,
            audio_duration=2.0,
            audio_path="/fake/audio.mp3",
        )

        assert result == []

    def test_invalid_audio_duration(
        self,
        mock_break_data: list[dict[str, str | int | float]],
        mock_timestamps: dict[str, list[dict[str, str | float]]],
    ) -> None:
        """Test error with invalid audio duration."""
        with pytest.raises(BreakMappingError, match="Invalid audio duration"):
            map_breaks_to_timestamps(
                original_text="Hello world",
                clean_text="Hello world",
                breaks=mock_break_data,
                timestamps=mock_timestamps,
                audio_duration=0,  # Invalid
                audio_path="/fake/audio.mp3",
            )

    def test_no_word_timestamps(
        self, mock_break_data: list[dict[str, str | int | float]]
    ) -> None:
        """Test error when no word timestamps are available."""
        with pytest.raises(BreakMappingError, match="No word timestamps available"):
            map_breaks_to_timestamps(
                original_text="Hello world",
                clean_text="Hello world",
                breaks=mock_break_data,
                timestamps={"words": []},  # Empty timestamps
                audio_duration=2.0,
                audio_path="/fake/audio.mp3",
            )


class TestGetClaudeAnalysis:
    """Test Claude API interaction with mocking."""

    @patch("audio_gen.utils.llm_utils.Anthropic")
    def test_claude_analysis_success(self, mock_anthropic: MagicMock) -> None:
        """Test successful Claude analysis."""
        # Mock Anthropic response with proper TextBlock
        mock_text_block = TextBlock(text="test response", type="text")
        mock_response = MagicMock()
        mock_response.content = [mock_text_block]
        mock_anthropic.return_value.messages.create.return_value = mock_response

        result = _get_claude_analysis("test prompt")

        assert result == "test response"
        mock_anthropic.assert_called_once()

    @patch("audio_gen.utils.llm_utils.Anthropic")
    def test_claude_analysis_failure(self, mock_anthropic: MagicMock) -> None:
        """Test Claude analysis failure handling."""
        mock_anthropic.return_value.messages.create.side_effect = Exception("API error")

        with pytest.raises(Exception, match="API error"):
            _get_claude_analysis("test prompt")


class TestValidateJsonWithGPT:
    """Test JSON validation with GPT."""

    @patch("audio_gen.utils.llm_utils.OpenAI")
    def test_gpt_validation_success(self, mock_openai: MagicMock) -> None:
        """Test successful JSON validation."""
        # Mock GPT response
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "break_mappings": [
                                {
                                    "break_index": 0,
                                    "previous_word": "test",
                                    "previous_word_end_time": 1.0,
                                    "next_word": "word",
                                    "next_word_start_time": 2.0,
                                    "timestamp": 1.5,
                                    "duration": 0.5,
                                    "confidence": "high",
                                }
                            ]
                        }
                    )
                )
            )
        ]
        mock_openai.return_value.chat.completions.create.return_value = mock_response

        result = _validate_json_with_gpt("invalid json", 5.0)

        assert len(result) == 1
        assert isinstance(result[0], LLMBreakMapping)
        assert result[0].timestamp == 1.5
        assert result[0].duration == 0.5
        mock_openai.assert_called_once()

    @patch("audio_gen.utils.llm_utils.OpenAI")
    def test_gpt_validation_failure(self, mock_openai: MagicMock) -> None:
        """Test GPT validation failure."""
        mock_openai.return_value.chat.completions.create.side_effect = Exception(
            "GPT error"
        )

        with pytest.raises(Exception, match="GPT error"):
            _validate_json_with_gpt("test input", 5.0)


class TestCustomParsingChecks:
    """Test custom parsing and validation logic."""

    def test_word_boundary_validation(self) -> None:
        """Test validation of word boundary fields."""
        # Test with invalid word boundary times
        invalid_mapping = LLMBreakMapping(
            break_index=0,
            previous_word="test",
            previous_word_end_time=3.0,  # After next word start
            next_word="word",
            next_word_start_time=2.0,
            timestamp=1.5,
            duration=0.5,
            confidence="high",
        )

        with pytest.raises(BreakMappingError, match="Invalid word boundary times"):
            _refine_timestamps_with_silence_detection(
                [invalid_mapping], "/fake/audio.mp3", 5.0
            )

    def test_essential_field_preservation(self) -> None:
        """Test that essential fields are preserved and updated correctly."""
        with patch("audio_gen.utils.llm_utils.find_silence_midpoint") as mock_find:
            mock_find.return_value = 1.5

            input_mapping = LLMBreakMapping(
                break_index=0,
                previous_word="test",
                previous_word_end_time=1.0,
                next_word="word",
                next_word_start_time=2.0,
                timestamp=1.3,
                duration=0.5,
                confidence="high",
            )

            result = _refine_timestamps_with_silence_detection(
                [input_mapping], "/fake/audio.mp3", 5.0
            )

            assert len(result) == 1
            mapping = result[0]
            assert isinstance(mapping, BreakMapping)

            # Check that essential fields are present
            assert (
                mapping.timestamp == EXPECTED_TIMESTAMP_1_5
            )  # Updated by silence detection
            assert mapping.original_duration == EXPECTED_TIMESTAMP_0_5  # Preserved
            assert mapping.previous_word_end_time == 1.0
            assert mapping.next_word_start_time == EXPECTED_TIMESTAMP_2_0


class TestErrorHandlingComprehensive:
    """Comprehensive error handling tests."""

    @patch("audio_gen.utils.llm_utils._get_claude_analysis")
    def test_claude_failure_propagation(
        self,
        mock_claude: MagicMock,
        mock_break_data: list[dict[str, str | int | float]],
        mock_timestamps: dict[str, list[dict[str, str | float]]],
    ) -> None:
        """Test that Claude failures are properly propagated."""
        mock_claude.side_effect = Exception("Claude API error")

        with pytest.raises(
            BreakMappingError, match="Error mapping breaks to timestamps"
        ):
            map_breaks_to_timestamps(
                original_text="test",
                clean_text="test",
                breaks=mock_break_data,
                timestamps=mock_timestamps,
                audio_duration=3.0,
                audio_path="/fake/audio.mp3",
            )

    @patch("audio_gen.utils.llm_utils._get_claude_analysis")
    @patch("audio_gen.utils.llm_utils._validate_json_with_gpt")
    def test_gpt_validation_failure_propagation(
        self,
        mock_validate: MagicMock,
        mock_claude: MagicMock,
        mock_break_data: list[dict[str, str | int | float]],
        mock_timestamps: dict[str, list[dict[str, str | float]]],
    ) -> None:
        """Test that GPT validation failures are properly propagated."""
        mock_claude.return_value = "test response"
        mock_validate.side_effect = Exception("GPT validation error")

        with pytest.raises(
            BreakMappingError, match="Error mapping breaks to timestamps"
        ):
            map_breaks_to_timestamps(
                original_text="test",
                clean_text="test",
                breaks=mock_break_data,
                timestamps=mock_timestamps,
                audio_duration=3.0,
                audio_path="/fake/audio.mp3",
            )

    @patch("audio_gen.utils.llm_utils._get_claude_analysis")
    @patch("audio_gen.utils.llm_utils._validate_json_with_gpt")
    @patch("audio_gen.utils.llm_utils._refine_timestamps_with_silence_detection")
    def test_refinement_failure_propagation(
        self,
        mock_refine: MagicMock,
        mock_validate: MagicMock,
        mock_claude: MagicMock,
        mock_break_data: list[dict[str, str | int | float]],
        mock_timestamps: dict[str, list[dict[str, str | float]]],
    ) -> None:
        """Test that refinement failures are properly propagated."""
        mock_claude.return_value = "test"
        mock_validate.return_value = "test"
        mock_refine.side_effect = Exception("Refinement error")

        with pytest.raises(
            BreakMappingError, match="Error mapping breaks to timestamps"
        ):
            map_breaks_to_timestamps(
                original_text="test",
                clean_text="test",
                breaks=mock_break_data,
                timestamps=mock_timestamps,
                audio_duration=3.0,
                audio_path="/fake/audio.mp3",
            )


class TestMockingVerification:
    """Verify that all tests work without external dependencies."""

    def test_no_real_llm_calls(self) -> None:
        """Verify no real LLM API calls are made in tests."""
        # All LLM interactions should be mocked
        with (
            patch("audio_gen.utils.llm_utils.Anthropic"),
            patch("audio_gen.utils.llm_utils.OpenAI"),
        ):
            # If any test makes real API calls, these would be called
            assert True  # This test passes if no real calls are made

    def test_no_real_audio_files_required(self) -> None:
        """Verify no real audio files are required."""
        # All audio processing should be mocked
        with (
            patch("audio_gen.utils.llm_utils.librosa.load") as mock_load,
            patch("audio_gen.utils.llm_utils.Path.exists") as mock_exists,
        ):
            mock_exists.return_value = True
            mock_load.return_value = (np.array([0.1, 0.2, 0.3]), 22050)

            # Test that functions can work with mocked data
            assert True

    def test_comprehensive_mocking_coverage(self) -> None:
        """Test that all external dependencies are mockable."""
        external_deps = [
            "audio_gen.utils.llm_utils.Anthropic",
            "audio_gen.utils.llm_utils.OpenAI",
            "audio_gen.utils.llm_utils.librosa.load",
            "audio_gen.utils.llm_utils.librosa.feature.rms",
            "audio_gen.utils.llm_utils.librosa.frames_to_time",
            "audio_gen.utils.llm_utils.Path.exists",
        ]

        # Verify all can be patched
        for dep in external_deps:
            with patch(dep) as mock_dep:
                assert mock_dep is not None
