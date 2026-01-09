"""Tests for all TTS clients with full mocking."""

import os
import tempfile
from collections.abc import Generator
from unittest.mock import MagicMock, patch

import pytest

# Test constants to avoid magic values
EXPECTED_WORDS_COUNT = 2

from audio_gen.clients import (
    ElevenLabsClient,
    GeminiClient,
    OpenAIClient,
    TTSClientFactory,
)
from audio_gen.clients.base import BaseTTSClient
from audio_gen.models import TranscriptionResult, WordTimestamp


@pytest.fixture
def mock_audio_file() -> Generator[str]:
    """Create a mock audio file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(b"fake_mp3_data")
        audio_path = f.name
    yield audio_path
    os.unlink(audio_path)


@pytest.fixture
def mock_transcription_result() -> TranscriptionResult:
    """Mock transcription result with word timestamps."""
    return TranscriptionResult(
        words=[
            WordTimestamp(word="Hello", start_time=0.0, end_time=0.5),
            WordTimestamp(word="world", start_time=0.6, end_time=1.1),
            WordTimestamp(word="test", start_time=1.2, end_time=1.6),
        ]
    )


class TestTTSClientFactory:
    """Test TTS client factory."""

    def test_create_openai_client(self) -> None:
        """Test creating OpenAI client."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = TTSClientFactory.create_client("openai")
            assert isinstance(client, OpenAIClient)

    def test_create_elevenlabs_client(self) -> None:
        """Test creating ElevenLabs client."""
        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}):
            client = TTSClientFactory.create_client("elevenlabs")
            assert isinstance(client, ElevenLabsClient)

    def test_create_gemini_client(self) -> None:
        """Test creating Gemini client."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}):
            client = TTSClientFactory.create_client("gemini")
            assert isinstance(client, GeminiClient)

    def test_invalid_provider(self) -> None:
        """Test error on invalid provider."""
        with pytest.raises(ValueError, match="Provider 'invalid_provider' not found"):
            TTSClientFactory.create_client("invalid_provider")


class TestOpenAIClient:
    """Test OpenAI TTS client."""

    @patch("audio_gen.clients.openai_client.OpenAI")
    def test_generate_speech_success(
        self, mock_openai: MagicMock, mock_audio_file: str
    ) -> None:
        """Test successful speech generation."""
        # Mock streaming response properly
        mock_streaming_response = MagicMock()
        mock_streaming_response.stream_to_file = MagicMock()

        mock_speech_context = MagicMock()
        mock_speech_context.__enter__ = MagicMock(return_value=mock_streaming_response)
        mock_speech_context.__exit__ = MagicMock(return_value=None)

        mock_openai.return_value.audio.speech.with_streaming_response.create.return_value = (
            mock_speech_context
        )

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}),
            patch("os.path.getsize", return_value=1024),
        ):  # Mock file size
            client = OpenAIClient()

            with tempfile.TemporaryDirectory() as temp_dir:
                result = client.generate_speech("Hello world", temp_dir, "test")

                assert result is not None
                assert result.endswith(".mp3")

    @patch("audio_gen.clients.openai_client.OpenAI")
    def test_transcribe_success(
        self,
        mock_openai: MagicMock,
        mock_audio_file: str,
        mock_transcription_result: TranscriptionResult,
    ) -> None:
        """Test successful transcription."""
        # Mock OpenAI transcription response
        mock_response = MagicMock()
        mock_response.words = [
            MagicMock(word="Hello", start=0.0, end=0.5),
            MagicMock(word="world", start=0.6, end=1.1),
        ]
        mock_openai.return_value.audio.transcriptions.create.return_value = (
            mock_response
        )

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}),
            patch("audio_gen.clients.base.librosa.get_duration", return_value=2.0),
        ):  # Mock duration
            client = OpenAIClient()
            result = client.transcribe(mock_audio_file)

            assert isinstance(result, TranscriptionResult)
            assert len(result.words) == EXPECTED_WORDS_COUNT
            assert result.words[0].word == "Hello"

    def test_missing_api_key(self) -> None:
        """Test error when API key is missing."""
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(ValueError, match="OPENAI_API_KEY"),
        ):
            OpenAIClient()


class TestElevenLabsClient:
    """Test ElevenLabs TTS client."""

    @patch("audio_gen.clients.elevenlabs_client.ElevenLabs")
    def test_generate_speech_success(self, mock_elevenlabs: MagicMock) -> None:
        """Test successful speech generation."""
        # Mock ElevenLabs response
        mock_audio_data = b"fake_audio_data"
        mock_elevenlabs.return_value.generate.return_value = mock_audio_data

        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}):
            client = ElevenLabsClient()

            with tempfile.TemporaryDirectory() as temp_dir:
                result = client.generate_speech("Hello world", temp_dir, "test")

                assert result is not None
                assert result.endswith(".mp3")
                assert os.path.exists(result)

    def test_transcribe_uses_elevenlabs(self, mock_audio_file: str) -> None:
        """Test that transcription uses ElevenLabs directly."""
        # Mock ElevenLabs transcription response
        mock_response = MagicMock()
        mock_response.words = [MagicMock(text="test", start=0.0, end=1.0)]

        with (
            patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}),
            patch("audio_gen.clients.base.librosa.get_duration", return_value=2.0),
            patch("audio_gen.clients.elevenlabs_client.ElevenLabs") as mock_elevenlabs,
        ):
            mock_elevenlabs.return_value.speech_to_text.convert.return_value = (
                mock_response
            )

            client = ElevenLabsClient()
            result = client.transcribe(mock_audio_file)

            assert isinstance(result, TranscriptionResult)
            mock_elevenlabs.return_value.speech_to_text.convert.assert_called_once()

    def test_missing_api_key(self) -> None:
        """Test error when API key is missing."""
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(ValueError, match="ELEVENLABS_API_KEY"),
        ):
            ElevenLabsClient()


class TestGeminiClient:
    """Test Gemini TTS client."""

    @patch("google.genai.Client")
    def test_generate_speech_success(self, mock_client: MagicMock) -> None:
        """Test successful speech generation."""
        # Mock Gemini response
        mock_response = MagicMock()
        mock_response.candidates = [
            MagicMock(
                content=MagicMock(
                    parts=[MagicMock(inline_data=MagicMock(data=b"fake_audio"))]
                )
            )
        ]
        mock_client.return_value.models.generate_content.return_value = mock_response

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}),
            patch("os.path.getsize", return_value=1024),
            patch("os.path.exists", return_value=True),
            patch.object(GeminiClient, "convert_to_mp3", return_value=True),
        ):
            client = GeminiClient()

            with tempfile.TemporaryDirectory() as temp_dir:
                result = client.generate_speech("Hello world", temp_dir, "test")

                assert result is not None
                assert result.endswith(".mp3")
                assert os.path.exists(result)

    @patch("google.genai.Client")
    def test_transcribe_uses_gemini(
        self, mock_genai: MagicMock, mock_audio_file: str
    ) -> None:
        """Test that transcription uses Gemini directly."""
        # Mock Gemini transcription response - just return a simple response
        mock_response_data = {
            "words": [{"word": "test", "start_time": 0.0, "end_time": 1.0}]
        }

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}),
            patch("audio_gen.clients.base.librosa.get_duration", return_value=2.0),
            patch.object(
                GeminiClient,
                "_call_gemini_transcription_api",
                return_value=mock_response_data,
            ),
        ):
            client = GeminiClient()
            result = client.transcribe(mock_audio_file)

            assert isinstance(result, TranscriptionResult)

    def test_missing_api_key(self) -> None:
        """Test error when API key is missing."""
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(ValueError, match="GEMINI_API_KEY"),
        ):
            GeminiClient()


class TestBaseTTSClient:
    """Test base TTS client abstract interface."""

    def test_cannot_instantiate_directly(self) -> None:
        """Test that BaseTTSClient cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseTTSClient()  # type: ignore[abstract]

    def test_subclass_must_implement_methods(self) -> None:
        """Test that subclasses must implement abstract methods."""

        class IncompleteClient(BaseTTSClient):
            pass

        with pytest.raises(TypeError):
            IncompleteClient()  # type: ignore[abstract]
