"""Simplified tests for TTS clients focusing on core functionality."""

import os
import tempfile
from unittest.mock import Mock, patch

import pytest

from audio_gen.clients import (
    ElevenLabsClient,
    GeminiClient,
    OpenAIClient,
    TTSClientFactory,
)
from audio_gen.clients.base import BaseTTSClient
from audio_gen.models import TranscriptionResult, WordTimestamp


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

    def test_factory_registry(self) -> None:
        """Test that all expected providers are registered."""
        # Clear environment and check factory has providers
        env_keys = {
            "OPENAI_API_KEY": "test",
            "ELEVENLABS_API_KEY": "test",
            "GEMINI_API_KEY": "test",
        }
        with patch.dict(os.environ, env_keys):
            providers = ["openai", "elevenlabs", "gemini"]
            for provider in providers:
                client = TTSClientFactory.create_client(provider)
                assert isinstance(client, BaseTTSClient)


class TestClientInitialization:
    """Test client initialization and configuration."""

    def test_openai_client_initialization(self) -> None:
        """Test OpenAI client initialization."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()
            assert hasattr(client, "openai_client")
            assert hasattr(client, "model")
            assert hasattr(client, "voice")

    def test_elevenlabs_client_initialization(self) -> None:
        """Test ElevenLabs client initialization."""
        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}):
            client = ElevenLabsClient()
            assert hasattr(client, "elevenlabs_client")
            assert hasattr(client, "voice_id")
            assert hasattr(client, "model_id")

    def test_gemini_client_initialization(self) -> None:
        """Test Gemini client initialization."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}):
            client = GeminiClient()
            assert hasattr(client, "client")
            assert hasattr(client, "model")

    def test_missing_api_keys(self) -> None:
        """Test that clients raise errors when API keys are missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="OPENAI_API_KEY"):
                OpenAIClient()

            with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
                ElevenLabsClient()

            with pytest.raises(ValueError, match="GEMINI_API_KEY"):
                GeminiClient()


class TestClientInterfaceCompliance:
    """Test that all clients properly implement the BaseTTSClient interface."""

    def test_openai_has_required_methods(self) -> None:
        """Test OpenAI client has all required methods."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()
            assert hasattr(client, "generate_speech")
            assert hasattr(client, "transcribe")
            assert callable(client.generate_speech)
            assert callable(client.transcribe)

    def test_elevenlabs_has_required_methods(self) -> None:
        """Test ElevenLabs client has all required methods."""
        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}):
            client = ElevenLabsClient()
            assert hasattr(client, "generate_speech")
            assert hasattr(client, "transcribe")
            assert callable(client.generate_speech)
            assert callable(client.transcribe)

    def test_gemini_has_required_methods(self) -> None:
        """Test Gemini client has all required methods."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}):
            client = GeminiClient()
            assert hasattr(client, "generate_speech")
            assert hasattr(client, "transcribe")
            assert callable(client.generate_speech)
            assert callable(client.transcribe)


class TestBaseTTSClient:
    """Test base TTS client abstract interface."""

    def test_cannot_instantiate_directly(self) -> None:
        """Test that BaseTTSClient cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseTTSClient()  # type: ignore

    def test_abstract_methods_exist(self) -> None:
        """Test that abstract methods are properly defined."""
        # Check that the abstract methods exist on the base class
        assert hasattr(BaseTTSClient, "generate_speech")
        assert hasattr(BaseTTSClient, "transcribe")

        # Check that they are marked as abstract
        assert getattr(BaseTTSClient.generate_speech, "__isabstractmethod__", False)
        assert getattr(BaseTTSClient.transcribe, "__isabstractmethod__", False)


class TestClientConfiguration:
    """Test client configuration and settings."""

    def test_openai_default_configuration(self) -> None:
        """Test OpenAI client default configuration."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()
            # Test default values are set
            assert client.model is not None
            assert client.voice is not None

    def test_elevenlabs_default_configuration(self) -> None:
        """Test ElevenLabs client default configuration."""
        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}):
            client = ElevenLabsClient()
            # Test default values are set
            assert client.voice_id is not None
            assert client.model_id is not None

    def test_gemini_default_configuration(self) -> None:
        """Test Gemini client default configuration."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}):
            client = GeminiClient()
            # Test default values are set
            assert client.model is not None


class TestClientMocking:
    """Test that clients can be properly mocked for testing."""

    def test_openai_client_mockable(self) -> None:
        """Test that OpenAI client can be mocked."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()

            # Mock the methods
            client.generate_speech = Mock(return_value="/fake/audio.mp3")  # type: ignore
            client.transcribe = Mock(
                return_value=TranscriptionResult(  # type: ignore
                    words=[WordTimestamp(word="test", start_time=0.0, end_time=1.0)]
                )
            )

            # Test mocked methods work
            speech_result = client.generate_speech("test", "/fake/dir", "test")
            assert speech_result == "/fake/audio.mp3"

            transcription_result = client.transcribe("/fake/audio.mp3")
            assert isinstance(transcription_result, TranscriptionResult)
            assert len(transcription_result.words) == 1

    def test_elevenlabs_client_mockable(self) -> None:
        """Test that ElevenLabs client can be mocked."""
        with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}):
            client = ElevenLabsClient()

            # Mock the methods
            client.generate_speech = Mock(return_value="/fake/audio.mp3")  # type: ignore
            client.transcribe = Mock(
                return_value=TranscriptionResult(  # type: ignore
                    words=[WordTimestamp(word="test", start_time=0.0, end_time=1.0)]
                )
            )

            # Test mocked methods work
            speech_result = client.generate_speech("test", "/fake/dir", "test")
            assert speech_result == "/fake/audio.mp3"

            transcription_result = client.transcribe("/fake/audio.mp3")
            assert isinstance(transcription_result, TranscriptionResult)

    def test_gemini_client_mockable(self) -> None:
        """Test that Gemini client can be mocked."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}):
            client = GeminiClient()

            # Mock the methods
            client.generate_speech = Mock(return_value="/fake/audio.mp3")  # type: ignore
            client.transcribe = Mock(
                return_value=TranscriptionResult(  # type: ignore
                    words=[WordTimestamp(word="test", start_time=0.0, end_time=1.0)]
                )
            )

            # Test mocked methods work
            speech_result = client.generate_speech("test", "/fake/dir", "test")
            assert speech_result == "/fake/audio.mp3"

            transcription_result = client.transcribe("/fake/audio.mp3")
            assert isinstance(transcription_result, TranscriptionResult)


class TestErrorHandling:
    """Test error handling across all clients."""

    def test_invalid_text_handling(self) -> None:
        """Test that clients handle invalid text appropriately."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()

            # Mock the client to simulate behavior without retry errors
            with (
                patch.object(client, "_normalize_text", return_value=""),
                patch.object(client, "openai_client"),
                pytest.raises(Exception),
            ):  # Catch RetryError or ValueError
                client.generate_speech("", "/fake/dir", "test")

    def test_output_directory_creation(self) -> None:
        """Test that clients create output directories properly."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()

            # Mock the API calls to avoid real requests
            with (
                patch.object(client, "openai_client") as mock_openai,
                patch("os.path.getsize", return_value=1024),
            ):
                mock_response = Mock()
                mock_response.stream_to_file = Mock()
                mock_context = Mock()
                mock_context.__enter__ = Mock(return_value=mock_response)
                mock_context.__exit__ = Mock(return_value=None)
                mock_openai.audio.speech.with_streaming_response.create.return_value = (
                    mock_context
                )

                with tempfile.TemporaryDirectory() as temp_dir:
                    nonexistent_subdir = os.path.join(temp_dir, "new_subdir")
                    result = client.generate_speech("test", nonexistent_subdir, "test")

                    # Directory should be created
                    assert os.path.exists(nonexistent_subdir)
                    assert result.endswith(".mp3")


class TestNoExternalDependencies:
    """Verify tests work without external dependencies."""

    def test_no_real_api_keys_required(self) -> None:
        """Test that tests work without real API keys."""
        # Tests should work with mock keys
        mock_keys = {
            "OPENAI_API_KEY": "mock_key",
            "ELEVENLABS_API_KEY": "mock_key",
            "GEMINI_API_KEY": "mock_key",
        }

        with patch.dict(os.environ, mock_keys):
            # All clients should initialize without real keys
            openai_client = OpenAIClient()
            elevenlabs_client = ElevenLabsClient()
            gemini_client = GeminiClient()

            assert isinstance(openai_client, OpenAIClient)
            assert isinstance(elevenlabs_client, ElevenLabsClient)
            assert isinstance(gemini_client, GeminiClient)

    def test_no_real_audio_files_required(self) -> None:
        """Test that tests work without real audio files."""
        # All audio operations should be mockable
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
            client = OpenAIClient()

            # Mock all audio-related operations
            client.generate_speech = Mock(return_value="/fake/path.mp3")  # type: ignore
            client.transcribe = Mock(
                return_value=TranscriptionResult(  # type: ignore
                    words=[WordTimestamp(word="test", start_time=0.0, end_time=1.0)]
                )
            )

            # Methods should work with mocked data
            speech_path = client.generate_speech("test", "/fake/dir", "test")
            transcription = client.transcribe(speech_path)

            assert speech_path == "/fake/path.mp3"
            assert isinstance(transcription, TranscriptionResult)

    def test_factory_works_without_real_setup(self) -> None:
        """Test that factory pattern works in isolated test environment."""
        # Factory should work with minimal environment
        providers = ["openai", "elevenlabs", "gemini"]

        for provider in providers:
            env_key = f"{provider.upper()}_API_KEY"
            with patch.dict(os.environ, {env_key: "test_key"}):
                client = TTSClientFactory.create_client(provider)
                assert isinstance(client, BaseTTSClient)
                assert hasattr(client, "generate_speech")
                assert hasattr(client, "transcribe")
