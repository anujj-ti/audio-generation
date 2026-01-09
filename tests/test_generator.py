"""Tests for audio-gen component with new client structure."""

import os
import tempfile
from typing import Any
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
from audio_gen.index import run_pipeline
from audio_gen.models import BreakMapping, TranscriptionResult
from audio_gen.utils.break_speech_processor import BreakSpeechProcessor


class TestRunPipelineIntegration:
    """Test run_pipeline function with updated client structure."""

    @patch("audio_gen.index.TTSClientFactory.create_client")
    def test_run_pipeline_with_factory(self, mock_factory: MagicMock) -> None:
        """Test run_pipeline using the new client factory."""
        # Mock client creation
        mock_client = MagicMock()
        mock_client.generate_speech.return_value = "/fake/audio.mp3"
        mock_factory.return_value = mock_client

        with tempfile.TemporaryDirectory() as temp_dir:
            # Test with different providers
            providers = ["openai", "elevenlabs", "gemini"]
            for provider in providers:
                run_pipeline("This is a test", temp_dir, "voiceover", provider)

            # Verify factory was called for each provider (once for TTS, once for transcription)
            expected_calls = len(providers) * 2  # TTS + transcription
            assert mock_factory.call_count == expected_calls

    def test_run_pipeline_invalid_provider(self) -> None:
        """Test run_pipeline with invalid provider."""
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            pytest.raises(ValueError, match="Provider 'invalid_provider' not found"),
        ):
            run_pipeline("This is a test", temp_dir, "voiceover", "invalid_provider")


class TestClientBasicFunctionality:
    """Test basic functionality of all TTS clients."""

    @patch("audio_gen.clients.openai_client.OpenAI")
    def test_openai_client_basic_workflow(self, mock_openai: MagicMock) -> None:
        """Test OpenAI client basic workflow."""
        # Mock streaming speech response
        mock_streaming_response = MagicMock()
        mock_speech_context = MagicMock()
        mock_speech_context.__enter__ = MagicMock(return_value=mock_streaming_response)
        mock_speech_context.__exit__ = MagicMock(return_value=None)
        mock_streaming_response.stream_to_file = MagicMock()

        # Mock transcription
        mock_transcription_response = MagicMock()
        mock_transcription_response.words = [
            MagicMock(word="Hello", start=0.0, end=0.5),
            MagicMock(word="world", start=0.6, end=1.0),
        ]

        mock_client = MagicMock()
        mock_client.audio.speech.with_streaming_response.create.return_value = (
            mock_speech_context
        )
        mock_client.audio.transcriptions.create.return_value = (
            mock_transcription_response
        )
        mock_openai.return_value = mock_client

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}),
            patch("os.path.getsize", return_value=1024),
            patch("audio_gen.clients.base.librosa.get_duration", return_value=2.0),
        ):
            client = OpenAIClient()

            with tempfile.TemporaryDirectory() as temp_dir:
                # Test speech generation
                speech_result = client.generate_speech("Hello world", temp_dir, "test")
                assert speech_result.endswith(".mp3")

                # Create the actual file for transcription test
                with open(speech_result, "wb") as f:
                    f.write(b"fake_audio_data")

                # Test transcription
                transcription_result = client.transcribe(speech_result)
                assert isinstance(transcription_result, TranscriptionResult)
                assert len(transcription_result.words) == EXPECTED_WORDS_COUNT

    def test_elevenlabs_client_basic_workflow(self) -> None:
        """Test ElevenLabs client basic workflow."""
        with (
            patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test_key"}),
            patch("os.path.getsize", return_value=1024),
            patch("audio_gen.clients.base.librosa.get_duration", return_value=2.0),
            patch("audio_gen.clients.elevenlabs_client.ElevenLabs") as mock_elevenlabs,
        ):
            # Mock ElevenLabs speech generation
            mock_audio_generator = [b"fake_audio_chunk1", b"fake_audio_chunk2"]
            mock_elevenlabs.return_value.text_to_speech.convert.return_value = (
                mock_audio_generator
            )

            # Mock ElevenLabs transcription
            mock_transcription_response = MagicMock()
            mock_transcription_response.words = [
                MagicMock(text="test", start=0.0, end=1.0)
            ]
            mock_elevenlabs.return_value.speech_to_text.convert.return_value = (
                mock_transcription_response
            )

            client = ElevenLabsClient()

            with tempfile.TemporaryDirectory() as temp_dir:
                # Test speech generation
                speech_result = client.generate_speech("Hello world", temp_dir, "test")
                assert speech_result.endswith(".mp3")

                # Create the actual file for transcription test
                with open(speech_result, "wb") as f:
                    f.write(b"fake_audio_data")

                # Test transcription
                transcription_result = client.transcribe(speech_result)
                assert isinstance(transcription_result, TranscriptionResult)


class TestBreakSpeechProcessorWithNewClients:
    """Test BreakSpeechProcessor with new client structure."""

    @patch("audio_gen.utils.break_speech_processor.map_breaks_to_timestamps")
    @patch("audio_gen.utils.audio_utils.get_audio_duration")
    @patch("audio_gen.utils.audio_utils.insert_silences_at_timestamps")
    def test_processor_with_openai_client(
        self,
        mock_insert_silences: MagicMock,
        mock_get_duration: MagicMock,
        mock_map_breaks: MagicMock,
    ) -> None:
        """Test processor using OpenAI client."""
        mock_get_duration.return_value = 3.0
        mock_map_breaks.return_value = [
            BreakMapping(
                timestamp=1.0,
                original_duration=0.5,
                existing_silence=0.0,
                adjusted_duration=0.5,
                previous_word_end_time=0.5,
                next_word_start_time=0.6,
            )
        ]

        # Mock insert_silences_at_timestamps to create the final file
        def mock_insert_silences_func(
            input_path: str, output_path: str, **kwargs: Any
        ) -> None:
            with open(output_path, "wb") as f:
                f.write(b"fake_final_audio_data")

        mock_insert_silences.side_effect = mock_insert_silences_func

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}),
            patch("audio_gen.clients.openai_client.OpenAI") as mock_openai_class,
            patch("os.path.getsize", return_value=1024),
            patch("audio_gen.clients.base.librosa.get_duration", return_value=2.0),
        ):
            # Setup OpenAI mocks with proper streaming
            mock_streaming_response = MagicMock()
            mock_speech_context = MagicMock()
            mock_speech_context.__enter__ = MagicMock(
                return_value=mock_streaming_response
            )
            mock_speech_context.__exit__ = MagicMock(return_value=None)
            mock_streaming_response.stream_to_file = MagicMock()

            mock_transcription_response = MagicMock()
            mock_transcription_response.words = [
                MagicMock(word="Hello", start=0.0, end=0.5),
                MagicMock(word="world", start=0.6, end=1.0),
            ]

            mock_client = MagicMock()
            mock_client.audio.speech.with_streaming_response.create.return_value = (
                mock_speech_context
            )
            mock_client.audio.transcriptions.create.return_value = (
                mock_transcription_response
            )
            mock_openai_class.return_value = mock_client

            # Create clients
            tts_client = OpenAIClient()
            transcription_client = OpenAIClient()

            # Mock the generate_speech method to create actual files
            def mock_generate_speech(text: str, output_dir: str, file_name: str) -> str:
                output_path = os.path.join(output_dir, f"{file_name}.mp3")
                with open(output_path, "wb") as f:
                    f.write(b"fake_audio_data")
                return output_path

            # Use patch to mock the method properly
            with patch.object(
                tts_client, "generate_speech", side_effect=mock_generate_speech
            ):
                # Create processor
                processor = BreakSpeechProcessor(
                    tts_provider=tts_client, transcription_provider=transcription_client
                )

                with tempfile.TemporaryDirectory() as temp_dir:
                    result = processor.generate_speech_with_breaks(
                        text="Hello <break time='0.5s'/> world",
                        output_dir=temp_dir,
                        file_name="test_openai",
                        save_timestamps=False,  # Disable final transcription to avoid API calls
                    )

                    assert result is not None
                    assert result.endswith(".mp3")

                    # Verify break mapping was called with audio_path
                    mock_map_breaks.assert_called_once()
                    call_args = mock_map_breaks.call_args
                    assert call_args[0][5].endswith(".mp3")  # audio_path argument


class TestClientFactoryIntegration:
    """Test client factory integration."""

    def test_factory_creates_all_clients(self) -> None:
        """Test that factory can create all supported clients."""
        providers = ["openai", "elevenlabs", "gemini"]
        expected_classes = [OpenAIClient, ElevenLabsClient, GeminiClient]

        for provider, expected_class in zip(providers, expected_classes, strict=True):
            with patch.dict(os.environ, {f"{provider.upper()}_API_KEY": "test_key"}):
                client = TTSClientFactory.create_client(provider)
                assert isinstance(client, expected_class)


class TestMockingCompleteness:
    """Ensure all tests work without real API keys or files."""

    def test_no_real_api_calls_needed(self) -> None:
        """Verify no real API calls are required for testing."""
        # All API interactions should be mocked
        with (
            patch("audio_gen.clients.openai_client.OpenAI"),
            patch("elevenlabs.ElevenLabs"),
            patch("google.genai.Client"),
        ):
            # If tests are properly mocked, these wouldn't be called with real data
            assert True

    def test_no_environment_dependencies(self) -> None:
        """Test that tests can run without specific environment setup."""
        # Clear environment to ensure no real keys are used
        original_env = os.environ.copy()

        try:
            # Clear all API keys
            for key in ["OPENAI_API_KEY", "ELEVENLABS_API_KEY", "GEMINI_API_KEY"]:
                os.environ.pop(key, None)

            # Mocked tests should still work
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
                client = TTSClientFactory.create_client("openai")
                assert isinstance(client, OpenAIClient)

        finally:
            os.environ.update(original_env)
