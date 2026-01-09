import argparse
import json
import logging
import os
import subprocess
from dataclasses import dataclass

from dotenv import load_dotenv

from audio_gen.clients.factory import TTSClientFactory
from audio_gen.llm import OpenAIReviewer
from audio_gen.utils.break_speech_processor import BreakSpeechProcessor
from audio_gen.utils.logger_config import get_module_logger

load_dotenv()

logger = get_module_logger()

# Constants
CUSTOM_PROVIDER_PARTS = 3  # custom_tts_transcription format
DEFAULT_TRANSCRIPTION_SERVICE = "deepgram"  # Changed from "openai" to "deepgram" for better accuracy


def _parse_provider_config(provider: str) -> tuple[str, str]:
    """
    Parse provider configuration to extract TTS and transcription providers.

    Args:
        provider: Provider string (e.g. 'gemini', 'custom_gemini_openai')

    Returns:
        tuple: (tts_provider, transcription_provider)
    """
    if provider.startswith("custom_"):
        # Parse custom format: custom_tts_transcription
        parts = provider.split("_")
        if len(parts) == CUSTOM_PROVIDER_PARTS:  # custom_gemini_openai
            tts_provider = parts[1]
            transcription_provider = parts[2]
            return tts_provider, transcription_provider
        else:
            raise ValueError(
                f"Invalid custom provider format: {provider}. Use format: custom_tts_transcription"
            )
    else:
        # Standard provider with default transcription
        return provider, DEFAULT_TRANSCRIPTION_SERVICE


@dataclass
class AudioConfig:
    """Configuration for audio generation pipeline."""

    text: str
    output_dir: str
    file_name: str
    tts_provider: str
    voice_id: str | None = None
    disable_qc: bool = False


def check_dependencies() -> dict[str, bool]:
    """
    Check if necessary dependencies for audio conversion are installed.

    Returns:
        dict: Results of dependency checks
    """
    results: dict[str, bool] = {"ffmpeg": False}

    # Check for ffmpeg
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, check=False
        )
        results["ffmpeg"] = result.returncode == 0
    except (FileNotFoundError, Exception):
        pass

    return results


def _generate_tts_audio(config: AudioConfig, logger: logging.Logger) -> str | None:
    """Generate TTS audio using the specified provider via factory.

    Args:
        config: Audio generation configuration
        logger: Logger instance

    Returns:
        str: Path to generated audio file if successful, None otherwise
    """
    try:
        # Parse provider configuration
        tts_provider, transcription_provider = _parse_provider_config(
            config.tts_provider
        )

        # Check if using custom provider format (uses BreakSpeechProcessor)
        if config.tts_provider.startswith("custom_"):
            logger.debug(
                f"Using BreakSpeechProcessor with TTS: {tts_provider}, Transcription: {transcription_provider}"
            )

            # Create both clients
            tts_client = TTSClientFactory.create_client(tts_provider)
            transcription_client = TTSClientFactory.create_client(
                transcription_provider
            )

            # Use BreakSpeechProcessor
            processor = BreakSpeechProcessor(
                tts_provider=tts_client, transcription_provider=transcription_client
            )

            return processor.generate_speech_with_breaks(
                config.text, config.output_dir, config.file_name, save_timestamps=True
            )
        else:
            # Use regular TTS client with transcription
            logger.debug(
                f"Using regular TTS: {tts_provider}, Transcription: {transcription_provider}"
            )
            tts_client = TTSClientFactory.create_client(tts_provider)
            transcription_client = TTSClientFactory.create_client(
                transcription_provider
            )

            # Generate speech
            audio_path = tts_client.generate_speech(
                config.text, config.output_dir, config.file_name
            )

            if audio_path:
                # Generate transcript
                logger.debug(f"Generating transcript with {transcription_provider}")
                try:
                    transcription = transcription_client.transcribe(audio_path)

                    # Save transcript to JSON
                    transcript_path = audio_path.replace(".mp3", "_timestamps.json")
                    transcript_data = {
                        "words": [
                            {
                                "word": word.word,
                                "start_time": word.start_time,
                                "end_time": word.end_time,
                            }
                            for word in transcription.words
                        ]
                    }

                    with open(transcript_path, "w", encoding="utf-8") as f:
                        json.dump(transcript_data, f, indent=2)

                    logger.debug(f"Transcript saved to: {transcript_path}")

                except Exception as e:
                    logger.error(f"Transcript generation failed: {e}")
                    raise

            return audio_path

    except ValueError as e:
        logger.error(f"Error in audio generation: {e}")
        logger.debug("Check API keys and network connectivity.")
        raise  # Re-raise ValueError
    except Exception as e:
        logger.error(f"Error in audio generation: {e}")
        logger.debug("Check API keys and network connectivity.")
        return None


# ruff: noqa: PLR0913
def run_pipeline(
    text: str,
    output_dir: str,
    file_name: str,
    tts_provider: str,
    voice_id: str | None = None,
    disable_qc: bool = False,
) -> None:
    """
    Run the full audio generation pipeline, including TTS and review.

    Args:
        text: The text to convert to speech (may contain <break> tags for custom providers)
        output_dir: Directory to save output files
        file_name: Base filename for output files
        tts_provider: TTS provider to use. Options:
            - Standard: 'elevenlabs', 'openai', 'gemini'
            - Custom: 'custom_tts_transcription' (e.g. 'custom_gemini_openai')
        voice_id: Voice ID to use for selected provider (optional)
        disable_qc: If True, skips the OpenAI QC review step (default: False)
    """
    # Create configuration
    config = AudioConfig(
        text=text,
        output_dir=output_dir,
        file_name=file_name,
        tts_provider=tts_provider,
        voice_id=voice_id,
        disable_qc=disable_qc,
    )

    # Setup a shared logger to prevent duplicate logging
    logger = logging.getLogger("audio_pipeline")
    # Avoid duplicate handlers
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    # Prevent propagation to root logger
    logger.propagate = False

    # Check for required dependencies
    dependencies = check_dependencies()
    if not dependencies["ffmpeg"]:
        logger.warning("IMPORTANT: ffmpeg is not installed. Audio conversion may fail.")
        logger.warning("Install ffmpeg: https://ffmpeg.org/download.html")

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)

    # Parse and log provider configuration
    tts_prov, transcription_prov = _parse_provider_config(config.tts_provider)
    if config.tts_provider.startswith("custom_"):
        logger.debug(
            f"Starting audio generation pipeline with custom providers - TTS: {tts_prov}, Transcription: {transcription_prov}"
        )
    else:
        logger.debug(f"Starting audio generation pipeline with {tts_prov}")

    # Step 1: Generate speech using selected TTS provider
    tts_result = _generate_tts_audio(config, logger)

    # Step 2: Only process timestamps if audio was successfully generated
    if tts_result:
        logger.debug(f"Successfully generated audio: {tts_result}")

        # Verify that the generated file is playable
        try:
            verify_audio_file(tts_result, logger)
        except Exception as e:
            logger.error(f"Generated file verification failed: {e}")

        # Initialize reviewer with same logger to avoid duplicate logging
        if not config.disable_qc:
            try:
                reviewer = OpenAIReviewer(logger=logger)
                reviewer.process_voiceover_timestamps(
                    config.output_dir, config.file_name
                )
            except Exception as e:
                logger.error(f"Error in timestamp processing: {e}")
    else:
        logger.error("Audio generation failed, skipping timestamp processing")


def verify_audio_file(file_path: str, logger: logging.Logger) -> None:
    """
    Verify that an audio file is valid and playable using ffmpeg.

    Args:
        file_path: Path to the audio file
        logger: Logger to use for output
    """
    if not os.path.exists(file_path):
        logger.error(f"Output file does not exist: {file_path}")
        return

    file_size = os.path.getsize(file_path)
    if file_size == 0:
        logger.error(f"Output file is empty: {file_path}")
        return

    logger.debug(f"Output file exists with size: {file_size} bytes")

    # Verify the audio file with ffmpeg
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", file_path, "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            logger.debug(f"Audio file verified as playable by ffmpeg: {file_path}")
        else:
            logger.warning(
                f"ffmpeg reports issues with the audio file: {result.stderr}"
            )
    except (FileNotFoundError, Exception) as e:
        logger.warning(f"Could not verify audio file with ffmpeg: {e}")
        logger.error("ffmpeg is required for audio validation. Please install it.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, type=str)
    parser.add_argument("--output_dir", default="outputs", type=str)
    parser.add_argument(
        "--tts_provider",
        default="elevenlabs",
        type=str,
        help="TTS provider to use. Options: elevenlabs, openai, gemini, or custom_tts_transcription (e.g. custom_gemini_openai for BreakSpeechProcessor)",
    )
    parser.add_argument(
        "--voice_id",
        default=None,
        type=str,
        help="Voice ID for ElevenLabs or voice name for Gemini",
    )
    parser.add_argument(
        "--disable_qc",
        action="store_true",
        help="If set, skips the OpenAI QC review step",
    )
    args = parser.parse_args()

    tts_provider = args.tts_provider
    output_dir = args.output_dir
    text = args.text
    voice_id = args.voice_id
    disable_qc = args.disable_qc
    run_pipeline(text, output_dir, "voiceover", tts_provider, voice_id, disable_qc)
