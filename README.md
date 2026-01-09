# Audio Generation Component

This component generates audio files from text and provides transcription services using various providers:
- **Speech Generation**: ElevenLabs, OpenAI, Google Gemini
- **Transcription**: OpenAI, ElevenLabs, Google Gemini, Deepgram (Nova-3)

## Installation

Install the required dependencies:

```bash
pip install -e .
```

For MP3 conversion to work correctly, you need to install ffmpeg:
- Install ffmpeg from https://ffmpeg.org/download.html

## Usage

```bash
python -m audio_gen.index --text "Your text here" --output_dir ./outputs --tts_provider openai
```

Options:
- `--text`: The text to convert to speech
- `--output_dir`: Directory to save output files (default: outputs)
- `--tts_provider`: TTS provider to use (elevenlabs, openai, or gemini)
- `--voice_id`: Voice ID for ElevenLabs or voice name for Gemini

## How Audio Files Are Handled

The component now uses a two-step approach:

1. Audio data from the LLM is always saved as a WAV file first
2. For PCM audio data (common from Gemini), proper WAV headers are added
3. The WAV file is then converted to MP3 format using ffmpeg
4. Both the original WAV and converted MP3 files are preserved
5. The MP3 file is returned as the primary output (with WAV as fallback if conversion fails)

## Common Issues

### Audio Files Not Playing

If you encounter issues with audio files not playing correctly:

1. Try both the MP3 and WAV versions of the file (both should be in the output directory)
2. Verify that ffmpeg is properly installed for MP3 conversion
3. Try playing the files with a reliable media player like VLC

## API Keys

Set API keys in your environment or .env file:
- OPENAI_API_KEY - for OpenAI
- ELEVENLABS_API_KEY - for ElevenLabs
- GEMINI_API_KEY - for Google Gemini
- DEEPGRAM_API_KEY - for Deepgram transcription

## Overview

This component provides functionality to:

1. Generate high-quality voiceovers from educational content using either ElevenLabs, OpenAI, or Google Gemini
2. Process JSON lesson files containing educational content with voiceover text
3. Validate voiceover pacing and quality using OpenAI
4. Generate word-level timestamps for synchronization
5. Support for multiple TTS providers with consistent output format

## Development

### Directory Structure

- `src/audio_gen/`: Main package source code
  - `__init__.py`: Package initialization
  - `index.py`: Main entry point and pipeline
  - `llm.py`: Voice generation and analysis components with provider implementations

### Code Quality Tools

The project uses several tools to maintain code quality:

- `mypy` for static type checking
- `black` for code formatting (line length: 88)
- `isort` for import sorting (configured to match black's style)

### Adding a New TTS Provider

To add a new TTS provider:

1. Create a new class in `llm.py` following the pattern of `ElevenLabsVoiceover` or `OpenAIVoiceover`
2. Implement the required methods:
   - `generate_speech(text: str, output_path: str) -> str | None`
   - `_normalize_text(text: str) -> str`

## License

[MIT License](LICENSE) 