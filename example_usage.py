#!/usr/bin/env python3
"""
Example usage of the audio-gen library.

This script demonstrates various ways to use the library to generate audio from text.
"""

from audio_gen import AudioConfig, run_pipeline
from audio_gen.clients import TTSClientFactory
from audio_gen.models import TranscriptionResult, WordTimestamp
from audio_gen.processors import BreakSpeechProcessor


def example_1_simple_usage():
    """Example 1: Simple high-level API usage."""
    print("\n=== Example 1: Simple Usage ===")
    print("Generating audio with OpenAI TTS...")
    
    run_pipeline(
        text="Hello world",
        output_dir="./outputs",
        file_name="hello_simple",
        tts_provider="openai"
    )
    print("✓ Audio generated: ./outputs/hello_simple.mp3")


def example_2_different_providers():
    """Example 2: Using different TTS providers."""
    print("\n=== Example 2: Different Providers ===")
    
    providers = ["openai", "elevenlabs", "gemini"]
    
    for provider in providers:
        try:
            print(f"\nTrying {provider}...")
            run_pipeline(
                text="Hello world",
                output_dir="./outputs",
                file_name=f"hello_{provider}",
                tts_provider=provider
            )
            print(f"✓ {provider} succeeded")
        except Exception as e:
            print(f"✗ {provider} failed: {e}")


def example_3_direct_client():
    """Example 3: Using TTS clients directly."""
    print("\n=== Example 3: Direct Client Usage ===")
    
    try:
        client = TTSClientFactory.create_client("openai")
        print("Generating speech...")
        
        audio_path = client.generate_speech(
            text="Hello world",
            output_dir="./outputs",
            file_name="hello_direct"
        )
        
        if audio_path:
            print(f"✓ Audio saved to: {audio_path}")
            
            # Transcribe to get word-level timestamps
            print("Transcribing audio...")
            transcription = client.transcribe(audio_path)
            print(f"✓ Transcription complete: {transcription.get_word_count()} words")
            print(f"  Duration: {transcription.get_total_duration():.2f} seconds")
            
            # Show first few words
            print("\nFirst few words:")
            for word in transcription.words[:3]:
                print(f"  '{word.word}' at {word.start_time:.2f}s - {word.end_time:.2f}s")
        else:
            print("✗ Audio generation failed")
            
    except Exception as e:
        print(f"✗ Error: {e}")


def example_4_break_processor():
    """Example 4: Using BreakSpeechProcessor with SSML breaks."""
    print("\n=== Example 4: Break Speech Processor ===")
    
    try:
        # Create clients
        tts_client = TTSClientFactory.create_client("gemini")
        transcription_client = TTSClientFactory.create_client("deepgram")
        
        # Create processor
        processor = BreakSpeechProcessor(
            tts_provider=tts_client,
            transcription_provider=transcription_client
        )
        
        print("Generating speech with break tag...")
        audio_path = processor.generate_speech_with_breaks(
            text="Hello <break time='1s'/> world",
            output_dir="./outputs",
            file_name="hello_with_break",
            save_timestamps=True,
            use_deterministic_timestamps=True
        )
        
        print(f"✓ Audio generated: {audio_path}")
        
    except Exception as e:
        print(f"✗ Error: {e}")


def example_5_available_providers():
    """Example 5: Check available providers."""
    print("\n=== Example 5: Available Providers ===")
    
    providers = TTSClientFactory.get_available_providers()
    print(f"Available TTS providers: {', '.join(providers)}")


def example_6_custom_transcription():
    """Example 6: Create custom transcription data."""
    print("\n=== Example 6: Custom Transcription ===")
    
    # Create custom word timestamps
    words = [
        WordTimestamp(word="Hello", start_time=0.0, end_time=0.5),
        WordTimestamp(word="world", start_time=0.6, end_time=1.0)
    ]
    
    transcription = TranscriptionResult(words=words)
    
    print(f"Custom transcription:")
    print(f"  Word count: {transcription.get_word_count()}")
    print(f"  Duration: {transcription.get_total_duration():.2f} seconds")
    
    for word in transcription.words:
        print(f"  '{word.word}': {word.start_time:.2f}s - {word.end_time:.2f}s")


def main():
    """Run all examples."""
    print("=" * 50)
    print("Audio Generation Library - Usage Examples")
    print("=" * 50)
    
    # Run examples
    example_5_available_providers()
    example_1_simple_usage()
    example_3_direct_client()
    example_6_custom_transcription()
    
    # These examples require specific API keys, so they're optional
    # Uncomment if you have the required API keys:
    # example_2_different_providers()
    # example_4_break_processor()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()

