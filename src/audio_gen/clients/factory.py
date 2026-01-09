"""
Factory for creating TTS (Text-to-Speech) clients.

This module provides a factory pattern implementation for creating different
TTS client instances based on provider specifications.
"""

from typing import Any, ClassVar

from .base import BaseTTSClient
from .deepgram_client import DeepgramClient
from .elevenlabs_client import ElevenLabsClient
from .gemini_client import GeminiClient
from .openai_client import OpenAIClient


class TTSClientFactory:
    """
    Factory for creating TTS client instances.

    This factory allows for easy creation and management of different TTS providers
    while maintaining a consistent interface.
    """

    # Registry of available TTS providers
    _providers: ClassVar[dict[str, type[BaseTTSClient]]] = {}

    @classmethod
    def register_provider(
        cls, provider_name: str, client_class: type[BaseTTSClient]
    ) -> None:
        """
        Register a TTS provider with the factory.

        Args:
            provider_name (str): Name of the provider (e.g., 'elevenlabs')
            client_class (type[BaseTTSClient]): The client class to register
        """
        cls._providers[provider_name.lower()] = client_class

    @classmethod
    def get_available_providers(cls) -> list[str]:
        """
        Get a list of all available TTS providers.

        Returns:
            list[str]: List of registered provider names
        """
        return list(cls._providers.keys())

    @classmethod
    def create_client(cls, provider_name: str, **kwargs: Any) -> BaseTTSClient:
        """
        Create a TTS client instance for the specified provider.

        Args:
            provider_name (str): Name of the provider (e.g., 'elevenlabs')
            **kwargs: Additional arguments to pass to the client constructor

        Returns:
            BaseTTSClient: Instance of the requested TTS client

        Raises:
            ValueError: If the provider is not registered
        """
        provider_name = provider_name.lower()
        if provider_name not in cls._providers:
            available = ", ".join(cls._providers.keys())
            raise ValueError(
                f"Provider '{provider_name}' not found. "
                f"Available providers: {available}"
            )

        client_class = cls._providers[provider_name]
        return client_class(**kwargs)


# Auto-register providers when importing
def _register_default_providers() -> None:
    """Register default TTS providers with the factory."""
    TTSClientFactory.register_provider("elevenlabs", ElevenLabsClient)
    TTSClientFactory.register_provider("openai", OpenAIClient)
    TTSClientFactory.register_provider("gemini", GeminiClient)
    TTSClientFactory.register_provider("deepgram", DeepgramClient)


# Register providers on module import
_register_default_providers()
