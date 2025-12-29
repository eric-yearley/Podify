"""Voice configuration module for Podify.

This module manages voice providers and speaker configurations for podcast generation.
It supports OpenAI TTS and ElevenLabs voice providers, with pre-configured speaker
personas for common podcast formats.
"""

import os
from abc import ABC, abstractmethod
from typing import Optional

from src.models import Speaker

# =============================================================================
# Voice Provider Base Class
# =============================================================================


class VoiceProvider(ABC):
    """Abstract base class for voice providers."""

    @abstractmethod
    def list_voices(self) -> list[dict]:
        """List all available voices from this provider.

        Returns:
            List of dictionaries containing voice information.
        """
        pass

    @abstractmethod
    def get_voice_info(self, voice_id: str) -> dict:
        """Get detailed information about a specific voice.

        Args:
            voice_id: The unique identifier for the voice.

        Returns:
            Dictionary containing voice details.
        """
        pass

    @abstractmethod
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize speech from text using the specified voice.

        Args:
            text: The text to convert to speech.
            voice_id: The voice identifier to use.
            **kwargs: Additional provider-specific options.

        Returns:
            Audio data as bytes.
        """
        pass


# =============================================================================
# OpenAI Voice Provider
# =============================================================================


class OpenAIVoiceProvider(VoiceProvider):
    """OpenAI TTS voice provider.

    Supports the following voices:
    - alloy: Balanced, neutral
    - echo: Authoritative, clear
    - fable: Warm, storytelling
    - onyx: Deep, professional male
    - nova: Warm, conversational female
    - shimmer: Energetic, upbeat
    """

    VOICE_CHARACTERISTICS: dict[str, dict] = {
        "alloy": {
            "id": "alloy",
            "name": "Alloy",
            "description": "Balanced, neutral",
            "gender": "neutral",
            "style": "balanced",
            "best_for": ["explainers", "neutral content", "general purpose"],
        },
        "echo": {
            "id": "echo",
            "name": "Echo",
            "description": "Authoritative, clear",
            "gender": "male",
            "style": "authoritative",
            "best_for": ["news", "expert commentary", "formal content"],
        },
        "fable": {
            "id": "fable",
            "name": "Fable",
            "description": "Warm, storytelling",
            "gender": "male",
            "style": "narrative",
            "best_for": ["stories", "narration", "long-form content"],
        },
        "onyx": {
            "id": "onyx",
            "name": "Onyx",
            "description": "Deep, professional male",
            "gender": "male",
            "style": "professional",
            "best_for": ["business", "podcasts", "professional content"],
        },
        "nova": {
            "id": "nova",
            "name": "Nova",
            "description": "Warm, conversational female",
            "gender": "female",
            "style": "conversational",
            "best_for": ["conversations", "interviews", "friendly content"],
        },
        "shimmer": {
            "id": "shimmer",
            "name": "Shimmer",
            "description": "Energetic, upbeat",
            "gender": "female",
            "style": "energetic",
            "best_for": ["upbeat content", "entertainment", "youth-focused"],
        },
    }

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the OpenAI voice provider.

        Args:
            api_key: OpenAI API key. If not provided, uses OPENAI_API_KEY env var.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = None

    @property
    def client(self):
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            import openai

            self._client = openai.OpenAI(api_key=self.api_key)
        return self._client

    def list_voices(self) -> list[dict]:
        """List all available OpenAI TTS voices.

        Returns:
            List of voice information dictionaries.
        """
        return list(self.VOICE_CHARACTERISTICS.values())

    def get_voice_info(self, voice_id: str) -> dict:
        """Get information about a specific OpenAI voice.

        Args:
            voice_id: The voice identifier (alloy, echo, fable, onyx, nova, shimmer).

        Returns:
            Dictionary containing voice details.

        Raises:
            ValueError: If voice_id is not a valid OpenAI voice.
        """
        voice_id_lower = voice_id.lower()
        if voice_id_lower not in self.VOICE_CHARACTERISTICS:
            valid_voices = ", ".join(self.VOICE_CHARACTERISTICS.keys())
            raise ValueError(
                f"Unknown voice '{voice_id}'. Valid voices are: {valid_voices}"
            )
        return self.VOICE_CHARACTERISTICS[voice_id_lower]

    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize speech using OpenAI TTS.

        Args:
            text: The text to convert to speech.
            voice_id: The voice identifier to use.
            **kwargs: Additional options:
                - model: TTS model to use (default: "tts-1")
                - response_format: Audio format (default: "mp3")
                - speed: Speech speed 0.25-4.0 (default: 1.0)

        Returns:
            Audio data as bytes.

        Raises:
            ValueError: If voice_id is not valid.
        """
        voice_id_lower = voice_id.lower()
        if voice_id_lower not in self.VOICE_CHARACTERISTICS:
            valid_voices = ", ".join(self.VOICE_CHARACTERISTICS.keys())
            raise ValueError(
                f"Unknown voice '{voice_id}'. Valid voices are: {valid_voices}"
            )

        model = kwargs.get("model", "tts-1")
        response_format = kwargs.get("response_format", "mp3")
        speed = kwargs.get("speed", 1.0)

        response = self.client.audio.speech.create(
            model=model,
            voice=voice_id_lower,
            input=text,
            response_format=response_format,
            speed=speed,
        )

        return response.content


# =============================================================================
# ElevenLabs Voice Provider
# =============================================================================


class ElevenLabsProvider(VoiceProvider):
    """ElevenLabs voice provider.

    Optional provider that offers higher quality, more natural voices.
    Requires an ElevenLabs API key to use.
    """

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the ElevenLabs voice provider.

        Args:
            api_key: ElevenLabs API key. If not provided, uses ELEVENLABS_API_KEY env var.
        """
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY")
        self._client = None
        self._available = None

    @property
    def is_available(self) -> bool:
        """Check if ElevenLabs is available (API key is set)."""
        if self._available is None:
            self._available = self.api_key is not None and len(self.api_key) > 0
        return self._available

    @property
    def client(self):
        """Lazy initialization of ElevenLabs client."""
        if not self.is_available:
            raise RuntimeError(
                "ElevenLabs API key not configured. "
                "Set ELEVENLABS_API_KEY environment variable."
            )
        if self._client is None:
            from elevenlabs.client import ElevenLabs

            self._client = ElevenLabs(api_key=self.api_key)
        return self._client

    def list_voices(self) -> list[dict]:
        """List all available ElevenLabs voices from the API.

        Returns:
            List of voice information dictionaries.

        Raises:
            RuntimeError: If ElevenLabs API key is not configured.
        """
        if not self.is_available:
            return []

        response = self.client.voices.get_all()
        voices = []

        for voice in response.voices:
            voice_info = {
                "id": voice.voice_id,
                "name": voice.name,
                "description": voice.description or "",
                "category": getattr(voice, "category", "custom"),
                "labels": voice.labels if voice.labels else {},
                "preview_url": getattr(voice, "preview_url", None),
            }
            voices.append(voice_info)

        return voices

    def get_voice_info(self, voice_id: str) -> dict:
        """Get information about a specific ElevenLabs voice.

        Args:
            voice_id: The voice identifier.

        Returns:
            Dictionary containing voice details.

        Raises:
            RuntimeError: If ElevenLabs API key is not configured.
            ValueError: If voice_id is not found.
        """
        if not self.is_available:
            raise RuntimeError(
                "ElevenLabs API key not configured. "
                "Set ELEVENLABS_API_KEY environment variable."
            )

        voice = self.client.voices.get(voice_id=voice_id)

        return {
            "id": voice.voice_id,
            "name": voice.name,
            "description": voice.description or "",
            "category": getattr(voice, "category", "custom"),
            "labels": voice.labels if voice.labels else {},
            "preview_url": getattr(voice, "preview_url", None),
        }

    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize speech using ElevenLabs TTS.

        Args:
            text: The text to convert to speech.
            voice_id: The voice identifier to use.
            **kwargs: Additional options:
                - model_id: Model to use (default: "eleven_monolingual_v1")
                - stability: Voice stability 0.0-1.0 (default: 0.5)
                - similarity_boost: Similarity boost 0.0-1.0 (default: 0.75)
                - style: Style exaggeration 0.0-1.0 (default: 0.0)
                - output_format: Audio format (default: "mp3_44100_128")

        Returns:
            Audio data as bytes.

        Raises:
            RuntimeError: If ElevenLabs API key is not configured.
        """
        if not self.is_available:
            raise RuntimeError(
                "ElevenLabs API key not configured. "
                "Set ELEVENLABS_API_KEY environment variable."
            )

        model_id = kwargs.get("model_id", "eleven_monolingual_v1")
        stability = kwargs.get("stability", 0.5)
        similarity_boost = kwargs.get("similarity_boost", 0.75)
        style = kwargs.get("style", 0.0)
        output_format = kwargs.get("output_format", "mp3_44100_128")

        audio_generator = self.client.generate(
            text=text,
            voice=voice_id,
            model=model_id,
            output_format=output_format,
            voice_settings={
                "stability": stability,
                "similarity_boost": similarity_boost,
                "style": style,
            },
        )

        # Collect all audio chunks into bytes
        audio_bytes = b"".join(audio_generator)
        return audio_bytes


# =============================================================================
# Pre-configured Speaker Personas
# =============================================================================


ALEX = Speaker(
    id="alex",
    name="Alex",
    role="Host",
    voice_id="onyx",
    voice_provider="OpenAI",
    personality_description="Professional male host, clear and authoritative",
)

SARAH = Speaker(
    id="sarah",
    name="Sarah",
    role="Host",
    voice_id="nova",
    voice_provider="OpenAI",
    personality_description="Warm female conversationalist",
)

MARCUS = Speaker(
    id="marcus",
    name="Marcus",
    role="Expert",
    voice_id="echo",
    voice_provider="OpenAI",
    personality_description="Male expert, knowledgeable and measured",
)

EMMA = Speaker(
    id="emma",
    name="Emma",
    role="Co_Host",
    voice_id="shimmer",
    voice_provider="OpenAI",
    personality_description="Energetic female co-host",
)

JAMES = Speaker(
    id="james",
    name="James",
    role="Narrator",
    voice_id="fable",
    voice_provider="OpenAI",
    personality_description="Calm male narrator, storytelling voice",
)

LILY = Speaker(
    id="lily",
    name="Lily",
    role="Host",
    voice_id="alloy",
    voice_provider="OpenAI",
    personality_description="Friendly female explainer",
)


# =============================================================================
# Utility Functions
# =============================================================================


def get_default_speakers() -> dict[str, Speaker]:
    """Get all pre-configured speaker personas.

    Returns:
        Dictionary mapping speaker IDs to Speaker objects.
    """
    return {
        "alex": ALEX,
        "sarah": SARAH,
        "marcus": MARCUS,
        "emma": EMMA,
        "james": JAMES,
        "lily": LILY,
    }


def recommend_voices(style: str, num_speakers: int = 2) -> list[Speaker]:
    """Recommend voice pairings based on podcast style.

    Args:
        style: The podcast style (Conversation, Interview, Solo_Explainer, etc.)
        num_speakers: Number of speakers needed.

    Returns:
        List of recommended Speaker objects.
    """
    style_lower = style.lower().replace(" ", "_")

    if style_lower == "conversation":
        # Pairs voices that sound different for natural conversation
        if num_speakers == 1:
            return [ALEX]
        elif num_speakers == 2:
            return [ALEX, SARAH]  # Male + Female for contrast
        else:
            return [ALEX, SARAH, EMMA][:num_speakers]

    elif style_lower == "interview":
        # Host + Expert pairing
        if num_speakers == 1:
            return [SARAH]  # Warm interviewer
        elif num_speakers == 2:
            return [SARAH, MARCUS]  # Interviewer + Expert
        else:
            return [SARAH, MARCUS, ALEX][:num_speakers]

    elif style_lower == "solo_explainer":
        # Single best voice for explanatory content
        return [LILY]  # Friendly explainer voice

    elif style_lower == "news_brief":
        # Authoritative news voice
        if num_speakers == 1:
            return [MARCUS]
        else:
            return [MARCUS, SARAH][:num_speakers]

    elif style_lower == "deep_dive":
        # For extended exploration content
        if num_speakers == 1:
            return [ALEX]
        elif num_speakers == 2:
            return [ALEX, MARCUS]
        else:
            return [ALEX, MARCUS, SARAH][:num_speakers]

    elif style_lower == "story":
        # Narrative storytelling voice
        if num_speakers == 1:
            return [JAMES]  # Narrator voice
        else:
            return [JAMES, LILY][:num_speakers]

    else:
        # Default: balanced pairing
        if num_speakers == 1:
            return [ALEX]
        elif num_speakers == 2:
            return [ALEX, SARAH]
        else:
            return [ALEX, SARAH, MARCUS][:num_speakers]


def create_speaker(
    name: str,
    voice_id: str,
    role: str,
    personality: str,
    provider: str = "OpenAI",
) -> Speaker:
    """Create a custom speaker configuration.

    Args:
        name: The speaker's display name.
        voice_id: The voice identifier for the TTS provider.
        role: The speaker's role (Host, Co_Host, Expert, Narrator, etc.)
        personality: Description of the speaker's personality.
        provider: The voice provider to use (default: "OpenAI").

    Returns:
        A new Speaker object with the specified configuration.
    """
    speaker_id = name.lower().replace(" ", "_")
    return Speaker(
        id=speaker_id,
        name=name,
        role=role,
        voice_id=voice_id,
        voice_provider=provider,
        personality_description=personality,
    )


def generate_preview(
    speaker: Speaker,
    sample_text: Optional[str] = None,
    provider: Optional[VoiceProvider] = None,
) -> bytes:
    """Generate a voice preview for a speaker.

    Args:
        speaker: The Speaker to generate a preview for.
        sample_text: Custom sample text. If None, uses a default introduction.
        provider: The VoiceProvider to use. If None, creates one based on speaker config.

    Returns:
        Audio data as bytes.
    """
    if sample_text is None:
        sample_text = (
            f"Hello, I'm {speaker.name}, and I'll be your {speaker.role} "
            f"for today's episode."
        )

    if provider is None:
        provider = get_provider(speaker.voice_provider)

    return provider.synthesize(sample_text, speaker.voice_id)


def get_provider(provider_name: str) -> VoiceProvider:
    """Factory function to get the appropriate voice provider.

    Args:
        provider_name: The name of the provider ("OpenAI" or "ElevenLabs").

    Returns:
        An instance of the appropriate VoiceProvider.

    Raises:
        ValueError: If provider_name is not recognized.
    """
    provider_lower = provider_name.lower()

    if provider_lower == "openai":
        return OpenAIVoiceProvider()
    elif provider_lower == "elevenlabs":
        provider = ElevenLabsProvider()
        if not provider.is_available:
            raise ValueError(
                "ElevenLabs provider requested but API key not configured. "
                "Set ELEVENLABS_API_KEY environment variable."
            )
        return provider
    else:
        raise ValueError(
            f"Unknown provider '{provider_name}'. "
            f"Valid providers are: OpenAI, ElevenLabs"
        )
