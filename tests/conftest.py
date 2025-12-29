"""
Pytest configuration and shared fixtures for Podify tests.

This module provides reusable fixtures for testing all Podify modules including:
- Sample content objects (SourceContent, PodcastConfig, PodcastScript)
- Mocked API clients (Anthropic, OpenAI)
- Temporary directories for audio output
- Test audio files
"""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    AudioSegment,
    Chapter,
    PodcastConfig,
    PodcastEpisode,
    PodcastScript,
    ScriptSegment,
    SourceContent,
    Speaker,
)


# =============================================================================
# Path Fixtures
# =============================================================================


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to the test fixtures directory."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def tmp_audio_dir(tmp_path: Path) -> Path:
    """
    Create a temporary directory for audio files.

    Automatically cleaned up after test completion.

    Returns:
        Path to the temporary audio directory.
    """
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """
    Create a temporary directory for general output files.

    Returns:
        Path to the temporary output directory.
    """
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# =============================================================================
# Sample Content Fixtures
# =============================================================================


@pytest.fixture
def sample_content() -> SourceContent:
    """
    Create a sample SourceContent object for testing.

    Returns:
        SourceContent with realistic test data.
    """
    return SourceContent(
        id="test-content-001",
        title="Understanding Machine Learning Basics",
        source_type="URL",
        original_text="""
        Machine learning is a subset of artificial intelligence that enables
        computers to learn from data without being explicitly programmed.
        There are three main types of machine learning: supervised learning,
        unsupervised learning, and reinforcement learning.

        In supervised learning, the algorithm learns from labeled training data.
        Common applications include image classification and spam detection.

        Unsupervised learning works with unlabeled data to find hidden patterns.
        Clustering and dimensionality reduction are typical examples.

        Reinforcement learning involves an agent learning through trial and error,
        receiving rewards or penalties for its actions.
        """,
        cleaned_text="""
        Machine learning is a subset of artificial intelligence that enables
        computers to learn from data without being explicitly programmed.
        There are three main types of machine learning: supervised learning,
        unsupervised learning, and reinforcement learning.

        In supervised learning, the algorithm learns from labeled training data.
        Common applications include image classification and spam detection.

        Unsupervised learning works with unlabeled data to find hidden patterns.
        Clustering and dimensionality reduction are typical examples.

        Reinforcement learning involves an agent learning through trial and error,
        receiving rewards or penalties for its actions.
        """,
        word_count=100,
        estimated_read_time=1,
        metadata={"author": "Test Author", "url": "https://example.com/ml-basics"},
        key_topics=["machine learning", "AI", "supervised learning", "data science"],
    )


@pytest.fixture
def sample_content_pdf() -> SourceContent:
    """
    Create a sample SourceContent from PDF source for testing.

    Returns:
        SourceContent simulating PDF extraction.
    """
    return SourceContent(
        id="test-pdf-001",
        title="Research Paper on Neural Networks",
        source_type="PDF",
        original_text="Abstract: This paper explores neural network architectures...",
        cleaned_text="This paper explores neural network architectures...",
        word_count=500,
        estimated_read_time=3,
        metadata={"author": "Dr. Jane Smith", "date": "2024-01-15"},
        key_topics=["neural networks", "deep learning", "architecture"],
    )


@pytest.fixture
def sample_config() -> PodcastConfig:
    """
    Create a sample PodcastConfig for testing.

    Returns:
        PodcastConfig with typical settings.
    """
    return PodcastConfig(
        style="Solo_Explainer",
        target_duration_minutes=15,
        tone="Educational",
        audience_level="General",
        include_intro=True,
        include_outro=True,
        music_style="Subtle",
    )


@pytest.fixture
def sample_config_interview() -> PodcastConfig:
    """
    Create a sample PodcastConfig for interview style.

    Returns:
        PodcastConfig for interview format.
    """
    return PodcastConfig(
        style="Interview",
        target_duration_minutes=30,
        tone="Professional",
        audience_level="Informed",
        include_intro=True,
        include_outro=True,
        music_style="None",
    )


@pytest.fixture
def sample_config_conversation() -> PodcastConfig:
    """
    Create a sample PodcastConfig for conversation style.

    Returns:
        PodcastConfig for conversation format.
    """
    return PodcastConfig(
        style="Conversation",
        target_duration_minutes=10,
        tone="Casual",
        audience_level="General",
        include_intro=True,
        include_outro=True,
        music_style="Upbeat",
    )


# =============================================================================
# Speaker Fixtures
# =============================================================================


@pytest.fixture
def sample_speaker_host() -> Speaker:
    """
    Create a sample host Speaker for testing.

    Returns:
        Speaker configured as podcast host.
    """
    return Speaker(
        id="host-001",
        name="Alex",
        role="Host",
        voice_id="onyx",
        voice_provider="OpenAI",
        personality_description="Professional and engaging podcast host",
    )


@pytest.fixture
def sample_speaker_expert() -> Speaker:
    """
    Create a sample expert Speaker for testing.

    Returns:
        Speaker configured as expert guest.
    """
    return Speaker(
        id="expert-001",
        name="Dr. Sarah",
        role="Expert",
        voice_id="nova",
        voice_provider="OpenAI",
        personality_description="Knowledgeable expert with clear explanations",
    )


@pytest.fixture
def sample_speaker_cohost() -> Speaker:
    """
    Create a sample co-host Speaker for testing.

    Returns:
        Speaker configured as podcast co-host.
    """
    return Speaker(
        id="cohost-001",
        name="Emma",
        role="Co_Host",
        voice_id="shimmer",
        voice_provider="OpenAI",
        personality_description="Enthusiastic and curious co-host",
    )


# =============================================================================
# Script Fixtures
# =============================================================================


@pytest.fixture
def sample_script_segment_intro() -> ScriptSegment:
    """Create a sample intro script segment."""
    return ScriptSegment(
        segment_type="Intro",
        speaker_id="host-001",
        text="Welcome to our podcast! Today we're diving into machine learning basics.",
        ssml_text=None,
        duration_estimate=15.0,
        notes="Opening hook",
    )


@pytest.fixture
def sample_script_segment_main() -> ScriptSegment:
    """Create a sample main content script segment."""
    return ScriptSegment(
        segment_type="Main",
        speaker_id="host-001",
        text="Machine learning is fascinating because it allows computers to learn patterns from data.",
        ssml_text=None,
        duration_estimate=45.0,
        notes="Core explanation",
    )


@pytest.fixture
def sample_script_segment_outro() -> ScriptSegment:
    """Create a sample outro script segment."""
    return ScriptSegment(
        segment_type="Outro",
        speaker_id="host-001",
        text="Thanks for listening! Don't forget to subscribe for more content.",
        ssml_text=None,
        duration_estimate=10.0,
        notes="Call to action",
    )


@pytest.fixture
def sample_script(
    sample_config: PodcastConfig,
    sample_script_segment_intro: ScriptSegment,
    sample_script_segment_main: ScriptSegment,
    sample_script_segment_outro: ScriptSegment,
) -> PodcastScript:
    """
    Create a complete sample PodcastScript for testing.

    Returns:
        PodcastScript with intro, main, and outro segments.
    """
    segments = [
        sample_script_segment_intro,
        sample_script_segment_main,
        sample_script_segment_outro,
    ]
    total_duration = sum(seg.duration_estimate for seg in segments)

    return PodcastScript(
        id="test-script-001",
        source_id="test-content-001",
        config=sample_config,
        title="Understanding Machine Learning Basics",
        description="An accessible introduction to machine learning concepts",
        segments=segments,
        total_duration_estimate=total_duration,
        created_date=datetime.now(),
    )


# =============================================================================
# Audio Fixtures
# =============================================================================


@pytest.fixture
def sample_audio_segment(tmp_audio_dir: Path) -> AudioSegment:
    """
    Create a sample AudioSegment with a dummy audio file.

    Creates a minimal MP3-like file for testing.

    Returns:
        AudioSegment pointing to a test audio file.
    """
    audio_path = tmp_audio_dir / "test_segment.mp3"
    # Create a minimal file that could pass as audio
    audio_path.write_bytes(b"\x00" * 1000)

    return AudioSegment(
        segment_id="audio-001",
        speaker_id="host-001",
        audio_filepath=str(audio_path),
        duration_seconds=15.0,
        waveform_data=None,
    )


@pytest.fixture
def sample_chapter() -> Chapter:
    """Create a sample Chapter for testing."""
    return Chapter(
        title="Introduction to Machine Learning",
        start_time=0.0,
        end_time=60.0,
    )


@pytest.fixture
def sample_episode(tmp_audio_dir: Path) -> PodcastEpisode:
    """
    Create a sample PodcastEpisode for testing.

    Returns:
        PodcastEpisode with realistic test data.
    """
    audio_path = tmp_audio_dir / "episode.mp3"
    audio_path.write_bytes(b"\x00" * 5000)

    return PodcastEpisode(
        id="episode-001",
        script_id="test-script-001",
        title="ML Basics Episode 1",
        description="Learn the fundamentals of machine learning",
        show_notes="## Summary\nThis episode covers ML basics.",
        audio_filepath=str(audio_path),
        duration_seconds=900.0,
        chapters=[
            Chapter(title="Introduction", start_time=0.0, end_time=60.0),
            Chapter(title="Main Content", start_time=60.0, end_time=800.0),
            Chapter(title="Conclusion", start_time=800.0, end_time=900.0),
        ],
        publish_date=datetime.now(),
        rss_metadata={"explicit": False},
    )


# =============================================================================
# Mock API Client Fixtures
# =============================================================================


@pytest.fixture
def mock_anthropic_client() -> MagicMock:
    """
    Create a mocked Anthropic client for testing script generation.

    The mock is configured to return realistic script-like JSON responses.

    Returns:
        MagicMock configured as an Anthropic client.
    """
    mock_client = MagicMock()

    # Configure the mock response
    mock_response = MagicMock()
    mock_response.content = [
        MagicMock(
            text=json.dumps({
                "title": "Test Episode",
                "segments": [
                    {
                        "speaker_name": "Alex",
                        "speaker_id": "host-001",
                        "text": "Welcome to the show!",
                        "segment_type": "intro",
                        "notes": "Opening",
                    },
                    {
                        "speaker_name": "Alex",
                        "speaker_id": "host-001",
                        "text": "Today we're discussing machine learning.",
                        "segment_type": "main",
                        "notes": "Main content",
                    },
                    {
                        "speaker_name": "Alex",
                        "speaker_id": "host-001",
                        "text": "Thanks for listening!",
                        "segment_type": "outro",
                        "notes": "Closing",
                    },
                ],
                "estimated_duration_minutes": 15,
                "summary": "An introduction to machine learning concepts.",
            })
        )
    ]

    mock_client.messages.create.return_value = mock_response

    return mock_client


@pytest.fixture
def mock_anthropic_client_analysis() -> MagicMock:
    """
    Create a mocked Anthropic client configured for content analysis.

    Returns:
        MagicMock configured to return analysis-style responses.
    """
    mock_client = MagicMock()

    mock_response = MagicMock()
    mock_response.content = [
        MagicMock(
            text=json.dumps({
                "topics": ["machine learning", "AI", "data science"],
                "content_type": "tutorial",
                "complexity_level": "intermediate",
                "main_arguments": [
                    "ML enables computers to learn from data",
                    "There are three types of ML",
                ],
                "summary": "An overview of machine learning fundamentals.",
            })
        )
    ]

    mock_client.messages.create.return_value = mock_response

    return mock_client


@pytest.fixture
def mock_openai_client() -> MagicMock:
    """
    Create a mocked OpenAI client for testing TTS.

    The mock is configured to return realistic audio-like bytes.

    Returns:
        MagicMock configured as an OpenAI client.
    """
    mock_client = MagicMock()

    # Create a mock response that returns bytes
    mock_response = MagicMock()
    mock_response.content = b"\x00\xff" * 5000  # Dummy audio bytes

    mock_client.audio.speech.create.return_value = mock_response

    return mock_client


@pytest.fixture
def mock_openai_tts_response() -> bytes:
    """
    Create mock audio bytes for TTS responses.

    Returns:
        Bytes that simulate an audio file.
    """
    # This creates a minimal valid MP3-like header
    return b"\xff\xfb\x90\x00" + b"\x00" * 1000


# =============================================================================
# HTTP Mock Fixtures
# =============================================================================


@pytest.fixture
def mock_httpx_response():
    """
    Create a fixture for mocking httpx responses.

    Returns a factory function for creating mock responses.
    """
    def _create_response(
        status_code: int = 200,
        text: str = "<html><body><h1>Test Article</h1><p>Content here.</p></body></html>",
        headers: dict = None,
    ):
        mock_response = MagicMock()
        mock_response.status_code = status_code
        mock_response.text = text
        mock_response.headers = headers or {"content-type": "text/html"}
        mock_response.raise_for_status = MagicMock()
        if status_code >= 400:
            from httpx import HTTPStatusError
            mock_response.raise_for_status.side_effect = HTTPStatusError(
                "Error", request=MagicMock(), response=mock_response
            )
        return mock_response

    return _create_response


# =============================================================================
# Feed Generator Fixtures
# =============================================================================


@pytest.fixture
def sample_podcast_info() -> dict:
    """
    Create sample podcast metadata for RSS feed testing.

    Returns:
        Dictionary with complete podcast information.
    """
    return {
        "title": "Test Tech Podcast",
        "description": "A podcast about technology and innovation.",
        "author": "Test Author",
        "email": "test@example.com",
        "website": "https://podcast.example.com",
        "artwork_url": "https://example.com/artwork.jpg",
        "category": "Technology",
        "subcategory": None,
        "language": "en",
        "explicit": False,
    }


# =============================================================================
# Cleanup Fixtures
# =============================================================================


@pytest.fixture(autouse=True)
def clean_cache():
    """
    Automatically clean up cache before each test.

    This prevents tests from interfering with each other via cached data.
    """
    cache_dir = Path(__file__).parent.parent / "data" / "cache"
    if cache_dir.exists():
        for cache_file in cache_dir.glob("*.json"):
            try:
                cache_file.unlink()
            except OSError:
                pass
    yield
    # Cleanup after test as well
    if cache_dir.exists():
        for cache_file in cache_dir.glob("*.json"):
            try:
                cache_file.unlink()
            except OSError:
                pass
