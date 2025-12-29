"""
Tests for Pydantic data models in the Podify system.

This module tests all Pydantic models for:
- Field validation
- Custom validators
- UUID generation
- Serialization/deserialization
- Model relationships
"""

import json
from datetime import datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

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


class TestSourceContent:
    """Tests for the SourceContent model."""

    def test_source_content_creation_valid(self):
        """Test creating a valid SourceContent instance."""
        content = SourceContent(
            title="Test Article",
            source_type="URL",
            original_text="Original text content",
            cleaned_text="Cleaned text content",
            word_count=100,
            estimated_read_time=1,
        )

        assert content.title == "Test Article"
        assert content.source_type == "URL"
        assert content.word_count == 100
        # Check UUID was generated
        assert content.id is not None
        UUID(content.id)  # Should not raise

    def test_source_content_id_generation(self):
        """Test that unique IDs are generated for each instance."""
        content1 = SourceContent(
            title="Test 1",
            source_type="Text",
            original_text="Text",
            cleaned_text="Text",
            word_count=1,
            estimated_read_time=1,
        )
        content2 = SourceContent(
            title="Test 2",
            source_type="Text",
            original_text="Text",
            cleaned_text="Text",
            word_count=1,
            estimated_read_time=1,
        )

        assert content1.id != content2.id

    def test_source_content_word_count_must_be_positive(self):
        """Test that word_count must be positive."""
        with pytest.raises(ValidationError) as exc_info:
            SourceContent(
                title="Test",
                source_type="Text",
                original_text="Text",
                cleaned_text="Text",
                word_count=0,
                estimated_read_time=1,
            )

        assert "word_count must be positive" in str(exc_info.value)

    def test_source_content_word_count_negative_fails(self):
        """Test that negative word_count raises validation error."""
        with pytest.raises(ValidationError):
            SourceContent(
                title="Test",
                source_type="Text",
                original_text="Text",
                cleaned_text="Text",
                word_count=-5,
                estimated_read_time=1,
            )

    def test_source_content_valid_source_types(self):
        """Test all valid source types."""
        valid_types = ["PDF", "URL", "Text", "Word", "Markdown"]

        for source_type in valid_types:
            content = SourceContent(
                title="Test",
                source_type=source_type,
                original_text="Text",
                cleaned_text="Text",
                word_count=1,
                estimated_read_time=1,
            )
            assert content.source_type == source_type

    def test_source_content_invalid_source_type(self):
        """Test that invalid source type raises error."""
        with pytest.raises(ValidationError):
            SourceContent(
                title="Test",
                source_type="InvalidType",
                original_text="Text",
                cleaned_text="Text",
                word_count=1,
                estimated_read_time=1,
            )

    def test_source_content_metadata_valid_keys(self):
        """Test metadata with valid keys."""
        content = SourceContent(
            title="Test",
            source_type="URL",
            original_text="Text",
            cleaned_text="Text",
            word_count=1,
            estimated_read_time=1,
            metadata={"author": "John", "date": "2024-01-01", "url": "https://example.com"},
        )

        assert content.metadata["author"] == "John"
        assert content.metadata["date"] == "2024-01-01"
        assert content.metadata["url"] == "https://example.com"

    def test_source_content_metadata_invalid_key_fails(self):
        """Test that invalid metadata keys raise error."""
        with pytest.raises(ValidationError) as exc_info:
            SourceContent(
                title="Test",
                source_type="URL",
                original_text="Text",
                cleaned_text="Text",
                word_count=1,
                estimated_read_time=1,
                metadata={"invalid_key": "value"},
            )

        assert "not allowed" in str(exc_info.value)

    def test_source_content_serialization(self):
        """Test model serialization to dict/JSON."""
        content = SourceContent(
            id="test-123",
            title="Test",
            source_type="Text",
            original_text="Original",
            cleaned_text="Cleaned",
            word_count=10,
            estimated_read_time=1,
            key_topics=["topic1", "topic2"],
        )

        data = content.model_dump()
        assert data["id"] == "test-123"
        assert data["title"] == "Test"
        assert data["key_topics"] == ["topic1", "topic2"]

        # Test JSON serialization
        json_str = content.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["id"] == "test-123"

    def test_source_content_deserialization(self):
        """Test model creation from dict."""
        data = {
            "id": "test-456",
            "title": "Deserialized",
            "source_type": "PDF",
            "original_text": "Original",
            "cleaned_text": "Cleaned",
            "word_count": 50,
            "estimated_read_time": 2,
            "metadata": {},
            "key_topics": [],
        }

        content = SourceContent(**data)
        assert content.id == "test-456"
        assert content.title == "Deserialized"


class TestPodcastConfig:
    """Tests for the PodcastConfig model."""

    def test_podcast_config_valid_creation(self):
        """Test creating a valid PodcastConfig."""
        config = PodcastConfig(
            style="Solo_Explainer",
            target_duration_minutes=15,
            tone="Professional",
            audience_level="General",
        )

        assert config.style == "Solo_Explainer"
        assert config.target_duration_minutes == 15
        assert config.include_intro is True  # Default
        assert config.include_outro is True  # Default
        assert config.music_style == "Subtle"  # Default

    def test_podcast_config_all_valid_durations(self):
        """Test all valid target duration values."""
        valid_durations = [5, 10, 15, 30, 60]

        for duration in valid_durations:
            config = PodcastConfig(
                style="Solo_Explainer",
                target_duration_minutes=duration,
                tone="Casual",
                audience_level="General",
            )
            assert config.target_duration_minutes == duration

    def test_podcast_config_invalid_duration_fails(self):
        """Test that invalid duration raises error."""
        with pytest.raises(ValidationError) as exc_info:
            PodcastConfig(
                style="Solo_Explainer",
                target_duration_minutes=20,  # Not in valid choices
                tone="Casual",
                audience_level="General",
            )

        assert "must be one of" in str(exc_info.value)

    def test_podcast_config_all_styles(self):
        """Test all valid podcast styles."""
        valid_styles = [
            "Solo_Explainer",
            "Interview",
            "Conversation",
            "News_Brief",
            "Deep_Dive",
            "Story",
        ]

        for style in valid_styles:
            config = PodcastConfig(
                style=style,
                target_duration_minutes=15,
                tone="Professional",
                audience_level="General",
            )
            assert config.style == style

    def test_podcast_config_all_tones(self):
        """Test all valid tone options."""
        valid_tones = ["Professional", "Casual", "Educational", "Entertaining"]

        for tone in valid_tones:
            config = PodcastConfig(
                style="Solo_Explainer",
                target_duration_minutes=15,
                tone=tone,
                audience_level="General",
            )
            assert config.tone == tone

    def test_podcast_config_all_audience_levels(self):
        """Test all valid audience levels."""
        valid_levels = ["General", "Informed", "Expert"]

        for level in valid_levels:
            config = PodcastConfig(
                style="Solo_Explainer",
                target_duration_minutes=15,
                tone="Professional",
                audience_level=level,
            )
            assert config.audience_level == level

    def test_podcast_config_all_music_styles(self):
        """Test all valid music styles."""
        valid_music = ["None", "Subtle", "Upbeat", "Corporate"]

        for music in valid_music:
            config = PodcastConfig(
                style="Solo_Explainer",
                target_duration_minutes=15,
                tone="Professional",
                audience_level="General",
                music_style=music,
            )
            assert config.music_style == music


class TestSpeaker:
    """Tests for the Speaker model."""

    def test_speaker_valid_creation(self):
        """Test creating a valid Speaker."""
        speaker = Speaker(
            name="Alex",
            role="Host",
            voice_id="onyx",
            voice_provider="OpenAI",
        )

        assert speaker.name == "Alex"
        assert speaker.role == "Host"
        assert speaker.voice_id == "onyx"
        assert speaker.id is not None

    def test_speaker_id_generation(self):
        """Test UUID generation for speakers."""
        speaker = Speaker(
            name="Test",
            role="Host",
            voice_id="alloy",
        )

        # Validate UUID format
        UUID(speaker.id)

    def test_speaker_valid_roles(self):
        """Test all valid speaker roles."""
        valid_roles = ["Host", "Co_Host", "Expert", "Narrator"]

        for role in valid_roles:
            speaker = Speaker(
                name="Test",
                role=role,
                voice_id="nova",
            )
            assert speaker.role == role

    def test_speaker_invalid_role_fails(self):
        """Test that invalid role raises error."""
        with pytest.raises(ValidationError):
            Speaker(
                name="Test",
                role="InvalidRole",
                voice_id="nova",
            )

    def test_speaker_voice_id_validation(self):
        """Test voice_id validation for valid characters."""
        # Valid voice IDs
        valid_ids = ["alloy", "echo-2", "custom_voice", "Voice123"]
        for voice_id in valid_ids:
            speaker = Speaker(name="Test", role="Host", voice_id=voice_id)
            assert speaker.voice_id == voice_id

    def test_speaker_empty_voice_id_fails(self):
        """Test that empty voice_id raises error."""
        with pytest.raises(ValidationError) as exc_info:
            Speaker(name="Test", role="Host", voice_id="")

        assert "cannot be empty" in str(exc_info.value)

    def test_speaker_whitespace_voice_id_fails(self):
        """Test that whitespace-only voice_id raises error."""
        with pytest.raises(ValidationError):
            Speaker(name="Test", role="Host", voice_id="   ")

    def test_speaker_voice_provider_options(self):
        """Test valid voice providers."""
        for provider in ["OpenAI", "ElevenLabs"]:
            speaker = Speaker(
                name="Test",
                role="Host",
                voice_id="test",
                voice_provider=provider,
            )
            assert speaker.voice_provider == provider


class TestScriptSegment:
    """Tests for the ScriptSegment model."""

    def test_script_segment_valid_creation(self):
        """Test creating a valid ScriptSegment."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host-001",
            text="This is the main content.",
            duration_estimate=30.0,
        )

        assert segment.segment_type == "Main"
        assert segment.speaker_id == "host-001"
        assert segment.duration_estimate == 30.0
        assert segment.ssml_text is None
        assert segment.notes == ""

    def test_script_segment_all_types(self):
        """Test all valid segment types."""
        valid_types = ["Intro", "Main", "Transition", "Aside", "Outro", "Ad_Break"]

        for seg_type in valid_types:
            segment = ScriptSegment(
                segment_type=seg_type,
                speaker_id="speaker",
                text="Content",
                duration_estimate=10.0,
            )
            assert segment.segment_type == seg_type

    def test_script_segment_duration_must_be_non_negative(self):
        """Test that duration must be non-negative."""
        # Zero is allowed
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="speaker",
            text="Content",
            duration_estimate=0.0,
        )
        assert segment.duration_estimate == 0.0

        # Negative should fail
        with pytest.raises(ValidationError) as exc_info:
            ScriptSegment(
                segment_type="Main",
                speaker_id="speaker",
                text="Content",
                duration_estimate=-1.0,
            )

        assert "must be non-negative" in str(exc_info.value)

    def test_script_segment_with_ssml(self):
        """Test segment with SSML text."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="speaker",
            text="Hello world",
            ssml_text='<speak>Hello <break time="500ms"/> world</speak>',
            duration_estimate=5.0,
        )

        assert segment.ssml_text is not None
        assert "<break" in segment.ssml_text


class TestPodcastScript:
    """Tests for the PodcastScript model."""

    def test_podcast_script_valid_creation(self, sample_config):
        """Test creating a valid PodcastScript."""
        segments = [
            ScriptSegment(
                segment_type="Intro",
                speaker_id="host",
                text="Welcome!",
                duration_estimate=10.0,
            ),
            ScriptSegment(
                segment_type="Main",
                speaker_id="host",
                text="Main content here.",
                duration_estimate=50.0,
            ),
        ]

        script = PodcastScript(
            source_id="source-001",
            config=sample_config,
            title="Test Episode",
            description="A test episode",
            segments=segments,
            total_duration_estimate=60.0,
        )

        assert script.title == "Test Episode"
        assert len(script.segments) == 2
        assert script.total_duration_estimate == 60.0
        assert script.id is not None

    def test_podcast_script_id_generation(self, sample_config):
        """Test UUID generation for scripts."""
        script = PodcastScript(
            source_id="source",
            config=sample_config,
            title="Test",
            description="Desc",
            segments=[],
            total_duration_estimate=0.0,
        )

        UUID(script.id)

    def test_podcast_script_created_date_default(self, sample_config):
        """Test that created_date defaults to now."""
        script = PodcastScript(
            source_id="source",
            config=sample_config,
            title="Test",
            description="Desc",
            segments=[],
            total_duration_estimate=0.0,
        )

        assert script.created_date is not None
        assert isinstance(script.created_date, datetime)


class TestAudioSegment:
    """Tests for the AudioSegment model."""

    def test_audio_segment_valid_creation(self):
        """Test creating a valid AudioSegment."""
        segment = AudioSegment(
            speaker_id="host",
            audio_filepath="/path/to/audio.mp3",
            duration_seconds=30.0,
        )

        assert segment.speaker_id == "host"
        assert segment.audio_filepath == "/path/to/audio.mp3"
        assert segment.duration_seconds == 30.0
        assert segment.segment_id is not None

    def test_audio_segment_duration_must_be_non_negative(self):
        """Test duration validation."""
        # Zero is allowed
        segment = AudioSegment(
            speaker_id="host",
            audio_filepath="/path/audio.mp3",
            duration_seconds=0.0,
        )
        assert segment.duration_seconds == 0.0

        # Negative should fail
        with pytest.raises(ValidationError):
            AudioSegment(
                speaker_id="host",
                audio_filepath="/path/audio.mp3",
                duration_seconds=-5.0,
            )

    def test_audio_segment_waveform_data(self):
        """Test optional waveform data."""
        waveform = [0.1, 0.5, 0.3, 0.8]
        segment = AudioSegment(
            speaker_id="host",
            audio_filepath="/path/audio.mp3",
            duration_seconds=10.0,
            waveform_data=waveform,
        )

        assert segment.waveform_data == waveform


class TestChapter:
    """Tests for the Chapter model."""

    def test_chapter_valid_creation(self):
        """Test creating a valid Chapter."""
        chapter = Chapter(
            title="Introduction",
            start_time=0.0,
            end_time=60.0,
        )

        assert chapter.title == "Introduction"
        assert chapter.start_time == 0.0
        assert chapter.end_time == 60.0

    def test_chapter_end_time_after_start_time(self):
        """Test that end_time must be >= start_time."""
        # Equal times are allowed
        chapter = Chapter(title="Point", start_time=30.0, end_time=30.0)
        assert chapter.end_time == chapter.start_time

        # End before start should fail
        with pytest.raises(ValidationError) as exc_info:
            Chapter(title="Invalid", start_time=60.0, end_time=30.0)

        assert "must be greater than or equal to start_time" in str(exc_info.value)


class TestPodcastEpisode:
    """Tests for the PodcastEpisode model."""

    def test_podcast_episode_valid_creation(self):
        """Test creating a valid PodcastEpisode."""
        episode = PodcastEpisode(
            script_id="script-001",
            title="Episode 1",
            description="First episode",
            show_notes="## Notes\nContent here.",
            audio_filepath="/path/to/episode.mp3",
            duration_seconds=900.0,
        )

        assert episode.title == "Episode 1"
        assert episode.duration_seconds == 900.0
        assert episode.id is not None
        assert len(episode.chapters) == 0

    def test_podcast_episode_duration_must_be_non_negative(self):
        """Test duration validation."""
        with pytest.raises(ValidationError):
            PodcastEpisode(
                script_id="script",
                title="Test",
                description="Desc",
                show_notes="Notes",
                audio_filepath="/path/audio.mp3",
                duration_seconds=-100.0,
            )

    def test_podcast_episode_chapters_within_duration(self):
        """Test that chapters must be within episode duration."""
        # Valid chapters within duration
        episode = PodcastEpisode(
            script_id="script",
            title="Test",
            description="Desc",
            show_notes="Notes",
            audio_filepath="/path/audio.mp3",
            duration_seconds=600.0,
            chapters=[
                Chapter(title="Intro", start_time=0.0, end_time=60.0),
                Chapter(title="Main", start_time=60.0, end_time=500.0),
                Chapter(title="Outro", start_time=500.0, end_time=600.0),
            ],
        )
        assert len(episode.chapters) == 3

    def test_podcast_episode_chapter_exceeds_duration_fails(self):
        """Test that chapter extending past duration fails."""
        with pytest.raises(ValidationError) as exc_info:
            PodcastEpisode(
                script_id="script",
                title="Test",
                description="Desc",
                show_notes="Notes",
                audio_filepath="/path/audio.mp3",
                duration_seconds=600.0,
                chapters=[
                    Chapter(title="Too Long", start_time=0.0, end_time=700.0),
                ],
            )

        assert "exceeds episode duration" in str(exc_info.value)

    def test_podcast_episode_with_publish_date(self):
        """Test episode with publish date."""
        now = datetime.now()
        episode = PodcastEpisode(
            script_id="script",
            title="Test",
            description="Desc",
            show_notes="Notes",
            audio_filepath="/path/audio.mp3",
            duration_seconds=300.0,
            publish_date=now,
        )

        assert episode.publish_date == now

    def test_podcast_episode_rss_metadata(self):
        """Test episode with RSS metadata."""
        episode = PodcastEpisode(
            script_id="script",
            title="Test",
            description="Desc",
            show_notes="Notes",
            audio_filepath="/path/audio.mp3",
            duration_seconds=300.0,
            rss_metadata={"explicit": False, "episode_type": "full"},
        )

        assert episode.rss_metadata["explicit"] is False
        assert episode.rss_metadata["episode_type"] == "full"

    def test_podcast_episode_serialization(self):
        """Test full episode serialization."""
        episode = PodcastEpisode(
            id="ep-001",
            script_id="script-001",
            title="Test Episode",
            description="Description",
            show_notes="## Show Notes",
            audio_filepath="/path/audio.mp3",
            duration_seconds=600.0,
            chapters=[Chapter(title="Intro", start_time=0.0, end_time=60.0)],
        )

        data = episode.model_dump()
        assert data["id"] == "ep-001"
        assert len(data["chapters"]) == 1
        assert data["chapters"][0]["title"] == "Intro"

        # Verify JSON serialization works
        json_str = episode.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["title"] == "Test Episode"
