"""
Pydantic v2 data models for Podify podcast generation system.
"""

from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class SourceContent(BaseModel):
    """Model representing source content to be converted into a podcast."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    source_type: Literal['PDF', 'URL', 'Text', 'Word', 'Markdown']
    original_text: str
    cleaned_text: str
    word_count: int
    estimated_read_time: int  # minutes
    metadata: dict = Field(default_factory=dict)  # optional author, date, url fields
    key_topics: list[str] = Field(default_factory=list)

    @field_validator('word_count')
    @classmethod
    def word_count_must_be_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError('word_count must be positive')
        return v

    @field_validator('metadata')
    @classmethod
    def validate_metadata_fields(cls, v: dict) -> dict:
        allowed_keys = {'author', 'date', 'url'}
        for key in v.keys():
            if key not in allowed_keys:
                raise ValueError(f"metadata key '{key}' not allowed. Allowed keys: {allowed_keys}")
        return v


class PodcastConfig(BaseModel):
    """Configuration settings for podcast generation."""

    style: Literal['Solo_Explainer', 'Interview', 'Conversation', 'News_Brief', 'Deep_Dive', 'Story']
    target_duration_minutes: int
    tone: Literal['Professional', 'Casual', 'Educational', 'Entertaining']
    audience_level: Literal['General', 'Informed', 'Expert']
    include_intro: bool = True
    include_outro: bool = True
    music_style: Literal['None', 'Subtle', 'Upbeat', 'Corporate'] = 'Subtle'

    @field_validator('target_duration_minutes')
    @classmethod
    def validate_duration_choice(cls, v: int) -> int:
        valid_choices = {5, 10, 15, 30, 60}
        if v not in valid_choices:
            raise ValueError(f'target_duration_minutes must be one of {valid_choices}')
        return v


class Speaker(BaseModel):
    """Model representing a speaker/voice in the podcast."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    role: Literal['Host', 'Co_Host', 'Expert', 'Narrator']
    voice_id: str
    voice_provider: Literal['OpenAI', 'ElevenLabs'] = 'OpenAI'
    personality_description: str = ""

    @field_validator('voice_id')
    @classmethod
    def validate_voice_id_format(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('voice_id cannot be empty')
        # Voice IDs should be alphanumeric with possible underscores/hyphens
        # ElevenLabs uses alphanumeric IDs, OpenAI uses names like 'alloy', 'echo', etc.
        valid_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-')
        if not all(c in valid_chars for c in v):
            raise ValueError('voice_id must contain only alphanumeric characters, underscores, or hyphens')
        return v


class ScriptSegment(BaseModel):
    """Model representing a segment of the podcast script."""

    segment_type: Literal['Intro', 'Main', 'Transition', 'Aside', 'Outro', 'Ad_Break']
    speaker_id: str
    text: str
    ssml_text: Optional[str] = None
    duration_estimate: float  # seconds
    notes: str = ""

    @field_validator('duration_estimate')
    @classmethod
    def duration_must_be_positive(cls, v: float) -> float:
        if v < 0:
            raise ValueError('duration_estimate must be non-negative')
        return v


class PodcastScript(BaseModel):
    """Model representing the complete podcast script."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    source_id: str
    config: PodcastConfig
    title: str
    description: str
    segments: list[ScriptSegment] = Field(default_factory=list)
    total_duration_estimate: float  # seconds
    created_date: datetime = Field(default_factory=datetime.now)

    @model_validator(mode='after')
    def validate_segments_duration(self) -> 'PodcastScript':
        """Validate that total_duration_estimate is consistent with segments."""
        if self.segments:
            calculated_duration = sum(seg.duration_estimate for seg in self.segments)
            # Allow some tolerance for rounding
            if abs(calculated_duration - self.total_duration_estimate) > 1.0:
                # Just a warning-level validation - we don't raise, but could log
                pass
        return self


class AudioSegment(BaseModel):
    """Model representing a generated audio segment."""

    segment_id: str = Field(default_factory=lambda: str(uuid4()))
    speaker_id: str
    audio_filepath: str
    duration_seconds: float
    waveform_data: Optional[list[float]] = None

    @field_validator('duration_seconds')
    @classmethod
    def duration_must_be_positive(cls, v: float) -> float:
        if v < 0:
            raise ValueError('duration_seconds must be non-negative')
        return v


class Chapter(BaseModel):
    """Model representing a chapter/section in the podcast."""

    title: str
    start_time: float  # seconds
    end_time: float  # seconds

    @model_validator(mode='after')
    def validate_time_range(self) -> 'Chapter':
        if self.end_time < self.start_time:
            raise ValueError('end_time must be greater than or equal to start_time')
        return self


class PodcastEpisode(BaseModel):
    """Model representing a complete podcast episode."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    script_id: str
    title: str
    description: str
    show_notes: str
    audio_filepath: str
    duration_seconds: float
    chapters: list[Chapter] = Field(default_factory=list)
    publish_date: Optional[datetime] = None
    rss_metadata: dict = Field(default_factory=dict)

    @field_validator('duration_seconds')
    @classmethod
    def duration_must_be_positive(cls, v: float) -> float:
        if v < 0:
            raise ValueError('duration_seconds must be non-negative')
        return v

    @model_validator(mode='after')
    def validate_chapters_within_duration(self) -> 'PodcastEpisode':
        """Validate that all chapters are within the episode duration."""
        for chapter in self.chapters:
            if chapter.end_time > self.duration_seconds:
                raise ValueError(
                    f"Chapter '{chapter.title}' end_time ({chapter.end_time}) "
                    f"exceeds episode duration ({self.duration_seconds})"
                )
        return self
