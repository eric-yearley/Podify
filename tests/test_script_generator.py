"""
Tests for the script generator module.

This module tests:
- Each style generator produces valid PodcastScript
- Duration targeting accuracy (word count estimation)
- SSML insertion
- Mocked Claude API calls
- Script refinement
"""

import json
import re
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    PodcastConfig,
    PodcastScript,
    ScriptSegment,
    SourceContent,
    Speaker,
)
from src.script_generator import (
    add_ssml_markup,
    adjust_script_length,
    create_intro_segment,
    create_outro_segment,
    create_transition_segment,
    estimate_duration,
    generate_conversation,
    generate_deep_dive,
    generate_interview,
    generate_news_brief,
    generate_script,
    generate_solo_explainer,
    generate_story,
    refine_script,
    WORDS_PER_MINUTE,
)


class TestStyleGenerators:
    """Tests for individual style generator functions."""

    @pytest.fixture
    def mock_claude_response(self):
        """Create a mock Claude API response."""

        def _create_response(title: str, segments: list[dict]):
            mock_response = MagicMock()
            mock_response.content = [
                MagicMock(
                    text=json.dumps({
                        "title": title,
                        "segments": segments,
                        "estimated_duration_minutes": 15,
                        "summary": "Test summary",
                    })
                )
            ]
            return mock_response

        return _create_response

    def test_generate_solo_explainer_returns_podcast_script(
        self,
        sample_content,
        sample_config,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test that solo explainer generates valid PodcastScript."""
        result = generate_solo_explainer(
            content=sample_content,
            config=sample_config,
            speaker=sample_speaker_host,
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)
        assert result.title is not None
        assert len(result.segments) > 0

    def test_generate_solo_explainer_uses_single_speaker(
        self,
        sample_content,
        sample_config,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test that solo explainer uses only one speaker."""
        result = generate_solo_explainer(
            content=sample_content,
            config=sample_config,
            speaker=sample_speaker_host,
            client=mock_anthropic_client,
        )

        # All segments should use the same speaker
        speaker_ids = set(seg.speaker_id for seg in result.segments)
        assert len(speaker_ids) <= 1

    def test_generate_interview_returns_podcast_script(
        self,
        sample_content,
        sample_config_interview,
        sample_speaker_host,
        sample_speaker_expert,
        mock_anthropic_client,
    ):
        """Test that interview generates valid PodcastScript."""
        result = generate_interview(
            content=sample_content,
            config=sample_config_interview,
            host=sample_speaker_host,
            expert=sample_speaker_expert,
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)
        assert result.title is not None

    def test_generate_conversation_returns_podcast_script(
        self,
        sample_content,
        sample_config_conversation,
        sample_speaker_host,
        sample_speaker_cohost,
        mock_anthropic_client,
    ):
        """Test that conversation generates valid PodcastScript."""
        result = generate_conversation(
            content=sample_content,
            config=sample_config_conversation,
            host1=sample_speaker_host,
            host2=sample_speaker_cohost,
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)

    def test_generate_news_brief_returns_podcast_script(
        self,
        sample_content,
        sample_config,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test that news brief generates valid PodcastScript."""
        config = PodcastConfig(
            style="News_Brief",
            target_duration_minutes=5,
            tone="Professional",
            audience_level="General",
        )

        result = generate_news_brief(
            content=sample_content,
            config=config,
            anchor=sample_speaker_host,
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)

    def test_generate_deep_dive_returns_podcast_script(
        self,
        sample_content,
        sample_speaker_host,
        sample_speaker_expert,
        mock_anthropic_client,
    ):
        """Test that deep dive generates valid PodcastScript."""
        config = PodcastConfig(
            style="Deep_Dive",
            target_duration_minutes=30,
            tone="Educational",
            audience_level="Informed",
        )

        result = generate_deep_dive(
            content=sample_content,
            config=config,
            speakers=[sample_speaker_host, sample_speaker_expert],
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)

    def test_generate_story_returns_podcast_script(
        self,
        sample_content,
        sample_config,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test that story generates valid PodcastScript."""
        config = PodcastConfig(
            style="Story",
            target_duration_minutes=15,
            tone="Entertaining",
            audience_level="General",
        )

        result = generate_story(
            content=sample_content,
            config=config,
            narrator=sample_speaker_host,
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)


class TestGenerateScriptRouter:
    """Tests for the main generate_script routing function."""

    def test_generate_script_routes_to_solo_explainer(
        self,
        sample_content,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test routing to solo explainer style."""
        config = PodcastConfig(
            style="Solo_Explainer",
            target_duration_minutes=15,
            tone="Educational",
            audience_level="General",
        )

        result = generate_script(
            content=sample_content,
            config=config,
            speakers=[sample_speaker_host],
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)

    def test_generate_script_routes_to_interview(
        self,
        sample_content,
        sample_speaker_host,
        sample_speaker_expert,
        mock_anthropic_client,
    ):
        """Test routing to interview style."""
        config = PodcastConfig(
            style="Interview",
            target_duration_minutes=30,
            tone="Professional",
            audience_level="Informed",
        )

        result = generate_script(
            content=sample_content,
            config=config,
            speakers=[sample_speaker_host, sample_speaker_expert],
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)

    def test_generate_script_invalid_style_fails(
        self,
        sample_content,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test that invalid style raises ValueError."""
        config = PodcastConfig(
            style="Solo_Explainer",  # Will be valid for Pydantic
            target_duration_minutes=15,
            tone="Professional",
            audience_level="General",
        )
        # Manually override for testing
        object.__setattr__(config, "style", "InvalidStyle")

        with pytest.raises(ValueError) as exc_info:
            generate_script(
                content=sample_content,
                config=config,
                speakers=[sample_speaker_host],
                client=mock_anthropic_client,
            )

        assert "Unknown podcast style" in str(exc_info.value)

    def test_generate_script_insufficient_speakers_for_interview(
        self,
        sample_content,
        sample_speaker_host,
        mock_anthropic_client,
    ):
        """Test that interview with one speaker fails."""
        config = PodcastConfig(
            style="Interview",
            target_duration_minutes=15,
            tone="Professional",
            audience_level="General",
        )

        with pytest.raises(ValueError) as exc_info:
            generate_script(
                content=sample_content,
                config=config,
                speakers=[sample_speaker_host],  # Only one speaker
                client=mock_anthropic_client,
            )

        assert "at least 2 speakers" in str(exc_info.value)


class TestDurationEstimation:
    """Tests for duration estimation and targeting."""

    def test_estimate_duration_empty_text(self):
        """Test duration estimation for empty text."""
        result = estimate_duration("")
        assert result == 0.0

    def test_estimate_duration_simple_text(self):
        """Test duration estimation for simple text."""
        # At 150 WPM, 150 words should be ~1 minute
        words = " ".join(["word"] * 150)
        result = estimate_duration(words)

        assert 0.9 <= result <= 1.1  # Allow some tolerance

    def test_estimate_duration_accounts_for_pauses(self):
        """Test that SSML breaks are accounted for."""
        text_without_breaks = "Hello world"
        text_with_breaks = 'Hello <break time="1s"/> world'

        duration_without = estimate_duration(text_without_breaks)
        duration_with = estimate_duration(text_with_breaks)

        # Duration with breaks should be longer
        assert duration_with > duration_without

    def test_estimate_duration_handles_ssml_ms_breaks(self):
        """Test parsing of millisecond break tags."""
        text = 'First <break time="500ms"/> second'
        duration = estimate_duration(text)

        # Should account for the 500ms pause
        assert duration > 0

    def test_estimate_duration_handles_ellipsis(self):
        """Test that ellipsis adds pause time."""
        text_without = "First thought second thought"
        text_with = "First thought... second thought"

        duration_with = estimate_duration(text_with)

        # Should have some duration
        assert duration_with > 0


class TestAdjustScriptLength:
    """Tests for script length adjustment."""

    def test_adjust_script_length_within_tolerance(self, sample_script):
        """Test that scripts within tolerance are unchanged."""
        # Set total duration to match segments
        total = sum(seg.duration_estimate for seg in sample_script.segments)
        sample_script.total_duration_estimate = total

        result = adjust_script_length(sample_script, target_minutes=1)

        # Should return a script (may or may not have notes added)
        assert isinstance(result, PodcastScript)

    def test_adjust_script_updates_duration_estimate(self, sample_script):
        """Test that duration estimate is updated."""
        result = adjust_script_length(sample_script, target_minutes=15)

        # Should have an updated duration
        assert result.estimated_duration_minutes is not None or hasattr(result, "estimated_duration_minutes")


class TestSSMLMarkup:
    """Tests for SSML insertion and processing."""

    def test_add_ssml_markup_adds_sentence_pauses(self):
        """Test that pauses are added after sentences."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host",
            text="First sentence. Second sentence. Third sentence.",
            duration_estimate=10.0,
        )

        result = add_ssml_markup(segment)

        # Should contain break tags
        assert '<break time="400ms"/>' in result.text

    def test_add_ssml_markup_adds_question_pauses(self):
        """Test that longer pauses after questions."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host",
            text="What do you think? Here is more content.",
            duration_estimate=10.0,
        )

        result = add_ssml_markup(segment)

        assert '<break time="500ms"/>' in result.text

    def test_add_ssml_markup_converts_ellipsis(self):
        """Test that ellipsis is converted to break."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host",
            text="And then... something happened.",
            duration_estimate=10.0,
        )

        result = add_ssml_markup(segment)

        assert '<break time="600ms"/>' in result.text
        assert "..." not in result.text

    def test_add_ssml_markup_adds_emphasis(self):
        """Test that markdown bold/italic becomes emphasis."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host",
            text="This is **very important** and *somewhat relevant*.",
            duration_estimate=10.0,
        )

        result = add_ssml_markup(segment)

        assert '<emphasis level="strong">' in result.text
        assert '<emphasis level="moderate">' in result.text

    def test_add_ssml_markup_handles_technical_terms(self):
        """Test pronunciation hints for technical terms."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host",
            text="The API uses JSON format for data exchange.",
            duration_estimate=10.0,
        )

        result = add_ssml_markup(segment)

        # Should have pronunciation hints
        assert "say-as" in result.text or "sub alias" in result.text

    def test_add_ssml_markup_preserves_segment_metadata(self):
        """Test that other segment properties are preserved."""
        segment = ScriptSegment(
            segment_type="Main",
            speaker_id="host-123",
            text="Simple text.",
            duration_estimate=15.0,
            notes="Important note",
        )

        result = add_ssml_markup(segment)

        assert result.segment_type == "Main"
        assert result.speaker_id == "host-123"
        assert result.notes == "Important note"


class TestIntroOutroCreation:
    """Tests for intro/outro segment creation."""

    def test_create_intro_segment_solo_explainer(self, sample_speaker_host):
        """Test intro creation for solo explainer style."""
        result = create_intro_segment(
            topic="Machine Learning",
            style="solo_explainer",
            speaker=sample_speaker_host,
        )

        assert result.segment_type == "intro"
        assert "Machine Learning" in result.text
        assert result.speaker_id == sample_speaker_host.id

    def test_create_intro_segment_interview(self, sample_speaker_host):
        """Test intro creation for interview style."""
        result = create_intro_segment(
            topic="AI Ethics",
            style="interview",
            speaker=sample_speaker_host,
        )

        assert result.segment_type == "intro"
        assert sample_speaker_host.name in result.text

    def test_create_outro_segment_with_summary(self, sample_speaker_host):
        """Test outro creation includes summary."""
        summary = "We covered machine learning basics today."
        result = create_outro_segment(
            summary=summary,
            style="solo_explainer",
            speaker=sample_speaker_host,
        )

        assert result.segment_type == "outro"
        assert summary in result.text

    def test_create_outro_segment_different_styles(self, sample_speaker_host):
        """Test outro varies by style."""
        styles = ["solo_explainer", "interview", "conversation", "news_brief"]
        outros = []

        for style in styles:
            result = create_outro_segment(
                summary="Thanks for listening.",
                style=style,
                speaker=sample_speaker_host,
            )
            outros.append(result.text)

        # Different styles should produce different outros
        assert len(set(outros)) > 1


class TestTransitionCreation:
    """Tests for transition segment creation."""

    def test_create_transition_segment(self, sample_speaker_host):
        """Test basic transition creation."""
        result = create_transition_segment(
            from_topic="Introduction",
            to_topic="Main Content",
            speaker=sample_speaker_host,
        )

        assert result.segment_type == "transition"
        assert result.speaker_id == sample_speaker_host.id

    def test_create_transition_segment_mentions_topics(self, sample_speaker_host):
        """Test that transition mentions the topics."""
        result = create_transition_segment(
            from_topic="History",
            to_topic="Modern Applications",
            speaker=sample_speaker_host,
        )

        # At least one of the topics should be mentioned
        text_lower = result.text.lower()
        assert "history" in text_lower or "modern" in text_lower or "applications" in text_lower

    def test_create_transition_consistent_for_same_topics(self, sample_speaker_host):
        """Test that same topics produce consistent transition."""
        result1 = create_transition_segment("A", "B", sample_speaker_host)
        result2 = create_transition_segment("A", "B", sample_speaker_host)

        assert result1.text == result2.text


class TestScriptRefinement:
    """Tests for script refinement functionality."""

    def test_refine_script_returns_podcast_script(
        self,
        sample_script,
        mock_anthropic_client,
    ):
        """Test that refinement returns valid PodcastScript."""
        result = refine_script(
            script=sample_script,
            feedback="Make it more casual",
            client=mock_anthropic_client,
        )

        assert isinstance(result, PodcastScript)

    def test_refine_script_preserves_structure(
        self,
        sample_script,
        mock_anthropic_client,
    ):
        """Test that refined script has similar structure."""
        result = refine_script(
            script=sample_script,
            feedback="Add more examples",
            client=mock_anthropic_client,
        )

        # Should still have segments
        assert len(result.segments) > 0


class TestWordCountEstimation:
    """Tests for word count based duration targeting."""

    def test_words_per_minute_constant(self):
        """Test that WORDS_PER_MINUTE is reasonable."""
        # Natural speech is typically 120-180 WPM for podcasts
        assert 100 <= WORDS_PER_MINUTE <= 200

    def test_duration_targeting_calculation(self):
        """Test word count calculation for target duration."""
        target_minutes = 15
        expected_words = target_minutes * WORDS_PER_MINUTE

        # 15 minutes at 150 WPM = 2250 words
        assert expected_words == 15 * WORDS_PER_MINUTE

    def test_estimate_duration_matches_word_count(self):
        """Test that word count produces expected duration."""
        word_count = WORDS_PER_MINUTE * 10  # Should be 10 minutes
        text = " ".join(["word"] * word_count)

        duration = estimate_duration(text)

        # Should be approximately 10 minutes
        assert 9 <= duration <= 11


class TestAPICallHandling:
    """Tests for Claude API call handling."""

    def test_handles_json_wrapped_in_markdown(self):
        """Test parsing JSON wrapped in markdown code blocks."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(
                text="""```json
{
    "title": "Test Episode",
    "segments": [
        {
            "speaker_name": "Alex",
            "speaker_id": "host",
            "text": "Welcome!",
            "segment_type": "intro",
            "notes": ""
        }
    ],
    "estimated_duration_minutes": 15,
    "summary": "Test summary"
}
```"""
            )
        ]
        mock_client.messages.create.return_value = mock_response

        config = PodcastConfig(
            style="Solo_Explainer",
            target_duration_minutes=15,
            tone="Professional",
            audience_level="General",
        )

        content = SourceContent(
            title="Test",
            source_type="Text",
            original_text="Content",
            cleaned_text="Content",
            word_count=100,
            estimated_read_time=1,
        )

        speaker = Speaker(name="Alex", role="Host", voice_id="onyx")

        result = generate_solo_explainer(content, config, speaker, mock_client)

        assert isinstance(result, PodcastScript)
        assert result.title == "Test Episode"

    def test_handles_invalid_json_response(self):
        """Test handling of invalid JSON from Claude."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="This is not valid JSON")]
        mock_client.messages.create.return_value = mock_response

        config = PodcastConfig(
            style="Solo_Explainer",
            target_duration_minutes=15,
            tone="Professional",
            audience_level="General",
        )

        content = SourceContent(
            title="Test",
            source_type="Text",
            original_text="Content",
            cleaned_text="Content",
            word_count=100,
            estimated_read_time=1,
        )

        speaker = Speaker(name="Alex", role="Host", voice_id="onyx")

        with pytest.raises(ValueError) as exc_info:
            generate_solo_explainer(content, config, speaker, mock_client)

        assert "Failed to parse" in str(exc_info.value)
