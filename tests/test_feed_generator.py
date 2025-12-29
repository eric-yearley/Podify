"""
Tests for the RSS feed generator module.

This module tests:
- RSS feed validity (parse with feedparser)
- iTunes spec compliance
- Episode addition
- Feed update functionality
- S3 integration
"""

import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree as ET

import pytest

from src.feed_generator import (
    add_episode_to_feed,
    add_tracking_pixel,
    add_tracking_prefix,
    create_corporate_podcast_feed,
    create_newsletter_podcast_feed,
    create_personal_podcast_feed,
    create_podcast_feed,
    get_itunes_categories,
    load_feed,
    save_feed,
    sync_feed_to_s3,
    update_feed,
    upload_episode_to_s3,
    upload_to_s3,
    validate_category,
    validate_feed,
    ITUNES_CATEGORIES,
)
from src.models import Chapter, PodcastEpisode


class TestItunesCategories:
    """Tests for iTunes category handling."""

    def test_get_itunes_categories_returns_dict(self):
        """Test that categories are returned as dictionary."""
        categories = get_itunes_categories()

        assert isinstance(categories, dict)
        assert len(categories) > 0

    def test_itunes_categories_contains_major_categories(self):
        """Test that major categories are present."""
        expected = [
            "Arts",
            "Business",
            "Comedy",
            "Education",
            "Technology",
            "News",
            "Science",
        ]

        categories = get_itunes_categories()

        for cat in expected:
            assert cat in categories

    def test_validate_category_valid_main(self):
        """Test validation of valid main category."""
        assert validate_category("Technology") is True
        assert validate_category("Science") is True
        assert validate_category("Business") is True

    def test_validate_category_invalid_main(self):
        """Test validation of invalid main category."""
        assert validate_category("NotACategory") is False
        assert validate_category("InvalidCategory") is False

    def test_validate_category_valid_subcategory(self):
        """Test validation of valid subcategory."""
        assert validate_category("Science", "Physics") is True
        assert validate_category("Business", "Investing") is True

    def test_validate_category_invalid_subcategory(self):
        """Test validation of invalid subcategory."""
        assert validate_category("Science", "NotASubcategory") is False
        assert validate_category("Technology", "Physics") is False

    def test_subcategories_for_arts(self):
        """Test subcategories for Arts category."""
        categories = get_itunes_categories()
        arts_subs = categories.get("Arts", [])

        assert "Books" in arts_subs
        assert "Design" in arts_subs
        assert "Visual Arts" in arts_subs


class TestCreatePodcastFeed:
    """Tests for podcast feed creation."""

    def test_create_podcast_feed_valid_info(self, sample_podcast_info):
        """Test creating feed with valid podcast info."""
        feed = create_podcast_feed(sample_podcast_info)

        assert feed is not None
        assert feed.title() == sample_podcast_info["title"]

    def test_create_podcast_feed_missing_required_field(self):
        """Test that missing required field raises error."""
        incomplete_info = {
            "title": "Test Podcast",
            # Missing other required fields
        }

        with pytest.raises(ValueError) as exc_info:
            create_podcast_feed(incomplete_info)

        assert "Missing required fields" in str(exc_info.value)

    def test_create_podcast_feed_invalid_category(self, sample_podcast_info):
        """Test that invalid category raises error."""
        sample_podcast_info["category"] = "InvalidCategory"

        with pytest.raises(ValueError) as exc_info:
            create_podcast_feed(sample_podcast_info)

        assert "Invalid iTunes category" in str(exc_info.value)

    def test_create_podcast_feed_with_subcategory(self, sample_podcast_info):
        """Test creating feed with valid subcategory."""
        sample_podcast_info["category"] = "Science"
        sample_podcast_info["subcategory"] = "Physics"

        feed = create_podcast_feed(sample_podcast_info)

        assert feed is not None

    def test_create_podcast_feed_invalid_subcategory(self, sample_podcast_info):
        """Test that invalid subcategory raises error."""
        sample_podcast_info["category"] = "Science"
        sample_podcast_info["subcategory"] = "InvalidSubcategory"

        with pytest.raises(ValueError):
            create_podcast_feed(sample_podcast_info)

    def test_create_podcast_feed_sets_language(self, sample_podcast_info):
        """Test that language is set correctly."""
        sample_podcast_info["language"] = "es"
        feed = create_podcast_feed(sample_podcast_info)

        assert feed.language() == "es"

    def test_create_podcast_feed_explicit_flag(self, sample_podcast_info):
        """Test that explicit flag is handled."""
        sample_podcast_info["explicit"] = True
        feed = create_podcast_feed(sample_podcast_info)

        # Feed should be created without error
        assert feed is not None


class TestAddEpisodeToFeed:
    """Tests for adding episodes to feeds."""

    def test_add_episode_basic(self, sample_podcast_info, sample_episode):
        """Test adding a basic episode."""
        feed = create_podcast_feed(sample_podcast_info)

        result = add_episode_to_feed(
            feed=feed,
            episode=sample_episode,
            audio_url="https://example.com/episode.mp3",
        )

        assert result is not None
        # Feed should now have entries
        entries = list(result.entry())
        assert len(entries) == 1

    def test_add_episode_with_artwork(self, sample_podcast_info, sample_episode):
        """Test adding episode with custom artwork."""
        feed = create_podcast_feed(sample_podcast_info)

        add_episode_to_feed(
            feed=feed,
            episode=sample_episode,
            audio_url="https://example.com/episode.mp3",
            artwork_url="https://example.com/episode-art.jpg",
        )

        entries = list(feed.entry())
        assert len(entries) == 1

    def test_add_episode_requires_audio_url(self, sample_podcast_info, sample_episode):
        """Test that audio_url is required."""
        feed = create_podcast_feed(sample_podcast_info)

        with pytest.raises(ValueError) as exc_info:
            add_episode_to_feed(
                feed=feed,
                episode=sample_episode,
                audio_url="",
            )

        assert "audio_url is required" in str(exc_info.value)

    def test_add_episode_with_chapters(self, sample_podcast_info, tmp_path):
        """Test adding episode with chapter markers."""
        feed = create_podcast_feed(sample_podcast_info)

        audio_path = tmp_path / "ep.mp3"
        audio_path.write_bytes(b"\x00" * 1000)

        episode = PodcastEpisode(
            script_id="script",
            title="Chapter Test",
            description="Episode with chapters",
            show_notes="Notes",
            audio_filepath=str(audio_path),
            duration_seconds=600.0,
            chapters=[
                Chapter(title="Intro", start_time=0.0, end_time=60.0),
                Chapter(title="Main", start_time=60.0, end_time=540.0),
                Chapter(title="Outro", start_time=540.0, end_time=600.0),
            ],
        )

        add_episode_to_feed(
            feed=feed,
            episode=episode,
            audio_url="https://example.com/episode.mp3",
        )

        entries = list(feed.entry())
        assert len(entries) == 1

    def test_add_multiple_episodes(self, sample_podcast_info, tmp_path):
        """Test adding multiple episodes."""
        feed = create_podcast_feed(sample_podcast_info)

        for i in range(3):
            audio_path = tmp_path / f"ep{i}.mp3"
            audio_path.write_bytes(b"\x00" * 1000)

            episode = PodcastEpisode(
                script_id=f"script-{i}",
                title=f"Episode {i + 1}",
                description=f"Description {i + 1}",
                show_notes=f"Notes {i + 1}",
                audio_filepath=str(audio_path),
                duration_seconds=300.0,
            )

            add_episode_to_feed(
                feed=feed,
                episode=episode,
                audio_url=f"https://example.com/ep{i}.mp3",
            )

        entries = list(feed.entry())
        assert len(entries) == 3


class TestSaveAndLoadFeed:
    """Tests for saving and loading feeds."""

    def test_save_feed_creates_file(self, sample_podcast_info, tmp_path):
        """Test that save creates an RSS file."""
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"

        result = save_feed(feed, str(filepath))

        assert Path(result).exists()
        assert filepath.read_text().startswith("<?xml")

    def test_save_feed_creates_directories(self, sample_podcast_info, tmp_path):
        """Test that save creates parent directories."""
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "deep" / "nested" / "feed.xml"

        result = save_feed(feed, str(filepath))

        assert Path(result).exists()

    def test_save_feed_returns_absolute_path(self, sample_podcast_info, tmp_path):
        """Test that absolute path is returned."""
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"

        result = save_feed(feed, str(filepath))

        assert os.path.isabs(result)

    def test_load_feed_from_file(self, sample_podcast_info, tmp_path):
        """Test loading a saved feed."""
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        loaded = load_feed(str(filepath))

        assert loaded is not None
        assert loaded.title() == sample_podcast_info["title"]

    def test_load_feed_file_not_found(self, tmp_path):
        """Test loading nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_feed(str(tmp_path / "nonexistent.xml"))

    def test_load_feed_invalid_xml(self, tmp_path):
        """Test loading invalid XML raises error."""
        invalid_file = tmp_path / "invalid.xml"
        invalid_file.write_text("This is not valid XML")

        with pytest.raises(ValueError):
            load_feed(str(invalid_file))


class TestValidateFeed:
    """Tests for RSS feed validation."""

    def test_validate_feed_valid(self, sample_podcast_info, tmp_path):
        """Test validation of valid feed."""
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        is_valid, issues = validate_feed(str(filepath))

        # Feed without episodes may have warnings but should be structurally valid
        # Check for critical issues
        critical_issues = [i for i in issues if not i.startswith("Warning:")]
        assert len(critical_issues) == 0 or is_valid

    def test_validate_feed_file_not_found(self, tmp_path):
        """Test validation of nonexistent file."""
        is_valid, issues = validate_feed(str(tmp_path / "missing.xml"))

        assert is_valid is False
        assert "File not found" in issues[0]

    def test_validate_feed_invalid_xml(self, tmp_path):
        """Test validation of invalid XML."""
        invalid_file = tmp_path / "invalid.xml"
        invalid_file.write_text("Not XML")

        is_valid, issues = validate_feed(str(invalid_file))

        assert is_valid is False
        assert any("XML" in issue or "parsing" in issue for issue in issues)

    def test_validate_feed_missing_channel(self, tmp_path):
        """Test validation catches missing channel."""
        no_channel = tmp_path / "no_channel.xml"
        no_channel.write_text('<?xml version="1.0"?><rss version="2.0"></rss>')

        is_valid, issues = validate_feed(str(no_channel))

        assert is_valid is False
        assert any("channel" in issue.lower() for issue in issues)

    def test_validate_feed_with_episodes(self, sample_podcast_info, sample_episode, tmp_path):
        """Test validation of feed with episodes."""
        feed = create_podcast_feed(sample_podcast_info)
        add_episode_to_feed(feed, sample_episode, "https://example.com/ep.mp3")

        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        is_valid, issues = validate_feed(str(filepath))

        # Should have fewer warnings with an episode
        warnings = [i for i in issues if i.startswith("Warning:")]
        assert "no episodes" not in str(warnings).lower()


class TestUpdateFeed:
    """Tests for feed update functionality."""

    def test_update_feed_adds_episode(self, sample_podcast_info, sample_episode, tmp_path):
        """Test that update adds new episode."""
        # Create initial feed
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        # Update with new episode
        result = update_feed(str(filepath), sample_episode, "https://example.com/ep.mp3")

        # Verify episode was added
        loaded = load_feed(result)
        entries = list(loaded.entry())
        assert len(entries) >= 1


class TestFeedTemplates:
    """Tests for pre-configured feed templates."""

    def test_create_personal_podcast_feed(self):
        """Test personal podcast template."""
        feed = create_personal_podcast_feed(
            name="My Personal Podcast",
            host_name="John Doe",
            email="john@example.com",
        )

        assert feed is not None
        assert "My Personal Podcast" in feed.title()

    def test_create_corporate_podcast_feed(self):
        """Test corporate podcast template."""
        feed = create_corporate_podcast_feed(
            company="Acme Inc",
            show_name="Acme Insights",
            contact="podcast@acme.com",
        )

        assert feed is not None
        assert "Acme Insights" in feed.title()

    def test_create_newsletter_podcast_feed(self):
        """Test newsletter podcast template."""
        feed = create_newsletter_podcast_feed(
            newsletter_name="Tech Weekly",
            author="Jane Smith",
        )

        assert feed is not None
        assert "Tech Weekly" in feed.title()
        assert "Audio Edition" in feed.title()


class TestS3Integration:
    """Tests for S3 upload functionality."""

    @patch("src.feed_generator.boto3")
    def test_upload_to_s3_success(self, mock_boto3, tmp_path):
        """Test successful S3 upload."""
        # Create test file
        test_file = tmp_path / "test.mp3"
        test_file.write_bytes(b"\x00" * 100)

        # Mock S3 client
        mock_client = MagicMock()
        mock_client.meta.region_name = "us-east-1"
        mock_boto3.client.return_value = mock_client

        result = upload_to_s3(
            str(test_file),
            bucket="test-bucket",
            key="audio/test.mp3",
        )

        assert "test-bucket" in result
        assert "test.mp3" in result
        mock_client.upload_file.assert_called_once()

    @patch("src.feed_generator.boto3")
    def test_upload_to_s3_auto_content_type(self, mock_boto3, tmp_path):
        """Test content type auto-detection."""
        test_file = tmp_path / "test.mp3"
        test_file.write_bytes(b"\x00" * 100)

        mock_client = MagicMock()
        mock_client.meta.region_name = "us-east-1"
        mock_boto3.client.return_value = mock_client

        upload_to_s3(str(test_file), "bucket", "key.mp3")

        # Verify content type was set
        call_args = mock_client.upload_file.call_args
        extra_args = call_args[1].get("ExtraArgs", {})
        assert "ContentType" in extra_args

    def test_upload_to_s3_file_not_found(self, tmp_path):
        """Test upload of nonexistent file."""
        with pytest.raises(FileNotFoundError):
            upload_to_s3(
                str(tmp_path / "missing.mp3"),
                bucket="bucket",
                key="key.mp3",
            )

    @patch("src.feed_generator.upload_to_s3")
    def test_upload_episode_to_s3(self, mock_upload, sample_episode):
        """Test uploading episode to S3."""
        mock_upload.return_value = "https://bucket.s3.amazonaws.com/episode.mp3"

        result = upload_episode_to_s3(
            episode=sample_episode,
            bucket="test-bucket",
            prefix="episodes",
        )

        assert "audio_url" in result
        assert "metadata_url" in result

    @patch("src.feed_generator.upload_to_s3")
    def test_sync_feed_to_s3(self, mock_upload, sample_podcast_info, tmp_path):
        """Test syncing feed to S3."""
        mock_upload.return_value = "https://bucket.s3.amazonaws.com/feed.xml"

        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        result = sync_feed_to_s3(str(filepath), "test-bucket", "feed.xml")

        assert "feed.xml" in result
        mock_upload.assert_called_once()


class TestTrackingIntegration:
    """Tests for analytics tracking features."""

    def test_add_tracking_prefix(self):
        """Test adding tracking prefix to URL."""
        audio_url = "https://cdn.example.com/episode.mp3"
        tracking_url = "https://chrt.fm/track/123456/"

        result = add_tracking_prefix(audio_url, tracking_url)

        assert result.startswith(tracking_url)
        assert audio_url in result

    def test_add_tracking_prefix_appends_slash(self):
        """Test that tracking URL gets trailing slash."""
        audio_url = "https://example.com/ep.mp3"
        tracking_url = "https://tracking.com/track"  # No trailing slash

        result = add_tracking_prefix(audio_url, tracking_url)

        assert "track/" in result

    def test_add_tracking_prefix_empty_audio_url(self):
        """Test that empty audio URL raises error."""
        with pytest.raises(ValueError):
            add_tracking_prefix("", "https://tracking.com/")

    def test_add_tracking_prefix_empty_tracking_url(self):
        """Test that empty tracking URL raises error."""
        with pytest.raises(ValueError):
            add_tracking_prefix("https://example.com/ep.mp3", "")

    def test_add_tracking_pixel(self):
        """Test adding tracking pixel to description."""
        description = "Episode description here."
        pixel_url = "https://analytics.example.com/pixel.gif?ep=123"

        result = add_tracking_pixel(description, pixel_url)

        assert description in result
        assert "<img" in result
        assert pixel_url in result
        assert 'width="1"' in result
        assert 'height="1"' in result

    def test_add_tracking_pixel_empty_description(self):
        """Test tracking pixel with empty description."""
        result = add_tracking_pixel("", "https://pixel.example.com/p.gif")

        assert "<img" in result

    def test_add_tracking_pixel_empty_url(self):
        """Test that empty pixel URL raises error."""
        with pytest.raises(ValueError):
            add_tracking_pixel("Description", "")


class TestFeedParsingWithFeedparser:
    """Tests using feedparser to validate feed structure."""

    def test_feed_parseable_by_feedparser(self, sample_podcast_info, tmp_path):
        """Test that generated feed is parseable by feedparser."""
        pytest.importorskip("feedparser")
        import feedparser

        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        parsed = feedparser.parse(str(filepath))

        assert parsed.bozo == 0  # No parse errors
        assert parsed.feed.title == sample_podcast_info["title"]

    def test_feed_with_episodes_parseable(self, sample_podcast_info, sample_episode, tmp_path):
        """Test feed with episodes is parseable."""
        pytest.importorskip("feedparser")
        import feedparser

        feed = create_podcast_feed(sample_podcast_info)
        add_episode_to_feed(feed, sample_episode, "https://example.com/ep.mp3")

        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        parsed = feedparser.parse(str(filepath))

        assert parsed.bozo == 0
        assert len(parsed.entries) >= 1

    def test_itunes_namespace_present(self, sample_podcast_info, tmp_path):
        """Test that iTunes namespace is properly declared."""
        feed = create_podcast_feed(sample_podcast_info)
        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        content = filepath.read_text()

        assert "xmlns:itunes" in content or "itunes.com" in content

    def test_episode_enclosure_present(self, sample_podcast_info, sample_episode, tmp_path):
        """Test that episode has enclosure element."""
        pytest.importorskip("feedparser")
        import feedparser

        feed = create_podcast_feed(sample_podcast_info)
        add_episode_to_feed(feed, sample_episode, "https://example.com/episode.mp3")

        filepath = tmp_path / "feed.xml"
        save_feed(feed, str(filepath))

        parsed = feedparser.parse(str(filepath))
        entry = parsed.entries[0]

        assert hasattr(entry, "enclosures") or hasattr(entry, "links")
