"""
Podcast RSS feed generator module for Podify.

Generates RSS feeds compliant with iTunes/Apple Podcasts, Spotify, and Google Podcasts specs.
Uses feedgen library for RSS generation with support for S3 hosting.
"""

import html
import logging
import mimetypes
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import boto3
from botocore.exceptions import ClientError
from feedgen.feed import FeedGenerator

from src.models import PodcastEpisode

# Configure logging
logger = logging.getLogger(__name__)

# iTunes podcast categories with subcategories
ITUNES_CATEGORIES: dict[str, list[str]] = {
    "Arts": [
        "Books",
        "Design",
        "Fashion & Beauty",
        "Food",
        "Performing Arts",
        "Visual Arts",
    ],
    "Business": [
        "Careers",
        "Entrepreneurship",
        "Investing",
        "Management",
        "Marketing",
        "Non-Profit",
    ],
    "Comedy": [
        "Comedy Interviews",
        "Improv",
        "Stand-Up",
    ],
    "Education": [
        "Courses",
        "How To",
        "Language Learning",
        "Self-Improvement",
    ],
    "Fiction": [
        "Comedy Fiction",
        "Drama",
        "Science Fiction",
    ],
    "Government": [],
    "Health & Fitness": [
        "Alternative Health",
        "Fitness",
        "Medicine",
        "Mental Health",
        "Nutrition",
        "Sexuality",
    ],
    "History": [],
    "Kids & Family": [
        "Education for Kids",
        "Parenting",
        "Pets & Animals",
        "Stories for Kids",
    ],
    "Leisure": [
        "Animation & Manga",
        "Automotive",
        "Aviation",
        "Crafts",
        "Games",
        "Hobbies",
        "Home & Garden",
        "Video Games",
    ],
    "Music": [
        "Music Commentary",
        "Music History",
        "Music Interviews",
    ],
    "News": [
        "Business News",
        "Daily News",
        "Entertainment News",
        "News Commentary",
        "Politics",
        "Sports News",
        "Tech News",
    ],
    "Religion & Spirituality": [
        "Buddhism",
        "Christianity",
        "Hinduism",
        "Islam",
        "Judaism",
        "Religion",
        "Spirituality",
    ],
    "Science": [
        "Astronomy",
        "Chemistry",
        "Earth Sciences",
        "Life Sciences",
        "Mathematics",
        "Natural Sciences",
        "Nature",
        "Physics",
        "Social Sciences",
    ],
    "Society & Culture": [
        "Documentary",
        "Personal Journals",
        "Philosophy",
        "Places & Travel",
        "Relationships",
    ],
    "Sports": [
        "Baseball",
        "Basketball",
        "Cricket",
        "Fantasy Sports",
        "Football",
        "Golf",
        "Hockey",
        "Rugby",
        "Running",
        "Soccer",
        "Swimming",
        "Tennis",
        "Volleyball",
        "Wilderness",
        "Wrestling",
    ],
    "Technology": [],
    "True Crime": [],
    "TV & Film": [
        "After Shows",
        "Film History",
        "Film Interviews",
        "Film Reviews",
        "TV Reviews",
    ],
}


def get_itunes_categories() -> dict[str, list[str]]:
    """
    Get the complete iTunes categories dictionary.

    Returns:
        Dictionary mapping category names to lists of subcategories.
    """
    return ITUNES_CATEGORIES.copy()


def validate_category(category: str, subcategory: str = None) -> bool:
    """
    Validate an iTunes category and optional subcategory.

    Args:
        category: Main iTunes category name.
        subcategory: Optional subcategory name.

    Returns:
        True if the category (and subcategory if provided) is valid.
    """
    if category not in ITUNES_CATEGORIES:
        return False

    if subcategory is not None:
        subcategories = ITUNES_CATEGORIES[category]
        if subcategory not in subcategories:
            return False

    return True


def _escape_xml(text: str) -> str:
    """
    Properly escape text for XML content.

    Args:
        text: Raw text to escape.

    Returns:
        XML-safe escaped text.
    """
    if text is None:
        return ""
    return html.escape(str(text), quote=True)


def _format_duration(seconds: float) -> str:
    """
    Format duration in seconds to HH:MM:SS format.

    Args:
        seconds: Duration in seconds.

    Returns:
        Formatted duration string.
    """
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def create_podcast_feed(podcast_info: dict) -> FeedGenerator:
    """
    Create a new podcast feed compliant with iTunes, Spotify, and Google Podcasts.

    Args:
        podcast_info: Dictionary containing podcast metadata:
            - title: str - Podcast title
            - description: str - Podcast description
            - author: str - Author/creator name
            - email: str - Contact email
            - website: str - Podcast website URL
            - artwork_url: str - URL to podcast artwork (1400x1400 to 3000x3000 recommended)
            - category: str - iTunes category
            - subcategory: str (optional) - iTunes subcategory
            - language: str = "en" - Language code
            - explicit: bool = False - Explicit content flag

    Returns:
        Configured FeedGenerator instance.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    # Validate required fields
    required_fields = ['title', 'description', 'author', 'email', 'website', 'artwork_url', 'category']
    missing_fields = [field for field in required_fields if field not in podcast_info or not podcast_info[field]]
    if missing_fields:
        raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

    # Validate category
    category = podcast_info['category']
    subcategory = podcast_info.get('subcategory')
    if not validate_category(category, subcategory):
        raise ValueError(f"Invalid iTunes category: {category}" +
                        (f" / {subcategory}" if subcategory else ""))

    # Create feed generator
    fg = FeedGenerator()

    # Load iTunes/Podcast namespace
    fg.load_extension('podcast')

    # Basic RSS fields
    fg.title(podcast_info['title'])
    fg.description(podcast_info['description'])
    fg.link(href=podcast_info['website'], rel='alternate')
    fg.language(podcast_info.get('language', 'en'))
    fg.copyright(f"Copyright {datetime.now().year} {podcast_info['author']}")
    fg.managingEditor(f"{podcast_info['email']} ({podcast_info['author']})")
    fg.webMaster(podcast_info['email'])
    fg.lastBuildDate(datetime.now(timezone.utc))
    fg.generator('Podify RSS Generator')

    # iTunes/Podcast specific fields
    fg.podcast.itunes_author(podcast_info['author'])
    fg.podcast.itunes_owner(
        name=podcast_info['author'],
        email=podcast_info['email']
    )
    fg.podcast.itunes_summary(podcast_info['description'])
    fg.podcast.itunes_subtitle(podcast_info['description'][:255] if len(podcast_info['description']) > 255 else podcast_info['description'])
    fg.podcast.itunes_image(podcast_info['artwork_url'])
    fg.podcast.itunes_explicit('yes' if podcast_info.get('explicit', False) else 'no')

    # Set category with optional subcategory
    if subcategory:
        fg.podcast.itunes_category(category, subcategory)
    else:
        fg.podcast.itunes_category(category)

    # Spotify compatibility - uses standard iTunes tags
    # Google Podcasts compatibility - uses standard RSS + iTunes tags

    logger.info(f"Created podcast feed: {podcast_info['title']}")
    return fg


def add_episode_to_feed(
    feed: FeedGenerator,
    episode: PodcastEpisode,
    audio_url: str,
    artwork_url: str = None
) -> FeedGenerator:
    """
    Add an episode to an existing podcast feed.

    Args:
        feed: FeedGenerator instance to add episode to.
        episode: PodcastEpisode model instance.
        audio_url: URL to the audio file (must be publicly accessible).
        artwork_url: Optional episode-specific artwork URL.

    Returns:
        Updated FeedGenerator instance.

    Raises:
        ValueError: If episode data is invalid.
    """
    if not audio_url:
        raise ValueError("audio_url is required")

    # Create feed entry
    fe = feed.add_entry()

    # Generate unique GUID based on episode ID
    fe.id(episode.id)
    fe.guid(episode.id, permalink=False)

    # Basic episode info
    fe.title(episode.title)
    fe.description(episode.description)

    # Publication date
    pub_date = episode.publish_date or datetime.now(timezone.utc)
    if pub_date.tzinfo is None:
        pub_date = pub_date.replace(tzinfo=timezone.utc)
    fe.published(pub_date)

    # Audio enclosure
    # Determine file size if possible (for better compatibility)
    fe.enclosure(audio_url, 0, 'audio/mpeg')  # Size 0 means unknown

    # iTunes/Podcast specific entry fields
    fe.podcast.itunes_author(feed.podcast.itunes_author() or 'Unknown')
    fe.podcast.itunes_summary(episode.description)
    fe.podcast.itunes_subtitle(episode.description[:255] if len(episode.description) > 255 else episode.description)
    fe.podcast.itunes_duration(_format_duration(episode.duration_seconds))
    fe.podcast.itunes_explicit('no')  # Default to non-explicit for episodes

    # Episode-specific artwork
    if artwork_url:
        fe.podcast.itunes_image(artwork_url)

    # Show notes as content
    if episode.show_notes:
        fe.content(episode.show_notes, type='html')

    # Add chapters as extended content if available
    if episode.chapters:
        chapter_text = "\n\nChapters:\n"
        for chapter in episode.chapters:
            start_time = _format_duration(chapter.start_time)
            chapter_text += f"{start_time} - {chapter.title}\n"

        # Append to description if no show notes, otherwise to show notes
        current_content = fe.content() or episode.description
        if isinstance(current_content, list) and current_content:
            current_content = current_content[0].get('value', episode.description)
        elif not isinstance(current_content, str):
            current_content = episode.description
        fe.content(current_content + chapter_text, type='html')

    logger.info(f"Added episode to feed: {episode.title}")
    return feed


def save_feed(feed: FeedGenerator, filepath: str) -> str:
    """
    Save the podcast feed to an RSS XML file.

    Args:
        feed: FeedGenerator instance to save.
        filepath: Path to save the RSS file.

    Returns:
        Absolute path to the saved file.

    Raises:
        IOError: If file cannot be written.
    """
    # Ensure directory exists
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Generate and save RSS feed
    feed.rss_file(str(path), pretty=True)

    abs_path = str(path.resolve())
    logger.info(f"Saved feed to: {abs_path}")
    return abs_path


def load_feed(filepath: str) -> FeedGenerator:
    """
    Load an existing RSS feed for updates.

    Args:
        filepath: Path to the RSS file.

    Returns:
        FeedGenerator instance populated from the file.

    Raises:
        FileNotFoundError: If file doesn't exist.
        ValueError: If file is not valid RSS.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Feed file not found: {filepath}")

    try:
        # Parse existing RSS file
        tree = ET.parse(filepath)
        root = tree.getroot()

        # Find channel element
        channel = root.find('channel')
        if channel is None:
            raise ValueError("Invalid RSS: no channel element found")

        # Create new feed generator
        fg = FeedGenerator()
        fg.load_extension('podcast')

        # Extract basic fields
        title_elem = channel.find('title')
        if title_elem is not None and title_elem.text:
            fg.title(title_elem.text)

        desc_elem = channel.find('description')
        if desc_elem is not None and desc_elem.text:
            fg.description(desc_elem.text)

        link_elem = channel.find('link')
        if link_elem is not None and link_elem.text:
            fg.link(href=link_elem.text, rel='alternate')

        language_elem = channel.find('language')
        if language_elem is not None and language_elem.text:
            fg.language(language_elem.text)

        copyright_elem = channel.find('copyright')
        if copyright_elem is not None and copyright_elem.text:
            fg.copyright(copyright_elem.text)

        # Extract iTunes namespace fields
        itunes_ns = '{http://www.itunes.com/dtds/podcast-1.0.dtd}'

        author_elem = channel.find(f'{itunes_ns}author')
        if author_elem is not None and author_elem.text:
            fg.podcast.itunes_author(author_elem.text)

        image_elem = channel.find(f'{itunes_ns}image')
        if image_elem is not None:
            href = image_elem.get('href')
            if href:
                fg.podcast.itunes_image(href)

        explicit_elem = channel.find(f'{itunes_ns}explicit')
        if explicit_elem is not None and explicit_elem.text:
            fg.podcast.itunes_explicit(explicit_elem.text)

        owner_elem = channel.find(f'{itunes_ns}owner')
        if owner_elem is not None:
            name_elem = owner_elem.find(f'{itunes_ns}name')
            email_elem = owner_elem.find(f'{itunes_ns}email')
            name = name_elem.text if name_elem is not None else None
            email = email_elem.text if email_elem is not None else None
            if name or email:
                fg.podcast.itunes_owner(name=name, email=email)

        # Load existing episodes
        for item in channel.findall('item'):
            fe = fg.add_entry()

            item_title = item.find('title')
            if item_title is not None and item_title.text:
                fe.title(item_title.text)

            item_desc = item.find('description')
            if item_desc is not None and item_desc.text:
                fe.description(item_desc.text)

            guid_elem = item.find('guid')
            if guid_elem is not None and guid_elem.text:
                fe.id(guid_elem.text)
                fe.guid(guid_elem.text, permalink=False)

            pub_date_elem = item.find('pubDate')
            if pub_date_elem is not None and pub_date_elem.text:
                try:
                    from email.utils import parsedate_to_datetime
                    pub_date = parsedate_to_datetime(pub_date_elem.text)
                    fe.published(pub_date)
                except (ValueError, TypeError):
                    pass

            enclosure_elem = item.find('enclosure')
            if enclosure_elem is not None:
                url = enclosure_elem.get('url', '')
                length = enclosure_elem.get('length', '0')
                mime_type = enclosure_elem.get('type', 'audio/mpeg')
                fe.enclosure(url, int(length) if length.isdigit() else 0, mime_type)

            # iTunes episode fields
            item_author = item.find(f'{itunes_ns}author')
            if item_author is not None and item_author.text:
                fe.podcast.itunes_author(item_author.text)

            duration_elem = item.find(f'{itunes_ns}duration')
            if duration_elem is not None and duration_elem.text:
                fe.podcast.itunes_duration(duration_elem.text)

            summary_elem = item.find(f'{itunes_ns}summary')
            if summary_elem is not None and summary_elem.text:
                fe.podcast.itunes_summary(summary_elem.text)

        logger.info(f"Loaded feed from: {filepath}")
        return fg

    except ET.ParseError as e:
        raise ValueError(f"Invalid RSS XML: {e}")


def validate_feed(filepath: str) -> tuple[bool, list[str]]:
    """
    Validate an RSS feed for iTunes/Spotify compliance.

    Args:
        filepath: Path to the RSS file.

    Returns:
        Tuple of (is_valid, list_of_issues).
    """
    issues: list[str] = []

    if not os.path.exists(filepath):
        return False, ["File not found"]

    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except ET.ParseError as e:
        return False, [f"XML parsing error: {e}"]

    # Check RSS version
    if root.tag != 'rss':
        issues.append("Root element must be 'rss'")

    version = root.get('version')
    if version != '2.0':
        issues.append(f"RSS version should be 2.0, found: {version}")

    # Find channel
    channel = root.find('channel')
    if channel is None:
        issues.append("Missing required 'channel' element")
        return False, issues

    # Required RSS fields
    required_channel_fields = ['title', 'description', 'link']
    for field in required_channel_fields:
        elem = channel.find(field)
        if elem is None or not elem.text:
            issues.append(f"Missing or empty required field: {field}")

    # iTunes namespace
    itunes_ns = '{http://www.itunes.com/dtds/podcast-1.0.dtd}'

    # Required iTunes fields for Apple Podcasts
    required_itunes_fields = [
        ('author', 'itunes:author'),
        ('image', 'itunes:image (podcast artwork)'),
        ('explicit', 'itunes:explicit'),
        ('category', 'itunes:category'),
    ]

    for field, display_name in required_itunes_fields:
        elem = channel.find(f'{itunes_ns}{field}')
        if elem is None:
            issues.append(f"Missing required iTunes field: {display_name}")
        elif field == 'image':
            href = elem.get('href')
            if not href:
                issues.append("itunes:image missing 'href' attribute")

    # Check owner element
    owner_elem = channel.find(f'{itunes_ns}owner')
    if owner_elem is None:
        issues.append("Missing itunes:owner element")
    else:
        name_elem = owner_elem.find(f'{itunes_ns}name')
        email_elem = owner_elem.find(f'{itunes_ns}email')
        if name_elem is None or not name_elem.text:
            issues.append("Missing itunes:owner/itunes:name")
        if email_elem is None or not email_elem.text:
            issues.append("Missing itunes:owner/itunes:email")

    # Validate episodes
    items = channel.findall('item')
    if not items:
        issues.append("Warning: Feed has no episodes")

    for i, item in enumerate(items, 1):
        item_title = item.find('title')
        if item_title is None or not item_title.text:
            issues.append(f"Episode {i}: Missing title")

        enclosure = item.find('enclosure')
        if enclosure is None:
            issues.append(f"Episode {i}: Missing enclosure (audio file)")
        else:
            url = enclosure.get('url')
            if not url:
                issues.append(f"Episode {i}: Enclosure missing URL")
            elif not url.startswith(('http://', 'https://')):
                issues.append(f"Episode {i}: Enclosure URL must be HTTP/HTTPS")

            mime_type = enclosure.get('type')
            if not mime_type:
                issues.append(f"Episode {i}: Enclosure missing MIME type")
            elif not mime_type.startswith('audio/'):
                issues.append(f"Episode {i}: Enclosure type should be audio/*")

        guid_elem = item.find('guid')
        if guid_elem is None or not guid_elem.text:
            issues.append(f"Episode {i}: Missing GUID")

    # Check for Spotify compatibility
    # Spotify requires same fields as iTunes plus good audio quality

    is_valid = len([i for i in issues if not i.startswith('Warning:')]) == 0
    return is_valid, issues


def update_feed(filepath: str, episode: PodcastEpisode, audio_url: str) -> str:
    """
    Append a new episode to an existing feed.

    Args:
        filepath: Path to the existing RSS file.
        episode: New PodcastEpisode to add.
        audio_url: URL to the episode audio file.

    Returns:
        Path to the updated feed file.

    Raises:
        FileNotFoundError: If feed file doesn't exist.
    """
    # Load existing feed
    feed = load_feed(filepath)

    # Add new episode
    add_episode_to_feed(feed, episode, audio_url)

    # Save updated feed
    return save_feed(feed, filepath)


# =============================================================================
# S3 Integration
# =============================================================================

def upload_to_s3(
    filepath: str,
    bucket: str,
    key: str,
    content_type: str = None
) -> str:
    """
    Upload a file to S3 and return the public URL.

    Args:
        filepath: Local path to the file.
        bucket: S3 bucket name.
        key: S3 object key (path within bucket).
        content_type: Optional MIME type. Auto-detected if not provided.

    Returns:
        Public URL of the uploaded file.

    Raises:
        FileNotFoundError: If local file doesn't exist.
        ClientError: If S3 upload fails.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    # Auto-detect content type if not provided
    if content_type is None:
        content_type, _ = mimetypes.guess_type(filepath)
        if content_type is None:
            content_type = 'application/octet-stream'

    # Create S3 client
    s3_client = boto3.client('s3')

    try:
        # Upload file
        extra_args = {
            'ContentType': content_type,
            'ACL': 'public-read'  # Make publicly accessible
        }

        s3_client.upload_file(filepath, bucket, key, ExtraArgs=extra_args)

        # Construct public URL
        # Use virtual-hosted style URL
        region = s3_client.meta.region_name or 'us-east-1'
        if region == 'us-east-1':
            url = f"https://{bucket}.s3.amazonaws.com/{key}"
        else:
            url = f"https://{bucket}.s3.{region}.amazonaws.com/{key}"

        logger.info(f"Uploaded to S3: {url}")
        return url

    except ClientError as e:
        logger.error(f"S3 upload failed: {e}")
        raise


def upload_episode_to_s3(
    episode: PodcastEpisode,
    bucket: str,
    prefix: str = "episodes"
) -> dict[str, str]:
    """
    Upload episode audio and metadata to S3.

    Args:
        episode: PodcastEpisode instance.
        bucket: S3 bucket name.
        prefix: Key prefix for organization.

    Returns:
        Dictionary with 'audio_url' and 'metadata_url' keys.

    Raises:
        FileNotFoundError: If audio file doesn't exist.
        ClientError: If S3 upload fails.
    """
    import json
    import tempfile

    # Prepare keys
    episode_prefix = f"{prefix}/{episode.id}"
    audio_filename = os.path.basename(episode.audio_filepath)
    audio_key = f"{episode_prefix}/{audio_filename}"
    metadata_key = f"{episode_prefix}/metadata.json"

    # Upload audio file
    audio_url = upload_to_s3(
        episode.audio_filepath,
        bucket,
        audio_key,
        'audio/mpeg'
    )

    # Create and upload metadata
    metadata = {
        'id': episode.id,
        'script_id': episode.script_id,
        'title': episode.title,
        'description': episode.description,
        'show_notes': episode.show_notes,
        'duration_seconds': episode.duration_seconds,
        'chapters': [
            {
                'title': ch.title,
                'start_time': ch.start_time,
                'end_time': ch.end_time
            }
            for ch in episode.chapters
        ],
        'publish_date': episode.publish_date.isoformat() if episode.publish_date else None,
        'rss_metadata': episode.rss_metadata,
        'audio_url': audio_url
    }

    # Write metadata to temp file and upload
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(metadata, f, indent=2)
        temp_path = f.name

    try:
        metadata_url = upload_to_s3(
            temp_path,
            bucket,
            metadata_key,
            'application/json'
        )
    finally:
        os.unlink(temp_path)

    logger.info(f"Uploaded episode to S3: {episode.title}")
    return {
        'audio_url': audio_url,
        'metadata_url': metadata_url
    }


def sync_feed_to_s3(
    feed_path: str,
    bucket: str,
    key: str = "feed.xml"
) -> str:
    """
    Upload podcast feed to S3 for public distribution.

    Args:
        feed_path: Local path to the RSS feed file.
        bucket: S3 bucket name.
        key: S3 object key for the feed.

    Returns:
        Public URL of the uploaded feed.
    """
    return upload_to_s3(
        feed_path,
        bucket,
        key,
        'application/rss+xml'
    )


# =============================================================================
# Feed Templates
# =============================================================================

def create_personal_podcast_feed(
    name: str,
    host_name: str,
    email: str
) -> FeedGenerator:
    """
    Create a pre-configured feed for personal podcast use.

    Args:
        name: Name of the podcast.
        host_name: Host/creator name.
        email: Contact email.

    Returns:
        Pre-configured FeedGenerator instance.
    """
    podcast_info = {
        'title': name,
        'description': f"A personal podcast by {host_name}.",
        'author': host_name,
        'email': email,
        'website': f"https://podcasts.example.com/{_slugify(name)}",
        'artwork_url': 'https://placeholder.example.com/podcast-art.jpg',
        'category': 'Society & Culture',
        'subcategory': 'Personal Journals',
        'language': 'en',
        'explicit': False,
    }

    return create_podcast_feed(podcast_info)


def create_corporate_podcast_feed(
    company: str,
    show_name: str,
    contact: str
) -> FeedGenerator:
    """
    Create a professionally branded podcast feed for corporate use.

    Args:
        company: Company name.
        show_name: Podcast show name.
        contact: Contact email.

    Returns:
        Pre-configured FeedGenerator instance.
    """
    podcast_info = {
        'title': show_name,
        'description': f"Official podcast from {company}. Stay updated with insights, stories, and expert perspectives.",
        'author': company,
        'email': contact,
        'website': f"https://www.{_slugify(company)}.com/podcast",
        'artwork_url': f"https://cdn.{_slugify(company)}.com/podcast-artwork.jpg",
        'category': 'Business',
        'subcategory': None,
        'language': 'en',
        'explicit': False,
    }

    return create_podcast_feed(podcast_info)


def create_newsletter_podcast_feed(
    newsletter_name: str,
    author: str
) -> FeedGenerator:
    """
    Create a feed optimized for newsletter-to-podcast conversion.

    Args:
        newsletter_name: Name of the newsletter.
        author: Author/creator name.

    Returns:
        Pre-configured FeedGenerator instance.
    """
    podcast_info = {
        'title': f"{newsletter_name} - Audio Edition",
        'description': f"Listen to {newsletter_name} as a podcast. Get the same great content in audio form, perfect for your commute.",
        'author': author,
        'email': f"{_slugify(author)}@newsletter.example.com",
        'website': f"https://newsletter.example.com/{_slugify(newsletter_name)}",
        'artwork_url': 'https://placeholder.example.com/newsletter-podcast.jpg',
        'category': 'News',
        'subcategory': 'News Commentary',
        'language': 'en',
        'explicit': False,
    }

    return create_podcast_feed(podcast_info)


def _slugify(text: str) -> str:
    """
    Convert text to URL-friendly slug.

    Args:
        text: Text to slugify.

    Returns:
        URL-friendly slug.
    """
    slug = text.lower()
    slug = re.sub(r'[^\w\s-]', '', slug)
    slug = re.sub(r'[\s_]+', '-', slug)
    slug = re.sub(r'-+', '-', slug)
    return slug.strip('-')


# =============================================================================
# Analytics Tracking
# =============================================================================

def add_tracking_prefix(audio_url: str, tracking_url: str) -> str:
    """
    Add a tracking prefix to an audio URL for download analytics.

    This enables podcast analytics services (like Chartable, Podtrac, etc.)
    to track downloads while redirecting to the actual audio file.

    Args:
        audio_url: Original audio file URL.
        tracking_url: Tracking service prefix URL.

    Returns:
        Modified URL with tracking prefix.

    Example:
        >>> add_tracking_prefix(
        ...     "https://cdn.example.com/episode.mp3",
        ...     "https://chrt.fm/track/123456/"
        ... )
        'https://chrt.fm/track/123456/https://cdn.example.com/episode.mp3'
    """
    if not audio_url:
        raise ValueError("audio_url is required")
    if not tracking_url:
        raise ValueError("tracking_url is required")

    # Ensure tracking URL ends with /
    if not tracking_url.endswith('/'):
        tracking_url += '/'

    return f"{tracking_url}{audio_url}"


def add_tracking_pixel(description: str, pixel_url: str) -> str:
    """
    Add a tracking pixel to episode description for open tracking.

    The tracking pixel is a 1x1 transparent image that fires when the
    description is viewed in podcast apps that render HTML.

    Args:
        description: Original episode description (HTML supported).
        pixel_url: URL to the tracking pixel image.

    Returns:
        Description with tracking pixel appended.

    Example:
        >>> add_tracking_pixel(
        ...     "Episode description here.",
        ...     "https://analytics.example.com/pixel.gif?ep=123"
        ... )
        'Episode description here.<img src="https://analytics.example.com/pixel.gif?ep=123" width="1" height="1" alt="" />'
    """
    if not description:
        description = ""
    if not pixel_url:
        raise ValueError("pixel_url is required")

    # Escape the URL for HTML attribute
    safe_url = _escape_xml(pixel_url)

    # Create tracking pixel HTML
    pixel_html = f'<img src="{safe_url}" width="1" height="1" alt="" />'

    return f"{description}{pixel_html}"
