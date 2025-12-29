"""Batch processing module for Podify podcast generation system.

This module handles batch and scheduled podcast generation including:
- Newsletter-to-podcast pipeline
- RSS feed monitoring
- Batch content processing
- Series management
- Queue management
- Scheduled generation
- CLI functions
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Literal, Optional
from uuid import uuid4

import anthropic
import feedparser
import httpx

from src.models import PodcastConfig, PodcastEpisode, PodcastScript, SourceContent

# Configure logging
logger = logging.getLogger(__name__)


# =============================================================================
# Newsletter Detection Patterns
# =============================================================================

NEWSLETTER_PATTERNS = {
    "substack": r"(substack\.com|\.substack\.)",
    "mailchimp": r"(mailchimp\.com|campaign-archive)",
    "convertkit": r"convertkit\.com",
    "buttondown": r"buttondown\.email",
    "revue": r"(getrevue\.co|revue\.email)",
    "ghost": r"ghost\.io",
    "beehiiv": r"beehiiv\.com",
}


def detect_newsletter_format(content: str, url: str = "") -> Optional[str]:
    """Detect the newsletter format from content or URL.

    Args:
        content: The newsletter content or HTML.
        url: The source URL if available.

    Returns:
        The detected newsletter platform name or None.
    """
    combined = f"{url} {content[:1000]}"

    for platform, pattern in NEWSLETTER_PATTERNS.items():
        if re.search(pattern, combined, re.IGNORECASE):
            return platform

    # Check for common newsletter indicators
    newsletter_indicators = [
        r"unsubscribe",
        r"view in browser",
        r"email preferences",
        r"newsletter",
        r"weekly digest",
    ]

    indicator_count = sum(
        1 for indicator in newsletter_indicators
        if re.search(indicator, content, re.IGNORECASE)
    )

    if indicator_count >= 2:
        return "generic_newsletter"

    return None


# =============================================================================
# Newsletter-to-Podcast Pipeline
# =============================================================================


def process_newsletter(
    url_or_content: str,
    config: PodcastConfig = None,
    client: anthropic.Anthropic = None,
) -> PodcastEpisode:
    """Process a newsletter into a podcast episode.

    Optimized for recurring newsletter conversion with consistent intro/outro
    and auto-detection of newsletter format.

    Args:
        url_or_content: Either a URL to fetch or raw newsletter content.
        config: Podcast configuration. If None, uses newsletter-optimized defaults.
        client: Anthropic client for script generation. If None, creates one.

    Returns:
        A generated PodcastEpisode.

    Raises:
        ValueError: If content cannot be fetched or processed.
    """
    if client is None:
        client = anthropic.Anthropic()

    # Default config optimized for newsletters
    if config is None:
        config = PodcastConfig(
            style="News_Brief",
            target_duration_minutes=10,
            tone="Professional",
            audience_level="Informed",
            include_intro=True,
            include_outro=True,
            music_style="Subtle",
        )

    # Fetch content if URL provided
    if url_or_content.startswith(("http://", "https://")):
        content = _fetch_url_content(url_or_content)
        source_url = url_or_content
    else:
        content = url_or_content
        source_url = ""

    # Detect newsletter format
    newsletter_format = detect_newsletter_format(content, source_url)
    logger.info(f"Detected newsletter format: {newsletter_format or 'unknown'}")

    # Clean and extract newsletter content
    cleaned_content = _clean_newsletter_content(content, newsletter_format)

    # Extract title from content
    title = _extract_newsletter_title(cleaned_content, source_url)

    # Create source content
    word_count = len(cleaned_content.split())
    source = SourceContent(
        title=title,
        source_type="URL" if source_url else "Text",
        original_text=content,
        cleaned_text=cleaned_content,
        word_count=word_count,
        estimated_read_time=max(1, word_count // 200),
        metadata={"url": source_url} if source_url else {},
        key_topics=[],
    )

    # Generate script using Claude
    script = _generate_newsletter_script(source, config, client)

    # Create episode (audio generation would be done by audio module)
    episode = PodcastEpisode(
        script_id=script.id,
        title=f"Newsletter: {title}",
        description=script.description,
        show_notes=f"Based on newsletter: {title}\n\n{script.description}",
        audio_filepath="",  # To be filled by audio generation
        duration_seconds=script.total_duration_estimate,
        chapters=[],
        publish_date=datetime.now(),
        rss_metadata={
            "newsletter_format": newsletter_format,
            "source_url": source_url,
        },
    )

    return episode


def _fetch_url_content(url: str) -> str:
    """Fetch content from a URL."""
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as http_client:
            response = http_client.get(url)
            response.raise_for_status()
            return response.text
    except httpx.HTTPError as e:
        raise ValueError(f"Failed to fetch URL {url}: {e}")


def _clean_newsletter_content(content: str, format_type: Optional[str]) -> str:
    """Clean newsletter content for podcast script generation."""
    from bs4 import BeautifulSoup

    # Parse HTML
    soup = BeautifulSoup(content, "html.parser")

    # Remove unwanted elements
    for element in soup.find_all(["script", "style", "nav", "footer", "header"]):
        element.decompose()

    # Remove unsubscribe links and email preference sections
    for element in soup.find_all(string=re.compile(
        r"(unsubscribe|view in browser|email preferences|manage subscription)",
        re.IGNORECASE
    )):
        if element.parent:
            element.parent.decompose()

    # Extract text
    text = soup.get_text(separator="\n", strip=True)

    # Clean up whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


def _extract_newsletter_title(content: str, url: str = "") -> str:
    """Extract title from newsletter content."""
    # Try to find title in first few lines
    lines = content.split("\n")[:10]

    for line in lines:
        line = line.strip()
        if 20 <= len(line) <= 150 and not line.startswith(("http", "www")):
            return line

    # Fallback to URL-based title
    if url:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        path = parsed.path.strip("/").split("/")[-1]
        if path:
            return path.replace("-", " ").replace("_", " ").title()

    return f"Newsletter - {datetime.now().strftime('%Y-%m-%d')}"


def _generate_newsletter_script(
    source: SourceContent,
    config: PodcastConfig,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """Generate a podcast script from newsletter content using Claude."""
    prompt = f"""Transform this newsletter content into an engaging podcast script.

Newsletter Title: {source.title}
Content:
{source.cleaned_text[:8000]}

Requirements:
- Style: {config.style}
- Duration: approximately {config.target_duration_minutes} minutes
- Tone: {config.tone}
- Audience: {config.audience_level}
- Include intro: {config.include_intro}
- Include outro: {config.include_outro}

For a newsletter podcast, maintain a consistent format:
1. Brief, recognizable intro
2. Headlines/key points summary
3. Deep dive into main topics
4. Takeaways and conclusion
5. Brief outro with call-to-action

Output a conversational script that sounds natural when read aloud.
Focus on the key insights and make the content engaging for listeners.
"""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    script_text = message.content[0].text

    # Estimate duration (roughly 150 words per minute)
    word_count = len(script_text.split())
    duration_seconds = (word_count / 150) * 60

    script = PodcastScript(
        source_id=source.id,
        config=config,
        title=source.title,
        description=f"Newsletter podcast: {source.title}",
        segments=[],  # Segments would be parsed from script_text
        total_duration_estimate=duration_seconds,
    )

    return script


# =============================================================================
# RSS Feed Monitoring
# =============================================================================


class RSSMonitor:
    """Monitor an RSS feed for new items and trigger callbacks."""

    def __init__(
        self,
        rss_url: str,
        callback: Callable,
        check_interval: int = 3600,
    ):
        """Initialize the RSS monitor.

        Args:
            rss_url: URL of the RSS feed to monitor.
            callback: Function to call when new items are found.
                     Signature: callback(items: list[dict]) -> None
            check_interval: Seconds between checks (default: 1 hour).
        """
        self.rss_url = rss_url
        self.callback = callback
        self.check_interval = check_interval
        self._last_check: Optional[datetime] = None
        self._seen_ids: set[str] = set()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        logger.info(f"RSSMonitor initialized for {rss_url}")

    def start(self) -> None:
        """Start monitoring the RSS feed in a background thread."""
        with self._lock:
            if self._running:
                logger.warning("RSSMonitor is already running")
                return

            self._running = True
            self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self._thread.start()
            logger.info(f"Started RSS monitoring for {self.rss_url}")

    def stop(self) -> None:
        """Stop monitoring the RSS feed."""
        with self._lock:
            self._running = False
            if self._thread:
                self._thread.join(timeout=5.0)
                self._thread = None
            logger.info(f"Stopped RSS monitoring for {self.rss_url}")

    def get_new_items(self) -> list[dict]:
        """Get new feed items since the last check.

        Returns:
            List of new feed item dictionaries.
        """
        try:
            feed = feedparser.parse(self.rss_url)

            if feed.bozo and not feed.entries:
                logger.error(f"Failed to parse RSS feed: {feed.bozo_exception}")
                return []

            new_items = []
            for entry in feed.entries:
                item_id = self._get_item_id(entry)

                if item_id not in self._seen_ids:
                    self._seen_ids.add(item_id)
                    new_items.append({
                        "id": item_id,
                        "title": entry.get("title", ""),
                        "link": entry.get("link", ""),
                        "summary": entry.get("summary", ""),
                        "published": entry.get("published", ""),
                        "author": entry.get("author", ""),
                    })

            self._last_check = datetime.now()
            return new_items

        except Exception as e:
            logger.error(f"Error fetching RSS feed: {e}")
            return []

    def _get_item_id(self, entry: dict) -> str:
        """Generate a unique ID for a feed entry."""
        # Try to use the entry's ID or GUID
        if hasattr(entry, "id") and entry.id:
            return entry.id
        if hasattr(entry, "guid") and entry.guid:
            return entry.guid

        # Fall back to hashing title + link
        content = f"{entry.get('title', '')}{entry.get('link', '')}"
        return hashlib.md5(content.encode()).hexdigest()

    def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        # Initial fetch to populate seen IDs
        self.get_new_items()

        while self._running:
            time.sleep(self.check_interval)

            if not self._running:
                break

            new_items = self.get_new_items()

            if new_items:
                logger.info(f"Found {len(new_items)} new RSS items")
                try:
                    self.callback(new_items)
                except Exception as e:
                    logger.error(f"Callback error: {e}")


def monitor_feed(
    rss_url: str,
    output_dir: str,
    config: PodcastConfig = None,
) -> RSSMonitor:
    """Create a monitor that auto-generates podcasts from new RSS items.

    Args:
        rss_url: URL of the RSS feed to monitor.
        output_dir: Directory to save generated podcasts.
        config: Podcast configuration to use.

    Returns:
        A configured and started RSSMonitor instance.
    """
    os.makedirs(output_dir, exist_ok=True)

    if config is None:
        config = PodcastConfig(
            style="News_Brief",
            target_duration_minutes=10,
            tone="Professional",
            audience_level="Informed",
        )

    def on_new_items(items: list[dict]) -> None:
        """Process new RSS items into podcasts."""
        for item in items:
            try:
                link = item.get("link", "")
                if link:
                    episode = process_newsletter(link, config)
                    logger.info(f"Generated podcast for: {item.get('title', 'Unknown')}")
            except Exception as e:
                logger.error(f"Failed to process RSS item: {e}")

    monitor = RSSMonitor(rss_url, on_new_items)
    monitor.start()

    return monitor


# =============================================================================
# Batch Job and Processing
# =============================================================================


@dataclass
class BatchJob:
    """Represents a batch processing job."""

    id: str = field(default_factory=lambda: str(uuid4()))
    sources: list[str] = field(default_factory=list)
    config: PodcastConfig = None
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    progress: float = 0.0
    results: list[PodcastEpisode] = field(default_factory=list)
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "sources": self.sources,
            "config": self.config.model_dump() if self.config else None,
            "status": self.status,
            "progress": self.progress,
            "results": [ep.model_dump() for ep in self.results],
            "error": self.error,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BatchJob":
        """Create from dictionary."""
        job = cls(
            id=data["id"],
            sources=data["sources"],
            config=PodcastConfig(**data["config"]) if data["config"] else None,
            status=data["status"],
            progress=data["progress"],
            error=data.get("error"),
            created_at=datetime.fromisoformat(data["created_at"]),
        )
        job.results = [PodcastEpisode(**ep) for ep in data.get("results", [])]
        return job


def process_batch(
    sources: list[str],
    config: PodcastConfig,
    output_dir: str = "outputs/podcasts",
    parallel_scripts: bool = True,
    progress_callback: Callable[[float, str], None] = None,
) -> list[PodcastEpisode]:
    """Process multiple sources into podcast episodes.

    Uses parallel script generation (Claude handles concurrent requests well)
    and sequential TTS (to respect API rate limits).

    Args:
        sources: List of source URLs or content strings.
        config: Podcast configuration to use for all episodes.
        output_dir: Directory to save output files.
        parallel_scripts: Whether to generate scripts in parallel.
        progress_callback: Optional callback for progress updates.
                          Signature: callback(progress: float, message: str)

    Returns:
        List of generated PodcastEpisode objects.
    """
    os.makedirs(output_dir, exist_ok=True)

    episodes: list[PodcastEpisode] = []
    total = len(sources)

    def report_progress(current: int, message: str = ""):
        if progress_callback:
            progress = current / total if total > 0 else 1.0
            progress_callback(progress, message)

    # Phase 1: Generate scripts (can be parallel)
    if parallel_scripts and len(sources) > 1:
        logger.info(f"Generating {total} scripts in parallel")
        scripts_and_sources = []

        with ThreadPoolExecutor(max_workers=min(5, total)) as executor:
            future_to_source = {
                executor.submit(_generate_script_for_source, src, config): src
                for src in sources
            }

            completed = 0
            for future in as_completed(future_to_source):
                source = future_to_source[future]
                completed += 1

                try:
                    script = future.result()
                    scripts_and_sources.append((script, source))
                    report_progress(completed * 0.5, f"Script {completed}/{total} generated")
                except Exception as e:
                    logger.error(f"Failed to generate script for {source}: {e}")
    else:
        # Sequential script generation
        logger.info(f"Generating {total} scripts sequentially")
        scripts_and_sources = []

        for i, source in enumerate(sources):
            try:
                script = _generate_script_for_source(source, config)
                scripts_and_sources.append((script, source))
                report_progress((i + 1) * 0.5 / total, f"Script {i + 1}/{total} generated")
            except Exception as e:
                logger.error(f"Failed to generate script for {source}: {e}")

    # Phase 2: Generate audio (sequential to respect rate limits)
    logger.info(f"Generating audio for {len(scripts_and_sources)} scripts")

    for i, (script, source) in enumerate(scripts_and_sources):
        try:
            # Audio generation would be handled by audio module
            # For now, create episode with placeholder
            episode = PodcastEpisode(
                script_id=script.id,
                title=script.title,
                description=script.description,
                show_notes=f"Generated from: {source[:100]}",
                audio_filepath=os.path.join(output_dir, f"{script.id}.mp3"),
                duration_seconds=script.total_duration_estimate,
                chapters=[],
                publish_date=datetime.now(),
            )
            episodes.append(episode)

            progress = 0.5 + ((i + 1) / len(scripts_and_sources)) * 0.5
            report_progress(progress, f"Episode {i + 1}/{len(scripts_and_sources)} created")

        except Exception as e:
            logger.error(f"Failed to create episode for {script.title}: {e}")

    logger.info(f"Batch processing complete: {len(episodes)} episodes created")
    return episodes


def _generate_script_for_source(source: str, config: PodcastConfig) -> PodcastScript:
    """Generate a script for a single source."""
    # Use the newsletter processor for URLs, or create content directly
    if source.startswith(("http://", "https://")):
        content = _fetch_url_content(source)
        title = _extract_newsletter_title(content, source)
    else:
        content = source
        title = content[:50].strip() + "..." if len(content) > 50 else content.strip()

    word_count = len(content.split())
    source_content = SourceContent(
        title=title,
        source_type="URL" if source.startswith("http") else "Text",
        original_text=source,
        cleaned_text=content,
        word_count=word_count,
        estimated_read_time=max(1, word_count // 200),
    )

    client = anthropic.Anthropic()
    return _generate_newsletter_script(source_content, config, client)


# =============================================================================
# Series Management
# =============================================================================


@dataclass
class PodcastSeries:
    """Represents a podcast series with episodes and branding."""

    name: str
    config: PodcastConfig
    episodes: list[PodcastEpisode] = field(default_factory=list)
    branding: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "config": self.config.model_dump(),
            "episodes": [ep.model_dump() for ep in self.episodes],
            "branding": self.branding,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PodcastSeries":
        """Create from dictionary."""
        series = cls(
            id=data["id"],
            name=data["name"],
            config=PodcastConfig(**data["config"]),
            branding=data.get("branding", {}),
            created_at=datetime.fromisoformat(data["created_at"]),
        )
        series.episodes = [PodcastEpisode(**ep) for ep in data.get("episodes", [])]
        return series


def create_series(
    name: str,
    config: PodcastConfig,
    branding: dict = None,
) -> PodcastSeries:
    """Create a new podcast series.

    Args:
        name: Name of the series.
        config: Default configuration for episodes in this series.
        branding: Optional branding dictionary with keys:
                 - intro_text: Custom intro text
                 - outro_text: Custom outro text
                 - music_paths: Dict of music file paths (intro, outro, transition)

    Returns:
        A new PodcastSeries instance.
    """
    if branding is None:
        branding = {
            "intro_text": f"Welcome to {name}",
            "outro_text": f"Thank you for listening to {name}",
            "music_paths": {},
        }

    series = PodcastSeries(
        name=name,
        config=config,
        branding=branding,
    )

    logger.info(f"Created podcast series: {name}")
    return series


def add_episode_to_series(
    series: PodcastSeries,
    episode: PodcastEpisode,
) -> PodcastSeries:
    """Add an episode to a series.

    Args:
        series: The series to add to.
        episode: The episode to add.

    Returns:
        The updated series.
    """
    series.episodes.append(episode)
    logger.info(f"Added episode '{episode.title}' to series '{series.name}'")
    return series


def save_series(series: PodcastSeries, filepath: str) -> None:
    """Save a series to a JSON file.

    Args:
        series: The series to save.
        filepath: Path to save the JSON file.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(series.to_dict(), f, indent=2, default=str)

    logger.info(f"Saved series '{series.name}' to {filepath}")


def load_series(filepath: str) -> PodcastSeries:
    """Load a series from a JSON file.

    Args:
        filepath: Path to the JSON file.

    Returns:
        The loaded PodcastSeries.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file is invalid.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    series = PodcastSeries.from_dict(data)
    logger.info(f"Loaded series '{series.name}' from {filepath}")
    return series


# =============================================================================
# Queue Management
# =============================================================================


class JobQueue:
    """Thread-safe job queue for batch processing."""

    def __init__(self):
        """Initialize the job queue."""
        self._jobs: dict[str, BatchJob] = {}
        self._priority_queue: list[tuple[int, str]] = []  # (priority, job_id)
        self._lock = threading.Lock()
        self._processing = False
        self._processor_thread: Optional[threading.Thread] = None

    def add_job(
        self,
        source: str,
        config: PodcastConfig,
        priority: int = 0,
    ) -> str:
        """Add a job to the queue.

        Args:
            source: Source URL or content to process.
            config: Podcast configuration.
            priority: Job priority (higher = processed first).

        Returns:
            The job ID.
        """
        with self._lock:
            job = BatchJob(sources=[source], config=config)
            self._jobs[job.id] = job
            self._priority_queue.append((priority, job.id))
            self._priority_queue.sort(key=lambda x: -x[0])  # Sort by priority descending

            logger.info(f"Added job {job.id} with priority {priority}")
            return job.id

    def get_job_status(self, job_id: str) -> Optional[BatchJob]:
        """Get the status of a job.

        Args:
            job_id: The job ID.

        Returns:
            The BatchJob or None if not found.
        """
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a pending job.

        Args:
            job_id: The job ID to cancel.

        Returns:
            True if cancelled, False if not found or already running.
        """
        with self._lock:
            job = self._jobs.get(job_id)

            if not job:
                return False

            if job.status != "pending":
                return False

            job.status = "failed"
            job.error = "Cancelled by user"

            # Remove from priority queue
            self._priority_queue = [
                (p, jid) for p, jid in self._priority_queue if jid != job_id
            ]

            logger.info(f"Cancelled job {job_id}")
            return True

    def get_pending_jobs(self) -> list[BatchJob]:
        """Get all pending jobs in priority order.

        Returns:
            List of pending BatchJob objects.
        """
        with self._lock:
            pending = []
            for _, job_id in self._priority_queue:
                job = self._jobs.get(job_id)
                if job and job.status == "pending":
                    pending.append(job)
            return pending

    def process_queue(self) -> None:
        """Process all jobs in the queue in priority order."""
        while True:
            # Get next pending job
            with self._lock:
                next_job = None
                for _, job_id in self._priority_queue:
                    job = self._jobs.get(job_id)
                    if job and job.status == "pending":
                        next_job = job
                        break

                if not next_job:
                    break

                next_job.status = "running"

            # Process the job outside the lock
            try:
                logger.info(f"Processing job {next_job.id}")

                def progress_callback(progress: float, message: str):
                    next_job.progress = progress

                episodes = process_batch(
                    sources=next_job.sources,
                    config=next_job.config,
                    progress_callback=progress_callback,
                )

                with self._lock:
                    next_job.results = episodes
                    next_job.status = "completed"
                    next_job.progress = 1.0

                logger.info(f"Completed job {next_job.id}")

            except Exception as e:
                with self._lock:
                    next_job.status = "failed"
                    next_job.error = str(e)

                logger.error(f"Job {next_job.id} failed: {e}")

    def start_processing(self) -> None:
        """Start processing jobs in a background thread."""
        with self._lock:
            if self._processing:
                return

            self._processing = True
            self._processor_thread = threading.Thread(
                target=self._processing_loop,
                daemon=True,
            )
            self._processor_thread.start()

    def stop_processing(self) -> None:
        """Stop the background processing thread."""
        with self._lock:
            self._processing = False
            if self._processor_thread:
                self._processor_thread.join(timeout=5.0)
                self._processor_thread = None

    def _processing_loop(self) -> None:
        """Background processing loop."""
        while self._processing:
            self.process_queue()
            time.sleep(1.0)  # Check for new jobs every second


# =============================================================================
# Scheduled Generation
# =============================================================================


@dataclass
class ScheduledJob:
    """Represents a scheduled podcast generation job."""

    source: str
    config: PodcastConfig
    schedule: str  # Cron-like format: "0 8 * * *" for daily at 8am
    enabled: bool = True
    id: str = field(default_factory=lambda: str(uuid4()))
    last_run: Optional[datetime] = None
    next_run: Optional[datetime] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "source": self.source,
            "config": self.config.model_dump(),
            "schedule": self.schedule,
            "enabled": self.enabled,
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "next_run": self.next_run.isoformat() if self.next_run else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScheduledJob":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            source=data["source"],
            config=PodcastConfig(**data["config"]),
            schedule=data["schedule"],
            enabled=data.get("enabled", True),
            last_run=datetime.fromisoformat(data["last_run"]) if data.get("last_run") else None,
            next_run=datetime.fromisoformat(data["next_run"]) if data.get("next_run") else None,
        )


class Scheduler:
    """Scheduler for automated podcast generation."""

    def __init__(self):
        """Initialize the scheduler."""
        self._jobs: dict[str, ScheduledJob] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def add_scheduled_job(self, job: ScheduledJob) -> str:
        """Add a scheduled job.

        Args:
            job: The ScheduledJob to add.

        Returns:
            The job ID.
        """
        with self._lock:
            job.next_run = self._calculate_next_run(job.schedule)
            self._jobs[job.id] = job
            logger.info(f"Added scheduled job {job.id}: {job.schedule}")
            return job.id

    def remove_scheduled_job(self, job_id: str) -> bool:
        """Remove a scheduled job.

        Args:
            job_id: The job ID to remove.

        Returns:
            True if removed, False if not found.
        """
        with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                logger.info(f"Removed scheduled job {job_id}")
                return True
            return False

    def list_scheduled_jobs(self) -> list[ScheduledJob]:
        """List all scheduled jobs.

        Returns:
            List of ScheduledJob objects.
        """
        with self._lock:
            return list(self._jobs.values())

    def start(self) -> None:
        """Start the scheduler."""
        with self._lock:
            if self._running:
                logger.warning("Scheduler is already running")
                return

            self._running = True
            self._thread = threading.Thread(target=self._scheduler_loop, daemon=True)
            self._thread.start()
            logger.info("Scheduler started")

    def stop(self) -> None:
        """Stop the scheduler."""
        with self._lock:
            self._running = False
            if self._thread:
                self._thread.join(timeout=5.0)
                self._thread = None
            logger.info("Scheduler stopped")

    def _scheduler_loop(self) -> None:
        """Main scheduler loop."""
        while self._running:
            now = datetime.now()

            with self._lock:
                jobs_to_run = []
                for job in self._jobs.values():
                    if job.enabled and job.next_run and job.next_run <= now:
                        jobs_to_run.append(job)

            for job in jobs_to_run:
                try:
                    logger.info(f"Running scheduled job {job.id}")
                    episode = process_newsletter(job.source, job.config)

                    with self._lock:
                        job.last_run = now
                        job.next_run = self._calculate_next_run(job.schedule)

                    logger.info(f"Scheduled job {job.id} completed")

                except Exception as e:
                    logger.error(f"Scheduled job {job.id} failed: {e}")

                    with self._lock:
                        job.next_run = self._calculate_next_run(job.schedule)

            # Check every minute
            time.sleep(60)

    def _calculate_next_run(self, schedule: str) -> datetime:
        """Calculate the next run time from a cron-like schedule.

        Simple implementation supporting:
        - "0 8 * * *" = daily at 8:00 AM
        - "0 */2 * * *" = every 2 hours
        - "*/30 * * * *" = every 30 minutes

        Args:
            schedule: Cron-like schedule string.

        Returns:
            The next datetime to run.
        """
        parts = schedule.split()
        if len(parts) != 5:
            # Default to 1 hour from now if invalid
            return datetime.now().replace(second=0, microsecond=0) + \
                   __import__("datetime").timedelta(hours=1)

        minute, hour, day, month, weekday = parts
        now = datetime.now()

        # Simple parsing for common patterns
        next_time = now.replace(second=0, microsecond=0)

        # Handle minute
        if minute.startswith("*/"):
            interval = int(minute[2:])
            minutes_until = interval - (now.minute % interval)
            if minutes_until == interval:
                minutes_until = 0
            next_time = next_time + __import__("datetime").timedelta(minutes=minutes_until)
        elif minute.isdigit():
            target_minute = int(minute)
            if now.minute >= target_minute:
                next_time = next_time + __import__("datetime").timedelta(hours=1)
            next_time = next_time.replace(minute=target_minute)

        # Handle hour
        if hour.startswith("*/"):
            interval = int(hour[2:])
            hours_until = interval - (now.hour % interval)
            if hours_until == interval:
                hours_until = 0
            if hours_until > 0:
                next_time = next_time.replace(hour=(now.hour + hours_until) % 24)
                if now.hour + hours_until >= 24:
                    next_time = next_time + __import__("datetime").timedelta(days=1)
        elif hour.isdigit():
            target_hour = int(hour)
            if now.hour > target_hour or (now.hour == target_hour and now.minute >= int(minute) if minute.isdigit() else False):
                next_time = next_time + __import__("datetime").timedelta(days=1)
            next_time = next_time.replace(hour=target_hour)

        return next_time


# =============================================================================
# CLI Functions
# =============================================================================


def cli_generate(
    source: str,
    style: str,
    duration: int,
    output: str,
) -> str:
    """CLI function to generate a single podcast.

    Args:
        source: Source URL or file path.
        style: Podcast style (e.g., "News_Brief", "Conversation").
        duration: Target duration in minutes.
        output: Output file path.

    Returns:
        Path to the generated audio file.
    """
    # Validate and create config
    valid_styles = ["Solo_Explainer", "Interview", "Conversation",
                    "News_Brief", "Deep_Dive", "Story"]

    if style not in valid_styles:
        raise ValueError(f"Invalid style '{style}'. Valid styles: {valid_styles}")

    valid_durations = [5, 10, 15, 30, 60]
    if duration not in valid_durations:
        raise ValueError(f"Invalid duration {duration}. Valid durations: {valid_durations}")

    config = PodcastConfig(
        style=style,
        target_duration_minutes=duration,
        tone="Professional",
        audience_level="Informed",
    )

    # Process the source
    logger.info(f"Generating podcast from: {source}")

    if source.startswith(("http://", "https://")):
        episode = process_newsletter(source, config)
    else:
        # Assume it's a file path
        if os.path.exists(source):
            with open(source, "r", encoding="utf-8") as f:
                content = f.read()
            episode = process_newsletter(content, config)
        else:
            raise FileNotFoundError(f"Source file not found: {source}")

    # Output path would be used by audio generation
    output_dir = os.path.dirname(output) or "."
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Generated podcast: {episode.title}")
    return output


def cli_batch(
    folder: str,
    config_file: str,
) -> list[str]:
    """CLI function to process a batch of files.

    Args:
        folder: Folder containing source files.
        config_file: Path to JSON config file.

    Returns:
        List of generated audio file paths.
    """
    # Load config
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with open(config_file, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    config = PodcastConfig(**config_data)

    # Find source files
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Not a directory: {folder}")

    sources = []
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        if os.path.isfile(filepath):
            # Read text-based files
            if filename.endswith((".txt", ".md", ".html")):
                with open(filepath, "r", encoding="utf-8") as f:
                    sources.append(f.read())

    if not sources:
        raise ValueError(f"No valid source files found in {folder}")

    logger.info(f"Processing {len(sources)} files from {folder}")

    # Process batch
    output_dir = os.path.join(folder, "output")
    episodes = process_batch(sources, config, output_dir)

    return [ep.audio_filepath for ep in episodes]


def cli_monitor(
    rss_url: str,
    output: str,
) -> None:
    """CLI function to start RSS feed monitoring.

    Args:
        rss_url: RSS feed URL to monitor.
        output: Output directory for generated podcasts.

    Note:
        This function blocks until interrupted.
    """
    logger.info(f"Starting RSS monitor for: {rss_url}")
    logger.info(f"Output directory: {output}")

    monitor = monitor_feed(rss_url, output)

    try:
        # Keep running until interrupted
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        logger.info("Stopping RSS monitor...")
        monitor.stop()
        logger.info("Monitor stopped")
