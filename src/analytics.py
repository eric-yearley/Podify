"""
Analytics module for Podify podcast generation system.

Tracks usage, costs, and provides insights for podcast production.
"""

import csv
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from src.models import PodcastScript

# ============================================================================
# Constants
# ============================================================================

ANALYTICS_BASE_DIR = Path("data/analytics")
ANALYTICS_FILE = ANALYTICS_BASE_DIR / "analytics.json"
EPISODES_DIR = ANALYTICS_BASE_DIR / "episodes"

# Cost estimates per 1K tokens/characters
CLAUDE_COST_PER_1K_TOKENS = 0.015  # Average for Claude API
OPENAI_TTS_COST_PER_1K_CHARS = 0.015
ELEVENLABS_TTS_COST_PER_1K_CHARS = 0.30

# Flesch-Kincaid constants
FLESCH_KINCAID_BASE = 206.835
FLESCH_KINCAID_WORD_FACTOR = 1.015
FLESCH_KINCAID_SYLLABLE_FACTOR = 84.6

# Common technical terms for density calculation
TECHNICAL_TERMS = {
    "algorithm", "api", "architecture", "authentication", "backend",
    "bandwidth", "blockchain", "cache", "cloud", "compiler", "cpu",
    "cryptocurrency", "database", "debugging", "deployment", "docker",
    "encryption", "endpoint", "framework", "frontend", "gpu", "http",
    "infrastructure", "interface", "javascript", "kubernetes", "latency",
    "machine learning", "microservice", "neural network", "optimization",
    "protocol", "python", "quantum", "repository", "runtime", "scalability",
    "sdk", "server", "sql", "ssl", "tcp", "terraform", "throughput",
    "typescript", "virtualization", "webhook", "yaml"
}


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class EpisodeStats:
    """Statistics for a single episode production."""
    episode_id: str
    created_at: datetime
    source_word_count: int
    script_word_count: int
    audio_duration_seconds: float
    tts_provider: str
    tts_cost: float
    claude_cost: float
    total_cost: float
    generation_time_seconds: float
    style: str

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        data['created_at'] = self.created_at.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'EpisodeStats':
        """Create from dictionary."""
        data = data.copy()
        if isinstance(data.get('created_at'), str):
            data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)


@dataclass
class ContentComplexity:
    """Content complexity analysis results."""
    reading_level: str  # e.g., "Grade 8", "College"
    flesch_kincaid_score: float
    technical_term_density: float
    avg_sentence_length: float
    topic_distribution: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'ContentComplexity':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class AudioMetrics:
    """Audio analysis metrics."""
    duration_seconds: float
    speaking_pace_wpm: float
    silence_percentage: float
    speaker_distribution: dict = field(default_factory=dict)  # % time per speaker
    loudness_lufs: float = -16.0  # Default broadcast standard

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'AudioMetrics':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class UsageStats:
    """Usage statistics for a time period."""
    period: str  # day/week/month
    episodes_created: int
    total_audio_minutes: float
    total_cost: float
    styles_used: dict = field(default_factory=dict)  # style -> count
    voices_used: dict = field(default_factory=dict)  # voice -> count

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'UsageStats':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class CostBreakdown:
    """Cost breakdown by service for a time period."""
    period: str
    claude_api: float
    openai_tts: float
    elevenlabs_tts: float
    total: float

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'CostBreakdown':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class QualityScore:
    """Quality assessment for an episode."""
    script_quality: float  # 0-100
    audio_quality: float  # 0-100
    overall_score: float  # 0-100
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'QualityScore':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class DashboardStats:
    """Summary statistics for dashboard display."""
    total_episodes: int
    total_audio_hours: float
    total_cost: float
    avg_episode_duration: float
    most_used_style: str
    most_used_voice: str
    recent_episodes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'DashboardStats':
        """Create from dictionary."""
        return cls(**data)


# ============================================================================
# Storage Utilities
# ============================================================================

def _ensure_analytics_dirs() -> None:
    """Ensure analytics directories exist."""
    ANALYTICS_BASE_DIR.mkdir(parents=True, exist_ok=True)
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)


def _load_analytics_file() -> dict:
    """Load the main analytics JSON file."""
    _ensure_analytics_dirs()
    if not ANALYTICS_FILE.exists():
        return {
            "aggregate": {
                "total_episodes": 0,
                "total_audio_seconds": 0.0,
                "total_cost": 0.0,
                "styles_used": {},
                "voices_used": {},
                "tts_providers_used": {}
            },
            "last_updated": datetime.now().isoformat()
        }
    try:
        with open(ANALYTICS_FILE, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return {
            "aggregate": {
                "total_episodes": 0,
                "total_audio_seconds": 0.0,
                "total_cost": 0.0,
                "styles_used": {},
                "voices_used": {},
                "tts_providers_used": {}
            },
            "last_updated": datetime.now().isoformat()
        }


def _save_analytics_file(data: dict) -> None:
    """Save the main analytics JSON file."""
    _ensure_analytics_dirs()
    data["last_updated"] = datetime.now().isoformat()
    with open(ANALYTICS_FILE, 'w') as f:
        json.dump(data, f, indent=2)


def _load_episode_analytics(episode_id: str) -> Optional[dict]:
    """Load analytics for a specific episode."""
    _ensure_analytics_dirs()
    episode_file = EPISODES_DIR / f"{episode_id}.json"
    if not episode_file.exists():
        return None
    try:
        with open(episode_file, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def _save_episode_analytics(episode_id: str, data: dict) -> None:
    """Save analytics for a specific episode."""
    _ensure_analytics_dirs()
    episode_file = EPISODES_DIR / f"{episode_id}.json"
    with open(episode_file, 'w') as f:
        json.dump(data, f, indent=2)


def _get_all_episode_files() -> list[Path]:
    """Get all episode analytics files."""
    _ensure_analytics_dirs()
    return list(EPISODES_DIR.glob("*.json"))


# ============================================================================
# Text Analysis Utilities
# ============================================================================

def _count_syllables(word: str) -> int:
    """Estimate syllable count for a word."""
    word = word.lower().strip()
    if not word:
        return 0

    # Remove trailing 'e'
    if word.endswith('e') and len(word) > 2:
        word = word[:-1]

    # Count vowel groups
    vowels = "aeiouy"
    count = 0
    prev_is_vowel = False

    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_is_vowel:
            count += 1
        prev_is_vowel = is_vowel

    return max(1, count)


def _count_sentences(text: str) -> int:
    """Count sentences in text."""
    # Split by sentence-ending punctuation
    sentences = re.split(r'[.!?]+', text)
    return len([s for s in sentences if s.strip()])


def _calculate_flesch_kincaid_score(text: str) -> float:
    """Calculate Flesch-Kincaid readability score."""
    words = text.split()
    word_count = len(words)

    if word_count == 0:
        return 0.0

    sentence_count = max(1, _count_sentences(text))
    syllable_count = sum(_count_syllables(word) for word in words)

    # Flesch Reading Ease formula
    score = (
        FLESCH_KINCAID_BASE
        - (FLESCH_KINCAID_WORD_FACTOR * (word_count / sentence_count))
        - (FLESCH_KINCAID_SYLLABLE_FACTOR * (syllable_count / word_count))
    )

    return max(0.0, min(100.0, score))


def _score_to_reading_level(score: float) -> str:
    """Convert Flesch-Kincaid score to reading level."""
    if score >= 90:
        return "Grade 5"
    elif score >= 80:
        return "Grade 6"
    elif score >= 70:
        return "Grade 7"
    elif score >= 60:
        return "Grade 8-9"
    elif score >= 50:
        return "Grade 10-12"
    elif score >= 30:
        return "College"
    else:
        return "Graduate"


def _calculate_technical_density(text: str) -> float:
    """Calculate density of technical terms in text."""
    words = text.lower().split()
    word_count = len(words)

    if word_count == 0:
        return 0.0

    # Count technical terms (including multi-word terms)
    text_lower = text.lower()
    technical_count = 0

    for term in TECHNICAL_TERMS:
        if " " in term:
            technical_count += text_lower.count(term)
        else:
            technical_count += words.count(term)

    return technical_count / word_count


def _extract_topic_distribution(text: str) -> dict[str, float]:
    """Extract topic distribution from text using keyword matching."""
    text_lower = text.lower()
    word_count = len(text.split())

    if word_count == 0:
        return {}

    # Topic keyword mappings
    topic_keywords = {
        "technology": ["software", "app", "digital", "computer", "tech", "code", "program"],
        "science": ["research", "study", "experiment", "theory", "hypothesis", "data"],
        "business": ["company", "market", "revenue", "profit", "strategy", "growth"],
        "health": ["medical", "health", "treatment", "patient", "doctor", "disease"],
        "education": ["learn", "teach", "student", "school", "course", "training"],
        "entertainment": ["movie", "music", "game", "show", "artist", "creative"],
    }

    topic_scores = {}
    for topic, keywords in topic_keywords.items():
        count = sum(text_lower.count(keyword) for keyword in keywords)
        if count > 0:
            topic_scores[topic] = count / word_count

    # Normalize to percentages
    total = sum(topic_scores.values())
    if total > 0:
        topic_scores = {k: v / total for k, v in topic_scores.items()}

    return topic_scores


# ============================================================================
# Production Analytics
# ============================================================================

def track_episode_creation(episode_id: str, data: dict) -> None:
    """
    Log episode creation with all relevant metrics.

    Args:
        episode_id: Unique episode identifier
        data: Dictionary containing:
            - source_word_count: int
            - script_word_count: int
            - audio_duration_seconds: float
            - tts_provider: str
            - tts_cost: float
            - claude_cost: float
            - generation_time_seconds: float
            - style: str
            - voice_id: str (optional)
    """
    _ensure_analytics_dirs()

    # Create episode stats
    total_cost = data.get('tts_cost', 0.0) + data.get('claude_cost', 0.0)

    episode_data = {
        "episode_id": episode_id,
        "created_at": datetime.now().isoformat(),
        "source_word_count": data.get('source_word_count', 0),
        "script_word_count": data.get('script_word_count', 0),
        "audio_duration_seconds": data.get('audio_duration_seconds', 0.0),
        "tts_provider": data.get('tts_provider', 'unknown'),
        "tts_cost": data.get('tts_cost', 0.0),
        "claude_cost": data.get('claude_cost', 0.0),
        "total_cost": total_cost,
        "generation_time_seconds": data.get('generation_time_seconds', 0.0),
        "style": data.get('style', 'unknown'),
        "voice_id": data.get('voice_id', 'unknown')
    }

    # Save episode-specific analytics
    _save_episode_analytics(episode_id, episode_data)

    # Update aggregate stats
    analytics = _load_analytics_file()
    agg = analytics.get("aggregate", {})

    agg["total_episodes"] = agg.get("total_episodes", 0) + 1
    audio_seconds = episode_data["audio_duration_seconds"]
    agg["total_audio_seconds"] = agg.get("total_audio_seconds", 0.0) + audio_seconds
    agg["total_cost"] = agg.get("total_cost", 0.0) + total_cost

    # Track styles
    styles = agg.get("styles_used", {})
    style = episode_data["style"]
    styles[style] = styles.get(style, 0) + 1
    agg["styles_used"] = styles

    # Track voices
    voices = agg.get("voices_used", {})
    voice_id = episode_data.get("voice_id", "unknown")
    voices[voice_id] = voices.get(voice_id, 0) + 1
    agg["voices_used"] = voices

    # Track TTS providers
    providers = agg.get("tts_providers_used", {})
    provider = episode_data["tts_provider"]
    providers[provider] = providers.get(provider, 0) + 1
    agg["tts_providers_used"] = providers

    analytics["aggregate"] = agg
    _save_analytics_file(analytics)


def get_episode_stats(episode_id: str) -> Optional[EpisodeStats]:
    """Retrieve stats for a specific episode."""
    data = _load_episode_analytics(episode_id)
    if data is None:
        return None
    return EpisodeStats.from_dict(data)


# ============================================================================
# Content Analytics
# ============================================================================

def analyze_content_complexity(text: str) -> ContentComplexity:
    """
    Analyze content complexity of text.

    Calculates Flesch-Kincaid readability, technical term density,
    average sentence length, and topic distribution.
    """
    if not text.strip():
        return ContentComplexity(
            reading_level="Unknown",
            flesch_kincaid_score=0.0,
            technical_term_density=0.0,
            avg_sentence_length=0.0,
            topic_distribution={}
        )

    # Calculate Flesch-Kincaid score
    fk_score = _calculate_flesch_kincaid_score(text)
    reading_level = _score_to_reading_level(fk_score)

    # Calculate technical density
    tech_density = _calculate_technical_density(text)

    # Calculate average sentence length
    words = text.split()
    sentences = _count_sentences(text)
    avg_sentence_length = len(words) / max(1, sentences)

    # Extract topic distribution
    topics = _extract_topic_distribution(text)

    return ContentComplexity(
        reading_level=reading_level,
        flesch_kincaid_score=round(fk_score, 2),
        technical_term_density=round(tech_density, 4),
        avg_sentence_length=round(avg_sentence_length, 2),
        topic_distribution=topics
    )


# ============================================================================
# Audio Analytics
# ============================================================================

def analyze_episode_audio(
    episode_id: str,
    script: PodcastScript,
    audio_path: str
) -> AudioMetrics:
    """
    Analyze audio metrics for an episode.

    Note: Full audio analysis requires external libraries (pydub, librosa).
    This implementation provides estimates based on script data.
    """
    # Calculate total word count from script segments
    total_words = sum(len(seg.text.split()) for seg in script.segments)

    # Calculate speaker distribution from script
    speaker_times: dict[str, float] = {}
    total_duration = script.total_duration_estimate

    for segment in script.segments:
        speaker_id = segment.speaker_id
        speaker_times[speaker_id] = speaker_times.get(speaker_id, 0.0) + segment.duration_estimate

    # Convert to percentages
    speaker_distribution = {}
    if total_duration > 0:
        for speaker_id, time in speaker_times.items():
            speaker_distribution[speaker_id] = round((time / total_duration) * 100, 2)

    # Estimate speaking pace (words per minute)
    speaking_pace = (total_words / total_duration * 60) if total_duration > 0 else 150.0

    # Estimate silence percentage (typical 5-10% for podcasts)
    silence_percentage = 7.0  # Default estimate

    # Check if audio file exists for actual analysis
    actual_duration = total_duration
    if os.path.exists(audio_path):
        # Could integrate with pydub/librosa here for actual analysis
        # For now, use script estimate
        pass

    return AudioMetrics(
        duration_seconds=actual_duration,
        speaking_pace_wpm=round(speaking_pace, 2),
        silence_percentage=silence_percentage,
        speaker_distribution=speaker_distribution,
        loudness_lufs=-16.0  # Broadcast standard
    )


# ============================================================================
# Usage Tracking
# ============================================================================

def _get_period_start(period: str) -> datetime:
    """Get the start datetime for a period."""
    now = datetime.now()
    if period == "day":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == "week":
        days_since_monday = now.weekday()
        return (now - timedelta(days=days_since_monday)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
    elif period == "month":
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def get_usage_stats(period: str = "month") -> UsageStats:
    """
    Get usage statistics for a time period.

    Args:
        period: "day", "week", or "month"
    """
    period_start = _get_period_start(period)

    episodes_created = 0
    total_audio_seconds = 0.0
    total_cost = 0.0
    styles_used: dict[str, int] = {}
    voices_used: dict[str, int] = {}

    # Scan all episode files
    for episode_file in _get_all_episode_files():
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)

            created_at = datetime.fromisoformat(data.get('created_at', ''))
            if created_at >= period_start:
                episodes_created += 1
                total_audio_seconds += data.get('audio_duration_seconds', 0.0)
                total_cost += data.get('total_cost', 0.0)

                style = data.get('style', 'unknown')
                styles_used[style] = styles_used.get(style, 0) + 1

                voice = data.get('voice_id', 'unknown')
                voices_used[voice] = voices_used.get(voice, 0) + 1
        except (json.JSONDecodeError, IOError, KeyError):
            continue

    return UsageStats(
        period=period,
        episodes_created=episodes_created,
        total_audio_minutes=round(total_audio_seconds / 60, 2),
        total_cost=round(total_cost, 2),
        styles_used=styles_used,
        voices_used=voices_used
    )


def get_usage_over_time(days: int = 30) -> list[dict]:
    """
    Get daily usage stats for graphing.

    Returns a list of daily statistics for the past N days.
    """
    daily_stats = []
    now = datetime.now()

    for i in range(days):
        date = now - timedelta(days=i)
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)

        episodes = 0
        audio_minutes = 0.0
        cost = 0.0

        for episode_file in _get_all_episode_files():
            try:
                with open(episode_file, 'r') as f:
                    data = json.load(f)

                created_at = datetime.fromisoformat(data.get('created_at', ''))
                if day_start <= created_at < day_end:
                    episodes += 1
                    audio_minutes += data.get('audio_duration_seconds', 0.0) / 60
                    cost += data.get('total_cost', 0.0)
            except (json.JSONDecodeError, IOError, KeyError):
                continue

        daily_stats.append({
            "date": day_start.strftime("%Y-%m-%d"),
            "episodes": episodes,
            "audio_minutes": round(audio_minutes, 2),
            "cost": round(cost, 2)
        })

    # Reverse to have oldest first
    return list(reversed(daily_stats))


# ============================================================================
# Cost Tracking
# ============================================================================

def get_cost_breakdown(period: str = "month") -> CostBreakdown:
    """
    Get cost breakdown by service for a time period.

    Args:
        period: "day", "week", or "month"
    """
    period_start = _get_period_start(period)

    claude_cost = 0.0
    openai_tts = 0.0
    elevenlabs_tts = 0.0

    for episode_file in _get_all_episode_files():
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)

            created_at = datetime.fromisoformat(data.get('created_at', ''))
            if created_at >= period_start:
                claude_cost += data.get('claude_cost', 0.0)

                provider = data.get('tts_provider', '').lower()
                tts_cost = data.get('tts_cost', 0.0)

                if 'openai' in provider:
                    openai_tts += tts_cost
                elif 'elevenlabs' in provider or 'eleven' in provider:
                    elevenlabs_tts += tts_cost
        except (json.JSONDecodeError, IOError, KeyError):
            continue

    total = claude_cost + openai_tts + elevenlabs_tts

    return CostBreakdown(
        period=period,
        claude_api=round(claude_cost, 2),
        openai_tts=round(openai_tts, 2),
        elevenlabs_tts=round(elevenlabs_tts, 2),
        total=round(total, 2)
    )


def estimate_monthly_cost(episodes_per_week: int, avg_duration: int) -> float:
    """
    Estimate monthly cost based on usage patterns.

    Args:
        episodes_per_week: Expected episodes per week
        avg_duration: Average episode duration in minutes

    Returns:
        Estimated monthly cost in USD
    """
    # Estimate based on historical averages or defaults
    analytics = _load_analytics_file()
    agg = analytics.get("aggregate", {})

    total_episodes = agg.get("total_episodes", 0)
    total_cost = agg.get("total_cost", 0.0)

    if total_episodes > 0:
        # Use historical average cost per episode
        avg_cost_per_episode = total_cost / total_episodes
    else:
        # Default estimates based on typical costs
        # Assume 150 words per minute, Claude cost + TTS cost
        words_per_episode = avg_duration * 150

        # Claude cost: ~1000 tokens for a 10-minute script
        claude_tokens = words_per_episode * 2  # Input + output
        claude_cost = (claude_tokens / 1000) * CLAUDE_COST_PER_1K_TOKENS

        # TTS cost: OpenAI by default (~5 chars per word)
        chars_estimate = words_per_episode * 5 / 1000
        tts_cost = chars_estimate * OPENAI_TTS_COST_PER_1K_CHARS

        avg_cost_per_episode = claude_cost + tts_cost

    episodes_per_month = episodes_per_week * 4.33  # Average weeks per month
    monthly_cost = avg_cost_per_episode * episodes_per_month

    return round(monthly_cost, 2)


# ============================================================================
# Quality Metrics
# ============================================================================

def assess_episode_quality(episode_id: str) -> QualityScore:
    """
    Assess quality of an episode using basic heuristics.

    Evaluates script structure, pacing, and other quality indicators.
    """
    data = _load_episode_analytics(episode_id)

    if data is None:
        return QualityScore(
            script_quality=0.0,
            audio_quality=0.0,
            overall_score=0.0,
            issues=["Episode not found"]
        )

    issues = []
    script_score = 100.0
    audio_score = 100.0

    # Check script quality metrics
    source_words = data.get('source_word_count', 0)
    script_words = data.get('script_word_count', 0)

    # Script should expand/condense source appropriately
    if source_words > 0 and script_words > 0:
        ratio = script_words / source_words
        if ratio < 0.3:
            script_score -= 20
            issues.append("Script significantly shorter than source - may lack depth")
        elif ratio > 3.0:
            script_score -= 10
            issues.append("Script much longer than source - may be overly verbose")

    # Check generation time (too fast might indicate issues)
    gen_time = data.get('generation_time_seconds', 0)
    if gen_time > 0 and gen_time < 5:
        script_score -= 15
        issues.append("Generation time unusually short")

    # Check audio duration
    audio_duration = data.get('audio_duration_seconds', 0)
    if audio_duration < 60:
        audio_score -= 20
        issues.append("Episode very short (under 1 minute)")
    elif audio_duration > 3600:
        audio_score -= 10
        issues.append("Episode very long (over 1 hour)")

    # Check cost reasonableness
    total_cost = data.get('total_cost', 0)
    if audio_duration > 0:
        cost_per_minute = total_cost / (audio_duration / 60)
        if cost_per_minute > 1.0:
            issues.append("Cost per minute unusually high")
        elif cost_per_minute < 0.01 and total_cost > 0:
            issues.append("Cost per minute unusually low")

    # Check for complete data
    if not data.get('tts_provider'):
        script_score -= 5
        issues.append("TTS provider not recorded")

    if not data.get('style'):
        script_score -= 5
        issues.append("Style not recorded")

    overall = (script_score + audio_score) / 2

    return QualityScore(
        script_quality=round(max(0, script_score), 2),
        audio_quality=round(max(0, audio_score), 2),
        overall_score=round(max(0, overall), 2),
        issues=issues
    )


# ============================================================================
# Dashboard Data
# ============================================================================

def get_dashboard_stats() -> DashboardStats:
    """Get summary statistics for dashboard display."""
    analytics = _load_analytics_file()
    agg = analytics.get("aggregate", {})

    total_episodes = agg.get("total_episodes", 0)
    total_audio_seconds = agg.get("total_audio_seconds", 0.0)
    total_cost = agg.get("total_cost", 0.0)

    # Calculate averages
    avg_duration = total_audio_seconds / total_episodes if total_episodes > 0 else 0.0

    # Find most used style
    styles = agg.get("styles_used", {})
    most_used_style = max(styles, key=styles.get) if styles else "None"

    # Find most used voice
    voices = agg.get("voices_used", {})
    most_used_voice = max(voices, key=voices.get) if voices else "None"

    # Get recent episodes
    recent_episodes = []
    episode_files = _get_all_episode_files()

    # Sort by modification time (most recent first)
    episode_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    for episode_file in episode_files[:10]:  # Get last 10
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)
            recent_episodes.append({
                "episode_id": data.get('episode_id', episode_file.stem),
                "created_at": data.get('created_at', ''),
                "style": data.get('style', 'unknown'),
                "duration_seconds": data.get('audio_duration_seconds', 0),
                "cost": data.get('total_cost', 0)
            })
        except (json.JSONDecodeError, IOError):
            continue

    return DashboardStats(
        total_episodes=total_episodes,
        total_audio_hours=round(total_audio_seconds / 3600, 2),
        total_cost=round(total_cost, 2),
        avg_episode_duration=round(avg_duration, 2),
        most_used_style=most_used_style,
        most_used_voice=most_used_voice,
        recent_episodes=recent_episodes
    )


# ============================================================================
# Export Functions
# ============================================================================

def export_analytics_csv(
    date_range: tuple[datetime, datetime],
    filepath: str
) -> str:
    """
    Export analytics data to CSV file.

    Args:
        date_range: Tuple of (start_date, end_date)
        filepath: Output file path

    Returns:
        Path to the created file
    """
    start_date, end_date = date_range

    episodes_data = []
    for episode_file in _get_all_episode_files():
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)

            created_at = datetime.fromisoformat(data.get('created_at', ''))
            if start_date <= created_at <= end_date:
                episodes_data.append(data)
        except (json.JSONDecodeError, IOError, KeyError):
            continue

    # Sort by creation date
    episodes_data.sort(key=lambda x: x.get('created_at', ''))

    # Define CSV columns
    fieldnames = [
        'episode_id', 'created_at', 'style', 'source_word_count',
        'script_word_count', 'audio_duration_seconds', 'tts_provider',
        'tts_cost', 'claude_cost', 'total_cost', 'generation_time_seconds'
    ]

    # Ensure parent directory exists
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(episodes_data)

    return filepath


def export_analytics_json(
    date_range: tuple[datetime, datetime],
    filepath: str
) -> str:
    """
    Export analytics data to JSON file.

    Args:
        date_range: Tuple of (start_date, end_date)
        filepath: Output file path

    Returns:
        Path to the created file
    """
    start_date, end_date = date_range

    episodes_data = []
    for episode_file in _get_all_episode_files():
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)

            created_at = datetime.fromisoformat(data.get('created_at', ''))
            if start_date <= created_at <= end_date:
                episodes_data.append(data)
        except (json.JSONDecodeError, IOError, KeyError):
            continue

    # Sort by creation date
    episodes_data.sort(key=lambda x: x.get('created_at', ''))

    # Ensure parent directory exists
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    export_data = {
        "export_date": datetime.now().isoformat(),
        "date_range": {
            "start": start_date.isoformat(),
            "end": end_date.isoformat()
        },
        "episode_count": len(episodes_data),
        "episodes": episodes_data
    }

    with open(filepath, 'w') as f:
        json.dump(export_data, f, indent=2)

    return filepath


def generate_report(period: str = "month") -> str:
    """
    Generate a human-readable analytics report.

    Args:
        period: "day", "week", or "month"

    Returns:
        Formatted report string
    """
    usage = get_usage_stats(period)
    costs = get_cost_breakdown(period)
    dashboard = get_dashboard_stats()

    period_display = {
        "day": "Today",
        "week": "This Week",
        "month": "This Month"
    }.get(period, period.title())

    # Build report
    separator = "=" * 60
    lines = [
        separator,
        f"PODIFY ANALYTICS REPORT - {period_display}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        separator,
        "",
        "PRODUCTION SUMMARY",
        "-" * 40,
        f"Episodes Created: {usage.episodes_created}",
        f"Total Audio: {usage.total_audio_minutes:.1f} minutes",
        f"Average Duration: {dashboard.avg_episode_duration / 60:.1f} minutes",
        "",
        "COST BREAKDOWN",
        "-" * 40,
        f"Claude API: ${costs.claude_api:.2f}",
        f"OpenAI TTS: ${costs.openai_tts:.2f}",
        f"ElevenLabs TTS: ${costs.elevenlabs_tts:.2f}",
        f"Total Cost: ${costs.total:.2f}",
        "",
    ]

    if usage.episodes_created > 0:
        avg_cost = costs.total / usage.episodes_created
        lines.append(f"Average Cost per Episode: ${avg_cost:.2f}")
        lines.append("")

    lines.extend([
        "STYLES USED",
        "-" * 40,
    ])

    if usage.styles_used:
        for style, count in sorted(usage.styles_used.items(), key=lambda x: -x[1]):
            lines.append(f"  {style}: {count} episodes")
    else:
        lines.append("  No data")

    lines.extend([
        "",
        "OVERALL STATISTICS",
        "-" * 40,
        f"Total Episodes (All Time): {dashboard.total_episodes}",
        f"Total Audio Hours: {dashboard.total_audio_hours:.1f}",
        f"Total Cost (All Time): ${dashboard.total_cost:.2f}",
        f"Most Used Style: {dashboard.most_used_style}",
        f"Most Used Voice: {dashboard.most_used_voice}",
        "",
        separator,
    ])

    return "\n".join(lines)


# ============================================================================
# Cleanup
# ============================================================================

def cleanup_old_analytics(days: int = 90) -> int:
    """
    Remove analytics older than N days.

    Args:
        days: Number of days to keep

    Returns:
        Count of files deleted
    """
    cutoff = datetime.now() - timedelta(days=days)
    deleted_count = 0

    for episode_file in _get_all_episode_files():
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)

            created_at = datetime.fromisoformat(data.get('created_at', ''))
            if created_at < cutoff:
                episode_file.unlink()
                deleted_count += 1
        except (json.JSONDecodeError, IOError, KeyError, ValueError):
            # If we can't read the file, check file modification time
            try:
                if datetime.fromtimestamp(episode_file.stat().st_mtime) < cutoff:
                    episode_file.unlink()
                    deleted_count += 1
            except (OSError, IOError):
                continue

    # Recalculate aggregate stats after cleanup
    if deleted_count > 0:
        _recalculate_aggregates()

    return deleted_count


def _recalculate_aggregates() -> None:
    """Recalculate aggregate statistics from episode files."""
    total_episodes = 0
    total_audio_seconds = 0.0
    total_cost = 0.0
    styles_used: dict[str, int] = {}
    voices_used: dict[str, int] = {}
    tts_providers_used: dict[str, int] = {}

    for episode_file in _get_all_episode_files():
        try:
            with open(episode_file, 'r') as f:
                data = json.load(f)

            total_episodes += 1
            total_audio_seconds += data.get('audio_duration_seconds', 0.0)
            total_cost += data.get('total_cost', 0.0)

            style = data.get('style', 'unknown')
            styles_used[style] = styles_used.get(style, 0) + 1

            voice = data.get('voice_id', 'unknown')
            voices_used[voice] = voices_used.get(voice, 0) + 1

            provider = data.get('tts_provider', 'unknown')
            tts_providers_used[provider] = tts_providers_used.get(provider, 0) + 1
        except (json.JSONDecodeError, IOError, KeyError):
            continue

    analytics = {
        "aggregate": {
            "total_episodes": total_episodes,
            "total_audio_seconds": total_audio_seconds,
            "total_cost": total_cost,
            "styles_used": styles_used,
            "voices_used": voices_used,
            "tts_providers_used": tts_providers_used
        }
    }

    _save_analytics_file(analytics)
