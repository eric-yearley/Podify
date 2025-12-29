"""
Text-to-Speech Engine Module for Podcast Generation.

This module provides comprehensive TTS synthesis capabilities for podcast generation,
supporting multiple providers (OpenAI, ElevenLabs) with caching, quality settings,
and parallel processing.
"""

import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

from src.models import AudioSegment, PodcastScript, ScriptSegment, Speaker
from src.voices import get_provider

# Configure logging
logger = logging.getLogger(__name__)


# Quality settings for different TTS modes
QUALITY_SETTINGS = {
    "draft": {"speed": 1.2, "format": "mp3"},  # Fast preview
    "standard": {"speed": 1.0, "format": "mp3"},  # Balanced
    "high": {"speed": 1.0, "format": "opus"},  # Best quality
}

# TTS pricing per 1K characters
TTS_PRICING = {
    "openai": 0.015,  # $0.015 per 1K characters
    "elevenlabs": 0.18,  # $0.18 per 1K characters
}

# Default cache location
CACHE_DIR = Path("data/cache/audio")

# Rate limiting settings
MAX_CONCURRENT_REQUESTS = 5
RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 1.0  # seconds


class TTSError(Exception):
    """Base exception for TTS-related errors."""

    pass


class TTSProviderError(TTSError):
    """Exception for provider-specific errors."""

    pass


class TTSRateLimitError(TTSError):
    """Exception for rate limit errors."""

    pass


# ============================================================================
# SSML Processing Functions
# ============================================================================


def strip_ssml(text: str) -> str:
    """
    Strip all SSML tags from text.

    Used for providers that don't support SSML (like OpenAI TTS).

    Args:
        text: Text potentially containing SSML tags.

    Returns:
        Plain text with all SSML tags removed.
    """
    if not text:
        return ""

    # Remove SSML speak wrapper
    text = re.sub(r"<speak[^>]*>", "", text)
    text = re.sub(r"</speak>", "", text)

    # Remove all other SSML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Clean up extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def convert_ssml_to_pauses(text: str) -> str:
    """
    Convert SSML break tags to natural pause indicators.

    Transforms <break time="Xs"/> to appropriate pause characters
    for providers that don't support SSML natively.

    Args:
        text: Text containing SSML break tags.

    Returns:
        Text with break tags converted to pause indicators.
    """
    if not text:
        return ""

    # Convert break tags with time attribute
    # Short breaks (< 500ms) -> single period
    # Medium breaks (500ms - 1s) -> ellipsis
    # Long breaks (> 1s) -> ellipsis with comma

    def replace_break(match):
        time_str = match.group(1)
        if time_str:
            # Parse time value
            if "ms" in time_str:
                ms = int(re.sub(r"[^\d]", "", time_str))
            elif "s" in time_str:
                ms = int(float(re.sub(r"[^\d.]", "", time_str)) * 1000)
            else:
                ms = 500  # default

            if ms < 500:
                return "."
            elif ms < 1000:
                return "..."
            else:
                return ", ..."
        return "..."

    # Handle break tags with time attribute
    text = re.sub(
        r'<break\s+time=["\']?(\d+(?:ms|s)?)["\']?\s*/?>',
        replace_break,
        text,
        flags=re.IGNORECASE,
    )

    # Handle break tags without time attribute
    text = re.sub(r"<break\s*/?>", "...", text, flags=re.IGNORECASE)

    # Remove remaining SSML tags
    text = strip_ssml(text)

    return text


# ============================================================================
# Audio File Management
# ============================================================================


def save_audio_segment(audio_bytes: bytes, filepath: str) -> str:
    """
    Save audio bytes to a file.

    Args:
        audio_bytes: Raw audio data to save.
        filepath: Destination file path.

    Returns:
        The absolute path to the saved file.

    Raises:
        TTSError: If saving fails.
    """
    try:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            f.write(audio_bytes)

        logger.debug(f"Saved audio segment to {filepath}")
        return str(path.absolute())

    except Exception as e:
        logger.error(f"Failed to save audio segment to {filepath}: {e}")
        raise TTSError(f"Failed to save audio: {e}") from e


def get_audio_duration(filepath: str) -> float:
    """
    Get the duration of an audio file in seconds.

    Attempts to use mutagen first, falls back to pydub.

    Args:
        filepath: Path to the audio file.

    Returns:
        Duration in seconds.

    Raises:
        TTSError: If duration cannot be determined.
    """
    try:
        # Try mutagen first (faster, no ffmpeg dependency)
        try:
            from mutagen.mp3 import MP3
            from mutagen.oggopus import OggOpus

            if filepath.endswith(".mp3"):
                audio = MP3(filepath)
                return audio.info.length
            elif filepath.endswith(".opus") or filepath.endswith(".ogg"):
                audio = OggOpus(filepath)
                return audio.info.length
        except ImportError:
            pass

        # Fall back to pydub
        try:
            from pydub import AudioSegment as PydubAudioSegment

            audio = PydubAudioSegment.from_file(filepath)
            return len(audio) / 1000.0  # Convert ms to seconds
        except ImportError:
            pass

        # Last resort: estimate based on file size and bitrate
        # Assuming 128kbps MP3
        file_size = os.path.getsize(filepath)
        estimated_duration = (file_size * 8) / (128 * 1000)
        logger.warning(
            f"Using estimated duration for {filepath}: {estimated_duration:.2f}s"
        )
        return estimated_duration

    except Exception as e:
        logger.error(f"Failed to get audio duration for {filepath}: {e}")
        raise TTSError(f"Failed to get audio duration: {e}") from e


def create_segment_metadata(segment: AudioSegment) -> dict:
    """
    Create metadata dictionary for an audio segment.

    Used for JSON sidecar files to store segment information.

    Args:
        segment: The AudioSegment to create metadata for.

    Returns:
        Dictionary containing segment metadata.
    """
    audio_format = None
    if segment.audio_filepath:
        audio_format = Path(segment.audio_filepath).suffix.lstrip(".")
    return {
        "segment_id": segment.segment_id,
        "filepath": segment.audio_filepath,
        "duration": segment.duration_seconds,
        "speaker_id": segment.speaker_id,
        "format": audio_format,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ============================================================================
# Caching Functions
# ============================================================================


def _get_cache_key(text: str, voice_id: str, quality: str) -> str:
    """
    Generate a cache key for TTS output.

    Args:
        text: The text to synthesize.
        voice_id: The voice identifier.
        quality: The quality setting.

    Returns:
        A SHA256 hash string as the cache key.
    """
    content = f"{text}|{voice_id}|{quality}"
    return hashlib.sha256(content.encode()).hexdigest()


def _check_cache(cache_key: str) -> Optional[str]:
    """
    Check if a cached audio file exists for the given key.

    Args:
        cache_key: The cache key to look up.

    Returns:
        The filepath if cached, None otherwise.
    """
    cache_dir = CACHE_DIR
    for ext in [".mp3", ".opus", ".ogg", ".wav"]:
        cache_file = cache_dir / f"{cache_key}{ext}"
        if cache_file.exists():
            logger.debug(f"Cache hit for key {cache_key[:16]}...")
            return str(cache_file.absolute())

    return None


def _save_to_cache(cache_key: str, audio_bytes: bytes, format: str = "mp3") -> str:
    """
    Save audio bytes to the cache.

    Args:
        cache_key: The cache key for this audio.
        audio_bytes: The audio data to cache.
        format: The audio format/extension.

    Returns:
        The path to the cached file.
    """
    cache_dir = CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir / f"{cache_key}.{format}"
    cache_file.write_bytes(audio_bytes)

    logger.debug(f"Cached audio to {cache_file}")
    return str(cache_file.absolute())


# ============================================================================
# Provider-Specific Synthesis Functions
# ============================================================================


def _synthesize_openai(
    text: str, voice_id: str, speed: float = 1.0, response_format: str = "mp3"
) -> bytes:
    """
    Synthesize speech using OpenAI TTS API.

    Args:
        text: The text to synthesize.
        voice_id: OpenAI voice ID (alloy, echo, fable, onyx, nova, shimmer).
        speed: Speech speed from 0.25 to 4.0 (default 1.0).
        response_format: Output format (mp3, opus, aac, flac, wav, pcm).

    Returns:
        Raw audio bytes.

    Raises:
        TTSProviderError: If synthesis fails.
    """
    try:
        from openai import OpenAI

        client = OpenAI()

        # Clamp speed to valid range
        speed = max(0.25, min(4.0, speed))

        # Strip SSML since OpenAI doesn't support it
        clean_text = convert_ssml_to_pauses(text)

        response = client.audio.speech.create(
            model="tts-1",
            voice=voice_id,
            input=clean_text,
            speed=speed,
            response_format=response_format,
        )

        # Get audio bytes from response
        audio_bytes = response.content

        logger.debug(
            f"OpenAI TTS: synthesized {len(clean_text)} chars with voice {voice_id}"
        )
        return audio_bytes

    except ImportError:
        raise TTSProviderError("OpenAI library not installed. Run: pip install openai")
    except Exception as e:
        logger.error(f"OpenAI TTS synthesis failed: {e}")
        raise TTSProviderError(f"OpenAI TTS failed: {e}") from e


def _synthesize_elevenlabs(
    text: str,
    voice_id: str,
    stability: float = 0.5,
    similarity_boost: float = 0.75,
    model_id: str = "eleven_multilingual_v2",
) -> bytes:
    """
    Synthesize speech using ElevenLabs API.

    Args:
        text: The text to synthesize (can include SSML).
        voice_id: ElevenLabs voice ID.
        stability: Voice stability (0.0 to 1.0).
        similarity_boost: Similarity enhancement (0.0 to 1.0).
        model_id: The model to use for synthesis.

    Returns:
        Raw audio bytes.

    Raises:
        TTSProviderError: If synthesis fails.
    """
    try:
        from elevenlabs import ElevenLabs

        client = ElevenLabs()

        # ElevenLabs supports SSML, but we'll convert breaks for consistency
        clean_text = convert_ssml_to_pauses(text)

        # Use the new SDK client-based API
        audio = client.text_to_speech.convert(
            text=clean_text,
            voice_id=voice_id,
            model_id=model_id,
            voice_settings={
                "stability": stability,
                "similarity_boost": similarity_boost,
            },
        )

        # Convert generator to bytes if needed
        if hasattr(audio, "__iter__") and not isinstance(audio, bytes):
            audio_bytes = b"".join(audio)
        else:
            audio_bytes = audio

        logger.debug(
            f"ElevenLabs TTS: synthesized {len(clean_text)} chars with voice {voice_id}"
        )
        return audio_bytes

    except ImportError:
        raise TTSProviderError(
            "ElevenLabs library not installed. Run: pip install elevenlabs"
        )
    except Exception as e:
        logger.error(f"ElevenLabs TTS synthesis failed: {e}")
        raise TTSProviderError(f"ElevenLabs TTS failed: {e}") from e


# ============================================================================
# Main Synthesis Functions
# ============================================================================


def synthesize_segment(
    segment: ScriptSegment, speaker: Speaker, quality: str = "standard"
) -> AudioSegment:
    """
    Synthesize a single script segment to audio.

    Args:
        segment: The script segment to synthesize.
        speaker: The speaker configuration with voice settings.
        quality: Quality level ("draft", "standard", "high").

    Returns:
        An AudioSegment with filepath and duration.

    Raises:
        TTSError: If synthesis fails after retries.
    """
    # Validate quality setting
    if quality not in QUALITY_SETTINGS:
        logger.warning(f"Unknown quality '{quality}', using 'standard'")
        quality = "standard"

    quality_config = QUALITY_SETTINGS[quality]
    voice_id = speaker.voice_id
    provider_name = speaker.voice_provider.lower()

    # Check cache first
    cache_key = _get_cache_key(segment.text, voice_id, quality)
    cached_path = _check_cache(cache_key)

    if cached_path:
        duration = get_audio_duration(cached_path)
        return AudioSegment(
            segment_id=str(id(segment)),
            audio_filepath=cached_path,
            duration_seconds=duration,
            speaker_id=speaker.id,
        )

    # Synthesize based on provider
    try:
        if provider_name == "openai":
            audio_bytes = _synthesize_openai(
                text=segment.text,
                voice_id=voice_id,
                speed=quality_config["speed"],
                response_format=quality_config["format"],
            )
        elif provider_name == "elevenlabs":
            audio_bytes = _synthesize_elevenlabs(
                text=segment.text,
                voice_id=voice_id,
            )
        else:
            # Try to use the provider interface
            provider = get_provider(provider_name)
            audio_bytes = provider.synthesize(segment.text, voice_id)

    except Exception as e:
        raise TTSError(f"Failed to synthesize segment: {e}") from e

    # Cache the result
    audio_format = quality_config["format"]
    cached_path = _save_to_cache(cache_key, audio_bytes, audio_format)

    # Get duration
    duration = get_audio_duration(cached_path)

    return AudioSegment(
        segment_id=str(id(segment)),
        audio_filepath=cached_path,
        duration_seconds=duration,
        speaker_id=speaker.id,
    )


def synthesize_script(
    script: PodcastScript,
    speakers: dict[str, Speaker],
    output_dir: str = "data/audio",
    quality: str = "standard",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> list[AudioSegment]:
    """
    Synthesize all segments in a podcast script.

    Processes segments in parallel with rate limiting and retry logic.

    Args:
        script: The podcast script containing segments to synthesize.
        speakers: Dictionary mapping speaker IDs to Speaker objects.
        output_dir: Base directory for output files.
        quality: Quality level ("draft", "standard", "high").
        progress_callback: Optional callback(current, total) for progress updates.

    Returns:
        List of AudioSegment objects in order.

    Raises:
        TTSError: If synthesis fails for any segment after retries.
    """
    if not script.segments:
        logger.warning("No segments to synthesize in script")
        return []

    total_segments = len(script.segments)
    logger.info(f"Starting synthesis of {total_segments} segments at quality '{quality}'")

    # Prepare output directory
    script_output_dir = Path(output_dir) / script.id
    script_output_dir.mkdir(parents=True, exist_ok=True)

    quality_config = QUALITY_SETTINGS.get(quality, QUALITY_SETTINGS["standard"])
    audio_format = quality_config["format"]

    results: dict[int, AudioSegment] = {}
    errors: list[tuple[int, Exception]] = []

    def process_segment(index: int, segment: ScriptSegment) -> tuple[int, AudioSegment]:
        """Process a single segment with retry logic."""
        speaker = speakers.get(segment.speaker_id)
        if not speaker:
            raise TTSError(f"Speaker '{segment.speaker_id}' not found in speakers dict")

        last_error = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                # Synthesize the segment
                audio_segment = synthesize_segment(segment, speaker, quality)

                # Copy to output directory with proper naming
                output_filename = (
                    f"{index:04d}_{segment.speaker_id}_{segment.segment_type}.{audio_format}"
                )
                output_path = script_output_dir / output_filename

                # If cached file is different from output path, copy it
                if audio_segment.audio_filepath != str(output_path):
                    import shutil

                    shutil.copy2(audio_segment.audio_filepath, output_path)
                    audio_segment = AudioSegment(
                        segment_id=audio_segment.segment_id,
                        audio_filepath=str(output_path.absolute()),
                        duration_seconds=audio_segment.duration_seconds,
                        speaker_id=audio_segment.speaker_id,
                    )

                # Save metadata sidecar
                metadata = create_segment_metadata(audio_segment)
                metadata_path = output_path.with_suffix(".json")
                with open(metadata_path, "w") as f:
                    json.dump(metadata, f, indent=2)

                return index, audio_segment

            except TTSRateLimitError as e:
                last_error = e
                delay = RETRY_BASE_DELAY * (2**attempt)
                logger.warning(
                    f"Rate limit hit for segment {index}, retrying in {delay}s..."
                )
                time.sleep(delay)

            except Exception as e:
                last_error = e
                if attempt < RETRY_ATTEMPTS - 1:
                    delay = RETRY_BASE_DELAY * (2**attempt)
                    logger.warning(
                        f"Error on segment {index} (attempt {attempt + 1}), "
                        f"retrying in {delay}s: {e}"
                    )
                    time.sleep(delay)

        raise TTSError(
            f"Failed to synthesize segment {index} after {RETRY_ATTEMPTS} attempts: {last_error}"
        )

    # Process segments in parallel with rate limiting
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as executor:
        future_to_index = {
            executor.submit(process_segment, i, seg): i
            for i, seg in enumerate(script.segments)
        }

        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                idx, audio_segment = future.result()
                results[idx] = audio_segment
                completed += 1

                if progress_callback:
                    progress_callback(completed, total_segments)

                logger.debug(f"Completed segment {idx + 1}/{total_segments}")

            except Exception as e:
                errors.append((index, e))
                logger.error(f"Failed to process segment {index}: {e}")

    # Check for errors
    if errors:
        error_indices = [str(i) for i, _ in errors]
        raise TTSError(
            f"Failed to synthesize segments: {', '.join(error_indices)}. "
            f"First error: {errors[0][1]}"
        )

    # Return results in order
    ordered_results = [results[i] for i in range(total_segments)]

    # Save script-level metadata
    script_metadata = {
        "script_id": script.id,
        "total_segments": total_segments,
        "quality": quality,
        "total_duration": sum(seg.duration_seconds for seg in ordered_results),
        "segments": [create_segment_metadata(seg) for seg in ordered_results],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(script_output_dir / "metadata.json", "w") as f:
        json.dump(script_metadata, f, indent=2)

    logger.info(
        f"Synthesis complete: {total_segments} segments, "
        f"total duration {script_metadata['total_duration']:.2f}s"
    )

    return ordered_results


# ============================================================================
# Cost Estimation
# ============================================================================


def estimate_tts_cost(script: PodcastScript) -> dict:
    """
    Estimate the TTS cost for synthesizing a script.

    Calculates costs based on character count and provider pricing.

    Args:
        script: The podcast script to estimate costs for.

    Returns:
        Dictionary with cost breakdown:
        {
            "openai": float,  # Cost if using OpenAI for all
            "elevenlabs": float,  # Cost if using ElevenLabs for all
            "total_characters": int,  # Total character count
            "per_segment": list[dict],  # Per-segment breakdown
        }
    """
    if not script.segments:
        return {
            "openai": 0.0,
            "elevenlabs": 0.0,
            "total_characters": 0,
            "per_segment": [],
        }

    total_chars = 0
    per_segment = []

    for idx, segment in enumerate(script.segments):
        char_count = len(segment.text)
        total_chars += char_count
        per_segment.append(
            {
                "segment_id": f"segment_{idx}",
                "speaker_id": segment.speaker_id,
                "characters": char_count,
                "openai_cost": (char_count / 1000) * TTS_PRICING["openai"],
                "elevenlabs_cost": (char_count / 1000) * TTS_PRICING["elevenlabs"],
            }
        )

    openai_cost = (total_chars / 1000) * TTS_PRICING["openai"]
    elevenlabs_cost = (total_chars / 1000) * TTS_PRICING["elevenlabs"]

    return {
        "openai": round(openai_cost, 4),
        "elevenlabs": round(elevenlabs_cost, 4),
        "total_characters": total_chars,
        "per_segment": per_segment,
    }


# ============================================================================
# Utility Functions
# ============================================================================


def clear_cache(older_than_days: Optional[int] = None) -> int:
    """
    Clear the TTS audio cache.

    Args:
        older_than_days: If provided, only clear files older than this many days.
                        If None, clear all cached files.

    Returns:
        Number of files deleted.
    """
    cache_dir = CACHE_DIR
    if not cache_dir.exists():
        return 0

    deleted = 0
    now = time.time()
    cutoff = now - (older_than_days * 86400) if older_than_days else None

    for cache_file in cache_dir.iterdir():
        if cache_file.is_file():
            if cutoff is None or cache_file.stat().st_mtime < cutoff:
                cache_file.unlink()
                deleted += 1

    logger.info(f"Cleared {deleted} files from cache")
    return deleted


def get_cache_stats() -> dict:
    """
    Get statistics about the TTS cache.

    Returns:
        Dictionary with cache statistics.
    """
    cache_dir = CACHE_DIR
    if not cache_dir.exists():
        return {"total_files": 0, "total_size_mb": 0.0, "oldest_file": None}

    files = list(cache_dir.iterdir())
    total_size = sum(f.stat().st_size for f in files if f.is_file())
    oldest = min((f.stat().st_mtime for f in files if f.is_file()), default=None)

    return {
        "total_files": len(files),
        "total_size_mb": round(total_size / (1024 * 1024), 2),
        "oldest_file": time.ctime(oldest) if oldest else None,
    }
