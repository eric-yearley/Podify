"""Audio production module for Podify podcast generation system.

This module handles audio assembly, processing, and production for podcast episodes
using pydub for audio manipulation and mutagen for metadata embedding.
"""

import os
import random
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

from pydub import AudioSegment as PydubAudioSegment
from pydub.silence import detect_silence

from src.models import (
    AudioSegment,
    Chapter,
    PodcastConfig,
    PodcastEpisode,
    PodcastScript,
)

# =============================================================================
# Exceptions
# =============================================================================


class AudioProductionError(Exception):
    """Base exception for audio production errors."""

    pass


class AudioFileNotFoundError(AudioProductionError):
    """Raised when an audio file cannot be found."""

    pass


class AudioFormatError(AudioProductionError):
    """Raised when an audio format is not supported or invalid."""

    pass


class MetadataEmbedError(AudioProductionError):
    """Raised when metadata embedding fails."""

    pass


# =============================================================================
# Helper Functions
# =============================================================================


def load_audio(filepath: str) -> PydubAudioSegment:
    """Load an audio file from disk.

    Args:
        filepath: Path to the audio file.

    Returns:
        Loaded pydub AudioSegment.

    Raises:
        AudioFileNotFoundError: If the file does not exist.
        AudioFormatError: If the file format is not supported.
    """
    if not os.path.exists(filepath):
        raise AudioFileNotFoundError(f"Audio file not found: {filepath}")

    try:
        # Determine format from extension
        ext = Path(filepath).suffix.lower().lstrip(".")
        format_map = {
            "mp3": "mp3",
            "m4a": "m4a",
            "mp4": "mp4",
            "wav": "wav",
            "ogg": "ogg",
            "opus": "opus",
            "flac": "flac",
        }

        audio_format = format_map.get(ext)
        if audio_format:
            return PydubAudioSegment.from_file(filepath, format=audio_format)
        else:
            # Try to auto-detect format
            return PydubAudioSegment.from_file(filepath)

    except Exception as e:
        raise AudioFormatError(f"Failed to load audio file '{filepath}': {e}")


def get_duration_seconds(audio: PydubAudioSegment) -> float:
    """Get the duration of an audio segment in seconds.

    Args:
        audio: A pydub AudioSegment.

    Returns:
        Duration in seconds.
    """
    return len(audio) / 1000.0


def create_chapter_markers(
    script: PodcastScript, audio_segments: list[AudioSegment]
) -> list[Chapter]:
    """Create chapter markers based on script segments and audio.

    Args:
        script: The podcast script with segment information.
        audio_segments: List of audio segments with timing.

    Returns:
        List of Chapter objects with timing information.
    """
    chapters = []
    current_time = 0.0

    # Group segments by type for chapter creation
    intro_segments = [
        seg
        for seg in script.segments
        if seg.segment_type == "Intro"
    ]
    main_segments = [
        seg
        for seg in script.segments
        if seg.segment_type == "Main"
    ]
    outro_segments = [
        seg
        for seg in script.segments
        if seg.segment_type == "Outro"
    ]

    # Create segment ID to audio duration mapping
    segment_durations = {}
    for i, audio_seg in enumerate(audio_segments):
        segment_durations[i] = audio_seg.duration_seconds

    segment_index = 0

    # Intro chapter
    if intro_segments:
        intro_duration = sum(
            segment_durations.get(segment_index + i, 0.0)
            for i in range(len(intro_segments))
        )
        if intro_duration > 0:
            chapters.append(
                Chapter(
                    title="Introduction",
                    start_time=current_time,
                    end_time=current_time + intro_duration,
                )
            )
            current_time += intro_duration
            segment_index += len(intro_segments)

    # Main content - could be split into multiple chapters based on transitions
    if main_segments:
        chapter_num = 1
        main_start = current_time

        for i, seg in enumerate(main_segments):
            seg_duration = segment_durations.get(segment_index + i, 0.0)

            # Create new chapter at transition points or every few segments
            if seg.segment_type == "Transition" or (
                i > 0 and i % 5 == 0
            ):
                if current_time > main_start:
                    chapters.append(
                        Chapter(
                            title=f"Part {chapter_num}",
                            start_time=main_start,
                            end_time=current_time,
                        )
                    )
                    chapter_num += 1
                    main_start = current_time

            current_time += seg_duration

        # Final main chapter
        if current_time > main_start:
            chapters.append(
                Chapter(
                    title=f"Part {chapter_num}" if chapter_num > 1 else "Main Content",
                    start_time=main_start,
                    end_time=current_time,
                )
            )
        segment_index += len(main_segments)

    # Outro chapter
    if outro_segments:
        outro_start = current_time
        outro_duration = sum(
            segment_durations.get(segment_index + i, 0.0)
            for i in range(len(outro_segments))
        )
        if outro_duration > 0:
            chapters.append(
                Chapter(
                    title="Outro",
                    start_time=outro_start,
                    end_time=outro_start + outro_duration,
                )
            )

    return chapters


# =============================================================================
# Audio Processing Functions
# =============================================================================


def normalize_audio(audio: PydubAudioSegment, target_dbfs: float = -16.0) -> PydubAudioSegment:
    """Normalize audio to a target dBFS level (podcast standard is -16 dBFS).

    Args:
        audio: The audio segment to normalize.
        target_dbfs: Target dBFS level (default: -16.0 for podcast standard).

    Returns:
        Normalized audio segment.
    """
    # Calculate the change needed
    change_in_dbfs = target_dbfs - audio.dBFS

    # Apply the gain change
    return audio.apply_gain(change_in_dbfs)


def apply_compression(
    audio: PydubAudioSegment, threshold: float = -20.0, ratio: float = 4.0
) -> PydubAudioSegment:
    """Apply basic dynamic range compression to audio.

    This is a simple implementation that reduces peaks above the threshold.

    Args:
        audio: The audio segment to compress.
        threshold: The dBFS threshold above which compression is applied.
        ratio: The compression ratio (e.g., 4.0 means 4:1 compression).

    Returns:
        Compressed audio segment.
    """
    # Simple soft-knee compression simulation
    # For more advanced compression, consider using external tools like sox

    if audio.dBFS > threshold:
        # Calculate how much above threshold we are
        overage = audio.dBFS - threshold

        # Calculate the reduction needed based on ratio
        reduction = overage - (overage / ratio)

        # Apply the reduction
        return audio.apply_gain(-reduction)

    return audio


def add_room_tone(
    audio: PydubAudioSegment, level_db: float = -40.0
) -> PydubAudioSegment:
    """Add subtle white noise (room tone) for warmth.

    Args:
        audio: The audio segment to add room tone to.
        level_db: Volume level of the room tone in dB (default: -40).

    Returns:
        Audio segment with room tone added.
    """
    # Generate white noise at the audio's sample rate and channels
    duration_ms = len(audio)
    sample_rate = audio.frame_rate
    channels = audio.channels

    # Generate random samples for white noise
    num_samples = int(sample_rate * (duration_ms / 1000.0))

    # Generate noise as bytes
    noise_samples = bytes(
        [random.randint(0, 255) for _ in range(num_samples * channels * 2)]
    )

    # Create AudioSegment from noise
    noise = PydubAudioSegment(
        data=noise_samples,
        sample_width=2,
        frame_rate=sample_rate,
        channels=channels,
    )

    # Adjust noise length to match audio
    if len(noise) > len(audio):
        noise = noise[: len(audio)]
    elif len(noise) < len(audio):
        # Loop noise to match duration
        loops_needed = (len(audio) // len(noise)) + 1
        noise = noise * loops_needed
        noise = noise[: len(audio)]

    # Normalize noise to very low level
    noise = noise.apply_gain(level_db - noise.dBFS)

    # Overlay noise on audio
    return audio.overlay(noise)


def crossfade_segments(
    seg1: PydubAudioSegment, seg2: PydubAudioSegment, duration_ms: int = 500
) -> PydubAudioSegment:
    """Crossfade between two audio segments for smooth transitions.

    Args:
        seg1: First audio segment.
        seg2: Second audio segment.
        duration_ms: Duration of crossfade in milliseconds.

    Returns:
        Combined audio with crossfade.
    """
    # Ensure crossfade duration doesn't exceed segment lengths
    max_fade = min(len(seg1), len(seg2), duration_ms)

    if max_fade < 10:
        # Too short for crossfade, just concatenate
        return seg1 + seg2

    return seg1.append(seg2, crossfade=max_fade)


# =============================================================================
# Music Integration Functions
# =============================================================================


def add_intro_music(
    episode_audio: PydubAudioSegment,
    music_path: str,
    fade_duration_ms: int = 3000,
    music_volume_reduction: float = -10.0,
) -> PydubAudioSegment:
    """Add intro music that fades under the episode audio.

    Args:
        episode_audio: The main episode audio.
        music_path: Path to the music file.
        fade_duration_ms: Duration of fade out for the music.
        music_volume_reduction: Volume reduction for music in dB.

    Returns:
        Audio with intro music added.

    Raises:
        AudioFileNotFoundError: If music file is not found.
    """
    music = load_audio(music_path)

    # Adjust music volume
    music = music.apply_gain(music_volume_reduction)

    # Determine music duration (fade duration + some overlap)
    music_duration = min(len(music), fade_duration_ms * 2)
    music = music[:music_duration]

    # Fade out the music
    music = music.fade_out(fade_duration_ms)

    # Create output with music at the beginning
    # Music plays for fade_duration_ms before fading under speech
    if len(music) > len(episode_audio):
        music = music[: len(episode_audio)]

    # Overlay music under the beginning of episode
    result = music.overlay(episode_audio, position=0)

    # Append any remaining episode audio
    if len(episode_audio) > len(result):
        result = result + episode_audio[len(result) :]

    return result


def add_outro_music(
    episode_audio: PydubAudioSegment,
    music_path: str,
    fade_duration_ms: int = 3000,
) -> PydubAudioSegment:
    """Add outro music that fades in at the end of the episode.

    Args:
        episode_audio: The main episode audio.
        music_path: Path to the music file.
        fade_duration_ms: Duration of fade in for the music.

    Returns:
        Audio with outro music added.

    Raises:
        AudioFileNotFoundError: If music file is not found.
    """
    music = load_audio(music_path)

    # Use last portion of music or full track if short
    music_duration = min(len(music), fade_duration_ms * 3)
    if len(music) > music_duration:
        music = music[-music_duration:]

    # Fade in the music
    music = music.fade_in(fade_duration_ms)

    # Calculate position to start music (overlapping with end of episode)
    overlap_duration = min(fade_duration_ms, len(episode_audio) // 4)
    music_start_position = len(episode_audio) - overlap_duration

    # Fade out the end of episode audio slightly
    episode_end = episode_audio[-overlap_duration:].fade_out(overlap_duration // 2)
    episode_start = episode_audio[:-overlap_duration]

    # Combine
    result = episode_start + episode_end

    # Overlay music at the end
    result = result.overlay(music[:overlap_duration], position=music_start_position)

    # Add remaining music after episode
    if len(music) > overlap_duration:
        result = result + music[overlap_duration:]

    return result


def add_background_music(
    episode_audio: PydubAudioSegment,
    music_path: str,
    volume_reduction_db: float = -20.0,
) -> PydubAudioSegment:
    """Add continuous background music throughout the episode.

    Args:
        episode_audio: The main episode audio.
        music_path: Path to the music file.
        volume_reduction_db: Volume reduction for background music in dB.

    Returns:
        Audio with background music.

    Raises:
        AudioFileNotFoundError: If music file is not found.
    """
    music = load_audio(music_path)

    # Reduce music volume significantly
    music = music.apply_gain(volume_reduction_db)

    # Loop music to match episode length
    if len(music) < len(episode_audio):
        loops_needed = (len(episode_audio) // len(music)) + 1
        music = music * loops_needed

    # Trim to exact episode length
    music = music[: len(episode_audio)]

    # Apply fade in/out to background music
    music = music.fade_in(2000).fade_out(2000)

    # Overlay music under episode
    return episode_audio.overlay(music)


# =============================================================================
# Sound Effects Functions
# =============================================================================


def add_transition_sound(
    audio: PydubAudioSegment,
    position_ms: int,
    sound_path: str,
    volume_db: float = -10.0,
) -> PydubAudioSegment:
    """Add a transition sound effect at a specific position.

    Args:
        audio: The audio segment to add the sound to.
        position_ms: Position in milliseconds to insert the sound.
        sound_path: Path to the sound effect file.
        volume_db: Volume adjustment for the sound effect in dB.

    Returns:
        Audio with transition sound added.

    Raises:
        AudioFileNotFoundError: If sound file is not found.
    """
    sound = load_audio(sound_path)

    # Adjust sound volume
    sound = sound.apply_gain(volume_db)

    # Ensure position is within bounds
    position_ms = max(0, min(position_ms, len(audio) - 1))

    # Overlay sound at position
    return audio.overlay(sound, position=position_ms)


# =============================================================================
# Silence Handling Functions
# =============================================================================


def remove_long_silences(
    audio: PydubAudioSegment,
    max_silence_ms: int = 1000,
    silence_thresh: int = -50,
) -> PydubAudioSegment:
    """Remove silences longer than the specified threshold.

    Args:
        audio: The audio segment to process.
        max_silence_ms: Maximum allowed silence duration in milliseconds.
        silence_thresh: Silence threshold in dBFS.

    Returns:
        Audio with long silences shortened.
    """
    # Detect silent sections
    silent_ranges = detect_silence(
        audio,
        min_silence_len=max_silence_ms,
        silence_thresh=silence_thresh,
    )

    if not silent_ranges:
        return audio

    # Process audio, keeping only max_silence_ms of each silent section
    result = PydubAudioSegment.empty()
    last_end = 0

    for silence_start, silence_end in silent_ranges:
        # Add audio before this silence
        result += audio[last_end:silence_start]

        # Add only max_silence_ms of silence
        silence_duration = silence_end - silence_start
        if silence_duration > max_silence_ms:
            # Add truncated silence
            result += audio[silence_start : silence_start + max_silence_ms]
        else:
            # Keep original silence
            result += audio[silence_start:silence_end]

        last_end = silence_end

    # Add remaining audio after last silence
    if last_end < len(audio):
        result += audio[last_end:]

    return result


def add_pause(
    audio: PydubAudioSegment, position_ms: int, duration_ms: int
) -> PydubAudioSegment:
    """Insert a pause (silence) at a specific position.

    Args:
        audio: The audio segment to modify.
        position_ms: Position in milliseconds to insert the pause.
        duration_ms: Duration of the pause in milliseconds.

    Returns:
        Audio with pause inserted.
    """
    # Create silence with same properties as input audio
    silence = PydubAudioSegment.silent(
        duration=duration_ms,
        frame_rate=audio.frame_rate,
    )

    # Ensure same channels
    if audio.channels == 2:
        silence = silence.set_channels(2)
    else:
        silence = silence.set_channels(1)

    # Split audio at position and insert silence
    position_ms = max(0, min(position_ms, len(audio)))
    before = audio[:position_ms]
    after = audio[position_ms:]

    return before + silence + after


# =============================================================================
# Export Functions
# =============================================================================


def export_audio(
    audio: PydubAudioSegment,
    filepath: str,
    format: str = "mp3",
    bitrate: str = "192k",
) -> str:
    """Export audio to a file with specified format and bitrate.

    Args:
        audio: The audio segment to export.
        filepath: Output file path.
        format: Audio format (mp3, m4a, wav, opus).
        bitrate: Bitrate for lossy formats (128k, 192k, 320k).

    Returns:
        Path to the exported file.

    Raises:
        AudioFormatError: If export fails.
    """
    # Ensure directory exists
    output_dir = os.path.dirname(filepath)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Validate format
    supported_formats = {"mp3", "m4a", "wav", "opus", "ogg", "flac"}
    format_lower = format.lower()
    if format_lower not in supported_formats:
        raise AudioFormatError(
            f"Unsupported format '{format}'. Supported: {supported_formats}"
        )

    # Validate bitrate
    valid_bitrates = {"64k", "128k", "192k", "256k", "320k"}
    if bitrate not in valid_bitrates:
        bitrate = "192k"

    try:
        export_params = {"format": format_lower}

        # Add bitrate for lossy formats
        if format_lower in {"mp3", "m4a", "opus", "ogg"}:
            export_params["bitrate"] = bitrate

        # For M4A, use AAC codec
        if format_lower == "m4a":
            export_params["codec"] = "aac"

        audio.export(filepath, **export_params)
        return filepath

    except Exception as e:
        raise AudioFormatError(f"Failed to export audio: {e}")


# =============================================================================
# Metadata Functions
# =============================================================================


def embed_metadata(filepath: str, metadata: dict) -> None:
    """Embed metadata into an audio file using mutagen.

    Args:
        filepath: Path to the audio file.
        metadata: Dictionary containing metadata fields:
            - title: Episode title
            - artist: Artist/host name
            - album: Podcast/show name
            - year: Release year
            - comment: Episode description
            - artwork: Path to artwork image file

    Raises:
        MetadataEmbedError: If metadata embedding fails.
    """
    try:
        from mutagen.easyid3 import EasyID3
        from mutagen.id3 import APIC, ID3
        from mutagen.mp3 import MP3
        from mutagen.mp4 import MP4, MP4Cover

        ext = Path(filepath).suffix.lower()

        if ext == ".mp3":
            # Handle MP3 files
            try:
                audio = EasyID3(filepath)
            except Exception:
                audio = MP3(filepath)
                audio.add_tags()
                audio = EasyID3(filepath)

            if "title" in metadata:
                audio["title"] = metadata["title"]
            if "artist" in metadata:
                audio["artist"] = metadata["artist"]
            if "album" in metadata:
                audio["album"] = metadata["album"]
            if "year" in metadata:
                audio["date"] = str(metadata["year"])

            audio.save()

            # Handle artwork separately for MP3
            if "artwork" in metadata and os.path.exists(metadata["artwork"]):
                audio = ID3(filepath)
                with open(metadata["artwork"], "rb") as img:
                    audio.add(
                        APIC(
                            encoding=3,
                            mime="image/jpeg",
                            type=3,
                            desc="Cover",
                            data=img.read(),
                        )
                    )
                audio.save()

        elif ext in (".m4a", ".mp4"):
            # Handle M4A/MP4 files
            audio = MP4(filepath)

            if "title" in metadata:
                audio["\xa9nam"] = [metadata["title"]]
            if "artist" in metadata:
                audio["\xa9ART"] = [metadata["artist"]]
            if "album" in metadata:
                audio["\xa9alb"] = [metadata["album"]]
            if "year" in metadata:
                audio["\xa9day"] = [str(metadata["year"])]
            if "comment" in metadata:
                audio["\xa9cmt"] = [metadata["comment"]]

            # Handle artwork for M4A
            if "artwork" in metadata and os.path.exists(metadata["artwork"]):
                with open(metadata["artwork"], "rb") as img:
                    artwork_data = img.read()
                    # Determine image format
                    if metadata["artwork"].lower().endswith(".png"):
                        image_format = MP4Cover.FORMAT_PNG
                    else:
                        image_format = MP4Cover.FORMAT_JPEG
                    audio["covr"] = [MP4Cover(artwork_data, imageformat=image_format)]

            audio.save()

        else:
            # For other formats, try generic mutagen approach
            from mutagen import File

            audio = File(filepath, easy=True)
            if audio is not None:
                if "title" in metadata:
                    audio["title"] = metadata["title"]
                if "artist" in metadata:
                    audio["artist"] = metadata["artist"]
                if "album" in metadata:
                    audio["album"] = metadata["album"]
                audio.save()

    except ImportError:
        raise MetadataEmbedError(
            "mutagen library is required for metadata embedding. "
            "Install with: pip install mutagen"
        )
    except Exception as e:
        raise MetadataEmbedError(f"Failed to embed metadata: {e}")


def embed_chapters(filepath: str, chapters: list[Chapter]) -> None:
    """Embed chapter markers into an MP4/M4A file.

    Args:
        filepath: Path to the audio file (must be M4A/MP4).
        chapters: List of Chapter objects with timing information.

    Raises:
        MetadataEmbedError: If chapter embedding fails.
        AudioFormatError: If file format doesn't support chapters.
    """
    ext = Path(filepath).suffix.lower()

    if ext not in (".m4a", ".mp4"):
        raise AudioFormatError(
            f"Chapter markers are only supported for M4A/MP4 files, got: {ext}"
        )

    try:
        from mutagen.mp4 import MP4

        audio = MP4(filepath)

        # Create chapter data
        # MP4 chapters use the 'chpl' atom (Nero chapters)
        # Format: list of (start_time_ms, title) tuples
        chapter_data = []
        for chapter in chapters:
            start_ms = int(chapter.start_time * 1000)
            chapter_data.append((start_ms, chapter.title))

        # Store chapters in custom atom
        # Note: Full chapter support requires specific MP4 atoms
        # This is a simplified implementation
        if chapter_data:
            # Store as custom metadata for now
            audio["\xa9cmt"] = [
                "Chapters: "
                + "; ".join(
                    f"{title} ({start // 1000 // 60}:{(start // 1000) % 60:02d})"
                    for start, title in chapter_data
                )
            ]
            audio.save()

    except ImportError:
        raise MetadataEmbedError(
            "mutagen library is required for chapter embedding. "
            "Install with: pip install mutagen"
        )
    except Exception as e:
        raise MetadataEmbedError(f"Failed to embed chapters: {e}")


# =============================================================================
# Waveform Generation
# =============================================================================


def generate_waveform_data(
    audio: PydubAudioSegment, num_points: int = 100
) -> list[float]:
    """Generate normalized waveform data for visualization.

    Args:
        audio: The audio segment to analyze.
        num_points: Number of data points to generate.

    Returns:
        List of normalized amplitude values (0.0 to 1.0).
    """
    # Get raw audio samples
    samples = audio.get_array_of_samples()

    if not samples:
        return [0.0] * num_points

    # Calculate samples per point
    samples_per_point = max(1, len(samples) // num_points)

    waveform = []
    max_amplitude = max(abs(min(samples)), abs(max(samples))) or 1

    for i in range(num_points):
        start_idx = i * samples_per_point
        end_idx = min(start_idx + samples_per_point, len(samples))

        if start_idx >= len(samples):
            waveform.append(0.0)
            continue

        # Get the peak amplitude in this segment
        segment_samples = samples[start_idx:end_idx]
        if segment_samples:
            peak = max(abs(min(segment_samples)), abs(max(segment_samples)))
            normalized = peak / max_amplitude
            waveform.append(normalized)
        else:
            waveform.append(0.0)

    return waveform


# =============================================================================
# Segment Assembly
# =============================================================================


def assemble_episode(
    audio_segments: list[AudioSegment],
    script: PodcastScript,
    config: PodcastConfig,
    output_path: Optional[str] = None,
) -> str:
    """Assemble audio segments into a complete episode.

    Args:
        audio_segments: List of AudioSegment objects with file paths.
        script: The podcast script for ordering information.
        config: Podcast configuration.
        output_path: Optional output path. If None, generates a path.

    Returns:
        Path to the assembled audio file.

    Raises:
        AudioFileNotFoundError: If segment audio files are not found.
        AudioProductionError: If assembly fails.
    """
    if not audio_segments:
        raise AudioProductionError("No audio segments provided for assembly")

    # Sort segments by their order in the script
    # Assuming segments are already in order, but verify
    sorted_segments = sorted(
        audio_segments,
        key=lambda x: next(
            (
                i
                for i, seg in enumerate(script.segments)
                if hasattr(x, "segment_id")
            ),
            0,
        ),
    )

    # Load and combine segments
    combined = PydubAudioSegment.empty()

    # Determine spacing based on config
    segment_spacing_ms = 500  # Default spacing
    if config.tone == "Casual":
        segment_spacing_ms = 300
    elif config.tone == "Professional":
        segment_spacing_ms = 700

    for i, segment in enumerate(sorted_segments):
        try:
            audio = load_audio(segment.audio_filepath)

            if i > 0:
                # Add spacing between segments
                silence = PydubAudioSegment.silent(duration=segment_spacing_ms)
                combined += silence

            combined += audio

        except AudioFileNotFoundError as e:
            raise AudioProductionError(
                f"Failed to load segment {i}: {e}"
            )

    # Generate output path if not provided
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"data/episodes/episode_{timestamp}.mp3"

    # Ensure directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Export assembled episode
    return export_audio(combined, output_path)


# =============================================================================
# Episode Production Pipeline
# =============================================================================


def produce_episode(
    audio_segments: list[AudioSegment],
    script: PodcastScript,
    config: PodcastConfig,
    music_config: Optional[dict] = None,
    output_dir: str = "data/episodes",
) -> PodcastEpisode:
    """Full production pipeline for creating a podcast episode.

    This function performs the complete production workflow:
    1. Load and normalize all segments
    2. Add intro music with crossfade (if configured)
    3. Assemble main content with transitions
    4. Add outro music (if configured)
    5. Apply final compression/normalization
    6. Export to configured format
    7. Create PodcastEpisode object with metadata

    Args:
        audio_segments: List of AudioSegment objects.
        script: The podcast script.
        config: Podcast configuration.
        music_config: Optional music configuration dict:
            - intro_music: Path to intro music file
            - outro_music: Path to outro music file
            - background_music: Path to background music file
            - transition_sound: Path to transition sound effect
            - intro_fade_duration: Fade duration in ms (default: 3000)
            - outro_fade_duration: Fade duration in ms (default: 3000)
            - music_volume_reduction: Volume reduction in dB (default: -10)
        output_dir: Directory to save the final episode.

    Returns:
        PodcastEpisode object with all metadata.

    Raises:
        AudioProductionError: If production fails.
    """
    if not audio_segments:
        raise AudioProductionError("No audio segments provided for production")

    music_config = music_config or {}

    # Step 1: Load and normalize all segments
    processed_segments = []
    for segment in audio_segments:
        try:
            audio = load_audio(segment.audio_filepath)
            audio = normalize_audio(audio)
            processed_segments.append(audio)
        except Exception as e:
            raise AudioProductionError(
                f"Failed to process segment '{segment.segment_id}': {e}"
            )

    # Step 2 & 3: Assemble main content with transitions
    combined = PydubAudioSegment.empty()

    # Determine transition style based on config
    use_crossfade = config.music_style != "None"
    crossfade_duration = 300 if config.tone == "Casual" else 500

    for i, audio in enumerate(processed_segments):
        if i == 0:
            combined = audio
        else:
            if use_crossfade and len(combined) > crossfade_duration:
                combined = crossfade_segments(combined, audio, crossfade_duration)
            else:
                # Add small gap between segments
                silence = PydubAudioSegment.silent(duration=200)
                combined = combined + silence + audio

    # Add transition sounds if configured
    if "transition_sound" in music_config:
        # Add transitions at segment boundaries
        transition_sound_path = music_config["transition_sound"]
        if os.path.exists(transition_sound_path):
            # Calculate segment boundaries
            current_pos = 0
            for i, segment in enumerate(audio_segments[:-1]):
                current_pos += int(segment.duration_seconds * 1000)
                try:
                    combined = add_transition_sound(
                        combined,
                        current_pos,
                        transition_sound_path,
                        volume_db=music_config.get("transition_volume", -10),
                    )
                except Exception:
                    pass  # Continue if transition sound fails

    # Step 4: Add intro music (if configured)
    if "intro_music" in music_config and config.music_style != "None":
        intro_path = music_config["intro_music"]
        if os.path.exists(intro_path):
            try:
                combined = add_intro_music(
                    combined,
                    intro_path,
                    fade_duration_ms=music_config.get("intro_fade_duration", 3000),
                    music_volume_reduction=music_config.get("music_volume_reduction", -10),
                )
            except Exception:
                # Log warning but continue
                pass

    # Step 5: Add outro music (if configured)
    if "outro_music" in music_config and config.music_style != "None":
        outro_path = music_config["outro_music"]
        if os.path.exists(outro_path):
            try:
                combined = add_outro_music(
                    combined,
                    outro_path,
                    fade_duration_ms=music_config.get("outro_fade_duration", 3000),
                )
            except Exception:
                # Log warning but continue
                pass

    # Add background music if configured
    if "background_music" in music_config and config.music_style != "None":
        bg_path = music_config["background_music"]
        if os.path.exists(bg_path):
            try:
                combined = add_background_music(
                    combined,
                    bg_path,
                    volume_reduction_db=music_config.get("bg_volume_reduction", -20),
                )
            except Exception:
                pass

    # Step 6: Apply final compression and normalization
    combined = apply_compression(combined, threshold=-20, ratio=4.0)
    combined = normalize_audio(combined, target_dbfs=-16.0)

    # Remove long silences
    combined = remove_long_silences(combined, max_silence_ms=1500)

    # Step 7: Export to configured format
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_title = "".join(
        c if c.isalnum() or c in " -_" else "_" for c in script.title
    ).strip()[:50]
    filename = f"{safe_title}_{timestamp}.mp3"
    output_path = os.path.join(output_dir, filename)

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Export
    export_audio(combined, output_path, format="mp3", bitrate="192k")

    # Create chapter markers
    chapters = create_chapter_markers(script, audio_segments)

    # Step 8: Embed metadata
    metadata = {
        "title": script.title,
        "album": "Podify Generated Podcast",
        "artist": "Podify",
        "year": datetime.now().year,
        "comment": script.description,
    }

    try:
        embed_metadata(output_path, metadata)
    except Exception:
        # Continue even if metadata embedding fails
        pass

    # Step 9: Create and return PodcastEpisode object
    duration_seconds = get_duration_seconds(combined)

    # Generate show notes from script
    show_notes = _generate_show_notes(script)

    episode = PodcastEpisode(
        id=str(uuid4()),
        script_id=script.id,
        title=script.title,
        description=script.description,
        show_notes=show_notes,
        audio_filepath=output_path,
        duration_seconds=duration_seconds,
        chapters=chapters,
        publish_date=datetime.now(),
        rss_metadata={
            "guid": str(uuid4()),
            "enclosure_url": output_path,
            "enclosure_type": "audio/mpeg",
            "enclosure_length": os.path.getsize(output_path) if os.path.exists(output_path) else 0,
        },
    )

    return episode


def _generate_show_notes(script: PodcastScript) -> str:
    """Generate show notes from a podcast script.

    Args:
        script: The podcast script.

    Returns:
        Formatted show notes string.
    """
    notes = [f"# {script.title}\n"]
    notes.append(f"{script.description}\n")
    notes.append("\n## Episode Outline\n")

    current_section = None
    for segment in script.segments:
        if segment.segment_type != current_section:
            current_section = segment.segment_type
            notes.append(f"\n### {current_section}\n")

        # Add segment notes if available
        if segment.notes:
            notes.append(f"- {segment.notes}\n")

    notes.append("\n---\n")
    notes.append(f"Duration: {int(script.total_duration_estimate // 60)} minutes\n")
    notes.append(f"Generated: {script.created_date.strftime('%Y-%m-%d')}\n")

    return "".join(notes)
