"""
Audio Enhancement Module for Podify.

This module provides advanced audio processing features including noise reduction,
voice enhancement, loudness normalization, and silence detection.

Optional dependencies:
    - scipy: For filtering and signal processing
    - librosa: For audio analysis
    - noisereduce: For background noise removal
    - pyloudnorm: For accurate LUFS measurement
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_silence as pydub_detect_silence

# Track available optional dependencies
_scipy_available = False
_librosa_available = False
_noisereduce_available = False
_pyloudnorm_available = False

# Try importing optional dependencies
try:
    import scipy
    from scipy import signal
    from scipy.ndimage import uniform_filter1d
    _scipy_available = True
except ImportError:
    scipy = None
    signal = None

try:
    import librosa
    _librosa_available = True
except ImportError:
    librosa = None

try:
    import noisereduce as nr
    _noisereduce_available = True
except ImportError:
    nr = None

try:
    import pyloudnorm as pyln
    _pyloudnorm_available = True
except ImportError:
    pyln = None


# Feature availability flag
ENHANCEMENT_AVAILABLE: bool = _scipy_available or _librosa_available or _noisereduce_available


def check_enhancement_deps() -> dict[str, bool]:
    """
    Check which optional enhancement features are available.

    Returns:
        Dictionary mapping dependency names to availability status.
    """
    return {
        "scipy": _scipy_available,
        "librosa": _librosa_available,
        "noisereduce": _noisereduce_available,
        "pyloudnorm": _pyloudnorm_available,
        "any_enhancement": ENHANCEMENT_AVAILABLE,
    }


def _audio_to_numpy(audio: AudioSegment) -> tuple[np.ndarray, int]:
    """
    Convert AudioSegment to numpy array.

    Args:
        audio: Input AudioSegment.

    Returns:
        Tuple of (samples as float32 array normalized to [-1, 1], sample rate).
    """
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)

    # Normalize to [-1, 1] based on bit depth
    max_val = float(2 ** (audio.sample_width * 8 - 1))
    samples = samples / max_val

    # Handle stereo audio
    if audio.channels == 2:
        samples = samples.reshape((-1, 2))

    return samples, audio.frame_rate


def _numpy_to_audio(
    samples: np.ndarray,
    sample_rate: int,
    sample_width: int = 2,
    channels: int = 1
) -> AudioSegment:
    """
    Convert numpy array back to AudioSegment.

    Args:
        samples: Audio samples as float32 array normalized to [-1, 1].
        sample_rate: Sample rate in Hz.
        sample_width: Bytes per sample (default 2 for 16-bit).
        channels: Number of audio channels.

    Returns:
        AudioSegment from the samples.
    """
    # Flatten stereo if needed
    if len(samples.shape) > 1:
        samples = samples.flatten()

    # Clip to prevent overflow
    samples = np.clip(samples, -1.0, 1.0)

    # Convert back to integer samples
    max_val = float(2 ** (sample_width * 8 - 1))
    int_samples = (samples * max_val).astype(np.int16)

    # Create AudioSegment
    audio = AudioSegment(
        int_samples.tobytes(),
        frame_rate=sample_rate,
        sample_width=sample_width,
        channels=channels
    )

    return audio


# =============================================================================
# Noise Reduction
# =============================================================================

def remove_background_noise(
    audio: AudioSegment,
    aggressiveness: float = 0.5
) -> AudioSegment:
    """
    Remove background noise using spectral gating.

    Uses noisereduce library for spectral gating noise reduction.
    Falls back to no-op if noisereduce is not available.

    Args:
        audio: Input audio to process.
        aggressiveness: Noise reduction strength from 0.0 (gentle) to 1.0 (aggressive).
                       Higher values remove more noise but may affect voice quality.

    Returns:
        Audio with reduced background noise, or original if noisereduce unavailable.
    """
    if not _noisereduce_available:
        return audio

    # Clamp aggressiveness
    aggressiveness = max(0.0, min(1.0, aggressiveness))

    samples, sample_rate = _audio_to_numpy(audio)

    # noisereduce parameters based on aggressiveness
    # prop_decrease controls how much noise is reduced
    prop_decrease = 0.5 + (aggressiveness * 0.5)  # 0.5 to 1.0

    # Handle stereo
    if len(samples.shape) > 1 and samples.shape[1] == 2:
        # Process each channel separately
        left = nr.reduce_noise(
            y=samples[:, 0],
            sr=sample_rate,
            prop_decrease=prop_decrease,
            stationary=True
        )
        right = nr.reduce_noise(
            y=samples[:, 1],
            sr=sample_rate,
            prop_decrease=prop_decrease,
            stationary=True
        )
        reduced = np.column_stack([left, right])
    else:
        reduced = nr.reduce_noise(
            y=samples.flatten() if len(samples.shape) > 1 else samples,
            sr=sample_rate,
            prop_decrease=prop_decrease,
            stationary=True
        )

    return _numpy_to_audio(reduced, sample_rate, audio.sample_width, audio.channels)


# =============================================================================
# Voice Enhancement
# =============================================================================

def enhance_voice_clarity(audio: AudioSegment) -> AudioSegment:
    """
    Enhance voice clarity with EQ adjustments.

    Boosts the 2-4kHz frequency range which adds presence and clarity
    to voice recordings. Requires scipy for filtering.

    Args:
        audio: Input audio to enhance.

    Returns:
        Enhanced audio, or original if scipy unavailable.
    """
    if not _scipy_available:
        return audio

    samples, sample_rate = _audio_to_numpy(audio)
    original_shape = samples.shape

    # Flatten for processing
    if len(samples.shape) > 1:
        samples = samples.flatten()

    # Design a peak filter for 2-4kHz presence boost
    # Center frequency at 3kHz with bandwidth covering 2-4kHz
    center_freq = 3000
    q_factor = 1.5  # Moderate Q for wide boost
    gain_db = 3.0

    # Convert to digital filter
    nyquist = sample_rate / 2

    if center_freq < nyquist:
        # Calculate filter coefficients for peaking EQ
        w0 = center_freq / nyquist

        # Simple bandpass to boost, then mix with original
        low_freq = 2000 / nyquist
        high_freq = min(4000 / nyquist, 0.99)  # Stay below Nyquist

        try:
            # Create bandpass filter for the presence region
            b, a = signal.butter(2, [low_freq, high_freq], btype='band')

            # Extract the presence frequencies
            presence = signal.filtfilt(b, a, samples)

            # Calculate gain multiplier
            gain_linear = 10 ** (gain_db / 20)

            # Add boosted presence to original
            enhanced = samples + presence * (gain_linear - 1)

            # Normalize to prevent clipping
            max_val = np.max(np.abs(enhanced))
            if max_val > 1.0:
                enhanced = enhanced / max_val

            samples = enhanced
        except Exception:
            # If filtering fails, return original
            pass

    # Reshape if was stereo
    if len(original_shape) > 1:
        samples = samples.reshape(original_shape)

    return _numpy_to_audio(samples, sample_rate, audio.sample_width, audio.channels)


def apply_de_essing(
    audio: AudioSegment,
    threshold: float = 0.5
) -> AudioSegment:
    """
    Reduce sibilance (harsh 's' sounds) in voice recordings.

    Uses frequency-selective compression to reduce harsh high frequencies
    while preserving natural voice character. Requires scipy.

    Args:
        audio: Input audio to process.
        threshold: Sensitivity from 0.0 (less reduction) to 1.0 (more reduction).

    Returns:
        De-essed audio, or original if scipy unavailable.
    """
    if not _scipy_available:
        return audio

    threshold = max(0.0, min(1.0, threshold))

    samples, sample_rate = _audio_to_numpy(audio)
    original_shape = samples.shape

    if len(samples.shape) > 1:
        samples = samples.flatten()

    nyquist = sample_rate / 2

    # Sibilance typically occurs in 4-8kHz range
    sibilance_low = min(4000 / nyquist, 0.99)
    sibilance_high = min(8000 / nyquist, 0.99)

    if sibilance_low >= sibilance_high:
        # Sample rate too low for de-essing
        if len(original_shape) > 1:
            samples = samples.reshape(original_shape)
        return _numpy_to_audio(samples, sample_rate, audio.sample_width, audio.channels)

    try:
        # Extract sibilant frequencies
        b, a = signal.butter(2, [sibilance_low, sibilance_high], btype='band')
        sibilance = signal.filtfilt(b, a, samples)

        # Calculate envelope of sibilance
        sib_envelope = np.abs(sibilance)

        # Smooth the envelope
        window_size = int(sample_rate * 0.01)  # 10ms window
        if window_size > 1:
            sib_envelope = uniform_filter1d(sib_envelope, window_size)

        # Calculate reduction based on threshold
        # Higher threshold = more sensitive to sibilance
        reduction_threshold = 0.1 * (1 - threshold) + 0.01

        # Calculate reduction amount
        reduction = np.where(
            sib_envelope > reduction_threshold,
            sib_envelope * threshold * 0.6,  # Reduce by up to 60%
            0
        )

        # Reduce sibilance
        processed = samples - sibilance * reduction

        # Normalize
        max_val = np.max(np.abs(processed))
        if max_val > 1.0:
            processed = processed / max_val

        samples = processed

    except Exception:
        pass

    if len(original_shape) > 1:
        samples = samples.reshape(original_shape)

    return _numpy_to_audio(samples, sample_rate, audio.sample_width, audio.channels)


def add_presence_boost(
    audio: AudioSegment,
    gain_db: float = 3.0
) -> AudioSegment:
    """
    Boost high-mid frequencies for improved clarity and presence.

    Adds a subtle boost in the 3-6kHz range to help voice cut through
    in a mix and sound more present.

    Args:
        audio: Input audio to process.
        gain_db: Amount of boost in decibels (default 3.0).

    Returns:
        Audio with presence boost, or original if scipy unavailable.
    """
    if not _scipy_available:
        return audio

    samples, sample_rate = _audio_to_numpy(audio)
    original_shape = samples.shape

    if len(samples.shape) > 1:
        samples = samples.flatten()

    nyquist = sample_rate / 2

    # Presence range: 3-6kHz
    low_freq = min(3000 / nyquist, 0.99)
    high_freq = min(6000 / nyquist, 0.99)

    if low_freq >= high_freq:
        if len(original_shape) > 1:
            samples = samples.reshape(original_shape)
        return _numpy_to_audio(samples, sample_rate, audio.sample_width, audio.channels)

    try:
        # Extract presence frequencies
        b, a = signal.butter(2, [low_freq, high_freq], btype='band')
        presence = signal.filtfilt(b, a, samples)

        # Calculate gain
        gain_linear = 10 ** (gain_db / 20) - 1

        # Add boosted presence
        boosted = samples + presence * gain_linear

        # Soft clip to prevent harsh clipping
        max_val = np.max(np.abs(boosted))
        if max_val > 1.0:
            boosted = np.tanh(boosted / max_val) * max_val
            boosted = boosted / np.max(np.abs(boosted))

        samples = boosted

    except Exception:
        pass

    if len(original_shape) > 1:
        samples = samples.reshape(original_shape)

    return _numpy_to_audio(samples, sample_rate, audio.sample_width, audio.channels)


# =============================================================================
# Loudness Normalization
# =============================================================================

def _measure_loudness_lufs(audio: AudioSegment) -> float:
    """
    Measure integrated loudness in LUFS.

    Uses pyloudnorm if available, otherwise estimates from dBFS.

    Args:
        audio: Audio to measure.

    Returns:
        Loudness in LUFS.
    """
    if _pyloudnorm_available:
        samples, sample_rate = _audio_to_numpy(audio)

        # pyloudnorm expects stereo or mono
        if len(samples.shape) == 1:
            samples = samples.reshape(-1, 1)

        meter = pyln.Meter(sample_rate)
        try:
            loudness = meter.integrated_loudness(samples)
            if np.isfinite(loudness):
                return loudness
        except Exception:
            pass

    # Fallback: estimate from dBFS
    # LUFS is typically close to dBFS for speech but slightly different
    # We apply a rough correction factor
    dbfs = audio.dBFS

    # Speech typically measures about 1-3 dB higher in LUFS than peak dBFS
    estimated_lufs = dbfs - 1.5

    return estimated_lufs


def normalize_loudness(
    audio: AudioSegment,
    target_lufs: float = -16.0
) -> AudioSegment:
    """
    Normalize audio loudness to target LUFS level.

    Standard podcast loudness is -16 LUFS.
    Uses pyloudnorm for accurate measurement if available,
    otherwise uses dBFS approximation.

    Args:
        audio: Input audio to normalize.
        target_lufs: Target loudness in LUFS (default -16 for podcasts).

    Returns:
        Loudness-normalized audio.
    """
    current_lufs = _measure_loudness_lufs(audio)

    if not np.isfinite(current_lufs):
        return audio

    # Calculate required gain
    gain_db = target_lufs - current_lufs

    # Limit gain to prevent extreme adjustments
    gain_db = max(-20, min(20, gain_db))

    # Apply gain
    normalized = audio + gain_db

    return normalized


def apply_true_peak_limiting(
    audio: AudioSegment,
    ceiling_db: float = -1.0
) -> AudioSegment:
    """
    Apply true peak limiting to prevent clipping.

    Reduces peaks that exceed the ceiling while maintaining
    overall loudness. Prevents digital clipping on playback.

    Args:
        audio: Input audio to limit.
        ceiling_db: Maximum peak level in dB (default -1.0).

    Returns:
        Peak-limited audio.
    """
    samples, sample_rate = _audio_to_numpy(audio)

    # Calculate current peak
    current_peak = np.max(np.abs(samples))
    current_peak_db = 20 * np.log10(current_peak) if current_peak > 0 else -100

    # Calculate ceiling in linear
    ceiling_linear = 10 ** (ceiling_db / 20)

    if current_peak > ceiling_linear:
        # Need to limit
        # Simple approach: apply gain reduction
        gain_reduction = ceiling_linear / current_peak
        samples = samples * gain_reduction

        # For more sophisticated limiting, use soft knee
        if _scipy_available:
            # Apply soft clipping for peaks near ceiling
            threshold = ceiling_linear * 0.9

            # Find samples above threshold
            above_threshold = np.abs(samples) > threshold

            if np.any(above_threshold):
                # Apply soft saturation to peaks
                samples = np.where(
                    np.abs(samples) > threshold,
                    np.sign(samples) * (threshold + np.tanh((np.abs(samples) - threshold) * 2) * (ceiling_linear - threshold)),
                    samples
                )

    return _numpy_to_audio(samples, sample_rate, audio.sample_width, audio.channels)


# =============================================================================
# Silence Detection and Trimming
# =============================================================================

def detect_silences(
    audio: AudioSegment,
    min_silence_len: int = 500,
    silence_thresh: int = -40
) -> list[tuple[int, int]]:
    """
    Detect silent regions in audio.

    Uses pydub's silence detection to find periods of low audio level.

    Args:
        audio: Audio to analyze.
        min_silence_len: Minimum silence length in milliseconds.
        silence_thresh: Silence threshold in dBFS.

    Returns:
        List of (start_ms, end_ms) tuples for each silent region.
    """
    silences = pydub_detect_silence(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh
    )

    return silences


def smart_trim_silences(
    audio: AudioSegment,
    max_silence_ms: int = 800,
    min_silence_ms: int = 200
) -> AudioSegment:
    """
    Intelligently trim silences while preserving natural pacing.

    Removes excessive silence (dead air) while keeping enough pause
    for natural speech rhythm. Short pauses are preserved completely,
    long pauses are shortened but not removed.

    Args:
        audio: Audio to process.
        max_silence_ms: Maximum allowed silence duration.
        min_silence_ms: Minimum silence to preserve for natural pacing.

    Returns:
        Audio with trimmed silences.
    """
    # Detect silences
    silences = detect_silences(
        audio,
        min_silence_len=min_silence_ms,
        silence_thresh=-40
    )

    if not silences:
        return audio

    # Process silences from end to start (to preserve indices)
    silences.sort(reverse=True, key=lambda x: x[0])

    result = audio

    for start_ms, end_ms in silences:
        silence_duration = end_ms - start_ms

        if silence_duration > max_silence_ms:
            # Calculate how much to trim
            trim_amount = silence_duration - max_silence_ms

            # Keep half of max_silence at start, half at end
            keep_at_start = min_silence_ms
            keep_at_end = max_silence_ms - min_silence_ms

            # Calculate trim points
            trim_start = start_ms + keep_at_start
            trim_end = end_ms - keep_at_end

            if trim_end > trim_start:
                # Remove the middle of the silence
                result = result[:trim_start] + result[trim_end:]

    return result


# =============================================================================
# Audio Analysis
# =============================================================================

@dataclass
class AudioAnalysis:
    """Comprehensive audio analysis results."""
    duration_seconds: float
    loudness_lufs: float
    peak_db: float
    speech_percentage: float
    quality_score: float  # 0-100


def _estimate_speech_percentage(audio: AudioSegment) -> float:
    """
    Estimate the percentage of audio containing speech.

    Uses silence detection to estimate how much of the audio
    contains actual speech vs silence/background.

    Args:
        audio: Audio to analyze.

    Returns:
        Percentage of audio containing speech (0-100).
    """
    duration_ms = len(audio)

    if duration_ms == 0:
        return 0.0

    # Detect silences
    silences = detect_silences(audio, min_silence_len=300, silence_thresh=-35)

    # Calculate total silence duration
    total_silence_ms = sum(end - start for start, end in silences)

    # Calculate speech percentage
    speech_ms = duration_ms - total_silence_ms
    speech_percentage = (speech_ms / duration_ms) * 100

    return max(0.0, min(100.0, speech_percentage))


def _calculate_quality_score(
    audio: AudioSegment,
    loudness_lufs: float,
    peak_db: float,
    speech_percentage: float
) -> float:
    """
    Calculate an overall quality score for the audio.

    Considers loudness, headroom, speech content, and other factors.

    Args:
        audio: Audio to analyze.
        loudness_lufs: Measured loudness.
        peak_db: Peak level.
        speech_percentage: Percentage of speech content.

    Returns:
        Quality score from 0 to 100.
    """
    score = 50.0  # Start at baseline

    # Loudness scoring (-16 LUFS is ideal for podcasts)
    ideal_lufs = -16.0
    lufs_deviation = abs(loudness_lufs - ideal_lufs)

    if lufs_deviation < 2:
        score += 15  # Excellent loudness
    elif lufs_deviation < 4:
        score += 10  # Good loudness
    elif lufs_deviation < 8:
        score += 5  # Acceptable
    else:
        score -= 10  # Poor loudness

    # Peak headroom scoring (should have some headroom, not be clipped)
    if -3 <= peak_db <= -1:
        score += 15  # Ideal headroom
    elif -6 <= peak_db < -3:
        score += 10  # Good headroom
    elif peak_db < -6:
        score += 5  # Too quiet
    elif peak_db > -0.5:
        score -= 15  # Likely clipping

    # Speech percentage scoring
    if speech_percentage >= 70:
        score += 10  # Good speech content
    elif speech_percentage >= 50:
        score += 5  # Moderate speech
    elif speech_percentage < 30:
        score -= 5  # Low speech content

    # Dynamic range consideration
    samples, _ = _audio_to_numpy(audio)
    if len(samples) > 0:
        # RMS to peak ratio indicates dynamic range
        rms = np.sqrt(np.mean(samples ** 2))
        peak = np.max(np.abs(samples))

        if peak > 0:
            crest_factor = peak / rms

            # Good crest factor for speech is around 4-10
            if 4 <= crest_factor <= 10:
                score += 10  # Good dynamics
            elif crest_factor > 10:
                score += 5  # Very dynamic (maybe too much)
            elif crest_factor < 3:
                score -= 5  # Over-compressed

    return max(0.0, min(100.0, score))


def analyze_audio(audio: AudioSegment) -> AudioAnalysis:
    """
    Perform comprehensive analysis of audio.

    Analyzes loudness, peaks, speech content, and overall quality.

    Args:
        audio: Audio to analyze.

    Returns:
        AudioAnalysis with all measurements.
    """
    duration_seconds = len(audio) / 1000.0

    # Measure loudness
    loudness_lufs = _measure_loudness_lufs(audio)

    # Measure peak
    samples, _ = _audio_to_numpy(audio)
    peak_linear = np.max(np.abs(samples)) if len(samples) > 0 else 0
    peak_db = 20 * np.log10(peak_linear) if peak_linear > 0 else -100

    # Estimate speech percentage
    speech_percentage = _estimate_speech_percentage(audio)

    # Calculate quality score
    quality_score = _calculate_quality_score(
        audio, loudness_lufs, peak_db, speech_percentage
    )

    return AudioAnalysis(
        duration_seconds=duration_seconds,
        loudness_lufs=loudness_lufs,
        peak_db=peak_db,
        speech_percentage=speech_percentage,
        quality_score=quality_score
    )


# =============================================================================
# Comparison Tools
# =============================================================================

def compare_audio(
    original: AudioSegment,
    processed: AudioSegment
) -> dict:
    """
    Compare metrics between original and processed audio.

    Args:
        original: Original audio before processing.
        processed: Audio after processing.

    Returns:
        Dictionary with comparison metrics:
        - loudness_change: Change in LUFS
        - peak_change: Change in peak dB
        - duration_change: Change in duration (seconds)
    """
    # Analyze both versions
    original_analysis = analyze_audio(original)
    processed_analysis = analyze_audio(processed)

    return {
        "loudness_change": processed_analysis.loudness_lufs - original_analysis.loudness_lufs,
        "peak_change": processed_analysis.peak_db - original_analysis.peak_db,
        "duration_change": processed_analysis.duration_seconds - original_analysis.duration_seconds,
        "original_loudness_lufs": original_analysis.loudness_lufs,
        "processed_loudness_lufs": processed_analysis.loudness_lufs,
        "original_peak_db": original_analysis.peak_db,
        "processed_peak_db": processed_analysis.peak_db,
        "original_duration_seconds": original_analysis.duration_seconds,
        "processed_duration_seconds": processed_analysis.duration_seconds,
        "original_quality_score": original_analysis.quality_score,
        "processed_quality_score": processed_analysis.quality_score,
    }


# =============================================================================
# Processing Presets
# =============================================================================

PRESETS: dict[str, dict] = {
    "podcast_standard": {
        "normalize_lufs": -16,
        "remove_noise": True,
        "noise_aggressiveness": 0.3,
        "enhance_voice": True,
        "trim_silences": True,
        "max_silence": 800
    },
    "broadcast": {
        "normalize_lufs": -24,
        "remove_noise": True,
        "noise_aggressiveness": 0.5,
        "enhance_voice": True,
        "de_ess": True,
        "true_peak_limit": -3
    },
    "audiobook": {
        "normalize_lufs": -18,
        "remove_noise": True,
        "noise_aggressiveness": 0.2,
        "enhance_voice": False,
        "trim_silences": True,
        "max_silence": 1000
    },
    "raw": {}  # No processing
}


def apply_preset(audio: AudioSegment, preset_name: str) -> AudioSegment:
    """
    Apply a processing preset to audio.

    Available presets:
    - podcast_standard: -16 LUFS, light noise reduction, voice enhancement
    - broadcast: -24 LUFS, moderate noise reduction, de-essing
    - audiobook: -18 LUFS, light noise reduction, silence trimming
    - raw: No processing

    Args:
        audio: Audio to process.
        preset_name: Name of preset to apply.

    Returns:
        Processed audio.

    Raises:
        ValueError: If preset_name is not recognized.
    """
    if preset_name not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {available}")

    preset = PRESETS[preset_name]

    if not preset:  # raw preset
        return audio

    processed = audio

    # Apply noise reduction
    if preset.get("remove_noise", False):
        aggressiveness = preset.get("noise_aggressiveness", 0.5)
        processed = remove_background_noise(processed, aggressiveness)

    # Apply voice enhancement
    if preset.get("enhance_voice", False):
        processed = enhance_voice_clarity(processed)

    # Apply de-essing
    if preset.get("de_ess", False):
        processed = apply_de_essing(processed)

    # Trim silences
    if preset.get("trim_silences", False):
        max_silence = preset.get("max_silence", 800)
        processed = smart_trim_silences(processed, max_silence_ms=max_silence)

    # Normalize loudness
    if "normalize_lufs" in preset:
        target_lufs = preset["normalize_lufs"]
        processed = normalize_loudness(processed, target_lufs)

    # Apply true peak limiting
    if "true_peak_limit" in preset:
        ceiling = preset["true_peak_limit"]
        processed = apply_true_peak_limiting(processed, ceiling)

    return processed


# =============================================================================
# Batch Processing
# =============================================================================

def process_audio_file(
    input_path: str,
    output_path: str,
    preset: str = "podcast_standard"
) -> AudioAnalysis:
    """
    Process a single audio file with a preset.

    Args:
        input_path: Path to input audio file.
        output_path: Path for output audio file.
        preset: Preset name to apply.

    Returns:
        AudioAnalysis of the processed audio.

    Raises:
        FileNotFoundError: If input file doesn't exist.
        ValueError: If preset is not recognized.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Load audio
    audio = AudioSegment.from_file(str(input_path))

    # Process with preset
    processed = apply_preset(audio, preset)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine output format from extension
    output_format = output_path.suffix.lstrip('.').lower()
    if output_format == 'mp3':
        processed.export(str(output_path), format='mp3', bitrate='192k')
    elif output_format == 'wav':
        processed.export(str(output_path), format='wav')
    elif output_format in ('ogg', 'oga'):
        processed.export(str(output_path), format='ogg')
    elif output_format == 'flac':
        processed.export(str(output_path), format='flac')
    else:
        # Default to mp3
        processed.export(str(output_path), format='mp3', bitrate='192k')

    # Analyze processed audio
    return analyze_audio(processed)


def process_audio_folder(
    input_dir: str,
    output_dir: str,
    preset: str = "podcast_standard"
) -> list[AudioAnalysis]:
    """
    Batch process all audio files in a folder.

    Processes all supported audio files (mp3, wav, ogg, flac, m4a)
    and saves them to the output directory with the same names.

    Args:
        input_dir: Directory containing audio files.
        output_dir: Directory for processed audio files.
        preset: Preset name to apply to all files.

    Returns:
        List of AudioAnalysis for each processed file.

    Raises:
        FileNotFoundError: If input directory doesn't exist.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Supported extensions
    supported_extensions = {'.mp3', '.wav', '.ogg', '.flac', '.m4a', '.aac', '.wma'}

    results = []

    for file_path in input_dir.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            output_path = output_dir / file_path.name

            try:
                analysis = process_audio_file(
                    str(file_path),
                    str(output_path),
                    preset
                )
                results.append(analysis)
            except Exception as e:
                # Log error but continue processing
                print(f"Error processing {file_path}: {e}")

    return results
