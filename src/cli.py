"""
Command-Line Interface for Podify Podcast Generator.

This module provides the main CLI interface for Podify, supporting:
- Podcast generation from various sources
- Batch processing of multiple sources
- RSS feed monitoring
- Voice management and preview
- Configuration management
- Usage statistics

Usage:
    podify generate <source> [options]
    podify batch <folder_or_file> [options]
    podify monitor <rss_url> [options]
    podify voices [options]
    podify config [options]
    podify stats [options]
"""

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import yaml

# ============================================================================
# Version and Constants
# ============================================================================

__version__ = "0.1.0"

# Valid choices for various options
VALID_STYLES = ["Solo_Explainer", "Interview", "Conversation", "News_Brief", "Deep_Dive", "Story"]
VALID_DURATIONS = [5, 10, 15, 30, 60]
VALID_TONES = ["Professional", "Casual", "Educational", "Entertaining"]
VALID_AUDIENCES = ["General", "Informed", "Expert"]
VALID_VOICES = ["alex", "sarah", "marcus", "emma", "james", "lily"]
VALID_FORMATS = ["mp3", "m4a", "wav"]
VALID_QUALITIES = ["draft", "standard", "high"]
VALID_PERIODS = ["day", "week", "month", "all"]

# Config file locations
CONFIG_PATHS = [
    Path.home() / ".podify" / "config.yaml",
    Path("./podify.yaml"),
]


# ============================================================================
# Configuration Management
# ============================================================================


def load_config() -> dict:
    """
    Load configuration from config files and environment variables.

    Priority (highest to lowest):
    1. Environment variables
    2. Local config (./podify.yaml)
    3. User config (~/.podify/config.yaml)
    4. Built-in defaults

    Returns:
        Merged configuration dictionary.
    """
    config = {
        "anthropic_api_key": None,
        "openai_api_key": None,
        "elevenlabs_api_key": None,
        "defaults": {
            "style": "Conversation",
            "duration": 15,
            "tone": "Casual",
            "voice": "sarah",
            "quality": "standard",
            "format": "mp3",
        },
        "output": {
            "directory": "./podcasts",
            "naming": "{date}_{title}",
        },
        "music": {
            "intro": None,
            "outro": None,
        },
    }

    # Load from config files (reverse order so local overrides user)
    for config_path in reversed(CONFIG_PATHS):
        if config_path.exists():
            try:
                with open(config_path, "r") as f:
                    file_config = yaml.safe_load(f) or {}
                    config = _merge_config(config, file_config)
            except Exception as e:
                print_warning(f"Failed to load config from {config_path}: {e}")

    # Environment variable overrides
    env_mappings = {
        "ANTHROPIC_API_KEY": "anthropic_api_key",
        "OPENAI_API_KEY": "openai_api_key",
        "ELEVENLABS_API_KEY": "elevenlabs_api_key",
        "PODIFY_STYLE": ("defaults", "style"),
        "PODIFY_DURATION": ("defaults", "duration"),
        "PODIFY_TONE": ("defaults", "tone"),
        "PODIFY_VOICE": ("defaults", "voice"),
        "PODIFY_QUALITY": ("defaults", "quality"),
        "PODIFY_FORMAT": ("defaults", "format"),
        "PODIFY_OUTPUT_DIR": ("output", "directory"),
    }

    for env_var, config_key in env_mappings.items():
        value = os.environ.get(env_var)
        if value:
            if isinstance(config_key, tuple):
                section, key = config_key
                if section not in config:
                    config[section] = {}
                # Convert to int if it looks like a number
                if key == "duration":
                    try:
                        value = int(value)
                    except ValueError:
                        pass
                config[section][key] = value
            else:
                config[config_key] = value

    # Expand environment variables in config values (for ${VAR} syntax)
    config = _expand_env_vars(config)

    return config


def _merge_config(base: dict, override: dict) -> dict:
    """Recursively merge override config into base config."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_config(result[key], value)
        else:
            result[key] = value
    return result


def _expand_env_vars(config: Any) -> Any:
    """Expand ${VAR} environment variable references in config values."""
    if isinstance(config, dict):
        return {k: _expand_env_vars(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [_expand_env_vars(item) for item in config]
    elif isinstance(config, str):
        # Handle ${VAR} syntax
        import re
        pattern = r'\$\{([^}]+)\}'
        def replace(match):
            var_name = match.group(1)
            return os.environ.get(var_name, "")
        return re.sub(pattern, replace, config)
    return config


def save_config(config: dict, path: Optional[Path] = None) -> None:
    """Save configuration to file."""
    if path is None:
        path = CONFIG_PATHS[0]  # Default to user config

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)


def create_default_config(path: Optional[Path] = None) -> Path:
    """Create a default configuration file."""
    if path is None:
        path = CONFIG_PATHS[0]

    default_config = {
        "anthropic_api_key": "${ANTHROPIC_API_KEY}",
        "openai_api_key": "${OPENAI_API_KEY}",
        "elevenlabs_api_key": "${ELEVENLABS_API_KEY}",
        "defaults": {
            "style": "Conversation",
            "duration": 15,
            "tone": "Casual",
            "voice": "sarah",
            "quality": "standard",
            "format": "mp3",
        },
        "output": {
            "directory": "./podcasts",
            "naming": "{date}_{title}",
        },
        "music": {
            "intro": "./music/intro.mp3",
            "outro": "./music/outro.mp3",
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(default_config, f, default_flow_style=False)
        f.write("\n# Example configuration for Podify\n")
        f.write("# API keys can be set via environment variables or directly here\n")

    return path


# ============================================================================
# Output Helpers
# ============================================================================


def print_error(message: str) -> None:
    """Print an error message in red."""
    print(f"\033[91mError: {message}\033[0m", file=sys.stderr)


def print_warning(message: str) -> None:
    """Print a warning message in yellow."""
    print(f"\033[93mWarning: {message}\033[0m", file=sys.stderr)


def print_success(message: str) -> None:
    """Print a success message in green."""
    print(f"\033[92m{message}\033[0m")


def print_info(message: str) -> None:
    """Print an info message in blue."""
    print(f"\033[94m{message}\033[0m")


def print_progress(stage: str, current: int = 0, total: int = 0, estimate: str = "") -> None:
    """
    Print progress information.

    Args:
        stage: Current stage name (e.g., "Ingesting", "Generating script")
        current: Current step number
        total: Total steps
        estimate: Estimated time remaining
    """
    if total > 0:
        percentage = int((current / total) * 100)
        bar_length = 30
        filled = int(bar_length * current / total)
        bar = "=" * filled + "-" * (bar_length - filled)
        time_str = f" ({estimate})" if estimate else ""
        print(f"\r{stage}: [{bar}] {percentage}%{time_str}", end="", flush=True)
    else:
        print(f"{stage}...", flush=True)


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds / 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds / 3600)
        minutes = int((seconds % 3600) / 60)
        return f"{hours}h {minutes}m"


def format_cost(cost: float) -> str:
    """Format cost in dollars."""
    if cost < 0.01:
        return f"${cost:.4f}"
    elif cost < 1:
        return f"${cost:.2f}"
    else:
        return f"${cost:.2f}"


# ============================================================================
# API Key Validation
# ============================================================================


def check_api_keys(config: dict, required: list[str] = None) -> bool:
    """
    Check if required API keys are configured.

    Args:
        config: Configuration dictionary
        required: List of required API keys (default: ["anthropic", "openai"])

    Returns:
        True if all required keys are present, False otherwise.
    """
    if required is None:
        required = ["anthropic", "openai"]

    missing = []

    if "anthropic" in required and not config.get("anthropic_api_key"):
        missing.append("ANTHROPIC_API_KEY")

    if "openai" in required and not config.get("openai_api_key"):
        missing.append("OPENAI_API_KEY")

    if "elevenlabs" in required and not config.get("elevenlabs_api_key"):
        missing.append("ELEVENLABS_API_KEY")

    if missing:
        print_error("Missing required API keys:")
        for key in missing:
            print(f"  - {key}")
        print("\nSet them via environment variables or in your config file:")
        print(f"  export {missing[0]}=your-api-key")
        print("\nOr run 'podify config --init' to create a config file.")
        return False

    return True


# ============================================================================
# Subcommand: generate
# ============================================================================


def cmd_generate(args: argparse.Namespace, config: dict) -> int:
    """
    Generate a podcast from a source.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    # Check API keys
    if not check_api_keys(config):
        return 1

    # Handle stdin input
    source = args.source
    if source == "-":
        print_info("Reading from stdin...")
        source = sys.stdin.read()
        if not source.strip():
            print_error("No input received from stdin")
            return 1

    # Get options with defaults from config
    defaults = config.get("defaults", {})
    style = args.style or defaults.get("style", "Conversation")
    duration = args.duration or defaults.get("duration", 15)
    tone = args.tone or defaults.get("tone", "Casual")
    audience = args.audience or "General"
    voice = args.voice or defaults.get("voice", "sarah")
    audio_format = args.format or defaults.get("format", "mp3")
    quality = args.quality or defaults.get("quality", "standard")
    include_music = not args.no_music
    dry_run = args.dry_run

    output_path = args.output
    if not output_path:
        output_dir = config.get("output", {}).get("directory", "./podcasts")
        naming = config.get("output", {}).get("naming", "{date}_{title}")
        # Generate default output path
        date_str = datetime.now().strftime("%Y%m%d")
        output_name = naming.format(date=date_str, title="episode")
        output_path = str(Path(output_dir) / f"{output_name}.{audio_format}")

    # Display configuration
    print_info(f"Generating podcast from: {source[:100]}{'...' if len(str(source)) > 100 else ''}")
    print(f"  Style: {style}")
    print(f"  Duration: {duration} minutes")
    print(f"  Tone: {tone}")
    print(f"  Audience: {audience}")
    print(f"  Voice: {voice}")
    print(f"  Quality: {quality}")
    print(f"  Format: {audio_format}")
    print(f"  Music: {'enabled' if include_music else 'disabled'}")
    if dry_run:
        print("  Mode: DRY RUN (script only)")
    print(f"  Output: {output_path}")
    print()

    try:
        # Import here to avoid circular imports and speed up CLI startup
        from src.ingestion import auto_ingest
        from src.models import PodcastConfig

        # Step 1: Ingest content
        print_progress("Ingesting content")
        start_time = time.time()
        content = auto_ingest(source)
        ingest_time = time.time() - start_time
        print()
        print_success(f"Ingested: {content.title} ({content.word_count} words)")
        print(f"  Read time estimate: {content.estimated_read_time} minutes")

        # Step 2: Create podcast config
        podcast_config = PodcastConfig(
            style=style,
            target_duration_minutes=duration,
            tone=tone,
            audience_level=audience,
            include_intro=include_music,
            include_outro=include_music,
            music_style="Subtle" if include_music else "None",
        )

        # Step 3: Generate script
        print()
        print_progress("Generating script")
        # TODO: Implement script generation when script_generator module is ready
        # For now, we'll show a placeholder
        print()
        print_info("Script generation requires the script_generator module (not yet implemented)")

        if dry_run:
            print()
            print_success("Dry run complete. Script would be generated here.")
            return 0

        # Step 4: Synthesize audio
        print()
        print_progress("Synthesizing audio")
        # TODO: Implement audio synthesis
        print()
        print_info("Audio synthesis requires full pipeline implementation")

        # Step 5: Produce final output
        print()
        print_progress("Producing final audio")
        # TODO: Implement audio production
        print()
        print_info("Final production requires the audio_producer module")

        # Show estimated cost
        # TODO: Calculate actual cost
        print()
        print_info("Estimated cost: $0.05 - $0.15 (varies by content length)")

        return 0

    except FileNotFoundError as e:
        print_error(f"File not found: {e}")
        return 1
    except ValueError as e:
        print_error(f"Invalid input: {e}")
        return 1
    except Exception as e:
        print_error(f"Generation failed: {e}")
        if os.environ.get("PODIFY_DEBUG"):
            import traceback
            traceback.print_exc()
        return 1


# ============================================================================
# Subcommand: batch
# ============================================================================


def cmd_batch(args: argparse.Namespace, config: dict) -> int:
    """
    Process multiple sources in batch.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    # Check API keys
    if not check_api_keys(config):
        return 1

    source_path = Path(args.folder_or_file)

    if not source_path.exists():
        print_error(f"Path not found: {source_path}")
        return 1

    # Load batch config if provided
    batch_config = config.copy()
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print_error(f"Config file not found: {args.config}")
            return 1
        try:
            with open(config_path, "r") as f:
                batch_config = _merge_config(batch_config, yaml.safe_load(f) or {})
        except Exception as e:
            print_error(f"Failed to load config file: {e}")
            return 1

    output_dir = args.output_dir or batch_config.get("output", {}).get("directory", "./podcasts")
    parallel = args.parallel or 1

    # Collect sources
    sources = []
    if source_path.is_dir():
        # Process all files in directory
        supported_extensions = [".pdf", ".docx", ".md", ".txt", ".markdown"]
        for ext in supported_extensions:
            sources.extend(source_path.glob(f"*{ext}"))
        sources.extend(source_path.glob("*.url"))  # URL list files
    elif source_path.suffix in [".txt", ".url"]:
        # Read URLs from file
        with open(source_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    sources.append(line)
    else:
        # Single file
        sources.append(source_path)

    if not sources:
        print_error("No sources found to process")
        return 1

    print_info(f"Found {len(sources)} sources to process")
    print(f"  Output directory: {output_dir}")
    print(f"  Parallel jobs: {parallel}")
    print()

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Process sources
    successful = 0
    failed = 0

    for i, source in enumerate(sources, 1):
        source_str = str(source)
        source_name = Path(source_str).stem if Path(source_str).exists() else source_str[:50]
        print(f"[{i}/{len(sources)}] Processing: {source_name}")

        try:
            # Create args for generate command
            gen_args = argparse.Namespace(
                source=source_str,
                style=batch_config.get("defaults", {}).get("style"),
                duration=batch_config.get("defaults", {}).get("duration"),
                tone=batch_config.get("defaults", {}).get("tone"),
                audience=batch_config.get("defaults", {}).get("audience"),
                voice=batch_config.get("defaults", {}).get("voice"),
                format=batch_config.get("defaults", {}).get("format"),
                quality=batch_config.get("defaults", {}).get("quality"),
                output=str(Path(output_dir) / f"{source_name}.mp3"),
                no_music=False,
                dry_run=False,
            )

            result = cmd_generate(gen_args, batch_config)
            if result == 0:
                successful += 1
            else:
                failed += 1

        except Exception as e:
            print_error(f"Failed to process {source_name}: {e}")
            failed += 1

        print()

    # Summary
    print()
    print_info("Batch processing complete:")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(sources)}")

    return 0 if failed == 0 else 1


# ============================================================================
# Subcommand: monitor
# ============================================================================


def cmd_monitor(args: argparse.Namespace, config: dict) -> int:
    """
    Monitor an RSS feed for new content.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    # Check API keys
    if not check_api_keys(config):
        return 1

    rss_url = args.rss_url
    output_dir = args.output_dir or config.get("output", {}).get("directory", "./podcasts")
    interval = args.interval or 60  # minutes
    daemon = args.daemon

    print_info(f"Monitoring RSS feed: {rss_url}")
    print(f"  Output directory: {output_dir}")
    print(f"  Check interval: {interval} minutes")
    print(f"  Daemon mode: {'enabled' if daemon else 'disabled'}")
    print()

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if daemon:
        print_info("Running in daemon mode. Press Ctrl+C to stop.")
        # TODO: Implement proper daemonization

    processed_entries = set()

    try:
        while True:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Checking feed...")

            try:
                import feedparser
                feed = feedparser.parse(rss_url)

                if feed.bozo:
                    print_warning(f"Feed parsing warning: {feed.bozo_exception}")

                new_entries = []
                for entry in feed.entries[:10]:  # Process up to 10 most recent
                    entry_id = entry.get("id") or entry.get("link") or entry.get("title")
                    if entry_id and entry_id not in processed_entries:
                        new_entries.append(entry)
                        processed_entries.add(entry_id)

                if new_entries:
                    print(f"  Found {len(new_entries)} new entries")
                    for entry in new_entries:
                        link = entry.get("link")
                        title = entry.get("title", "Untitled")
                        print(f"  - {title}")

                        if link:
                            # Generate podcast from entry
                            gen_args = argparse.Namespace(
                                source=link,
                                style=args.style or config.get("defaults", {}).get("style"),
                                duration=args.duration or config.get("defaults", {}).get("duration"),
                                tone=args.tone or config.get("defaults", {}).get("tone"),
                                audience=args.audience or "General",
                                voice=args.voice or config.get("defaults", {}).get("voice"),
                                format=args.format or config.get("defaults", {}).get("format"),
                                quality=args.quality or config.get("defaults", {}).get("quality"),
                                output=str(Path(output_dir) / f"{title[:50]}.mp3"),
                                no_music=args.no_music if hasattr(args, "no_music") else False,
                                dry_run=False,
                            )
                            cmd_generate(gen_args, config)
                else:
                    print("  No new entries")

            except ImportError:
                print_error("feedparser not installed. Run: pip install feedparser")
                return 1
            except Exception as e:
                print_error(f"Failed to process feed: {e}")

            if not daemon:
                break

            print(f"  Next check in {interval} minutes...")
            time.sleep(interval * 60)

    except KeyboardInterrupt:
        print()
        print_info("Monitoring stopped.")

    return 0


# ============================================================================
# Subcommand: voices
# ============================================================================


def cmd_voices(args: argparse.Namespace, config: dict) -> int:
    """
    List and preview available voices.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    from src.voices import (
        ElevenLabsProvider,
        OpenAIVoiceProvider,
        generate_preview,
        get_default_speakers,
    )

    if args.preview:
        # Generate preview for a specific voice
        voice_id = args.preview.lower()
        speakers = get_default_speakers()

        if voice_id not in speakers:
            print_error(f"Unknown voice: {voice_id}")
            print(f"Available voices: {', '.join(speakers.keys())}")
            return 1

        speaker = speakers[voice_id]
        print_info(f"Generating preview for {speaker.name}...")

        try:
            audio_bytes = generate_preview(speaker)
            output_path = Path(f"preview_{voice_id}.mp3")
            output_path.write_bytes(audio_bytes)
            print_success(f"Preview saved to: {output_path}")
            return 0
        except Exception as e:
            print_error(f"Failed to generate preview: {e}")
            return 1

    # List voices
    print_info("Available Voices")
    print("=" * 60)

    # Pre-configured speakers
    print()
    print("Pre-configured Speakers:")
    print("-" * 40)
    speakers = get_default_speakers()
    for speaker_id, speaker in speakers.items():
        print(f"  {speaker_id:10} | {speaker.name:10} | {speaker.role:10} | {speaker.personality_description}")

    # Filter by provider if specified
    provider_filter = args.provider.lower() if args.provider else None

    # OpenAI voices
    if provider_filter is None or provider_filter == "openai":
        print()
        print("OpenAI TTS Voices:")
        print("-" * 40)
        openai_provider = OpenAIVoiceProvider()
        for voice in openai_provider.list_voices():
            print(f"  {voice['id']:10} | {voice['name']:10} | {voice['description']}")
            print(f"             Best for: {', '.join(voice['best_for'])}")

    # ElevenLabs voices (if available)
    if provider_filter is None or provider_filter == "elevenlabs":
        print()
        print("ElevenLabs Voices:")
        print("-" * 40)
        try:
            elevenlabs_provider = ElevenLabsProvider()
            if elevenlabs_provider.is_available:
                voices = elevenlabs_provider.list_voices()
                for voice in voices[:10]:  # Show first 10
                    print(f"  {voice['id'][:20]:20} | {voice['name']:15} | {voice.get('description', '')[:30]}")
                if len(voices) > 10:
                    print(f"  ... and {len(voices) - 10} more voices")
            else:
                print("  (Not configured - set ELEVENLABS_API_KEY to enable)")
        except Exception as e:
            print(f"  (Error loading voices: {e})")

    print()
    print("Use --preview <voice_id> to generate a sample audio file.")

    return 0


# ============================================================================
# Subcommand: config
# ============================================================================


def cmd_config(args: argparse.Namespace, config: dict) -> int:
    """
    Manage configuration.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    if args.init:
        # Create default config file
        config_path = create_default_config()
        print_success(f"Created default config file: {config_path}")
        print("Edit this file to configure your API keys and default settings.")
        return 0

    if args.show:
        # Show current configuration
        print_info("Current Configuration")
        print("=" * 60)

        # Show loaded config files
        print()
        print("Config files:")
        for config_path in CONFIG_PATHS:
            status = "loaded" if config_path.exists() else "not found"
            print(f"  {config_path}: {status}")

        print()
        print("Settings:")

        def print_config(cfg: dict, indent: int = 2):
            for key, value in cfg.items():
                prefix = " " * indent
                if isinstance(value, dict):
                    print(f"{prefix}{key}:")
                    print_config(value, indent + 2)
                else:
                    # Mask API keys
                    if "api_key" in key.lower() and value:
                        display_value = value[:8] + "..." if len(str(value)) > 8 else "***"
                    else:
                        display_value = value
                    print(f"{prefix}{key}: {display_value}")

        print_config(config)
        return 0

    if args.set:
        # Set a config value
        if len(args.set) != 2:
            print_error("--set requires exactly 2 arguments: <key> <value>")
            return 1

        key, value = args.set

        # Parse key path (e.g., "defaults.style" -> ["defaults", "style"])
        key_parts = key.split(".")

        # Load existing config
        config_path = CONFIG_PATHS[0]
        existing_config = {}
        if config_path.exists():
            with open(config_path, "r") as f:
                existing_config = yaml.safe_load(f) or {}

        # Set the value
        current = existing_config
        for part in key_parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]

        # Try to convert value to appropriate type
        if value.lower() in ("true", "false"):
            value = value.lower() == "true"
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass  # Keep as string

        current[key_parts[-1]] = value

        # Save config
        save_config(existing_config, config_path)
        print_success(f"Set {key} = {value}")
        return 0

    # Show help if no option specified
    print("Usage: podify config [--show | --init | --set <key> <value>]")
    print()
    print("Options:")
    print("  --show             Show current configuration")
    print("  --init             Create default config file")
    print("  --set <key> <val>  Set a configuration value")
    print()
    print("Examples:")
    print("  podify config --init")
    print("  podify config --show")
    print("  podify config --set defaults.style Interview")

    return 0


# ============================================================================
# Subcommand: stats
# ============================================================================


def cmd_stats(args: argparse.Namespace, config: dict) -> int:
    """
    Show usage statistics.

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    period = args.period or "all"
    show_costs = args.costs
    export_path = args.export

    print_info(f"Usage Statistics ({period})")
    print("=" * 60)

    # Calculate date range
    now = datetime.now()
    if period == "day":
        start_date = now - timedelta(days=1)
    elif period == "week":
        start_date = now - timedelta(weeks=1)
    elif period == "month":
        start_date = now - timedelta(days=30)
    else:
        start_date = None

    # TODO: Implement actual stats collection
    # For now, show placeholder data

    stats = {
        "podcasts_generated": 0,
        "total_duration_minutes": 0,
        "sources_processed": 0,
        "words_ingested": 0,
        "audio_files_created": 0,
        "cache_hits": 0,
        "api_calls": {
            "anthropic": 0,
            "openai_tts": 0,
            "elevenlabs": 0,
        },
        "costs": {
            "anthropic": 0.0,
            "openai_tts": 0.0,
            "elevenlabs": 0.0,
            "total": 0.0,
        },
    }

    # Check cache stats
    try:
        from src.ingestion import get_cache_stats as get_ingestion_cache_stats
        from src.tts_engine import get_cache_stats as get_tts_cache_stats

        ingestion_cache = get_ingestion_cache_stats()
        tts_cache = get_tts_cache_stats()

        print()
        print("Cache Statistics:")
        print(f"  Ingestion cache: {ingestion_cache['num_entries']} entries ({ingestion_cache['total_size_mb']:.2f} MB)")
        print(f"  TTS cache: {tts_cache['total_files']} files ({tts_cache['total_size_mb']:.2f} MB)")
    except Exception as e:
        print_warning(f"Could not load cache stats: {e}")

    print()
    print("Generation Statistics:")
    print(f"  Podcasts generated: {stats['podcasts_generated']}")
    print(f"  Total duration: {stats['total_duration_minutes']} minutes")
    print(f"  Sources processed: {stats['sources_processed']}")
    print(f"  Words ingested: {stats['words_ingested']:,}")

    if show_costs:
        print()
        print("Cost Breakdown:")
        print(f"  Anthropic (Claude): {format_cost(stats['costs']['anthropic'])}")
        print(f"  OpenAI TTS: {format_cost(stats['costs']['openai_tts'])}")
        print(f"  ElevenLabs: {format_cost(stats['costs']['elevenlabs'])}")
        print(f"  Total: {format_cost(stats['costs']['total'])}")

    print()
    print("API Calls:")
    print(f"  Anthropic: {stats['api_calls']['anthropic']}")
    print(f"  OpenAI TTS: {stats['api_calls']['openai_tts']}")
    print(f"  ElevenLabs: {stats['api_calls']['elevenlabs']}")

    if export_path:
        # Export to CSV
        try:
            import csv
            with open(export_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Metric", "Value"])
                writer.writerow(["Period", period])
                writer.writerow(["Podcasts Generated", stats["podcasts_generated"]])
                writer.writerow(["Total Duration (min)", stats["total_duration_minutes"]])
                writer.writerow(["Sources Processed", stats["sources_processed"]])
                writer.writerow(["Words Ingested", stats["words_ingested"]])
                writer.writerow(["Anthropic Calls", stats["api_calls"]["anthropic"]])
                writer.writerow(["OpenAI TTS Calls", stats["api_calls"]["openai_tts"]])
                writer.writerow(["ElevenLabs Calls", stats["api_calls"]["elevenlabs"]])
                writer.writerow(["Anthropic Cost", stats["costs"]["anthropic"]])
                writer.writerow(["OpenAI TTS Cost", stats["costs"]["openai_tts"]])
                writer.writerow(["ElevenLabs Cost", stats["costs"]["elevenlabs"]])
                writer.writerow(["Total Cost", stats["costs"]["total"]])
            print_success(f"Stats exported to: {export_path}")
        except Exception as e:
            print_error(f"Failed to export stats: {e}")
            return 1

    print()
    print_info("Note: Statistics tracking is not yet fully implemented.")

    return 0


# ============================================================================
# Argument Parser Setup
# ============================================================================


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""

    # Main parser
    parser = argparse.ArgumentParser(
        prog="podify",
        description="Podify - Transform any content into engaging podcasts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify generate https://example.com/article --style conversation --duration 10
  podify generate paper.pdf --style solo_explainer -o episode.mp3
  podify generate - --style news_brief < article.txt
  podify batch ./articles --config podcast.yaml
  podify monitor https://newsletter.com/feed --interval 60
  podify voices --list
  podify voices --preview sarah
  podify config --init
  podify stats --period month --costs

For more information, visit: https://github.com/podify/podify
""",
    )

    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"Podify {__version__}",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output",
    )

    # Subparsers
    subparsers = parser.add_subparsers(
        dest="command",
        title="Commands",
        description="Available commands",
        metavar="<command>",
    )

    # -------------------------------------------------------------------------
    # generate subcommand
    # -------------------------------------------------------------------------
    generate_parser = subparsers.add_parser(
        "generate",
        help="Create podcast from a source",
        description="Generate a podcast episode from a URL, file, or stdin input.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify generate https://example.com/article
  podify generate paper.pdf --style solo_explainer --duration 15
  podify generate article.md -o my_podcast.mp3 --voice alex
  echo "Hello world" | podify generate - --style news_brief
""",
    )

    generate_parser.add_argument(
        "source",
        help="URL, file path, or '-' for stdin",
    )

    generate_parser.add_argument(
        "--style",
        choices=[s.lower() for s in VALID_STYLES],
        type=str.lower,
        help=f"Podcast style ({', '.join(VALID_STYLES)})",
    )

    generate_parser.add_argument(
        "--duration",
        type=int,
        choices=VALID_DURATIONS,
        help=f"Target duration in minutes ({', '.join(map(str, VALID_DURATIONS))})",
    )

    generate_parser.add_argument(
        "--tone",
        choices=[t.lower() for t in VALID_TONES],
        type=str.lower,
        help=f"Podcast tone ({', '.join(VALID_TONES)})",
    )

    generate_parser.add_argument(
        "--audience",
        choices=[a.lower() for a in VALID_AUDIENCES],
        type=str.lower,
        help=f"Target audience level ({', '.join(VALID_AUDIENCES)})",
    )

    generate_parser.add_argument(
        "-o", "--output",
        help="Output file path",
    )

    generate_parser.add_argument(
        "--voice",
        choices=VALID_VOICES,
        help=f"Primary voice ({', '.join(VALID_VOICES)})",
    )

    generate_parser.add_argument(
        "--format",
        choices=VALID_FORMATS,
        help=f"Output audio format ({', '.join(VALID_FORMATS)})",
    )

    generate_parser.add_argument(
        "--quality",
        choices=VALID_QUALITIES,
        help=f"Audio quality ({', '.join(VALID_QUALITIES)})",
    )

    generate_parser.add_argument(
        "--no-music",
        action="store_true",
        help="Skip intro/outro music",
    )

    generate_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate script only, no audio synthesis",
    )

    # -------------------------------------------------------------------------
    # batch subcommand
    # -------------------------------------------------------------------------
    batch_parser = subparsers.add_parser(
        "batch",
        help="Process multiple sources",
        description="Process multiple sources from a folder or URL list file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify batch ./articles
  podify batch urls.txt --config podcast.yaml
  podify batch ./documents --output-dir ./podcasts --parallel 4
""",
    )

    batch_parser.add_argument(
        "folder_or_file",
        help="Folder path or file with list of URLs",
    )

    batch_parser.add_argument(
        "-c", "--config",
        help="YAML config file for batch settings",
    )

    batch_parser.add_argument(
        "-o", "--output-dir",
        help="Output directory for generated podcasts",
    )

    batch_parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel jobs (default: 1)",
    )

    # -------------------------------------------------------------------------
    # monitor subcommand
    # -------------------------------------------------------------------------
    monitor_parser = subparsers.add_parser(
        "monitor",
        help="Watch RSS feed for new content",
        description="Monitor an RSS feed and automatically generate podcasts for new entries.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify monitor https://example.com/feed.xml
  podify monitor https://blog.example.com/rss --interval 30 --daemon
  podify monitor https://newsletter.com/feed -o ./episodes
""",
    )

    monitor_parser.add_argument(
        "rss_url",
        help="RSS feed URL to monitor",
    )

    monitor_parser.add_argument(
        "-o", "--output-dir",
        help="Output directory for generated podcasts",
    )

    monitor_parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Check interval in minutes (default: 60)",
    )

    monitor_parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run in background as a daemon",
    )

    # Add generation options to monitor
    monitor_parser.add_argument(
        "--style",
        choices=[s.lower() for s in VALID_STYLES],
        type=str.lower,
        help="Podcast style",
    )

    monitor_parser.add_argument(
        "--duration",
        type=int,
        choices=VALID_DURATIONS,
        help="Target duration in minutes",
    )

    monitor_parser.add_argument(
        "--tone",
        choices=[t.lower() for t in VALID_TONES],
        type=str.lower,
        help="Podcast tone",
    )

    monitor_parser.add_argument(
        "--audience",
        choices=[a.lower() for a in VALID_AUDIENCES],
        type=str.lower,
        help="Target audience level",
    )

    monitor_parser.add_argument(
        "--voice",
        choices=VALID_VOICES,
        help="Primary voice",
    )

    monitor_parser.add_argument(
        "--format",
        choices=VALID_FORMATS,
        help="Output audio format",
    )

    monitor_parser.add_argument(
        "--quality",
        choices=VALID_QUALITIES,
        help="Audio quality",
    )

    monitor_parser.add_argument(
        "--no-music",
        action="store_true",
        help="Skip intro/outro music",
    )

    # -------------------------------------------------------------------------
    # voices subcommand
    # -------------------------------------------------------------------------
    voices_parser = subparsers.add_parser(
        "voices",
        help="List and preview voices",
        description="List available voices and generate preview audio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify voices --list
  podify voices --provider openai
  podify voices --preview sarah
""",
    )

    voices_parser.add_argument(
        "--list", "-l",
        action="store_true",
        default=True,
        help="List all available voices (default)",
    )

    voices_parser.add_argument(
        "--preview",
        metavar="VOICE_ID",
        help="Generate preview audio for a voice",
    )

    voices_parser.add_argument(
        "--provider",
        choices=["openai", "elevenlabs"],
        help="Filter by provider",
    )

    # -------------------------------------------------------------------------
    # config subcommand
    # -------------------------------------------------------------------------
    config_parser = subparsers.add_parser(
        "config",
        help="Manage configuration",
        description="View and modify Podify configuration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify config --show
  podify config --init
  podify config --set defaults.style Interview
  podify config --set defaults.duration 30
""",
    )

    config_parser.add_argument(
        "--show",
        action="store_true",
        help="Show current configuration",
    )

    config_parser.add_argument(
        "--set",
        nargs=2,
        metavar=("KEY", "VALUE"),
        help="Set a configuration value",
    )

    config_parser.add_argument(
        "--init",
        action="store_true",
        help="Create default config file",
    )

    # -------------------------------------------------------------------------
    # stats subcommand
    # -------------------------------------------------------------------------
    stats_parser = subparsers.add_parser(
        "stats",
        help="Show usage statistics",
        description="Display usage statistics and cost information.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  podify stats
  podify stats --period week
  podify stats --costs --period month
  podify stats --export stats.csv
""",
    )

    stats_parser.add_argument(
        "--period",
        choices=VALID_PERIODS,
        help=f"Time period ({', '.join(VALID_PERIODS)})",
    )

    stats_parser.add_argument(
        "--costs",
        action="store_true",
        help="Show cost breakdown",
    )

    stats_parser.add_argument(
        "--export",
        metavar="FILE",
        help="Export statistics to CSV file",
    )

    return parser


# ============================================================================
# Main Entry Point
# ============================================================================


def main(argv: list[str] = None) -> int:
    """
    Main entry point for the Podify CLI.

    Args:
        argv: Command line arguments (uses sys.argv if None)

    Returns:
        Exit code (0 for success, non-zero for error)
    """
    parser = create_parser()
    args = parser.parse_args(argv)

    # Set debug mode
    if args.debug:
        os.environ["PODIFY_DEBUG"] = "1"

    # Load configuration
    config = load_config()

    # Route to subcommand
    if args.command is None:
        parser.print_help()
        return 0

    command_handlers = {
        "generate": cmd_generate,
        "batch": cmd_batch,
        "monitor": cmd_monitor,
        "voices": cmd_voices,
        "config": cmd_config,
        "stats": cmd_stats,
    }

    handler = command_handlers.get(args.command)
    if handler:
        try:
            return handler(args, config)
        except KeyboardInterrupt:
            print()
            print_info("Operation cancelled.")
            return 130
        except Exception as e:
            print_error(f"Unexpected error: {e}")
            if os.environ.get("PODIFY_DEBUG"):
                import traceback
                traceback.print_exc()
            return 1
    else:
        print_error(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
