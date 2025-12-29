"""Show notes generator module for Podify.

This module generates show notes, transcripts, and social media content
for podcast episodes using Claude AI.
"""

import json
from pathlib import Path

import anthropic

from src.models import Chapter, PodcastEpisode, PodcastScript, SourceContent

# =============================================================================
# Constants
# =============================================================================

CLAUDE_MODEL = "claude-sonnet-4-20250514"

# Average speaking rate in words per minute for duration estimates
WORDS_PER_MINUTE = 150


# =============================================================================
# Utility Functions
# =============================================================================


def _format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS timestamp.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted timestamp string.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_timestamp_srt(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm).

    Args:
        seconds: Time in seconds.

    Returns:
        SRT formatted timestamp string.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def _format_timestamp_vtt(seconds: float) -> str:
    """Format seconds as WebVTT timestamp (HH:MM:SS.mmm).

    Args:
        seconds: Time in seconds.

    Returns:
        WebVTT formatted timestamp string.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def _call_claude(
    client: anthropic.Anthropic,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
) -> str:
    """Make a call to Claude API.

    Args:
        client: Anthropic client instance.
        system_prompt: System prompt for Claude.
        user_prompt: User prompt for Claude.
        max_tokens: Maximum tokens in response.

    Returns:
        Claude's response text.

    Raises:
        anthropic.APIError: If the API call fails.
    """
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


# =============================================================================
# Show Notes Generation
# =============================================================================


def generate_show_notes(
    script: PodcastScript,
    source: SourceContent,
    client: anthropic.Anthropic,
) -> str:
    """Generate formatted show notes for a podcast episode.

    Args:
        script: The podcast script.
        source: The original source content.
        client: Anthropic client for Claude API calls.

    Returns:
        Formatted show notes with summary, key topics, links, and credits.

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are an expert podcast producer creating show notes.
Generate comprehensive show notes that include:
1. A compelling summary paragraph (2-3 sentences)
2. Key topics and takeaways as bullet points (5-8 items)
3. Links and resources mentioned (if any are referenced in the content)
4. Guest/source credits

Format the output as clean Markdown. Be concise but informative.
Do not include any preamble or explanatory text outside the show notes themselves."""

    # Build context from script and source
    script_text = "\n\n".join(
        f"[{seg.segment_type}] {seg.text}" for seg in script.segments
    )

    user_prompt = f"""Create show notes for this podcast episode.

Title: {script.title}
Description: {script.description}

Source Title: {source.title}
Source Type: {source.source_type}
Key Topics from Source: {', '.join(source.key_topics) if source.key_topics else 'Not specified'}

Script Content:
{script_text}

Source Metadata:
{json.dumps(source.metadata, indent=2) if source.metadata else 'None provided'}

Generate professional show notes in Markdown format."""

    return _call_claude(client, system_prompt, user_prompt, max_tokens=1500)


# =============================================================================
# Chapter Generation
# =============================================================================


def extract_chapters(script: PodcastScript) -> list[Chapter]:
    """Extract chapters from script segments.

    Creates chapters based on segment types and content, with descriptive
    titles and timestamps calculated from segment durations.

    Args:
        script: The podcast script to extract chapters from.

    Returns:
        List of Chapter objects with titles and timestamps.
    """
    chapters = []
    current_time = 0.0

    # Map segment types to chapter title templates
    segment_type_titles = {
        "Intro": "Introduction",
        "Outro": "Closing",
        "Ad_Break": "Sponsor Message",
        "Transition": None,  # Skip transitions
    }

    chapter_counter = 1

    for i, segment in enumerate(script.segments):
        segment_start = current_time
        segment_end = current_time + segment.duration_estimate

        # Determine if this segment should become a chapter
        if segment.segment_type in segment_type_titles:
            title = segment_type_titles[segment.segment_type]
            if title is not None:
                chapters.append(
                    Chapter(
                        title=title,
                        start_time=segment_start,
                        end_time=segment_end,
                    )
                )
        elif segment.segment_type in ("Main", "Aside"):
            # Generate descriptive title from content
            # Use first sentence or first 50 characters as title base
            text = segment.text.strip()
            first_sentence = text.split(".")[0] if "." in text else text[:50]

            # Clean up and truncate for chapter title
            title = first_sentence.strip()
            if len(title) > 60:
                title = title[:57] + "..."

            # If title is too generic, use numbered format
            if len(title) < 10 or title.lower().startswith(("so", "and", "but", "the")):
                title = f"Part {chapter_counter}: {segment.segment_type}"
                chapter_counter += 1

            chapters.append(
                Chapter(
                    title=title,
                    start_time=segment_start,
                    end_time=segment_end,
                )
            )

        current_time = segment_end

    # Merge consecutive chapters if they're too short (< 30 seconds)
    merged_chapters = []
    for chapter in chapters:
        duration = chapter.end_time - chapter.start_time
        if merged_chapters and duration < 30:
            # Extend previous chapter instead
            merged_chapters[-1] = Chapter(
                title=merged_chapters[-1].title,
                start_time=merged_chapters[-1].start_time,
                end_time=chapter.end_time,
            )
        else:
            merged_chapters.append(chapter)

    return merged_chapters


def format_chapters_for_podcast(chapters: list[Chapter]) -> str:
    """Format chapters for podcast player display.

    Args:
        chapters: List of Chapter objects.

    Returns:
        Formatted string with timestamps and titles.
        Format: "00:00:00 - Introduction\n00:02:30 - Main Topic"
    """
    lines = []
    for chapter in chapters:
        timestamp = _format_timestamp(chapter.start_time)
        lines.append(f"{timestamp} - {chapter.title}")
    return "\n".join(lines)


# =============================================================================
# Transcript Generation
# =============================================================================


def generate_transcript(
    script: PodcastScript,
    include_timestamps: bool = True,
) -> str:
    """Generate a readable transcript from the podcast script.

    Args:
        script: The podcast script.
        include_timestamps: Whether to include timestamps every paragraph.

    Returns:
        Formatted transcript with speaker labels and optional timestamps.
    """
    lines = []
    current_time = 0.0
    speaker_map: dict[str, str] = {}

    for segment in script.segments:
        # Get speaker name (use speaker_id if no mapping available)
        speaker_id = segment.speaker_id
        if speaker_id not in speaker_map:
            # Create a friendly name from speaker_id
            speaker_map[speaker_id] = speaker_id.replace("_", " ").title()

        speaker_name = speaker_map[speaker_id]

        # Build the line
        if include_timestamps:
            timestamp = _format_timestamp(current_time)
            line = f"[{timestamp}] {speaker_name}: {segment.text}"
        else:
            line = f"{speaker_name}: {segment.text}"

        lines.append(line)
        lines.append("")  # Empty line between segments

        current_time += segment.duration_estimate

    return "\n".join(lines).strip()


def export_transcript_srt(script: PodcastScript) -> str:
    """Export transcript in SRT subtitle format.

    Args:
        script: The podcast script.

    Returns:
        SRT formatted subtitle file content.
    """
    lines = []
    current_time = 0.0
    subtitle_index = 1

    for segment in script.segments:
        start_time = current_time
        end_time = current_time + segment.duration_estimate

        # Split long segments into smaller subtitle chunks (max 10 seconds each)
        text = segment.text.strip()
        words = text.split()

        if segment.duration_estimate > 10 and len(words) > 10:
            # Split into chunks
            chunk_duration = segment.duration_estimate / max(1, len(words) // 15)
            chunk_start = start_time
            chunk_words = []

            for word in words:
                chunk_words.append(word)
                if len(chunk_words) >= 15:
                    chunk_end = min(chunk_start + chunk_duration, end_time)
                    chunk_text = " ".join(chunk_words)

                    lines.append(str(subtitle_index))
                    lines.append(
                        f"{_format_timestamp_srt(chunk_start)} --> "
                        f"{_format_timestamp_srt(chunk_end)}"
                    )
                    lines.append(chunk_text)
                    lines.append("")

                    subtitle_index += 1
                    chunk_start = chunk_end
                    chunk_words = []

            # Handle remaining words
            if chunk_words:
                chunk_text = " ".join(chunk_words)
                lines.append(str(subtitle_index))
                lines.append(
                    f"{_format_timestamp_srt(chunk_start)} --> "
                    f"{_format_timestamp_srt(end_time)}"
                )
                lines.append(chunk_text)
                lines.append("")
                subtitle_index += 1
        else:
            # Short segment, single subtitle
            lines.append(str(subtitle_index))
            lines.append(
                f"{_format_timestamp_srt(start_time)} --> "
                f"{_format_timestamp_srt(end_time)}"
            )
            lines.append(text)
            lines.append("")
            subtitle_index += 1

        current_time = end_time

    return "\n".join(lines)


def export_transcript_vtt(script: PodcastScript) -> str:
    """Export transcript in WebVTT format.

    Args:
        script: The podcast script.

    Returns:
        WebVTT formatted subtitle file content.
    """
    lines = ["WEBVTT", ""]

    current_time = 0.0

    for i, segment in enumerate(script.segments):
        start_time = current_time
        end_time = current_time + segment.duration_estimate

        # Split long segments into smaller subtitle chunks
        text = segment.text.strip()
        words = text.split()

        if segment.duration_estimate > 10 and len(words) > 10:
            # Split into chunks
            chunk_duration = segment.duration_estimate / max(1, len(words) // 15)
            chunk_start = start_time
            chunk_words = []
            chunk_index = 1

            for word in words:
                chunk_words.append(word)
                if len(chunk_words) >= 15:
                    chunk_end = min(chunk_start + chunk_duration, end_time)
                    chunk_text = " ".join(chunk_words)

                    lines.append(f"segment-{i + 1}-{chunk_index}")
                    lines.append(
                        f"{_format_timestamp_vtt(chunk_start)} --> "
                        f"{_format_timestamp_vtt(chunk_end)}"
                    )
                    lines.append(chunk_text)
                    lines.append("")

                    chunk_index += 1
                    chunk_start = chunk_end
                    chunk_words = []

            # Handle remaining words
            if chunk_words:
                chunk_text = " ".join(chunk_words)
                lines.append(f"segment-{i + 1}-{chunk_index}")
                lines.append(
                    f"{_format_timestamp_vtt(chunk_start)} --> "
                    f"{_format_timestamp_vtt(end_time)}"
                )
                lines.append(chunk_text)
                lines.append("")
        else:
            # Short segment, single subtitle
            lines.append(f"segment-{i + 1}")
            lines.append(
                f"{_format_timestamp_vtt(start_time)} --> "
                f"{_format_timestamp_vtt(end_time)}"
            )
            lines.append(text)
            lines.append("")

        current_time = end_time

    return "\n".join(lines)


# =============================================================================
# SEO Optimization
# =============================================================================


def generate_seo_title(
    source: SourceContent,
    client: anthropic.Anthropic,
) -> str:
    """Generate an SEO-optimized title for the podcast episode.

    Args:
        source: The source content.
        client: Anthropic client for Claude API calls.

    Returns:
        SEO-optimized title (max 60 characters).

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are an SEO expert specializing in podcast content.
Generate a single, compelling podcast episode title that is:
- Maximum 60 characters
- Includes relevant keywords naturally
- Engaging and click-worthy
- Clear about the episode topic

Return ONLY the title, nothing else."""

    user_prompt = f"""Create an SEO-optimized podcast episode title for this content:

Title: {source.title}
Key Topics: {', '.join(source.key_topics) if source.key_topics else 'General content'}
Content Type: {source.source_type}

First 500 characters of content:
{source.cleaned_text[:500]}

Generate a title (max 60 characters):"""

    title = _call_claude(client, system_prompt, user_prompt, max_tokens=100)

    # Ensure max length
    title = title.strip().strip('"').strip("'")
    if len(title) > 60:
        title = title[:57] + "..."

    return title


def generate_seo_description(
    source: SourceContent,
    client: anthropic.Anthropic,
) -> str:
    """Generate an SEO-optimized meta description.

    Args:
        source: The source content.
        client: Anthropic client for Claude API calls.

    Returns:
        Meta description (max 160 characters).

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are an SEO expert specializing in podcast content.
Generate a meta description that is:
- Maximum 160 characters
- Includes primary keywords
- Has a clear call-to-action or value proposition
- Summarizes the episode content

Return ONLY the description, nothing else."""

    user_prompt = f"""Create an SEO meta description for this podcast episode:

Title: {source.title}
Key Topics: {', '.join(source.key_topics) if source.key_topics else 'General content'}

First 500 characters of content:
{source.cleaned_text[:500]}

Generate a description (max 160 characters):"""

    description = _call_claude(client, system_prompt, user_prompt, max_tokens=200)

    # Ensure max length
    description = description.strip().strip('"').strip("'")
    if len(description) > 160:
        description = description[:157] + "..."

    return description


def generate_keywords(
    source: SourceContent,
    client: anthropic.Anthropic,
) -> list[str]:
    """Generate relevant keywords/tags for SEO.

    Args:
        source: The source content.
        client: Anthropic client for Claude API calls.

    Returns:
        List of relevant keywords/tags.

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are an SEO expert specializing in podcast content.
Generate a list of relevant keywords and tags for podcast discoverability.
Include:
- Topic-specific keywords
- Related concepts
- Industry terms
- Searchable phrases

Return keywords as a comma-separated list, nothing else."""

    user_prompt = f"""Generate SEO keywords for this podcast episode:

Title: {source.title}
Key Topics: {', '.join(source.key_topics) if source.key_topics else 'General content'}
Content Type: {source.source_type}

First 1000 characters of content:
{source.cleaned_text[:1000]}

Generate 10-15 relevant keywords (comma-separated):"""

    response = _call_claude(client, system_prompt, user_prompt, max_tokens=300)

    # Parse comma-separated keywords
    keywords = [kw.strip() for kw in response.split(",")]
    keywords = [kw for kw in keywords if kw]  # Remove empty strings

    return keywords


# =============================================================================
# Social Media Content
# =============================================================================


def generate_tweet(
    episode: PodcastEpisode,
    client: anthropic.Anthropic,
) -> str:
    """Generate a Twitter-ready post for the episode.

    Args:
        episode: The podcast episode.
        client: Anthropic client for Claude API calls.

    Returns:
        Tweet text (max 280 characters).

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are a social media expert creating podcast promotional content.
Create a tweet that is:
- Maximum 280 characters
- Engaging and conversational
- Includes a call-to-action
- Uses relevant hashtags (2-3 max)

Return ONLY the tweet text, nothing else."""

    user_prompt = f"""Create a promotional tweet for this podcast episode:

Title: {episode.title}
Description: {episode.description}
Duration: {int(episode.duration_seconds // 60)} minutes

Generate a tweet (max 280 characters):"""

    tweet = _call_claude(client, system_prompt, user_prompt, max_tokens=150)

    # Ensure max length
    tweet = tweet.strip()
    if len(tweet) > 280:
        tweet = tweet[:277] + "..."

    return tweet


def generate_linkedin_post(
    episode: PodcastEpisode,
    client: anthropic.Anthropic,
) -> str:
    """Generate a LinkedIn-format post for the episode.

    Args:
        episode: The podcast episode.
        client: Anthropic client for Claude API calls.

    Returns:
        LinkedIn post text (professional tone).

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are a social media expert creating professional content for LinkedIn.
Create a LinkedIn post that is:
- Professional and insightful tone
- 150-300 words
- Opens with a hook or thought-provoking question
- Provides value through key insights
- Ends with a clear call-to-action
- Uses appropriate line breaks for readability

Return ONLY the post text, nothing else."""

    # Build chapter summary if available
    chapter_summary = ""
    if episode.chapters:
        topics = [ch.title for ch in episode.chapters[:5]]
        chapter_summary = f"Topics covered: {', '.join(topics)}"

    user_prompt = f"""Create a LinkedIn post for this podcast episode:

Title: {episode.title}
Description: {episode.description}
Duration: {int(episode.duration_seconds // 60)} minutes
{chapter_summary}

Show Notes Preview:
{episode.show_notes[:500] if episode.show_notes else 'Not available'}

Generate a professional LinkedIn post:"""

    return _call_claude(client, system_prompt, user_prompt, max_tokens=500)


def generate_audiogram_script(
    episode: PodcastEpisode,
    client: anthropic.Anthropic,
) -> str:
    """Generate a 60-second highlight script for video audiogram.

    Args:
        episode: The podcast episode.
        client: Anthropic client for Claude API calls.

    Returns:
        60-second script for audiogram video.

    Raises:
        anthropic.APIError: If the API call fails.
    """
    system_prompt = """You are a podcast producer creating audiogram content.
Create a 60-second script that:
- Captures the most engaging/valuable moment
- Works well as standalone content
- Hooks listeners in the first 5 seconds
- Ends with a teaser for the full episode
- Is approximately 150 words (60 seconds of speech)

Return ONLY the script text, nothing else."""

    user_prompt = f"""Create a 60-second audiogram script for this podcast episode:

Title: {episode.title}
Description: {episode.description}

Show Notes:
{episode.show_notes[:1000] if episode.show_notes else 'Not available'}

Generate a 60-second highlight script (approximately 150 words):"""

    return _call_claude(client, system_prompt, user_prompt, max_tokens=300)


# =============================================================================
# Output Formatting
# =============================================================================


def format_show_notes_html(
    show_notes: str,
    episode: PodcastEpisode,
) -> str:
    """Format show notes as HTML.

    Args:
        show_notes: Markdown show notes content.
        episode: The podcast episode.

    Returns:
        HTML formatted show notes.
    """
    # Basic Markdown to HTML conversion
    html_content = show_notes

    # Convert markdown headers
    import re

    html_content = re.sub(r"^### (.+)$", r"<h3>\1</h3>", html_content, flags=re.MULTILINE)
    html_content = re.sub(r"^## (.+)$", r"<h2>\1</h2>", html_content, flags=re.MULTILINE)
    html_content = re.sub(r"^# (.+)$", r"<h1>\1</h1>", html_content, flags=re.MULTILINE)

    # Convert bold and italic
    html_content = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html_content)
    html_content = re.sub(r"\*(.+?)\*", r"<em>\1</em>", html_content)

    # Convert links
    html_content = re.sub(r"\[(.+?)\]\((.+?)\)", r'<a href="\2">\1</a>', html_content)

    # Convert bullet points
    lines = html_content.split("\n")
    in_list = False
    formatted_lines = []

    for line in lines:
        if line.strip().startswith("- "):
            if not in_list:
                formatted_lines.append("<ul>")
                in_list = True
            formatted_lines.append(f"<li>{line.strip()[2:]}</li>")
        else:
            if in_list:
                formatted_lines.append("</ul>")
                in_list = False
            if line.strip():
                if not line.strip().startswith("<"):
                    formatted_lines.append(f"<p>{line}</p>")
                else:
                    formatted_lines.append(line)
            else:
                formatted_lines.append("")

    if in_list:
        formatted_lines.append("</ul>")

    html_content = "\n".join(formatted_lines)

    # Build complete HTML document
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{episode.title} - Show Notes</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            line-height: 1.6;
            color: #333;
        }}
        h1 {{ color: #1a1a1a; border-bottom: 2px solid #007bff; padding-bottom: 10px; }}
        h2 {{ color: #333; margin-top: 30px; }}
        h3 {{ color: #555; }}
        ul {{ padding-left: 20px; }}
        li {{ margin-bottom: 8px; }}
        a {{ color: #007bff; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
        .episode-info {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }}
        .episode-info p {{ margin: 5px 0; }}
    </style>
</head>
<body>
    <h1>{episode.title}</h1>
    <div class="episode-info">
        <p><strong>Duration:</strong> {int(episode.duration_seconds // 60)} minutes</p>
        <p><strong>Description:</strong> {episode.description}</p>
    </div>
    {html_content}
</body>
</html>"""

    return html


def format_show_notes_markdown(
    show_notes: str,
    episode: PodcastEpisode,
) -> str:
    """Format show notes as Markdown.

    Args:
        show_notes: Show notes content.
        episode: The podcast episode.

    Returns:
        Markdown formatted show notes with episode header.
    """
    duration_minutes = int(episode.duration_seconds // 60)

    markdown = f"""# {episode.title}

**Duration:** {duration_minutes} minutes

{episode.description}

---

{show_notes}
"""

    # Add chapters if available
    if episode.chapters:
        markdown += "\n## Chapters\n\n"
        markdown += format_chapters_for_podcast(episode.chapters)
        markdown += "\n"

    return markdown


def format_show_notes_plain(
    show_notes: str,
    episode: PodcastEpisode,
) -> str:
    """Format show notes as plain text.

    Args:
        show_notes: Show notes content.
        episode: The podcast episode.

    Returns:
        Plain text formatted show notes.
    """
    import re

    # Remove markdown formatting
    plain = show_notes

    # Remove headers (keep text)
    plain = re.sub(r"^#+\s*", "", plain, flags=re.MULTILINE)

    # Remove bold/italic markers
    plain = re.sub(r"\*\*(.+?)\*\*", r"\1", plain)
    plain = re.sub(r"\*(.+?)\*", r"\1", plain)

    # Convert links to plain text
    plain = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1 (\2)", plain)

    duration_minutes = int(episode.duration_seconds // 60)

    text = f"""{episode.title}
{'=' * len(episode.title)}

Duration: {duration_minutes} minutes

{episode.description}

{'-' * 40}

{plain}
"""

    # Add chapters if available
    if episode.chapters:
        text += "\nChapters:\n"
        text += format_chapters_for_podcast(episode.chapters)
        text += "\n"

    return text


def format_show_notes_json(
    show_notes: str,
    episode: PodcastEpisode,
) -> dict:
    """Format show notes as a JSON-serializable dictionary.

    Args:
        show_notes: Show notes content.
        episode: The podcast episode.

    Returns:
        Dictionary with structured show notes data.
    """
    return {
        "episode": {
            "id": episode.id,
            "title": episode.title,
            "description": episode.description,
            "duration_seconds": episode.duration_seconds,
            "duration_minutes": int(episode.duration_seconds // 60),
            "audio_filepath": episode.audio_filepath,
            "publish_date": episode.publish_date.isoformat() if episode.publish_date else None,
        },
        "show_notes": show_notes,
        "chapters": [
            {
                "title": ch.title,
                "start_time": ch.start_time,
                "end_time": ch.end_time,
                "start_timestamp": _format_timestamp(ch.start_time),
            }
            for ch in episode.chapters
        ],
        "rss_metadata": episode.rss_metadata,
    }


# =============================================================================
# Complete Episode Package
# =============================================================================


def create_episode_package(
    episode: PodcastEpisode,
    script: PodcastScript,
    source: SourceContent,
    client: anthropic.Anthropic,
    output_dir: str,
) -> dict:
    """Create a complete episode package with all assets.

    Generates and saves:
    - show_notes.md
    - show_notes.html
    - transcript.txt
    - transcript.srt
    - chapters.txt
    - social_media.json

    Args:
        episode: The podcast episode.
        script: The podcast script.
        source: The source content.
        client: Anthropic client for Claude API calls.
        output_dir: Directory to save assets.

    Returns:
        Dictionary with paths to all generated files.

    Raises:
        OSError: If directory creation or file writing fails.
        anthropic.APIError: If any Claude API call fails.
    """
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_paths = {}

    # Generate show notes if not already present
    if not episode.show_notes:
        show_notes = generate_show_notes(script, source, client)
    else:
        show_notes = episode.show_notes

    # Generate chapters if not already present
    if not episode.chapters:
        chapters = extract_chapters(script)
        # Update episode with chapters
        # (create new instance since Pydantic models are immutable by default)
        episode = PodcastEpisode(
            id=episode.id,
            script_id=episode.script_id,
            title=episode.title,
            description=episode.description,
            show_notes=show_notes,
            audio_filepath=episode.audio_filepath,
            duration_seconds=episode.duration_seconds,
            chapters=chapters,
            publish_date=episode.publish_date,
            rss_metadata=episode.rss_metadata,
        )

    # Save show notes (Markdown)
    md_path = output_path / "show_notes.md"
    md_content = format_show_notes_markdown(show_notes, episode)
    md_path.write_text(md_content, encoding="utf-8")
    file_paths["show_notes_md"] = str(md_path)

    # Save show notes (HTML)
    html_path = output_path / "show_notes.html"
    html_content = format_show_notes_html(show_notes, episode)
    html_path.write_text(html_content, encoding="utf-8")
    file_paths["show_notes_html"] = str(html_path)

    # Generate and save transcript
    transcript_path = output_path / "transcript.txt"
    transcript = generate_transcript(script, include_timestamps=True)
    transcript_path.write_text(transcript, encoding="utf-8")
    file_paths["transcript"] = str(transcript_path)

    # Save SRT subtitles
    srt_path = output_path / "transcript.srt"
    srt_content = export_transcript_srt(script)
    srt_path.write_text(srt_content, encoding="utf-8")
    file_paths["transcript_srt"] = str(srt_path)

    # Save WebVTT subtitles
    vtt_path = output_path / "transcript.vtt"
    vtt_content = export_transcript_vtt(script)
    vtt_path.write_text(vtt_content, encoding="utf-8")
    file_paths["transcript_vtt"] = str(vtt_path)

    # Save chapters
    chapters_path = output_path / "chapters.txt"
    chapters_content = format_chapters_for_podcast(episode.chapters)
    chapters_path.write_text(chapters_content, encoding="utf-8")
    file_paths["chapters"] = str(chapters_path)

    # Generate social media content
    social_media = {
        "tweet": generate_tweet(episode, client),
        "linkedin_post": generate_linkedin_post(episode, client),
        "audiogram_script": generate_audiogram_script(episode, client),
        "seo": {
            "title": generate_seo_title(source, client),
            "description": generate_seo_description(source, client),
            "keywords": generate_keywords(source, client),
        },
    }

    # Save social media content
    social_path = output_path / "social_media.json"
    social_path.write_text(json.dumps(social_media, indent=2), encoding="utf-8")
    file_paths["social_media"] = str(social_path)

    # Save complete episode data as JSON
    episode_json_path = output_path / "episode.json"
    episode_data = format_show_notes_json(show_notes, episode)
    episode_data["social_media"] = social_media
    episode_json_path.write_text(json.dumps(episode_data, indent=2), encoding="utf-8")
    file_paths["episode_json"] = str(episode_json_path)

    return file_paths
