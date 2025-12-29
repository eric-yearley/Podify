"""
Podify - Content to Podcast Generator

Main Streamlit web interface for the Podify podcast generation system.
Provides a comprehensive UI for content ingestion, script generation,
audio production, and publishing.
"""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.audio_producer import produce_episode
from src.feed_generator import create_podcast_feed
from src.ingestion import auto_ingest

# Import Podify modules
from src.models import (
    PodcastConfig,
    PodcastScript,
    ScriptSegment,
    Speaker,
)
from src.script_generator import generate_script
from src.show_notes import create_episode_package
from src.tts_engine import estimate_tts_cost, synthesize_script
from src.voices import generate_preview, get_default_speakers, recommend_voices

# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Podify - Content to Podcast",
    page_icon=":microphone:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Session State Initialization
# =============================================================================


def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        # Current episode state
        "current_episode_id": None,
        "source_content": None,
        "podcast_config": None,
        "podcast_script": None,
        "audio_segments": [],
        "episode": None,
        # UI state
        "selected_speakers": {},
        "selected_tab": 0,
        # Settings
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "elevenlabs_api_key": os.getenv("ELEVENLABS_API_KEY", ""),
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
        # Defaults
        "default_style": "Conversation",
        "default_duration": 15,
        "default_tone": "Casual",
        "default_audience": "General",
        # Library
        "saved_episodes": [],
        "saved_projects": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# =============================================================================
# Helper Functions
# =============================================================================


def get_data_dir() -> Path:
    """Get the data directory path."""
    return Path(__file__).parent.parent / "data"


def get_episodes_dir() -> Path:
    """Get the episodes directory path."""
    return get_data_dir() / "episodes"


def get_scripts_dir() -> Path:
    """Get the scripts directory path."""
    return get_data_dir() / "scripts"


def get_audio_dir() -> Path:
    """Get the audio directory path."""
    return get_data_dir() / "audio"


def get_music_dir() -> Path:
    """Get the music directory path."""
    return get_data_dir() / "music"


def load_saved_projects() -> list[dict]:
    """Load list of saved projects from disk."""
    projects = []
    scripts_dir = get_scripts_dir()
    if scripts_dir.exists():
        for script_file in scripts_dir.glob("*.json"):
            try:
                with open(script_file) as f:
                    data = json.load(f)
                    projects.append({
                        "id": data.get("id", script_file.stem),
                        "title": data.get("title", "Untitled"),
                        "created": data.get("created_date", "Unknown"),
                        "path": str(script_file),
                    })
            except Exception:
                pass
    return projects


def load_saved_episodes() -> list[dict]:
    """Load list of saved episodes from disk."""
    episodes = []
    episodes_dir = get_episodes_dir()
    if episodes_dir.exists():
        for episode_file in episodes_dir.glob("*/metadata.json"):
            try:
                with open(episode_file) as f:
                    data = json.load(f)
                    episodes.append({
                        "id": data.get("id", episode_file.parent.name),
                        "title": data.get("title", "Untitled"),
                        "duration": data.get("duration_seconds", 0),
                        "path": str(episode_file.parent),
                    })
            except Exception:
                pass
    return episodes


def get_sample_content() -> str:
    """Return sample content for demo purposes."""
    return """
# The Future of Artificial Intelligence

Artificial Intelligence (AI) is transforming every aspect of our lives, from how we work
to how we communicate. In this exploration, we'll dive into the key trends shaping the
future of AI and what it means for society.

## Key Topics

1. **Large Language Models**: The rise of GPT-4, Claude, and other large language models
   has revolutionized natural language processing. These models can now write, code,
   analyze, and create in ways that seemed impossible just years ago.

2. **AI in Healthcare**: From drug discovery to diagnostic imaging, AI is accelerating
   medical breakthroughs. Machine learning algorithms can now detect diseases earlier
   and more accurately than ever before.

3. **Autonomous Systems**: Self-driving cars, drones, and robots are becoming increasingly
   sophisticated. These systems are learning to navigate complex environments and make
   decisions in real-time.

4. **Ethical Considerations**: As AI becomes more powerful, we must grapple with important
   questions about privacy, bias, job displacement, and the responsible development of
   these technologies.

## The Path Forward

The future of AI will be shaped by how we choose to develop and deploy these technologies.
By focusing on beneficial AI that augments human capabilities while addressing potential
risks, we can create a future where AI serves humanity's best interests.

What role will you play in shaping this future?
"""


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a readable string."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}:{secs:02d}"


def get_music_files(category: str) -> list[str]:
    """Get available music files for a category."""
    music_dir = get_music_dir() / category
    if music_dir.exists():
        return [f.stem for f in music_dir.glob("*.mp3")]
    return ["None"]


# =============================================================================
# Sidebar
# =============================================================================


def render_sidebar():
    """Render the sidebar with project selector and settings."""
    with st.sidebar:
        st.title("Podify")
        st.caption("Content to Podcast Generator")

        st.divider()

        # Project/Episode Selector
        st.subheader("Projects")

        projects = load_saved_projects()
        project_options = ["New Project"] + [p["title"] for p in projects]
        selected_project = st.selectbox(
            "Select Project",
            project_options,
            key="project_selector",
        )

        if selected_project != "New Project":
            project = next((p for p in projects if p["title"] == selected_project), None)
            if project and st.button("Load Project", use_container_width=True):
                try:
                    with open(project["path"]) as f:
                        script_data = json.load(f)
                    st.session_state.podcast_script = PodcastScript(**script_data)
                    st.success(f"Loaded: {project['title']}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to load project: {e}")

        st.divider()

        # Quick Settings
        st.subheader("Quick Settings")

        st.session_state.default_duration = st.slider(
            "Target Duration (minutes)",
            min_value=5,
            max_value=60,
            value=st.session_state.default_duration,
            step=5,
        )

        style_options = [
            "Solo_Explainer", "Interview", "Conversation",
            "News_Brief", "Deep_Dive", "Story"
        ]
        default_idx = 2  # Default to "Conversation"
        if st.session_state.default_style in style_options:
            default_idx = style_options.index(st.session_state.default_style)
        st.session_state.default_style = st.selectbox(
            "Default Style",
            style_options,
            index=default_idx,
        )

        st.divider()

        # Voice Preview Section
        st.subheader("Voice Preview")

        speakers = get_default_speakers()
        selected_voice = st.selectbox(
            "Select Voice",
            list(speakers.keys()),
            format_func=lambda x: f"{speakers[x].name} ({speakers[x].role})",
        )

        if st.button("Preview Voice", use_container_width=True):
            try:
                with st.spinner("Generating preview..."):
                    speaker = speakers[selected_voice]
                    audio_bytes = generate_preview(speaker)
                    st.audio(audio_bytes, format="audio/mp3")
            except Exception as e:
                st.error(f"Preview failed: {e}")

        st.divider()

        # Cost Estimator
        st.subheader("Cost Estimator")

        if st.session_state.podcast_script:
            try:
                cost_estimate = estimate_tts_cost(st.session_state.podcast_script)
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("OpenAI", f"${cost_estimate['openai']:.4f}")
                with col2:
                    st.metric("ElevenLabs", f"${cost_estimate['elevenlabs']:.4f}")
                st.caption(f"Total characters: {cost_estimate['total_characters']:,}")
            except Exception as e:
                st.warning(f"Could not estimate cost: {e}")
        else:
            st.info("Generate a script to see cost estimates")


# =============================================================================
# Tab 1: Create Episode
# =============================================================================


def render_create_episode_tab():
    """Render the Create Episode tab."""
    st.header("Create New Episode")

    # Content Input Section
    st.subheader("Content Input")

    col1, col2 = st.columns([2, 1])

    with col1:
        input_method = st.radio(
            "Input Method",
            ["URL", "File Upload", "Paste Text"],
            horizontal=True,
        )

        content_text = None

        if input_method == "URL":
            url_input = st.text_input("Enter URL", placeholder="https://example.com/article")
            if st.button("Fetch Content"):
                if url_input:
                    with st.spinner("Fetching content..."):
                        try:
                            source_content = auto_ingest(url_input)
                            st.session_state.source_content = source_content
                            content_text = source_content.cleaned_text
                            st.success("Content fetched successfully!")
                        except Exception as e:
                            st.error(f"Failed to fetch content: {e}")
                else:
                    st.warning("Please enter a URL")

        elif input_method == "File Upload":
            uploaded_file = st.file_uploader(
                "Upload File",
                type=["pdf", "docx", "txt", "md"],
            )
            if uploaded_file:
                with st.spinner("Processing file..."):
                    try:
                        # Save to temp file and process
                        suffix = Path(uploaded_file.name).suffix
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name

                        source_content = auto_ingest(tmp_path)
                        st.session_state.source_content = source_content
                        content_text = source_content.cleaned_text
                        os.unlink(tmp_path)
                        st.success("File processed successfully!")
                    except Exception as e:
                        st.error(f"Failed to process file: {e}")

        else:  # Paste Text
            content_text = st.text_area(
                "Paste Content",
                height=300,
                placeholder="Paste your article, blog post, or any text content here...",
            )

            if st.button("Load Sample", type="secondary"):
                content_text = get_sample_content()
                st.session_state.sample_loaded = True
                st.rerun()

            if "sample_loaded" in st.session_state and st.session_state.sample_loaded:
                content_text = get_sample_content()

            if content_text:
                try:
                    source_content = auto_ingest(content_text)
                    st.session_state.source_content = source_content
                except Exception as e:
                    st.error(f"Failed to process text: {e}")

    with col2:
        st.subheader("Content Preview")
        if st.session_state.source_content:
            source = st.session_state.source_content
            st.metric("Word Count", f"{source.word_count:,}")
            st.metric("Est. Read Time", f"{source.estimated_read_time} min")

            if source.key_topics:
                st.write("**Key Topics:**")
                for topic in source.key_topics[:5]:
                    st.write(f"- {topic}")
        else:
            st.info("Load content to see preview")

    st.divider()

    # Podcast Configuration
    st.subheader("Podcast Configuration")

    config_col1, config_col2, config_col3 = st.columns(3)

    with config_col1:
        style = st.selectbox(
            "Style",
            ["Solo_Explainer", "Interview", "Conversation", "News_Brief", "Deep_Dive", "Story"],
            index=2,
            help="The format and style of the podcast",
        )

        duration_options = [5, 10, 15, 30, 60]
        duration = st.select_slider(
            "Target Duration (minutes)",
            options=duration_options,
            value=15,
        )

    with config_col2:
        tone = st.selectbox(
            "Tone",
            ["Professional", "Casual", "Educational", "Entertaining"],
            index=1,
            help="The overall tone of the podcast",
        )

        audience = st.selectbox(
            "Audience Level",
            ["General", "Informed", "Expert"],
            index=0,
            help="The target audience expertise level",
        )

    with config_col3:
        include_intro = st.checkbox("Include Intro", value=True)
        include_outro = st.checkbox("Include Outro", value=True)

        music_style = st.selectbox(
            "Music Style",
            ["None", "Subtle", "Upbeat", "Corporate"],
            index=1,
        )

    st.divider()

    # Speaker Selection
    st.subheader("Speaker Selection")

    speakers = get_default_speakers()
    num_speakers = 2 if style in ["Interview", "Conversation"] else 1
    recommended = recommend_voices(style, num_speakers=num_speakers)

    speaker_cols = st.columns(len(speakers))

    for i, (speaker_id, speaker) in enumerate(speakers.items()):
        with speaker_cols[i % len(speaker_cols)]:
            is_recommended = any(s.id == speaker_id for s in recommended)
            card_style = "border: 2px solid #4CAF50;" if is_recommended else ""

            with st.container():
                card_html = f"""
                    <div style="padding: 10px; border-radius: 8px;
                         background: #1E1E1E; {card_style}">
                        <h4>{speaker.name}</h4>
                        <p style="color: #888; margin: 0;">{speaker.role}</p>
                        <p style="font-size: 12px; color: #666;">
                            {speaker.personality_description}
                        </p>
                    </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)

                if st.checkbox(
                    f"Select {speaker.name}",
                    value=is_recommended,
                    key=f"speaker_{speaker_id}",
                ):
                    st.session_state.selected_speakers[speaker_id] = speaker
                elif speaker_id in st.session_state.selected_speakers:
                    del st.session_state.selected_speakers[speaker_id]

                if st.button("Preview", key=f"preview_{speaker_id}", use_container_width=True):
                    try:
                        audio_bytes = generate_preview(speaker)
                        st.audio(audio_bytes, format="audio/mp3")
                    except Exception as e:
                        st.error(f"Preview failed: {e}")

    st.divider()

    # Generate Script Button
    if st.button("Generate Script", type="primary", use_container_width=True):
        if not st.session_state.source_content:
            st.error("Please load content first")
        elif not st.session_state.selected_speakers:
            st.error("Please select at least one speaker")
        else:
            try:
                with st.spinner("Generating podcast script..."):
                    # Create config
                    config = PodcastConfig(
                        style=style,
                        target_duration_minutes=duration,
                        tone=tone,
                        audience_level=audience,
                        include_intro=include_intro,
                        include_outro=include_outro,
                        music_style=music_style,
                    )
                    st.session_state.podcast_config = config

                    # Generate script
                    script = generate_script(
                        source_content=st.session_state.source_content,
                        config=config,
                        speakers=list(st.session_state.selected_speakers.values()),
                    )
                    st.session_state.podcast_script = script

                    st.success("Script generated successfully!")
                    st.info("Switch to the 'Edit Script' tab to review and edit your script.")

            except Exception as e:
                st.error(f"Failed to generate script: {e}")


# =============================================================================
# Tab 2: Edit Script
# =============================================================================


def render_edit_script_tab():
    """Render the Edit Script tab."""
    st.header("Edit Script")

    if not st.session_state.podcast_script:
        st.warning("No script loaded. Please generate a script in the 'Create Episode' tab first.")
        return

    script = st.session_state.podcast_script
    speakers = get_default_speakers()

    # Script Info
    st.subheader(script.title)
    st.caption(script.description)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Segments", len(script.segments))
    with col2:
        st.metric("Est. Duration", format_duration(script.total_duration_estimate))
    with col3:
        total_words = sum(len(seg.text.split()) for seg in script.segments)
        st.metric("Total Words", f"{total_words:,}")

    st.divider()

    # SSML Helper Buttons
    st.subheader("SSML Helpers")
    helper_cols = st.columns(4)
    with helper_cols[0]:
        if st.button("Add Short Pause", use_container_width=True):
            st.session_state.ssml_insert = '<break time="300ms"/>'
    with helper_cols[1]:
        if st.button("Add Long Pause", use_container_width=True):
            st.session_state.ssml_insert = '<break time="1s"/>'
    with helper_cols[2]:
        if st.button("Add Emphasis", use_container_width=True):
            st.session_state.ssml_insert = '<emphasis level="strong">text</emphasis>'
    with helper_cols[3]:
        if st.button("Add Whisper", use_container_width=True):
            st.session_state.ssml_insert = '<prosody volume="soft">text</prosody>'

    if "ssml_insert" in st.session_state:
        st.code(st.session_state.ssml_insert, language="xml")
        st.caption("Copy and paste into segment text where needed")

    st.divider()

    # Segment-by-Segment View
    st.subheader("Script Segments")

    updated_segments = []

    for i, segment in enumerate(script.segments):
        with st.expander(f"Segment {i + 1}: {segment.segment_type}", expanded=(i < 3)):
            seg_col1, seg_col2 = st.columns([3, 1])

            with seg_col1:
                # Segment Type
                segment_types = [
                    "Intro", "Main", "Transition", "Aside", "Outro", "Ad_Break"
                ]
                new_type = st.selectbox(
                    "Type",
                    segment_types,
                    index=segment_types.index(segment.segment_type),
                    key=f"type_{i}",
                )

                # Speaker Assignment
                speaker_options = list(speakers.keys())
                if segment.speaker_id in speaker_options:
                    current_speaker_idx = speaker_options.index(segment.speaker_id)
                else:
                    current_speaker_idx = 0
                new_speaker = st.selectbox(
                    "Speaker",
                    speaker_options,
                    index=current_speaker_idx,
                    format_func=lambda x: speakers[x].name,
                    key=f"speaker_{i}",
                )

                # Text Editor
                new_text = st.text_area(
                    "Text",
                    value=segment.text,
                    height=150,
                    key=f"text_{i}",
                )

            with seg_col2:
                st.metric("Est. Duration", format_duration(segment.duration_estimate))
                st.metric("Words", len(segment.text.split()))

                if st.button("Regenerate", key=f"regen_{i}", use_container_width=True):
                    st.info("Regeneration would happen here")

                if st.button("Preview Audio", key=f"preview_seg_{i}", use_container_width=True):
                    try:
                        speaker = speakers[new_speaker]
                        audio_bytes = generate_preview(speaker, sample_text=new_text[:200])
                        st.audio(audio_bytes, format="audio/mp3")
                    except Exception as e:
                        st.error(f"Preview failed: {e}")

            # Create updated segment
            updated_segment = ScriptSegment(
                segment_type=new_type,
                speaker_id=new_speaker,
                text=new_text,
                ssml_text=segment.ssml_text,
                duration_estimate=segment.duration_estimate,
                notes=segment.notes,
            )
            updated_segments.append(updated_segment)

    st.divider()

    # Add/Remove Segment Buttons
    button_cols = st.columns(4)

    with button_cols[0]:
        if st.button("Add Segment at End", use_container_width=True):
            new_segment = ScriptSegment(
                segment_type="Main",
                speaker_id=list(speakers.keys())[0],
                text="New segment text...",
                duration_estimate=30.0,
            )
            updated_segments.append(new_segment)
            st.success("Added new segment")

    with button_cols[1]:
        segment_to_remove = st.number_input(
            "Segment # to remove",
            min_value=1,
            max_value=len(updated_segments),
            value=1,
            key="remove_segment_num",
        )

    with button_cols[2]:
        if st.button("Remove Segment", use_container_width=True):
            if len(updated_segments) > 1:
                idx = int(segment_to_remove) - 1
                if 0 <= idx < len(updated_segments):
                    updated_segments.pop(idx)
                    st.success(f"Removed segment {segment_to_remove}")

    with button_cols[3]:
        if st.button("Save Changes", type="primary", use_container_width=True):
            # Update script with new segments
            total_duration = sum(seg.duration_estimate for seg in updated_segments)
            updated_script = PodcastScript(
                id=script.id,
                source_id=script.source_id,
                config=script.config,
                title=script.title,
                description=script.description,
                segments=updated_segments,
                total_duration_estimate=total_duration,
                created_date=script.created_date,
            )
            st.session_state.podcast_script = updated_script

            # Save to disk
            scripts_dir = get_scripts_dir()
            scripts_dir.mkdir(parents=True, exist_ok=True)
            script_path = scripts_dir / f"{script.id}.json"
            with open(script_path, "w") as f:
                f.write(updated_script.model_dump_json(indent=2))

            st.success("Script saved!")


# =============================================================================
# Tab 3: Production
# =============================================================================


def render_production_tab():
    """Render the Production tab."""
    st.header("Audio Production")

    if not st.session_state.podcast_script:
        st.warning("No script loaded. Please generate a script first.")
        return

    script = st.session_state.podcast_script
    speakers = get_default_speakers()

    # Production Settings
    st.subheader("Production Settings")

    settings_cols = st.columns(3)

    with settings_cols[0]:
        quality = st.selectbox(
            "Audio Quality",
            ["draft", "standard", "high"],
            index=1,
            help="Higher quality takes longer but sounds better",
        )

    with settings_cols[1]:
        output_format = st.selectbox(
            "Output Format",
            ["mp3", "wav", "ogg"],
            index=0,
        )

    with settings_cols[2]:
        # Cost estimate
        try:
            cost = estimate_tts_cost(script)
            st.metric("Estimated Cost (OpenAI)", f"${cost['openai']:.4f}")
        except Exception:
            st.info("Cost estimate unavailable")

    st.divider()

    # Music Selection
    st.subheader("Music Selection")

    music_cols = st.columns(2)

    with music_cols[0]:
        intro_music_options = ["None"] + get_music_files("intros")
        intro_music = st.selectbox(
            "Intro Music",
            intro_music_options,
            index=0,
        )

    with music_cols[1]:
        outro_music_options = ["None"] + get_music_files("outros")
        outro_music = st.selectbox(
            "Outro Music",
            outro_music_options,
            index=0,
        )

    st.divider()

    # Generate Audio Button
    if st.button("Generate Audio", type="primary", use_container_width=True):
        try:
            progress_bar = st.progress(0, text="Starting audio generation...")

            def update_progress(current, total):
                progress = current / total
                progress_bar.progress(progress, text=f"Processing segment {current}/{total}")

            with st.spinner("Synthesizing audio..."):
                # Map speaker IDs to Speaker objects
                speaker_map = {}
                for segment in script.segments:
                    if segment.speaker_id not in speaker_map:
                        if segment.speaker_id in speakers:
                            speaker_map[segment.speaker_id] = speakers[segment.speaker_id]
                        else:
                            # Use first available speaker
                            speaker_map[segment.speaker_id] = list(speakers.values())[0]

                audio_segments = synthesize_script(
                    script=script,
                    speakers=speaker_map,
                    quality=quality,
                    progress_callback=update_progress,
                )
                st.session_state.audio_segments = audio_segments

            progress_bar.progress(1.0, text="Audio generation complete!")
            st.success(f"Generated {len(audio_segments)} audio segments!")

        except Exception as e:
            st.error(f"Audio generation failed: {e}")

    st.divider()

    # Display Generated Segments
    if st.session_state.audio_segments:
        st.subheader("Generated Audio Segments")

        segment_audio_pairs = zip(script.segments, st.session_state.audio_segments)
        for i, (segment, audio_seg) in enumerate(segment_audio_pairs):
            default_speaker = Speaker(
                id='unknown', name='Unknown', role='Host', voice_id='alloy'
            )
            speaker = speakers.get(segment.speaker_id, default_speaker)
            expander_title = f"Segment {i + 1}: {segment.segment_type} ({speaker.name})"
            with st.expander(expander_title):
                seg_cols = st.columns([3, 1])

                with seg_cols[0]:
                    if len(segment.text) > 200:
                        text_preview = segment.text[:200] + "..."
                    else:
                        text_preview = segment.text
                    st.caption(text_preview)

                    if audio_seg.audio_filepath and Path(audio_seg.audio_filepath).exists():
                        st.audio(audio_seg.audio_filepath, format=f"audio/{output_format}")
                    else:
                        st.warning("Audio file not found")

                with seg_cols[1]:
                    st.metric("Duration", format_duration(audio_seg.duration_seconds))

                    if st.button("Re-generate", key=f"regen_audio_{i}", use_container_width=True):
                        st.info("Re-generation would happen here")

        st.divider()

        # Produce Final Episode
        if st.button("Produce Final Episode", type="primary", use_container_width=True):
            try:
                with st.spinner("Producing final episode..."):
                    episode = produce_episode(
                        script=script,
                        audio_segments=st.session_state.audio_segments,
                        intro_music=intro_music if intro_music != "None" else None,
                        outro_music=outro_music if outro_music != "None" else None,
                    )
                    st.session_state.episode = episode

                st.success("Episode produced successfully!")
                st.info("Switch to the 'Publish' tab to finalize and export your episode.")

            except Exception as e:
                st.error(f"Failed to produce episode: {e}")


# =============================================================================
# Tab 4: Publish
# =============================================================================


def render_publish_tab():
    """Render the Publish tab."""
    st.header("Publish Episode")

    if not st.session_state.episode:
        if st.session_state.podcast_script:
            st.warning("Episode not yet produced. Please complete audio production first.")
        else:
            st.warning("No episode available. Please create and produce an episode first.")
        return

    episode = st.session_state.episode

    # Episode Metadata Editor
    st.subheader("Episode Metadata")

    meta_cols = st.columns(2)

    with meta_cols[0]:
        episode_title = st.text_input(
            "Episode Title",
            value=episode.title,
        )

        episode_description = st.text_area(
            "Description",
            value=episode.description,
            height=150,
        )

    with meta_cols[1]:
        publish_date = st.date_input(
            "Publish Date",
            value=datetime.now(),
        )

        # Artwork uploader
        artwork = st.file_uploader(
            "Episode Artwork",
            type=["jpg", "jpeg", "png"],
            help="Square image, at least 1400x1400 pixels recommended",
        )

        if artwork:
            st.image(artwork, width=200)

    st.divider()

    # Show Notes
    st.subheader("Show Notes")

    show_notes = st.text_area(
        "Show Notes (Markdown supported)",
        value=episode.show_notes,
        height=200,
    )

    with st.expander("Preview Show Notes"):
        st.markdown(show_notes)

    st.divider()

    # Chapter Editor
    st.subheader("Chapters")

    if episode.chapters:
        for i, chapter in enumerate(episode.chapters):
            chap_cols = st.columns([3, 1, 1])
            with chap_cols[0]:
                new_title = st.text_input(
                    f"Chapter {i + 1} Title",
                    value=chapter.title,
                    key=f"chap_title_{i}",
                )
            with chap_cols[1]:
                st.text(f"Start: {format_duration(chapter.start_time)}")
            with chap_cols[2]:
                st.text(f"End: {format_duration(chapter.end_time)}")
    else:
        st.info("No chapters defined. Chapters can be added based on script segments.")

        if st.button("Auto-generate Chapters"):
            # This would generate chapters based on segments
            st.info("Chapter generation would happen here")

    st.divider()

    # Export Options
    st.subheader("Export Options")

    export_cols = st.columns(4)

    with export_cols[0]:
        if st.button("Download Audio", use_container_width=True):
            if Path(episode.audio_filepath).exists():
                with open(episode.audio_filepath, "rb") as f:
                    st.download_button(
                        "Click to Download",
                        data=f.read(),
                        file_name=f"{episode.title}.mp3",
                        mime="audio/mpeg",
                    )
            else:
                st.error("Audio file not found")

    with export_cols[1]:
        if st.button("Download Show Notes", use_container_width=True):
            st.download_button(
                "Click to Download",
                data=show_notes,
                file_name=f"{episode.title}_notes.md",
                mime="text/markdown",
            )

    with export_cols[2]:
        if st.button("Download Transcript", use_container_width=True):
            if st.session_state.podcast_script:
                transcript = "\n\n".join(
                    f"**{seg.speaker_id}**: {seg.text}"
                    for seg in st.session_state.podcast_script.segments
                )
                st.download_button(
                    "Click to Download",
                    data=transcript,
                    file_name=f"{episode.title}_transcript.md",
                    mime="text/markdown",
                )

    with export_cols[3]:
        if st.button("Export Package", use_container_width=True):
            try:
                with st.spinner("Creating episode package..."):
                    package = create_episode_package(episode)
                st.success(f"Package created at: {package}")
            except Exception as e:
                st.error(f"Failed to create package: {e}")

    st.divider()

    # RSS Feed Generation
    st.subheader("RSS Feed")

    rss_cols = st.columns(2)

    with rss_cols[0]:
        podcast_title = st.text_input("Podcast Title", value="My Podcast")
        podcast_description = st.text_input("Podcast Description", value="A great podcast")
        podcast_author = st.text_input("Author", value="Your Name")

    with rss_cols[1]:
        podcast_email = st.text_input("Contact Email", value="email@example.com")
        podcast_website = st.text_input("Website", value="https://example.com")
        podcast_category = st.selectbox(
            "Category",
            ["Technology", "Business", "Education", "Entertainment", "News", "Science"],
        )

    if st.button("Generate RSS Feed", use_container_width=True):
        try:
            with st.spinner("Generating RSS feed..."):
                feed = create_podcast_feed(
                    title=podcast_title,
                    description=podcast_description,
                    author=podcast_author,
                    email=podcast_email,
                    website=podcast_website,
                    category=podcast_category,
                    episodes=[episode],
                )
            st.success("RSS feed generated!")
            st.code(feed, language="xml")
        except Exception as e:
            st.error(f"Failed to generate feed: {e}")

    st.divider()

    # Share Links
    st.subheader("Share")

    share_cols = st.columns(3)

    with share_cols[0]:
        if st.button("Copy Share Link", use_container_width=True):
            st.info("Share link would be generated here")

    with share_cols[1]:
        if st.button("Share to Twitter", use_container_width=True):
            st.info("Twitter share would happen here")

    with share_cols[2]:
        if st.button("Share to LinkedIn", use_container_width=True):
            st.info("LinkedIn share would happen here")


# =============================================================================
# Tab 5: Library
# =============================================================================


def render_library_tab():
    """Render the Library tab."""
    st.header("Episode Library")

    # Search and Filter
    search_cols = st.columns([3, 1, 1])

    with search_cols[0]:
        search_query = st.text_input(
            "Search Episodes",
            placeholder="Search by title...",
        )

    with search_cols[1]:
        sort_by = st.selectbox(
            "Sort By",
            ["Date (Newest)", "Date (Oldest)", "Title (A-Z)", "Duration"],
        )

    with search_cols[2]:
        filter_status = st.selectbox(
            "Status",
            ["All", "Published", "Draft"],
        )

    st.divider()

    # Load episodes
    episodes = load_saved_episodes()

    # Apply search filter
    if search_query:
        episodes = [e for e in episodes if search_query.lower() in e["title"].lower()]

    # Statistics Summary
    st.subheader("Statistics")

    stats_cols = st.columns(4)

    with stats_cols[0]:
        st.metric("Total Episodes", len(episodes))

    with stats_cols[1]:
        total_duration = sum(e.get("duration", 0) for e in episodes)
        st.metric("Total Duration", format_duration(total_duration))

    with stats_cols[2]:
        st.metric("This Month", len([e for e in episodes if True]))  # Would filter by date

    with stats_cols[3]:
        st.metric("Avg. Duration", format_duration(total_duration / max(len(episodes), 1)))

    st.divider()

    # Episode List
    st.subheader("Episodes")

    if not episodes:
        st.info("No episodes found. Create your first episode in the 'Create Episode' tab!")
    else:
        for episode in episodes:
            with st.expander(f"{episode['title']}"):
                ep_cols = st.columns([3, 1])

                with ep_cols[0]:
                    st.write(f"**Duration:** {format_duration(episode.get('duration', 0))}")
                    st.write(f"**Path:** {episode.get('path', 'Unknown')}")

                    # Audio player
                    audio_path = Path(episode.get("path", "")) / "episode.mp3"
                    if audio_path.exists():
                        st.audio(str(audio_path), format="audio/mp3")

                with ep_cols[1]:
                    if st.button("Edit", key=f"edit_{episode['id']}", use_container_width=True):
                        st.info("Would load episode for editing")

                    if st.button("Delete", key=f"delete_{episode['id']}", use_container_width=True):
                        st.warning("Delete functionality would go here")

                    if st.button("Download", key=f"dl_{episode['id']}", use_container_width=True):
                        st.info("Download functionality would go here")


# =============================================================================
# Tab 6: Settings
# =============================================================================


def render_settings_tab():
    """Render the Settings tab."""
    st.header("Settings")

    # API Keys
    st.subheader("API Keys")

    st.warning(
        "API keys are stored in session state only. "
        "For persistent storage, use environment variables."
    )

    api_cols = st.columns(2)

    with api_cols[0]:
        openai_key = st.text_input(
            "OpenAI API Key",
            value=st.session_state.openai_api_key,
            type="password",
            help="Required for TTS with OpenAI voices",
        )
        if openai_key != st.session_state.openai_api_key:
            st.session_state.openai_api_key = openai_key
            os.environ["OPENAI_API_KEY"] = openai_key
            st.success("OpenAI API key updated")

        anthropic_key = st.text_input(
            "Anthropic API Key",
            value=st.session_state.anthropic_api_key,
            type="password",
            help="Required for script generation with Claude",
        )
        if anthropic_key != st.session_state.anthropic_api_key:
            st.session_state.anthropic_api_key = anthropic_key
            os.environ["ANTHROPIC_API_KEY"] = anthropic_key
            st.success("Anthropic API key updated")

    with api_cols[1]:
        elevenlabs_key = st.text_input(
            "ElevenLabs API Key",
            value=st.session_state.elevenlabs_api_key,
            type="password",
            help="Optional: for high-quality ElevenLabs voices",
        )
        if elevenlabs_key != st.session_state.elevenlabs_api_key:
            st.session_state.elevenlabs_api_key = elevenlabs_key
            os.environ["ELEVENLABS_API_KEY"] = elevenlabs_key
            st.success("ElevenLabs API key updated")

    st.divider()

    # Default Podcast Settings
    st.subheader("Default Podcast Settings")

    default_cols = st.columns(2)

    with default_cols[0]:
        style_opts = [
            "Solo_Explainer", "Interview", "Conversation",
            "News_Brief", "Deep_Dive", "Story"
        ]
        style_idx = 2  # Default to Conversation
        if st.session_state.default_style in style_opts:
            style_idx = style_opts.index(st.session_state.default_style)
        default_style = st.selectbox(
            "Default Style",
            style_opts,
            index=style_idx,
            key="settings_default_style",
        )
        st.session_state.default_style = default_style

        tone_opts = ["Professional", "Casual", "Educational", "Entertaining"]
        tone_idx = 1  # Default to Casual
        if st.session_state.default_tone in tone_opts:
            tone_idx = tone_opts.index(st.session_state.default_tone)
        default_tone = st.selectbox(
            "Default Tone",
            tone_opts,
            index=tone_idx,
            key="settings_default_tone",
        )
        st.session_state.default_tone = default_tone

    with default_cols[1]:
        default_duration = st.select_slider(
            "Default Duration (minutes)",
            options=[5, 10, 15, 30, 60],
            value=st.session_state.default_duration,
            key="settings_default_duration",
        )
        st.session_state.default_duration = default_duration

        audience_opts = ["General", "Informed", "Expert"]
        audience_idx = 0  # Default to General
        if st.session_state.default_audience in audience_opts:
            audience_idx = audience_opts.index(st.session_state.default_audience)
        default_audience = st.selectbox(
            "Default Audience Level",
            audience_opts,
            index=audience_idx,
            key="settings_default_audience",
        )
        st.session_state.default_audience = default_audience

    st.divider()

    # Voice Preferences
    st.subheader("Voice Preferences")

    voice_cols = st.columns(2)

    with voice_cols[0]:
        preferred_provider = st.selectbox(
            "Preferred Voice Provider",
            ["OpenAI", "ElevenLabs"],
            index=0,
        )

    with voice_cols[1]:
        tts_quality = st.selectbox(
            "Default TTS Quality",
            ["draft", "standard", "high"],
            index=1,
        )

    st.divider()

    # Export Preferences
    st.subheader("Export Preferences")

    export_cols = st.columns(2)

    with export_cols[0]:
        default_audio_format = st.selectbox(
            "Default Audio Format",
            ["mp3", "wav", "ogg", "flac"],
            index=0,
        )

        audio_bitrate = st.selectbox(
            "Audio Bitrate",
            ["128 kbps", "192 kbps", "256 kbps", "320 kbps"],
            index=1,
        )

    with export_cols[1]:
        include_chapters = st.checkbox("Include Chapter Markers", value=True)
        include_artwork = st.checkbox("Include Artwork in File", value=True)
        normalize_audio = st.checkbox("Normalize Audio Levels", value=True)

    st.divider()

    # Data Management
    st.subheader("Data Management")

    data_cols = st.columns(3)

    with data_cols[0]:
        if st.button("Clear Cache", use_container_width=True):
            try:
                from src.tts_engine import clear_cache
                deleted = clear_cache()
                st.success(f"Cleared {deleted} cached files")
            except Exception as e:
                st.error(f"Failed to clear cache: {e}")

    with data_cols[1]:
        if st.button("View Cache Stats", use_container_width=True):
            try:
                from src.tts_engine import get_cache_stats
                stats = get_cache_stats()
                st.json(stats)
            except Exception as e:
                st.error(f"Failed to get stats: {e}")

    with data_cols[2]:
        if st.button("Reset All Settings", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            init_session_state()
            st.success("Settings reset to defaults")
            st.rerun()


# =============================================================================
# Main Application
# =============================================================================


def main():
    """Main application entry point."""
    # Render sidebar
    render_sidebar()

    # Main content area with tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Create Episode",
        "Edit Script",
        "Production",
        "Publish",
        "Library",
        "Settings",
    ])

    with tab1:
        render_create_episode_tab()

    with tab2:
        render_edit_script_tab()

    with tab3:
        render_production_tab()

    with tab4:
        render_publish_tab()

    with tab5:
        render_library_tab()

    with tab6:
        render_settings_tab()


if __name__ == "__main__":
    main()
