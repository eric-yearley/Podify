"""
Templates and customization module for Podify.

This module manages script templates, show notes templates, brand configuration,
and podcast presets.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import jinja2

# Base paths
TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
SCRIPTS_DIR = TEMPLATES_DIR / "scripts"
SHOW_NOTES_DIR = TEMPLATES_DIR / "show_notes"
CUSTOM_DIR = TEMPLATES_DIR / "custom"


# =============================================================================
# Template Loading
# =============================================================================

def _get_jinja_env() -> jinja2.Environment:
    """Get Jinja2 environment configured for template loading."""
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


def load_template(template_name: str) -> jinja2.Template:
    """
    Load a Jinja2 template by name.

    Args:
        template_name: Template name with path relative to templates/ dir
                      (e.g., "scripts/solo_explainer.jinja2")

    Returns:
        Loaded Jinja2 template object

    Raises:
        jinja2.TemplateNotFound: If template doesn't exist
    """
    env = _get_jinja_env()
    return env.get_template(template_name)


def list_templates(template_type: Optional[str] = None) -> list[str]:
    """
    List available templates.

    Args:
        template_type: Filter by type - "scripts", "show_notes", or None for all

    Returns:
        List of template names (relative paths from templates/)
    """
    templates = []

    search_dirs = []
    if template_type is None:
        search_dirs = [SCRIPTS_DIR, SHOW_NOTES_DIR, CUSTOM_DIR]
    elif template_type == "scripts":
        search_dirs = [SCRIPTS_DIR]
    elif template_type == "show_notes":
        search_dirs = [SHOW_NOTES_DIR]
    elif template_type == "custom":
        search_dirs = [CUSTOM_DIR]

    for search_dir in search_dirs:
        if search_dir.exists():
            for file_path in search_dir.glob("*"):
                if file_path.is_file() and not file_path.name.startswith("."):
                    rel_path = file_path.relative_to(TEMPLATES_DIR)
                    templates.append(str(rel_path))

    return sorted(templates)


# =============================================================================
# Intro/Outro Templates
# =============================================================================

INTRO_TEMPLATES = {
    "professional": (
        "Welcome to {show_name}. I'm your host, {host_name}. "
        "Today, we're diving into {episode_topic}. Let's get started."
    ),
    "casual": (
        "Hey everyone, welcome back to {show_name}! I'm {host_name}, and today "
        "we're going to talk about something really interesting: {episode_topic}."
    ),
    "energetic": (
        "What's up everybody! You're listening to {show_name} with your host {host_name}! "
        "Today's episode is all about {episode_topic} - and trust me, you don't want to miss this!"
    ),
    "storytelling": (
        "Picture this... {episode_topic}. Welcome to {show_name}, I'm {host_name}, "
        "and today we're going on a journey together."
    ),
    "news": (
        "Good day, I'm {host_name}, and this is {show_name}. "
        "Today's top story: {episode_topic}."
    ),
    "educational": (
        "Hello and welcome to {show_name}. I'm your host, {host_name}. "
        "In today's episode, we'll be exploring {episode_topic}. "
        "Whether you're a beginner or an expert, there's something here for you."
    ),
}

OUTRO_TEMPLATES = {
    "professional": (
        "Thank you for joining us on {show_name}. "
        "If you enjoyed this episode, please subscribe and leave a review. "
        "Until next time, I'm {host_name}. Take care."
    ),
    "casual": (
        "Alright folks, that's a wrap for today! Thanks so much for hanging out with us. "
        "If you liked this episode, hit that subscribe button and share it with a friend. "
        "I'm {host_name}, and I'll catch you in the next one!"
    ),
    "energetic": (
        "And that's all the time we have today! You've been listening to {show_name}! "
        "Smash that subscribe button, leave us a five-star review, and share this "
        "with everyone you know! I'm {host_name}, and I'll see you next time - "
        "same place, same energy!"
    ),
    "storytelling": (
        "And so our story comes to a close... for now. "
        "Thank you for joining me on this journey. I'm {host_name}, "
        "and this has been {show_name}. Until we meet again."
    ),
    "news": (
        "That's all for today's edition of {show_name}. "
        "For {show_name}, I'm {host_name}. Stay informed."
    ),
    "educational": (
        "I hope you learned something valuable today. "
        "Thank you for listening to {show_name}. "
        "For more resources, check the show notes. "
        "I'm {host_name}. Keep learning, keep growing."
    ),
}


def get_intro_template(style: str) -> str:
    """
    Get intro text template by style.

    Args:
        style: Style name (professional, casual, energetic, storytelling, news, educational)

    Returns:
        Template string with {show_name}, {host_name}, {episode_topic} placeholders
    """
    style_lower = style.lower()
    if style_lower not in INTRO_TEMPLATES:
        available = ", ".join(INTRO_TEMPLATES.keys())
        raise ValueError(f"Unknown intro style '{style}'. Available: {available}")
    return INTRO_TEMPLATES[style_lower]


def get_outro_template(style: str) -> str:
    """
    Get outro text template by style.

    Args:
        style: Style name (professional, casual, energetic, storytelling, news, educational)

    Returns:
        Template string with {show_name}, {host_name} placeholders
    """
    style_lower = style.lower()
    if style_lower not in OUTRO_TEMPLATES:
        available = ", ".join(OUTRO_TEMPLATES.keys())
        raise ValueError(f"Unknown outro style '{style}'. Available: {available}")
    return OUTRO_TEMPLATES[style_lower]


# =============================================================================
# Brand Configuration
# =============================================================================

@dataclass
class BrandConfig:
    """Configuration for podcast branding."""
    name: str
    tagline: str = ""
    host_names: list[str] = field(default_factory=list)
    intro_text: str = ""
    outro_text: str = ""
    music_intro_path: str = ""
    music_outro_path: str = ""
    artwork_path: str = ""
    colors: dict = field(default_factory=lambda: {
        "primary": "#6366F1",
        "secondary": "#EC4899",
        "background": "#1F2937",
        "text": "#F9FAFB",
        "accent": "#10B981",
    })

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BrandConfig":
        """Create from dictionary."""
        return cls(**data)


def create_brand_config(name: str, **kwargs) -> BrandConfig:
    """
    Create a new brand configuration.

    Args:
        name: Brand/podcast name
        **kwargs: Additional BrandConfig fields

    Returns:
        New BrandConfig instance
    """
    return BrandConfig(name=name, **kwargs)


def save_brand_config(config: BrandConfig, filepath: str) -> None:
    """
    Save brand configuration to a JSON file.

    Args:
        config: BrandConfig to save
        filepath: Path to save to
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2)


def load_brand_config(filepath: str) -> BrandConfig:
    """
    Load brand configuration from a JSON file.

    Args:
        filepath: Path to load from

    Returns:
        Loaded BrandConfig instance

    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file isn't valid JSON
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return BrandConfig.from_dict(data)


# =============================================================================
# Template Customization
# =============================================================================

def create_custom_template(name: str, template_type: str, content: str) -> str:
    """
    Create a custom template.

    Args:
        name: Template name (without extension)
        template_type: Type - "scripts" or "show_notes"
        content: Template content (Jinja2 syntax)

    Returns:
        Path to created template (relative to templates/)
    """
    # Ensure custom directory exists
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)

    # Determine extension based on type
    if template_type == "scripts":
        ext = ".jinja2"
    elif template_type == "show_notes":
        ext = ".md"
    else:
        ext = ".jinja2"

    # Create filename
    filename = f"{name}_{template_type}{ext}"
    filepath = CUSTOM_DIR / filename

    # Write content
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    return str(filepath.relative_to(TEMPLATES_DIR))


def edit_template(template_path: str, new_content: str) -> None:
    """
    Edit an existing template.

    Args:
        template_path: Path to template (absolute or relative to templates/)
        new_content: New template content

    Raises:
        FileNotFoundError: If template doesn't exist
    """
    # Handle both absolute and relative paths
    path = Path(template_path)
    if not path.is_absolute():
        path = TEMPLATES_DIR / path

    if not path.exists():
        raise FileNotFoundError(f"Template not found: {template_path}")

    with open(path, "w", encoding="utf-8") as f:
        f.write(new_content)


def get_template_variables(template_name: str) -> list[str]:
    """
    Extract variable names from a template.

    Args:
        template_name: Template name (relative to templates/)

    Returns:
        List of variable names found in the template
    """
    template_path = TEMPLATES_DIR / template_name

    with open(template_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Find all Jinja2 variable references
    # Matches {{ variable }}, {{ variable.attr }}, {{ variable|filter }}
    pattern = r'\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)'

    # Also find variables in for loops and if statements
    loop_pattern = r'\{%\s*for\s+\w+\s+in\s+([a-zA-Z_][a-zA-Z0-9_]*)'
    if_pattern = r'\{%\s*if\s+([a-zA-Z_][a-zA-Z0-9_]*)'

    variables = set()

    for match in re.finditer(pattern, content):
        variables.add(match.group(1))

    for match in re.finditer(loop_pattern, content):
        variables.add(match.group(1))

    for match in re.finditer(if_pattern, content):
        var = match.group(1)
        # Exclude Jinja2 keywords
        if var not in ("true", "false", "none", "not"):
            variables.add(var)

    # Remove common Jinja2 built-ins
    builtins = {"loop", "range", "dict", "lipsum", "cycler", "joiner"}
    variables -= builtins

    return sorted(list(variables))


# =============================================================================
# Podcast Presets
# =============================================================================

PODCAST_PRESETS = {
    "tech_news_daily": {
        "style": "News_Brief",
        "duration": 5,
        "tone": "Professional",
        "speakers": ["Alex"],
        "intro": (
            "Welcome to Tech News Daily, your five-minute briefing on the "
            "latest in technology. I'm Alex, let's dive into today's top stories."
        ),
        "outro": (
            "That's all for today's Tech News Daily. Stay informed, stay ahead. "
            "See you tomorrow."
        ),
        "description": (
            "A quick daily tech news briefing covering the top stories "
            "in technology."
        ),
        "music_style": "upbeat_electronic",
    },
    "deep_dive": {
        "style": "Deep_Dive",
        "duration": 30,
        "tone": "Educational",
        "speakers": ["Sarah", "Marcus"],
        "intro": (
            "Welcome to Deep Dive, where we explore complex topics in depth. "
            "I'm Sarah, joined as always by Marcus. Today we're taking a closer "
            "look at a topic that deserves more than just surface-level coverage."
        ),
        "outro": (
            "Thanks for going deep with us today. If you enjoyed this episode, "
            "please subscribe and leave a review. We'll see you next time for "
            "another Deep Dive."
        ),
        "description": "An in-depth exploration of complex topics with expert analysis.",
        "music_style": "ambient_thoughtful",
    },
    "paper_review": {
        "style": "Solo_Explainer",
        "duration": 15,
        "tone": "Educational",
        "speakers": ["Dr. Chen"],
        "intro": (
            "Hello everyone, I'm Dr. Chen, and welcome to Paper Review. "
            "Today we're breaking down a fascinating research paper that you "
            "need to know about."
        ),
        "outro": (
            "That's our paper review for today. If you found this helpful, "
            "please share it with others who might benefit. Until next time, "
            "keep reading and keep learning."
        ),
        "description": "Academic paper reviews explained in accessible terms.",
        "music_style": "classical_light",
    },
    "newsletter_audio": {
        "style": "Solo_Explainer",
        "duration": 10,
        "tone": "Casual",
        "speakers": ["Jordan"],
        "intro": (
            "Hey there! It's Jordan with your audio newsletter. Got my coffee, "
            "got my notes, let's catch up on what's been happening."
        ),
        "outro": (
            "And that's your update for today! Thanks for listening. Don't "
            "forget to check out the links in the show notes. Talk soon!"
        ),
        "description": "A casual audio version of newsletter content.",
        "music_style": "indie_acoustic",
    },
    "interview_spotlight": {
        "style": "Interview",
        "duration": 45,
        "tone": "Conversational",
        "speakers": ["Emily", "Guest"],
        "intro": (
            "Welcome to Interview Spotlight, where we have meaningful "
            "conversations with remarkable people. I'm Emily, and today I'm "
            "thrilled to introduce our special guest."
        ),
        "outro": (
            "Thank you so much for joining us today. To our listeners, if you "
            "enjoyed this conversation, please subscribe and share with friends. "
            "Until next time."
        ),
        "description": "In-depth interviews with industry leaders and experts.",
        "music_style": "jazz_smooth",
    },
    "debate_club": {
        "style": "Conversation",
        "duration": 25,
        "tone": "Analytical",
        "speakers": ["Mike", "Lisa"],
        "intro": (
            "Welcome to Debate Club! I'm Mike, and I'm here with Lisa. "
            "We're going to look at both sides of a controversial topic today."
        ),
        "outro": (
            "Thanks for listening to the debate. We'd love to hear your "
            "thoughts - drop a comment or send us a message. See you next "
            "time on Debate Club!"
        ),
        "description": (
            "Thoughtful debates exploring multiple perspectives on "
            "important issues."
        ),
        "music_style": "dramatic_orchestral",
    },
    "story_time": {
        "style": "Story",
        "duration": 20,
        "tone": "Narrative",
        "speakers": ["Narrator"],
        "intro": "Close your eyes and open your mind. Welcome to Story Time.",
        "outro": (
            "And so our tale comes to an end... for now. Thank you for "
            "listening. Sweet dreams, and we'll see you for the next story."
        ),
        "description": "Engaging stories and narratives for all audiences.",
        "music_style": "cinematic_emotional",
    },
}


def get_podcast_preset(name: str) -> dict:
    """
    Get a podcast preset configuration by name.

    Args:
        name: Preset name (e.g., "tech_news_daily", "deep_dive")

    Returns:
        Preset configuration dictionary

    Raises:
        KeyError: If preset doesn't exist
    """
    name_lower = name.lower()
    if name_lower not in PODCAST_PRESETS:
        available = ", ".join(PODCAST_PRESETS.keys())
        raise KeyError(f"Unknown preset '{name}'. Available: {available}")
    return PODCAST_PRESETS[name_lower].copy()


def list_podcast_presets() -> list[str]:
    """
    List all available podcast presets.

    Returns:
        List of preset names
    """
    return list(PODCAST_PRESETS.keys())


# =============================================================================
# Template Rendering
# =============================================================================

def render_script_template(template_name: str, variables: dict) -> str:
    """
    Render a script template with given variables.

    Args:
        template_name: Template name (e.g., "solo_explainer" or "scripts/solo_explainer.jinja2")
        variables: Dictionary of template variables

    Returns:
        Rendered script text
    """
    # Normalize template name
    if not template_name.startswith("scripts/"):
        template_name = f"scripts/{template_name}"
    if not template_name.endswith(".jinja2"):
        template_name += ".jinja2"

    template = load_template(template_name)
    return template.render(**variables)


def render_show_notes_template(template_name: str, episode_data: dict) -> str:
    """
    Render a show notes template with episode data.

    Args:
        template_name: Template name (e.g., "standard" or "show_notes/standard.md")
        episode_data: Dictionary containing episode information

    Returns:
        Rendered show notes markdown
    """
    # Normalize template name
    if not template_name.startswith("show_notes/"):
        template_name = f"show_notes/{template_name}"
    if not template_name.endswith(".md"):
        template_name += ".md"

    template = load_template(template_name)
    return template.render(**episode_data)


# =============================================================================
# Utility Functions
# =============================================================================

def ensure_template_directories() -> None:
    """Ensure all template directories exist."""
    for directory in [SCRIPTS_DIR, SHOW_NOTES_DIR, CUSTOM_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_template_info(template_name: str) -> dict:
    """
    Get information about a template.

    Args:
        template_name: Template name (relative to templates/)

    Returns:
        Dictionary with template info (path, type, variables)
    """
    template_path = TEMPLATES_DIR / template_name

    if not template_path.exists():
        raise FileNotFoundError(f"Template not found: {template_name}")

    # Determine type
    if template_name.startswith("scripts/"):
        template_type = "scripts"
    elif template_name.startswith("show_notes/"):
        template_type = "show_notes"
    elif template_name.startswith("custom/"):
        template_type = "custom"
    else:
        template_type = "unknown"

    return {
        "name": template_name,
        "path": str(template_path),
        "type": template_type,
        "variables": get_template_variables(template_name),
    }
