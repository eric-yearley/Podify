"""
Script Generator Module for Podify.

This module uses Claude to transform content into podcast scripts with various styles.
Supports multiple podcast formats including solo explainer, interview, conversation,
news brief, deep dive, and story formats.
"""

import re

import anthropic

from src.models import (
    PodcastConfig,
    PodcastScript,
    ScriptSegment,
    SourceContent,
    Speaker,
)

# Constants
MODEL_NAME = "claude-sonnet-4-20250514"
WORDS_PER_MINUTE = 150  # Average speaking rate for natural conversation


# =============================================================================
# System Prompts for Different Styles
# =============================================================================

def _get_base_system_prompt(style: str, audience_level: str, tone: str) -> str:
    """Generate the base system prompt with style and audience context."""

    audience_descriptions = {
        "beginner": (
            "newcomers with little to no background knowledge. Explain all "
            "concepts from first principles, avoid jargon, and use "
            "relatable analogies."
        ),
        "general": (
            "a general audience with basic familiarity. Balance accessibility "
            "with depth, define technical terms when first used, and "
            "provide context."
        ),
        "intermediate": (
            "listeners with some background knowledge. You can use "
            "field-specific terminology but still explain complex "
            "concepts clearly."
        ),
        "expert": (
            "specialists who understand the domain deeply. Use precise "
            "technical language, discuss nuances, and engage with "
            "advanced concepts directly."
        ),
    }

    tone_descriptions = {
        "casual": "friendly and relaxed, like chatting with a knowledgeable friend over coffee",
        "professional": "polished and authoritative while remaining approachable and engaging",
        "academic": "scholarly and precise, suitable for educational content",
        "entertaining": "lively and engaging with humor and energy",
        "serious": "measured and thoughtful, appropriate for weighty topics",
    }

    audience_desc = audience_descriptions.get(audience_level, audience_descriptions["general"])
    tone_desc = tone_descriptions.get(tone, tone_descriptions["casual"])

    return f"""You are an expert podcast script writer creating {style} content.

AUDIENCE: Your listeners are {audience_desc}

TONE: The delivery should be {tone_desc}.

CRITICAL WRITING GUIDELINES:
1. Write NATURAL, CONVERSATIONAL dialogue that sounds like real people talking
2. AVOID robotic, AI-sounding phrases like:
   - "Let's dive in" / "dive into"
   - "That's a great question"
   - "Absolutely" as a response
   - "In conclusion" / "To summarize"
   - "It's important to note that"
   - "Let's unpack that"
   - Starting sentences with "So,"

3. USE natural verbal patterns:
   - Occasional filler words (um, uh, well, you know) - but sparingly
   - Self-corrections ("I mean...")
   - Incomplete thoughts followed by clarification
   - Rhetorical questions
   - Personal anecdotes and examples
   - Contractions (it's, we're, that's, etc.)

4. Create RHYTHM and VARIETY:
   - Mix short punchy sentences with longer flowing ones
   - Use pauses naturally (indicate with "..." or stage directions)
   - Include moments of genuine enthusiasm or concern
   - Allow for occasional tangents that add color

5. TECHNICAL TERMS:
   - When introducing technical terms, weave definitions naturally into dialogue
   - Use analogies that your audience would understand
   - Don't over-explain to experts; don't under-explain to beginners

OUTPUT FORMAT:
Return the script as a JSON object with this structure:
{{
    "title": "Episode title",
    "segments": [
        {{
            "speaker_name": "Name of speaker",
            "speaker_id": "speaker_id",
            "text": "What they say",
            "segment_type": "intro|main|transition|outro",
            "notes": "Optional production notes"
        }}
    ],
    "estimated_duration_minutes": 15,
    "summary": "Brief episode summary for show notes"
}}
"""


def _get_solo_explainer_prompt() -> str:
    """Get the specific prompt for solo explainer style."""
    return """
STYLE: SOLO EXPLAINER
You are writing for a single host who is an expert educator. The host should:
- Sound like they're explaining to a friend, not lecturing
- Use "you" to address the listener directly
- Share personal insights and "aha moments"
- Build concepts progressively
- Use vivid examples and analogies
- Ask rhetorical questions to keep engagement
- Acknowledge potential listener confusion at tricky points
- Sound genuinely excited about the material

Structure:
1. Hook - Start with something intriguing or surprising
2. Context - Why does this matter? Who should care?
3. Core Content - Break into digestible chunks with examples
4. Key Takeaways - Practical applications or next steps
5. Close - Leave them thinking or with a call to action
"""


def _get_interview_prompt() -> str:
    """Get the specific prompt for interview style."""
    return """
STYLE: INTERVIEW (Host + Expert)
You are writing dialogue between a curious host and a knowledgeable expert.

HOST should:
- Ask genuinely curious questions (not just setups)
- Follow up on interesting points
- Occasionally push back or ask for clarification
- Represent the audience's perspective
- Summarize complex points for listeners
- Show genuine reactions ("Wow, I didn't realize...")
- Keep the conversation flowing naturally

EXPERT should:
- Sound authoritative but accessible
- Use stories and examples, not just facts
- Admit uncertainty where appropriate
- Get animated about their passion points
- Occasionally go on brief tangents (that the host can guide back)
- Reference real-world applications

Conversation should feel:
- Like a genuine exchange, not a scripted Q&A
- Dynamic with back-and-forth
- Include moments of discovery
- Natural interruptions and agreements
"""


def _get_conversation_prompt() -> str:
    """Get the specific prompt for conversation style."""
    return """
STYLE: CONVERSATION (Two Co-Hosts)
You are writing dialogue between two co-hosts who have great chemistry.

The co-hosts should:
- Have distinct perspectives and personalities
- Naturally build on each other's points
- Occasionally disagree respectfully
- Complete each other's sentences sometimes
- Share different examples from their own experience
- Have inside jokes or callbacks (if appropriate)
- React genuinely to each other's points
- Take turns driving the conversation

Conversation dynamics:
- One host might be more skeptical, the other more enthusiastic
- They should genuinely learn from each other
- Include friendly banter without derailing
- Natural tangents that enrich the discussion
- Moments where they reach shared conclusions together
"""


def _get_news_brief_prompt() -> str:
    """Get the specific prompt for news brief style."""
    return """
STYLE: NEWS BRIEF
You are writing for a news anchor delivering a concise, informative briefing.

The anchor should:
- Be authoritative but personable (not robotic)
- Get to the point quickly
- Prioritize the most newsworthy information
- Use clear, vivid language
- Add brief context where needed
- Include relevant quotes or data points
- Sound informed and prepared
- End with significance or implications

Structure:
1. Headline/Hook - What's the news?
2. Key Details - Who, what, when, where
3. Context - Why it matters, background
4. Implications - What happens next?
5. Sign-off - Brief, professional close

Keep it tight and impactful. Every sentence should earn its place.
"""


def _get_deep_dive_prompt() -> str:
    """Get the specific prompt for deep dive style."""
    return """
STYLE: DEEP DIVE
You are writing an extended exploration that goes beneath the surface.

Features:
- Multiple segments with clear transitions
- Mix of explanation, analysis, and discussion
- Include multiple perspectives on complex issues
- Use primary sources and expert opinions
- Build to genuine insights, not just information
- Allow for nuance and complexity
- Include "wait, but..." moments where you complicate the narrative

Structure:
1. Opening Hook - Why should anyone spend 30+ minutes on this?
2. Background - Set the stage, establish stakes
3. Core Exploration - Multiple segments diving into different aspects
4. Complications - Address counterarguments, edge cases, nuances
5. Synthesis - Bring threads together
6. Implications - So what? What now?
7. Close - Memorable ending that resonates

Each segment should have its own mini-arc while contributing to the whole.
"""


def _get_story_prompt() -> str:
    """Get the specific prompt for story/narrative style."""
    return """
STYLE: STORY/NARRATIVE
You are writing in a narrative storytelling format.

The narrator should:
- Paint vivid scenes with sensory details
- Create a sense of forward momentum
- Use the present tense for immediacy when appropriate
- Build tension and release
- Give voice to characters through quotes and paraphrase
- Connect facts to human experiences
- Use pacing deliberately - speed up and slow down
- Create emotional resonance

Narrative techniques:
- Start in medias res when effective
- Use scene-setting to ground the listener
- Weave exposition naturally into narrative
- Create cliffhangers and payoffs
- End scenes with hooks to the next
- Let moments breathe when they need to

The goal is to make information memorable through story.
"""


# =============================================================================
# Style-Specific Generators
# =============================================================================

def generate_solo_explainer(
    content: SourceContent,
    config: PodcastConfig,
    speaker: Speaker,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate a solo explainer podcast script.

    Single host explaining a topic in an educational, engaging tone.
    Best for tutorials, explanations, and educational content.

    Args:
        content: The source content to transform
        config: Podcast configuration settings
        speaker: The solo host speaker
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content
    """
    system_prompt = (
        _get_base_system_prompt("solo explainer", config.audience_level, config.tone)
        + _get_solo_explainer_prompt()
    )

    user_prompt = f"""Create a {config.target_duration_minutes}-minute solo explainer podcast episode.

SPEAKER:
- Name: {speaker.name}
- Voice style: {speaker.personality_description or 'Natural and engaging'}

CONTENT TO TRANSFORM:
Title: {content.title}
Source: {content.source_type}

{content.text}

---

Remember:
- Target duration: {config.target_duration_minutes} minutes (approximately {config.target_duration_minutes * WORDS_PER_MINUTE} words)
- Make it sound natural and conversational
- The speaker should sound genuinely interested in the topic
- Use appropriate examples for a {config.audience_level} audience
"""

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=[speaker],
        config=config,
        client=client,
    )


def generate_interview(
    content: SourceContent,
    config: PodcastConfig,
    host: Speaker,
    expert: Speaker,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate an interview-style podcast script.

    Host interviews an expert in a Q&A format with natural conversation flow.
    Best for technical topics and expert insights.

    Args:
        content: The source content to transform
        config: Podcast configuration settings
        host: The interviewer speaker
        expert: The expert being interviewed
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content
    """
    system_prompt = (
        _get_base_system_prompt("interview", config.audience_level, config.tone)
        + _get_interview_prompt()
    )

    user_prompt = f"""Create a {config.target_duration_minutes}-minute interview podcast episode.

SPEAKERS:
1. HOST - {host.name}
   - Role: Interviewer, asks questions and guides conversation
   - Style: {host.personality_description or 'Curious and engaging'}

2. EXPERT - {expert.name}
   - Role: Subject matter expert
   - Style: {expert.personality_description or 'Knowledgeable and articulate'}

CONTENT TO TRANSFORM:
Title: {content.title}
Source: {content.source_type}

{content.text}

---

Create a natural back-and-forth interview. The host should:
- Ask probing questions that a {config.audience_level} listener would want answered
- Follow up on interesting points
- Occasionally summarize for clarity

The expert should:
- Share insights with enthusiasm
- Use examples and stories
- Make complex concepts accessible

Target: {config.target_duration_minutes} minutes (~{config.target_duration_minutes * WORDS_PER_MINUTE} words)
"""

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=[host, expert],
        config=config,
        client=client,
    )


def generate_conversation(
    content: SourceContent,
    config: PodcastConfig,
    host1: Speaker,
    host2: Speaker,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate a conversation-style podcast script.

    Two co-hosts discuss a topic casually with good chemistry and banter.
    Best for opinion pieces and discussions.

    Args:
        content: The source content to transform
        config: Podcast configuration settings
        host1: First co-host speaker
        host2: Second co-host speaker
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content
    """
    system_prompt = (
        _get_base_system_prompt("conversation", config.audience_level, config.tone)
        + _get_conversation_prompt()
    )

    user_prompt = f"""Create a {config.target_duration_minutes}-minute conversation podcast episode.

CO-HOSTS:
1. {host1.name}
   - Personality: {host1.personality_description or 'Thoughtful and analytical'}

2. {host2.name}
   - Personality: {host2.personality_description or 'Enthusiastic and curious'}

Give each host a distinct voice and perspective. They should complement each other.

CONTENT TO DISCUSS:
Title: {content.title}
Source: {content.source_type}

{content.text}

---

Create a natural conversation where:
- Both hosts contribute meaningfully
- They build on each other's ideas
- There's genuine chemistry and occasional friendly disagreement
- The discussion feels organic, not scripted
- They explore different angles of the topic
- Appropriate for {config.audience_level} listeners

Target: {config.target_duration_minutes} minutes (~{config.target_duration_minutes * WORDS_PER_MINUTE} words)
"""

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=[host1, host2],
        config=config,
        client=client,
    )


def generate_news_brief(
    content: SourceContent,
    config: PodcastConfig,
    anchor: Speaker,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate a news brief podcast script.

    Concise, news anchor style delivery. Best for daily digests and updates.

    Args:
        content: The source content to transform
        config: Podcast configuration settings
        anchor: The news anchor speaker
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content
    """
    system_prompt = (
        _get_base_system_prompt("news brief", config.audience_level, config.tone)
        + _get_news_brief_prompt()
    )

    user_prompt = f"""Create a {config.target_duration_minutes}-minute news brief podcast episode.

ANCHOR: {anchor.name}
- Style: {anchor.personality_description or 'Professional and authoritative'}

CONTENT TO REPORT:
Title: {content.title}
Source: {content.source_type}

{content.text}

---

Deliver this as a polished news brief:
- Lead with the most important information
- Be concise but not robotic
- Include relevant context
- End with significance/implications
- Sound informed and credible

Target: {config.target_duration_minutes} minutes (~{config.target_duration_minutes * WORDS_PER_MINUTE} words)
Keep it tight - every sentence should matter.
"""

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=[anchor],
        config=config,
        client=client,
    )


def generate_deep_dive(
    content: SourceContent,
    config: PodcastConfig,
    speakers: list[Speaker],
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate a deep dive podcast script.

    Extended exploration with multiple segments. Best for research papers
    and complex topics that need thorough treatment.

    Args:
        content: The source content to transform
        config: Podcast configuration settings
        speakers: List of speakers (can be 1-3)
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content
    """
    system_prompt = (
        _get_base_system_prompt("deep dive", config.audience_level, config.tone)
        + _get_deep_dive_prompt()
    )

    speakers_desc = "\n".join([
        f"{i+1}. {s.name}: {s.personality_description or 'Knowledgeable contributor'}"
        for i, s in enumerate(speakers)
    ])

    user_prompt = f"""Create a {config.target_duration_minutes}-minute deep dive podcast episode.

SPEAKERS:
{speakers_desc}

CONTENT TO EXPLORE:
Title: {content.title}
Source: {content.source_type}

{content.text}

---

Create an extended, thorough exploration:
- Divide into clear segments with transitions
- Go beyond surface-level coverage
- Address nuances and complications
- If multiple speakers, use dialogue; if solo, use clear section breaks
- Build to genuine insights
- Appropriate depth for {config.audience_level} listeners

Target: {config.target_duration_minutes} minutes (~{config.target_duration_minutes * WORDS_PER_MINUTE} words)
This is a deep dive - take time to explore properly.
"""

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=speakers,
        config=config,
        client=client,
    )


def generate_story(
    content: SourceContent,
    config: PodcastConfig,
    narrator: Speaker,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate a narrative storytelling podcast script.

    Narrative format with vivid storytelling. Best for book chapters
    and content that benefits from dramatic presentation.

    Args:
        content: The source content to transform
        config: Podcast configuration settings
        narrator: The narrator speaker
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content
    """
    system_prompt = (
        _get_base_system_prompt("narrative story", config.audience_level, config.tone)
        + _get_story_prompt()
    )

    user_prompt = f"""Create a {config.target_duration_minutes}-minute narrative podcast episode.

NARRATOR: {narrator.name}
- Style: {narrator.personality_description or 'Warm and compelling storyteller'}

CONTENT TO TRANSFORM:
Title: {content.title}
Source: {content.source_type}

{content.text}

---

Transform this into compelling narrative:
- Use storytelling techniques (scene-setting, tension, character)
- Make facts memorable through story
- Create emotional resonance
- Use vivid, sensory language
- Vary pacing deliberately
- The narrator should bring the content to life

Target: {config.target_duration_minutes} minutes (~{config.target_duration_minutes * WORDS_PER_MINUTE} words)
Tell a story that captures and holds attention.
"""

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=[narrator],
        config=config,
        client=client,
    )


# =============================================================================
# Main Generator Router
# =============================================================================

def generate_script(
    content: SourceContent,
    config: PodcastConfig,
    speakers: list[Speaker],
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Generate a podcast script by routing to the appropriate style generator.

    This is the main entry point for script generation. It routes to the
    appropriate style-specific generator based on config.style.

    Args:
        content: The source content to transform
        config: Podcast configuration including style
        speakers: List of speakers for the podcast
        client: Anthropic client instance

    Returns:
        PodcastScript with the generated content

    Raises:
        ValueError: If style is unknown or speaker requirements aren't met
    """
    style = config.style.lower().replace("-", "_").replace(" ", "_")

    if style == "solo_explainer":
        if len(speakers) < 1:
            raise ValueError("Solo explainer requires at least 1 speaker")
        return generate_solo_explainer(content, config, speakers[0], client)

    elif style == "interview":
        if len(speakers) < 2:
            raise ValueError("Interview style requires at least 2 speakers (host and expert)")
        return generate_interview(content, config, speakers[0], speakers[1], client)

    elif style == "conversation":
        if len(speakers) < 2:
            raise ValueError("Conversation style requires at least 2 speakers (co-hosts)")
        return generate_conversation(content, config, speakers[0], speakers[1], client)

    elif style == "news_brief":
        if len(speakers) < 1:
            raise ValueError("News brief requires at least 1 speaker (anchor)")
        return generate_news_brief(content, config, speakers[0], client)

    elif style == "deep_dive":
        if len(speakers) < 1:
            raise ValueError("Deep dive requires at least 1 speaker")
        return generate_deep_dive(content, config, speakers, client)

    elif style == "story":
        if len(speakers) < 1:
            raise ValueError("Story style requires at least 1 speaker (narrator)")
        return generate_story(content, config, speakers[0], client)

    else:
        raise ValueError(
            f"Unknown podcast style: {config.style}. "
            f"Valid styles: solo_explainer, interview, conversation, "
            f"news_brief, deep_dive, story"
        )


# =============================================================================
# Script Structure Helpers
# =============================================================================

def create_intro_segment(topic: str, style: str, speaker: Speaker) -> ScriptSegment:
    """
    Create an intro segment for a podcast episode.

    Args:
        topic: The topic of the episode
        style: The podcast style
        speaker: The speaker delivering the intro

    Returns:
        ScriptSegment containing the intro
    """
    style_intros = {
        "solo_explainer": (
            f"Hey everyone, welcome back. Today we're getting into something "
            f"I've been wanting to talk about for a while - {topic}. This is one "
            f"of those topics that seems simple on the surface but... well, stick "
            f"around and you'll see what I mean."
        ),
        "interview": (
            f"Welcome to the show. I'm {speaker.name}, and today I've got a "
            f"fascinating conversation lined up for you. We're tackling {topic}, "
            f"and I've brought in someone who really knows their stuff. "
            f"Let's get into it."
        ),
        "conversation": (
            f"Hey, welcome back everyone. I'm {speaker.name}, and we've got a "
            f"good one today. We're going to be talking about {topic}, and I have "
            f"some thoughts... but I'm curious to see where this goes."
        ),
        "news_brief": (
            f"Good day. I'm {speaker.name} with your briefing. Today's focus: "
            f"{topic}. Here's what you need to know."
        ),
        "deep_dive": (
            f"Welcome to the deep dive. I'm {speaker.name}. Today we're going "
            f"beneath the surface on {topic}. Get comfortable - this one's going "
            f"to take a minute, but I promise it's worth it."
        ),
        "story": (
            f"Picture this... {topic}. I'm {speaker.name}, and I'm going to tell "
            f"you a story. Not just the facts - the real story behind what happened."
        ),
    }

    text = style_intros.get(
        style.lower().replace("-", "_").replace(" ", "_"),
        f"Welcome. I'm {speaker.name}, and today we're exploring {topic}."
    )

    return ScriptSegment(
        speaker_name=speaker.name,
        speaker_id=speaker.id,
        text=text,
        segment_type="intro",
        notes="Opening segment - set energy and hook the audience",
    )


def create_outro_segment(summary: str, style: str, speaker: Speaker) -> ScriptSegment:
    """
    Create an outro segment for a podcast episode.

    Args:
        summary: Brief summary or key takeaway
        style: The podcast style
        speaker: The speaker delivering the outro

    Returns:
        ScriptSegment containing the outro
    """
    style_outros = {
        "solo_explainer": (
            f"So there you have it. {summary} If this got you thinking, that's "
            f"exactly what I was hoping for. Thanks for hanging out with me today. "
            f"Until next time."
        ),
        "interview": (
            f"What a conversation. {summary} Thanks so much to our guest for "
            f"sharing their expertise, and thanks to all of you for listening. "
            f"We'll see you next time."
        ),
        "conversation": (
            f"Well, that went places I didn't expect. {summary} Thanks for "
            f"listening to us hash this out. Catch you on the next one."
        ),
        "news_brief": (
            f"{summary} That's your briefing for today. I'm {speaker.name}. "
            f"Stay informed."
        ),
        "deep_dive": (
            f"And that brings us back to the surface. {summary} Thanks for taking "
            f"this journey with me. There's always more to explore, but for now... "
            f"until next time."
        ),
        "story": (
            f"And that's the story. {summary} I'm {speaker.name}. Thanks for "
            f"listening."
        ),
    }

    text = style_outros.get(
        style.lower().replace("-", "_").replace(" ", "_"),
        f"That wraps things up. {summary} Thanks for listening."
    )

    return ScriptSegment(
        speaker_name=speaker.name,
        speaker_id=speaker.id,
        text=text,
        segment_type="outro",
        notes="Closing segment - leave audience satisfied",
    )


def create_transition_segment(
    from_topic: str,
    to_topic: str,
    speaker: Speaker,
) -> ScriptSegment:
    """
    Create a transition segment between topics.

    Args:
        from_topic: The topic we're leaving
        to_topic: The topic we're moving to
        speaker: The speaker handling the transition

    Returns:
        ScriptSegment containing the transition
    """
    transitions = [
        f"Now, that brings us to something related - {to_topic}.",
        f"Speaking of which... this connects to {to_topic}, and here's how.",
        (
            f"Okay, so we've covered {from_topic}. But there's more to this story. "
            f"Let's talk about {to_topic}."
        ),
        f"Hold that thought on {from_topic}. Because {to_topic}? That changes things.",
        f"Alright, shifting gears here. {to_topic} - and this is where it gets interesting.",
    ]

    # Use a simple hash to pick a transition consistently
    idx = (hash(from_topic + to_topic) % len(transitions))

    return ScriptSegment(
        speaker_name=speaker.name,
        speaker_id=speaker.id,
        text=transitions[idx],
        segment_type="transition",
        notes=f"Transition from {from_topic} to {to_topic}",
    )


# =============================================================================
# Duration Targeting
# =============================================================================

def estimate_duration(text: str) -> float:
    """
    Estimate the speaking duration of text in minutes.

    Uses an average speaking rate of ~150 words per minute for natural
    conversational delivery.

    Args:
        text: The text to estimate duration for

    Returns:
        Estimated duration in minutes
    """
    # Count words (split on whitespace)
    words = len(text.split())

    # Add time for pauses (SSML breaks, ellipses, etc.)
    pause_patterns = [
        (r'<break[^>]*time="(\d+)ms"[^>]*/>', lambda m: int(m.group(1)) / 60000),
        (r'<break[^>]*time="(\d+(?:\.\d+)?)s"[^>]*/>', lambda m: float(m.group(1)) / 60),
        (r'\.\.\.', lambda m: 0.01),  # ~0.6 seconds for ellipsis
    ]

    pause_time = 0.0
    for pattern, time_func in pause_patterns:
        for match in re.finditer(pattern, text):
            pause_time += time_func(match)

    # Calculate base duration from word count
    base_duration = words / WORDS_PER_MINUTE

    return base_duration + pause_time


def adjust_script_length(
    script: PodcastScript,
    target_minutes: int,
) -> PodcastScript:
    """
    Adjust a script to better match the target duration.

    This function estimates the current duration and provides guidance
    for how the script should be modified. Note: For significant changes,
    consider using refine_script() with Claude.

    Args:
        script: The podcast script to adjust
        target_minutes: Target duration in minutes

    Returns:
        Updated PodcastScript (may be unchanged if within tolerance)
    """
    # Calculate current duration
    total_text = " ".join(segment.text for segment in script.segments)
    current_duration = estimate_duration(total_text)

    # Update the estimated duration
    script.estimated_duration_minutes = round(current_duration, 1)

    # Calculate difference
    diff_minutes = current_duration - target_minutes
    diff_percent = (diff_minutes / target_minutes) * 100 if target_minutes > 0 else 0

    # If within 10% tolerance, just return with updated estimate
    if abs(diff_percent) <= 10:
        return script

    # Add a note about the adjustment needed
    if diff_minutes > 0:
        adjustment_note = (
            f"Script is ~{abs(diff_percent):.0f}% longer than target. "
            f"Consider tightening dialogue or removing tangents."
        )
    else:
        adjustment_note = (
            f"Script is ~{abs(diff_percent):.0f}% shorter than target. "
            f"Consider adding more examples, discussion, or depth."
        )

    # Add note to the last segment
    if script.segments:
        last_segment = script.segments[-1]
        existing_notes = last_segment.notes or ""
        last_segment.notes = (
            f"{existing_notes} | DURATION: {adjustment_note}".strip(" |")
        )

    return script


# =============================================================================
# SSML Enhancement
# =============================================================================

def add_ssml_markup(segment: ScriptSegment) -> ScriptSegment:
    """
    Add SSML markup to a script segment for better TTS rendering.

    Adds:
    - Pauses after sentences and at natural break points
    - Emphasis on key phrases
    - Pronunciation hints for technical terms

    Args:
        segment: The script segment to enhance

    Returns:
        New ScriptSegment with SSML markup added
    """
    text = segment.text

    # Add pauses after sentences (medium pause)
    text = re.sub(r'\.(\s+)([A-Z])', r'.<break time="400ms"/>\1\2', text)

    # Add longer pauses after question marks
    text = re.sub(r'\?(\s+)([A-Z])', r'?<break time="500ms"/>\1\2', text)

    # Add pauses after exclamation marks
    text = re.sub(r'!(\s+)([A-Z])', r'!<break time="400ms"/>\1\2', text)

    # Add pauses around ellipses
    text = re.sub(r'\.\.\.', r'<break time="600ms"/>', text)

    # Add pauses after colons when followed by explanation
    text = re.sub(r':(\s+)([a-z])', r':<break time="300ms"/>\1\2', text)

    # Add emphasis to text in asterisks (markdown bold)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<emphasis level="strong">\1</emphasis>', text)
    text = re.sub(r'\*([^*]+)\*', r'<emphasis level="moderate">\1</emphasis>', text)

    # Add pauses after common transition words
    transition_words = [
        "However", "But", "Now", "So", "Well", "Actually", "Basically",
        "Interestingly", "Importantly", "Surprisingly", "Frankly"
    ]
    for word in transition_words:
        text = re.sub(
            rf'\b({word}),',
            r'\1<break time="200ms"/>,',
            text
        )

    # Add pauses around parenthetical content
    text = re.sub(
        r'\(([^)]+)\)',
        r'<break time="200ms"/>(\1)<break time="200ms"/>',
        text
    )

    # Common technical term pronunciations
    pronunciations = {
        "API": '<say-as interpret-as="characters">API</say-as>',
        "SQL": '<sub alias="sequel">SQL</sub>',
        "AWS": '<say-as interpret-as="characters">AWS</say-as>',
        "HTTPS": '<say-as interpret-as="characters">HTTPS</say-as>',
        "JSON": '<sub alias="jay-son">JSON</sub>',
        "OAuth": '<sub alias="oh-auth">OAuth</sub>',
        "CLI": '<say-as interpret-as="characters">CLI</say-as>',
        "GUI": '<sub alias="gooey">GUI</sub>',
        "README": '<sub alias="read me">README</sub>',
        "UI": '<say-as interpret-as="characters">UI</say-as>',
        "UX": '<say-as interpret-as="characters">UX</say-as>',
        "AI": '<say-as interpret-as="characters">AI</say-as>',
        "ML": '<say-as interpret-as="characters">ML</say-as>',
        "IoT": '<sub alias="eye-oh-tee">IoT</sub>',
        "async": '<sub alias="ay-sink">async</sub>',
        "vs": '<sub alias="versus">vs</sub>',
        "etc": '<sub alias="et cetera">etc</sub>',
        "e.g.": '<sub alias="for example">e.g.</sub>',
        "i.e.": '<sub alias="that is">i.e.</sub>',
    }

    for term, ssml in pronunciations.items():
        # Match whole words only, case-sensitive
        text = re.sub(rf'\b{re.escape(term)}\b', ssml, text)

    return ScriptSegment(
        speaker_name=segment.speaker_name,
        speaker_id=segment.speaker_id,
        text=text,
        segment_type=segment.segment_type,
        notes=segment.notes,
    )


# =============================================================================
# Script Refinement
# =============================================================================

def refine_script(
    script: PodcastScript,
    feedback: str,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Refine an existing script based on user feedback.

    Allows users to request changes like:
    - "Make it more casual"
    - "Add more examples"
    - "Shorten the intro"
    - "Include a discussion about X"

    Args:
        script: The current podcast script
        feedback: User's requested changes
        client: Anthropic client instance

    Returns:
        Refined PodcastScript incorporating the feedback
    """
    system_prompt = """You are a podcast script editor. You will receive an existing \
podcast script and user feedback requesting changes.

Your job is to revise the script according to the feedback while:
1. Maintaining the overall structure and flow
2. Keeping the same speakers and their distinct voices
3. Preserving what works well in the original
4. Making targeted improvements based on the feedback

Return the revised script in the same JSON format as the original:
{
    "title": "Episode title",
    "segments": [
        {
            "speaker_name": "Name of speaker",
            "speaker_id": "speaker_id",
            "text": "What they say",
            "segment_type": "intro|main|transition|outro",
            "notes": "Optional production notes"
        }
    ],
    "estimated_duration_minutes": 15,
    "summary": "Brief episode summary for show notes"
}

Be thoughtful about the changes - don't over-correct. Make the minimum changes \
needed to address the feedback effectively."""

    # Serialize current script
    segments_data = [
        {
            "speaker_name": s.speaker_name,
            "speaker_id": s.speaker_id,
            "text": s.text,
            "segment_type": s.segment_type,
            "notes": s.notes,
        }
        for s in script.segments
    ]

    current_script_json = {
        "title": script.title,
        "segments": segments_data,
        "estimated_duration_minutes": script.estimated_duration_minutes,
        "summary": script.summary,
    }

    user_prompt = f"""CURRENT SCRIPT:
{current_script_json}

USER FEEDBACK:
{feedback}

Please revise the script according to the feedback. Return the complete revised \
script in JSON format."""

    # Get speakers from script
    speaker_ids = list(set(s.speaker_id for s in script.segments))
    speakers = [
        Speaker(id=sid, name=next(s.speaker_name for s in script.segments if s.speaker_id == sid))
        for sid in speaker_ids
    ]

    # Create a minimal config for parsing
    config = PodcastConfig(
        style="custom",
        target_duration_minutes=script.estimated_duration_minutes or 15,
    )

    return _call_claude_for_script(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        speakers=speakers,
        config=config,
        client=client,
    )


# =============================================================================
# Internal Helpers
# =============================================================================

def _call_claude_for_script(
    system_prompt: str,
    user_prompt: str,
    speakers: list[Speaker],
    config: PodcastConfig,
    client: anthropic.Anthropic,
) -> PodcastScript:
    """
    Make a Claude API call and parse the response into a PodcastScript.

    Args:
        system_prompt: The system prompt for Claude
        user_prompt: The user prompt with content and instructions
        speakers: List of speakers for the podcast
        config: Podcast configuration
        client: Anthropic client instance

    Returns:
        Parsed PodcastScript

    Raises:
        ValueError: If response cannot be parsed
    """
    import json

    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=8192,
        system=system_prompt,
        messages=[
            {"role": "user", "content": user_prompt}
        ],
    )

    # Extract text content from response
    response_text = ""
    for block in response.content:
        if hasattr(block, "text"):
            response_text += block.text

    # Parse JSON from response
    # Try to find JSON in the response (it might be wrapped in markdown)
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to parse the whole response as JSON
        json_str = response_text.strip()

    try:
        script_data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse script JSON from Claude response: {e}")

    # Build speaker lookup
    speaker_lookup = {s.id: s for s in speakers}
    speaker_name_lookup = {s.name: s for s in speakers}

    # Parse segments
    segments = []
    for seg_data in script_data.get("segments", []):
        speaker_id = seg_data.get("speaker_id", "")
        speaker_name = seg_data.get("speaker_name", "")

        # Try to find the speaker
        if speaker_id and speaker_id in speaker_lookup:
            pass  # speaker_id is valid
        elif speaker_name and speaker_name in speaker_name_lookup:
            speaker_id = speaker_name_lookup[speaker_name].id
        elif speakers:
            # Default to first speaker
            speaker_id = speakers[0].id
            speaker_name = speakers[0].name

        # Determine final speaker name
        if speaker_name:
            final_speaker_name = speaker_name
        elif speakers:
            final_speaker_name = speaker_lookup.get(speaker_id, speakers[0]).name
        else:
            final_speaker_name = "Host"

        # Determine final speaker ID
        final_speaker_id = speaker_id or (speakers[0].id if speakers else "host")

        segment = ScriptSegment(
            speaker_name=final_speaker_name,
            speaker_id=final_speaker_id,
            text=seg_data.get("text", ""),
            segment_type=seg_data.get("segment_type", "main"),
            notes=seg_data.get("notes"),
        )
        segments.append(segment)

    return PodcastScript(
        title=script_data.get("title", "Untitled Episode"),
        segments=segments,
        estimated_duration_minutes=script_data.get("estimated_duration_minutes"),
        summary=script_data.get("summary", ""),
        source_content_id=None,
        config=config,
    )
