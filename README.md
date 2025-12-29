# Podify

AI-powered content-to-podcast tool that transforms documents, articles, and research into engaging audio content with natural conversation, multiple voices, and professional production.

## Features

- **Multi-format Content Ingestion**: PDF, Word documents, URLs, Markdown, and plain text
- **Multiple Podcast Styles**: Solo explainer, interview, conversation, news brief, deep dive, and story formats
- **Natural AI Scripts**: Claude-powered script generation with realistic dialogue and transitions
- **Professional Voices**: OpenAI TTS and ElevenLabs integration with multiple voice options
- **Audio Production**: Automatic assembly, music integration, and broadcast-ready processing
- **Podcast Publishing**: RSS feed generation, chapter markers, and show notes

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd podify

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"

# For audio enhancement features
pip install -e ".[enhancement]"
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# Required: ANTHROPIC_API_KEY, OPENAI_API_KEY
```

### Launch the App

```bash
streamlit run src/app.py
```

### CLI Usage

```bash
# Generate podcast from URL
podify generate "https://example.com/article" --style conversation --duration 15

# Process local file
podify generate paper.pdf --style solo_explainer --duration 30

# Batch process folder
podify batch ./articles --config config.yaml

# Monitor RSS feed
podify monitor "https://newsletter.com/feed" --output ./episodes
```

## Podcast Styles

| Style | Description | Best For |
|-------|-------------|----------|
| Solo Explainer | Single host explaining topic | Educational content, tutorials |
| Interview | Host + Expert Q&A format | Technical topics, expert insights |
| Conversation | Two co-hosts discussing | Opinion pieces, discussions |
| News Brief | Concise, news anchor style | Daily digests, updates |
| Deep Dive | Extended exploration | Research papers, complex topics |
| Story | Narrative format | Book chapters, narratives |

## Voice Options

### OpenAI TTS Voices
- **Alloy** - Balanced, friendly
- **Echo** - Authoritative, clear
- **Fable** - Warm, storytelling
- **Onyx** - Deep, professional
- **Nova** - Warm, conversational
- **Shimmer** - Energetic, upbeat

### Pre-configured Speakers
- **Alex** - Male professional host
- **Sarah** - Female warm conversationalist
- **Marcus** - Male authoritative expert
- **Emma** - Female energetic co-host
- **James** - Male calm narrator
- **Lily** - Female friendly explainer

## Project Structure

```
podify/
├── src/
│   ├── __init__.py
│   ├── app.py              # Streamlit application
│   ├── cli.py              # Command-line interface
│   ├── models.py           # Pydantic data models
│   ├── ingestion.py        # Content ingestion
│   ├── script_generator.py # AI script generation
│   ├── voices.py           # Voice configuration
│   ├── tts_engine.py       # Text-to-speech engine
│   ├── audio_producer.py   # Audio production
│   ├── show_notes.py       # Show notes generation
│   ├── feed_generator.py   # RSS feed generation
│   ├── batch.py            # Batch processing
│   ├── enhancement.py      # Audio enhancement
│   ├── templates.py        # Template management
│   └── analytics.py        # Analytics and insights
├── data/
│   ├── inputs/             # Source content
│   ├── scripts/            # Generated scripts
│   ├── audio/              # Audio segments
│   ├── episodes/           # Final episodes
│   └── music/              # Music library
├── templates/
│   ├── scripts/            # Script templates
│   └── show_notes/         # Show notes templates
├── tests/                  # Test suite
├── docs/                   # Documentation
└── outputs/
    └── podcasts/           # Published podcasts
```

## Cost Estimates

| Provider | Cost | Notes |
|----------|------|-------|
| OpenAI TTS | ~$0.015/min audio | Most cost-effective |
| ElevenLabs | ~$0.18/min audio | Higher quality, more voices |
| Claude (scripts) | ~$0.01-0.05/script | Depends on content length |

**Typical 15-minute episode: ~$0.25-0.50 with OpenAI TTS**

## Example Use Cases

| Input | Style | Output |
|-------|-------|--------|
| Research paper PDF | Solo Explainer | 15-min accessible summary |
| Newsletter URL | News Brief | 5-min daily digest |
| Blog post | Conversation | 10-min two-host discussion |
| Technical documentation | Deep Dive | 30-min tutorial |
| News article | Interview | Host + Expert Q&A format |
| Book chapter | Story | Narrative audiobook style |

## Requirements

- Python 3.10+
- Anthropic API key (Claude)
- OpenAI API key (TTS)
- Optional: ElevenLabs API key (premium voices)
- Optional: AWS credentials (S3 hosting)

## License

MIT License
