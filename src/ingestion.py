"""
Content Ingestion Module for Podify Podcast Generator.

This module handles multi-format content ingestion from various sources including:
- PDF documents
- Web URLs
- Plain text
- Word documents (.docx)
- Markdown files

It provides content cleaning, analysis, and caching capabilities for efficient
processing of source materials.
"""

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import anthropic
import httpx
import markdown
from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader

from src.models import SourceContent

# Configure logging
logger = logging.getLogger(__name__)

# Cache configuration
CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Average words per minute for reading time calculation
WORDS_PER_MINUTE = 225

# Common boilerplate patterns to remove
BOILERPLATE_PATTERNS = [
    r"^Share this article[:\s]*$",
    r"^Follow us on[:\s]*.*$",
    r"^Subscribe to our newsletter[:\s]*$",
    r"^Advertisement[:\s]*$",
    r"^Sponsored[:\s]*$",
    r"^Related Articles?[:\s]*$",
    r"^Read more[:\s]*$",
    r"^Continue reading[:\s]*$",
    r"^Sign up for[:\s]*.*$",
    r"^Join our[:\s]*.*$",
    r"^Copyright \d{4}.*$",
    r"^All rights reserved.*$",
    r"^\d+ (min|minute)s? read$",
    r"^Written by[:\s]*.*$",
    r"^Published[:\s]*\d+.*$",
    r"^Updated[:\s]*\d+.*$",
    r"^Tags?[:\s]*.*$",
    r"^Categories?[:\s]*.*$",
    r"^Comments?[:\s]*\(\d+\)$",
    r"^Leave a comment[:\s]*$",
    r"^Print this page[:\s]*$",
    r"^Email this article[:\s]*$",
]


def _compute_hash(content: str) -> str:
    """Compute SHA-256 hash of content for caching."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _get_cache_path(content_hash: str) -> Path:
    """Get the cache file path for a given content hash."""
    return CACHE_DIR / f"{content_hash}.json"


def _load_from_cache(content_hash: str) -> Optional[SourceContent]:
    """
    Load cached content if available.

    Args:
        content_hash: SHA-256 hash of the original content

    Returns:
        SourceContent if cached, None otherwise
    """
    cache_path = _get_cache_path(content_hash)
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.debug(f"Cache hit for hash: {content_hash[:16]}...")
                return SourceContent(**data)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load cache for {content_hash[:16]}: {e}")
            return None
    return None


def _save_to_cache(content: SourceContent, content_hash: str) -> None:
    """
    Save content to cache.

    Args:
        content: SourceContent to cache
        content_hash: SHA-256 hash of the original content
    """
    cache_path = _get_cache_path(content_hash)
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(content.model_dump(mode="json"), f, indent=2, default=str)
        logger.debug(f"Cached content with hash: {content_hash[:16]}...")
    except OSError as e:
        logger.warning(f"Failed to save cache for {content_hash[:16]}: {e}")


def clean_text(text: str) -> str:
    """
    Clean and normalize text content.

    Performs the following operations:
    - Remove boilerplate text patterns
    - Fix encoding issues
    - Normalize whitespace
    - Convert or remove URLs
    - Remove citation markers like [1], [2]

    Args:
        text: Raw text to clean

    Returns:
        Cleaned and normalized text
    """
    if not text:
        return ""

    # Fix encoding issues - normalize unicode
    text = unicodedata.normalize("NFKC", text)

    # Replace common encoding artifacts
    encoding_fixes = {
        "\u2019": "'",  # Right single quotation mark
        "\u2018": "'",  # Left single quotation mark
        "\u201c": '"',  # Left double quotation mark
        "\u201d": '"',  # Right double quotation mark
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u2026": "...",  # Ellipsis
        "\u00a0": " ",  # Non-breaking space
        "\ufeff": "",  # BOM
        "\u200b": "",  # Zero-width space
        "\u200c": "",  # Zero-width non-joiner
        "\u200d": "",  # Zero-width joiner
        "\r\n": "\n",  # Windows line endings
        "\r": "\n",  # Old Mac line endings
    }
    for old, new in encoding_fixes.items():
        text = text.replace(old, new)

    # Remove citation markers like [1], [2], [1,2], [1-3], etc.
    text = re.sub(r"\[\d+(?:[-,]\d+)*\]", "", text)
    text = re.sub(r"\(\d+(?:[-,]\d+)*\)", "", text)  # Also handle (1), (2) style

    # Convert URLs to readable format or remove them
    # First, try to extract meaningful text from URLs
    def url_to_text(match: re.Match) -> str:
        url = match.group(0)
        try:
            parsed = urlparse(url)
            # Just keep the domain for context
            domain = parsed.netloc.replace("www.", "")
            if domain:
                return f"(link: {domain})"
            return ""
        except Exception:
            return ""

    # Handle markdown-style links [text](url)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Handle HTML-style links
    text = re.sub(r"<a[^>]*>([^<]*)</a>", r"\1", text, flags=re.IGNORECASE)

    # Handle bare URLs
    text = re.sub(
        r"https?://[^\s<>\"\'\)]+",
        url_to_text,
        text,
    )

    # Remove boilerplate patterns
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped_line = line.strip()
        is_boilerplate = False
        for pattern in BOILERPLATE_PATTERNS:
            if re.match(pattern, stripped_line, re.IGNORECASE):
                is_boilerplate = True
                break
        if not is_boilerplate:
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    # Normalize whitespace
    # Replace multiple spaces with single space (but preserve newlines)
    text = re.sub(r"[^\S\n]+", " ", text)
    # Replace 3+ consecutive newlines with 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove leading/trailing whitespace from each line
    text = "\n".join(line.strip() for line in text.split("\n"))
    # Remove leading/trailing whitespace from entire text
    text = text.strip()

    return text


def _calculate_word_count(text: str) -> int:
    """Calculate word count from text."""
    if not text:
        return 0
    words = text.split()
    return len(words)


def _calculate_read_time(word_count: int) -> int:
    """Calculate estimated reading time in minutes."""
    if word_count <= 0:
        return 0
    return max(1, round(word_count / WORDS_PER_MINUTE))


def ingest_pdf(filepath: str) -> SourceContent:
    """
    Ingest content from a PDF file.

    Handles multi-column layouts and preserves section structure as best as possible.

    Args:
        filepath: Path to the PDF file

    Returns:
        SourceContent with extracted and cleaned text

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be parsed as PDF
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {filepath}")

    if not path.suffix.lower() == ".pdf":
        raise ValueError(f"File is not a PDF: {filepath}")

    logger.info(f"Ingesting PDF: {filepath}")

    try:
        reader = PdfReader(filepath)
        text_parts = []
        title = None

        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                # Try to extract title from first page
                if page_num == 0 and not title:
                    lines = page_text.strip().split("\n")
                    if lines:
                        # First non-empty line is often the title
                        for line in lines[:5]:  # Check first 5 lines
                            line = line.strip()
                            if line and len(line) > 5 and len(line) < 200:
                                title = line
                                break

                text_parts.append(page_text)

        original_text = "\n\n".join(text_parts)

        # Check cache
        content_hash = _compute_hash(original_text + filepath)
        cached = _load_from_cache(content_hash)
        if cached:
            return cached

        cleaned_text = clean_text(original_text)
        word_count = _calculate_word_count(cleaned_text)
        read_time = _calculate_read_time(word_count)

        # Extract metadata from PDF
        metadata: dict[str, Any] = {}
        if reader.metadata:
            if reader.metadata.title:
                title = reader.metadata.title
                metadata["author"] = reader.metadata.author or ""
            if reader.metadata.author:
                metadata["author"] = reader.metadata.author
            if reader.metadata.creation_date:
                metadata["date"] = str(reader.metadata.creation_date)

        content = SourceContent(
            title=title or path.stem,
            source_type="PDF",
            original_text=original_text,
            cleaned_text=cleaned_text,
            word_count=word_count,
            estimated_read_time=read_time,
            metadata=metadata,
        )

        _save_to_cache(content, content_hash)
        logger.info(f"Successfully ingested PDF: {filepath} ({word_count} words)")
        return content

    except Exception as e:
        logger.error(f"Failed to ingest PDF {filepath}: {e}")
        raise ValueError(f"Failed to parse PDF: {e}") from e


def ingest_url(url: str) -> SourceContent:
    """
    Ingest content from a web URL.

    Extracts main article content while ignoring navigation, ads, and sidebars.
    Handles common article sites with specialized extraction.

    Args:
        url: URL to fetch and extract content from

    Returns:
        SourceContent with extracted and cleaned text

    Raises:
        ValueError: If the URL is invalid or content cannot be fetched
    """
    # Validate URL
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid URL: {url}")

    logger.info(f"Ingesting URL: {url}")

    # Check cache first
    content_hash = _compute_hash(url)
    cached = _load_from_cache(content_hash)
    if cached:
        return cached

    try:
        # Fetch the page
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()

        html_content = response.text
        soup = BeautifulSoup(html_content, "html.parser")

        # Remove unwanted elements
        unwanted_selectors = [
            "nav",
            "header",
            "footer",
            "aside",
            ".sidebar",
            ".navigation",
            ".nav",
            ".menu",
            ".advertisement",
            ".ad",
            ".ads",
            ".social-share",
            ".share-buttons",
            ".comments",
            ".comment-section",
            ".related-posts",
            ".related-articles",
            ".newsletter",
            ".subscribe",
            ".popup",
            ".modal",
            ".cookie-notice",
            ".cookie-banner",
            "#cookie-consent",
            ".breadcrumb",
            ".breadcrumbs",
            "script",
            "style",
            "noscript",
            "iframe",
            "form",
            ".author-bio",
            ".tags",
            ".categories",
        ]

        for selector in unwanted_selectors:
            for element in soup.select(selector):
                element.decompose()

        # Extract title
        title = None
        # Try common title locations
        title_selectors = [
            "h1.entry-title",
            "h1.post-title",
            "h1.article-title",
            "h1.headline",
            "article h1",
            ".post h1",
            ".content h1",
            "h1",
        ]
        for selector in title_selectors:
            title_elem = soup.select_one(selector)
            if title_elem and title_elem.get_text(strip=True):
                title = title_elem.get_text(strip=True)
                break

        # Fallback to <title> tag
        if not title:
            title_tag = soup.find("title")
            if title_tag:
                title = title_tag.get_text(strip=True)
                # Clean up common title patterns
                title = re.sub(r"\s*[|\-]\s*[^|]+$", "", title)  # Remove site name

        # Extract main content
        content_selectors = [
            "article",
            "[role='main']",
            "main",
            ".post-content",
            ".entry-content",
            ".article-content",
            ".article-body",
            ".post-body",
            ".content",
            ".story-body",
            "#content",
            "#main-content",
        ]

        main_content = None
        for selector in content_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                break

        # Fallback to body if no main content found
        if not main_content:
            main_content = soup.body or soup

        # Extract text from paragraphs and headings
        text_elements = main_content.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li"])
        text_parts = []

        for elem in text_elements:
            text = elem.get_text(strip=True)
            if text and len(text) > 20:  # Filter out very short fragments
                # Add heading markers for structure
                if elem.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
                    text_parts.append(f"\n## {text}\n")
                else:
                    text_parts.append(text)

        original_text = "\n\n".join(text_parts)

        if not original_text.strip():
            # Fallback: get all text
            original_text = main_content.get_text(separator="\n", strip=True)

        cleaned_text = clean_text(original_text)
        word_count = _calculate_word_count(cleaned_text)
        read_time = _calculate_read_time(word_count)

        metadata: dict[str, Any] = {"url": url}

        # Try to extract author
        author_selectors = [
            ".author",
            ".byline",
            "[rel='author']",
            ".author-name",
            ".post-author",
        ]
        for selector in author_selectors:
            author_elem = soup.select_one(selector)
            if author_elem:
                author = author_elem.get_text(strip=True)
                if author and len(author) < 100:  # Sanity check
                    metadata["author"] = author
                    break

        # Try to extract date
        date_selectors = [
            "time[datetime]",
            ".date",
            ".published",
            ".post-date",
            ".entry-date",
        ]
        for selector in date_selectors:
            date_elem = soup.select_one(selector)
            if date_elem:
                date_str = date_elem.get("datetime") or date_elem.get_text(strip=True)
                if date_str:
                    metadata["date"] = str(date_str)
                    break

        content = SourceContent(
            title=title or parsed.netloc,
            source_type="URL",
            original_text=original_text,
            cleaned_text=cleaned_text,
            word_count=word_count,
            estimated_read_time=read_time,
            metadata=metadata,
        )

        _save_to_cache(content, content_hash)
        logger.info(f"Successfully ingested URL: {url} ({word_count} words)")
        return content

    except httpx.HTTPError as e:
        logger.error(f"HTTP error fetching {url}: {e}")
        raise ValueError(f"Failed to fetch URL: {e}") from e
    except Exception as e:
        logger.error(f"Failed to ingest URL {url}: {e}")
        raise ValueError(f"Failed to ingest URL: {e}") from e


def ingest_text(text: str, title: str = "Untitled") -> SourceContent:
    """
    Ingest plain text content.

    Args:
        text: Raw text content
        title: Optional title for the content

    Returns:
        SourceContent with cleaned text
    """
    if not text or not text.strip():
        raise ValueError("Text content cannot be empty")

    logger.info(f"Ingesting text: {title}")

    # Check cache
    content_hash = _compute_hash(text)
    cached = _load_from_cache(content_hash)
    if cached:
        # Update title if different
        if cached.title != title and title != "Untitled":
            cached.title = title
        return cached

    cleaned_text = clean_text(text)
    word_count = _calculate_word_count(cleaned_text)
    read_time = _calculate_read_time(word_count)

    content = SourceContent(
        title=title,
        source_type="Text",
        original_text=text,
        cleaned_text=cleaned_text,
        word_count=word_count,
        estimated_read_time=read_time,
        metadata={},
    )

    _save_to_cache(content, content_hash)
    logger.info(f"Successfully ingested text: {title} ({word_count} words)")
    return content


def ingest_docx(filepath: str) -> SourceContent:
    """
    Ingest content from a Word document (.docx).

    Extracts paragraphs and headings while preserving document structure.

    Args:
        filepath: Path to the .docx file

    Returns:
        SourceContent with extracted and cleaned text

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be parsed
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"DOCX file not found: {filepath}")

    if not path.suffix.lower() == ".docx":
        raise ValueError(f"File is not a DOCX: {filepath}")

    logger.info(f"Ingesting DOCX: {filepath}")

    try:
        doc = Document(filepath)
        text_parts = []
        title = None

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            # Check if paragraph is a heading
            if para.style and para.style.name and "Heading" in para.style.name:
                if not title and "Heading 1" in para.style.name:
                    title = text
                text_parts.append(f"\n## {text}\n")
            else:
                text_parts.append(text)

        original_text = "\n\n".join(text_parts)

        # Check cache
        content_hash = _compute_hash(original_text + filepath)
        cached = _load_from_cache(content_hash)
        if cached:
            return cached

        cleaned_text = clean_text(original_text)
        word_count = _calculate_word_count(cleaned_text)
        read_time = _calculate_read_time(word_count)

        # Extract metadata from document properties
        metadata: dict[str, Any] = {}
        core_props = doc.core_properties
        if core_props.author:
            metadata["author"] = core_props.author
        if core_props.created:
            metadata["date"] = str(core_props.created)

        content = SourceContent(
            title=title or path.stem,
            source_type="Word",
            original_text=original_text,
            cleaned_text=cleaned_text,
            word_count=word_count,
            estimated_read_time=read_time,
            metadata=metadata,
        )

        _save_to_cache(content, content_hash)
        logger.info(f"Successfully ingested DOCX: {filepath} ({word_count} words)")
        return content

    except Exception as e:
        logger.error(f"Failed to ingest DOCX {filepath}: {e}")
        raise ValueError(f"Failed to parse DOCX: {e}") from e


def ingest_markdown(filepath: str) -> SourceContent:
    """
    Ingest content from a Markdown file.

    Converts Markdown to plain text while preserving structure.

    Args:
        filepath: Path to the .md file

    Returns:
        SourceContent with extracted and cleaned text

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be parsed
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {filepath}")

    if path.suffix.lower() not in [".md", ".markdown"]:
        raise ValueError(f"File is not Markdown: {filepath}")

    logger.info(f"Ingesting Markdown: {filepath}")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            md_content = f.read()

        # Check cache
        content_hash = _compute_hash(md_content + filepath)
        cached = _load_from_cache(content_hash)
        if cached:
            return cached

        # Convert markdown to HTML, then extract text
        html_content = markdown.markdown(
            md_content,
            extensions=["extra", "smarty", "sane_lists"],
        )

        # Parse HTML to extract clean text
        soup = BeautifulSoup(html_content, "html.parser")

        # Extract title from first h1
        title = None
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)

        # Get text with some structure preserved
        text_parts = []
        for elem in soup.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li"]):
            text = elem.get_text(strip=True)
            if text:
                if elem.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
                    text_parts.append(f"\n## {text}\n")
                else:
                    text_parts.append(text)

        original_text = md_content
        extracted_text = "\n\n".join(text_parts) if text_parts else soup.get_text()

        cleaned_text = clean_text(extracted_text)
        word_count = _calculate_word_count(cleaned_text)
        read_time = _calculate_read_time(word_count)

        content = SourceContent(
            title=title or path.stem,
            source_type="Markdown",
            original_text=original_text,
            cleaned_text=cleaned_text,
            word_count=word_count,
            estimated_read_time=read_time,
            metadata={},
        )

        _save_to_cache(content, content_hash)
        logger.info(f"Successfully ingested Markdown: {filepath} ({word_count} words)")
        return content

    except Exception as e:
        logger.error(f"Failed to ingest Markdown {filepath}: {e}")
        raise ValueError(f"Failed to parse Markdown: {e}") from e


def auto_ingest(source: str) -> SourceContent:
    """
    Automatically detect source type and ingest content.

    Detection logic:
    1. If source starts with http:// or https://, treat as URL
    2. If source is a file path with recognized extension, use appropriate handler
    3. Otherwise, treat as raw text

    Args:
        source: URL, file path, or raw text

    Returns:
        SourceContent from the appropriate ingestion function

    Raises:
        ValueError: If the source cannot be ingested
    """
    logger.info(f"Auto-detecting source type for: {source[:100]}...")

    # Check if it's a URL
    if source.startswith(("http://", "https://")):
        logger.info("Detected source type: URL")
        return ingest_url(source)

    # Check if it's a file path
    path = Path(source)
    if path.exists() and path.is_file():
        extension = path.suffix.lower()

        if extension == ".pdf":
            logger.info("Detected source type: PDF")
            return ingest_pdf(source)
        elif extension == ".docx":
            logger.info("Detected source type: DOCX")
            return ingest_docx(source)
        elif extension in [".md", ".markdown"]:
            logger.info("Detected source type: Markdown")
            return ingest_markdown(source)
        elif extension == ".txt":
            logger.info("Detected source type: Text file")
            with open(source, "r", encoding="utf-8") as f:
                text = f.read()
            return ingest_text(text, title=path.stem)
        else:
            # Try to read as text file
            try:
                with open(source, "r", encoding="utf-8") as f:
                    text = f.read()
                logger.info(f"Detected source type: Text file (extension: {extension})")
                return ingest_text(text, title=path.stem)
            except UnicodeDecodeError:
                raise ValueError(f"Unsupported file type: {extension}")

    # Check if it looks like a file path but doesn't exist
    if "/" in source or "\\" in source or source.endswith((".pdf", ".docx", ".md", ".txt")):
        raise FileNotFoundError(f"File not found: {source}")

    # Treat as raw text
    logger.info("Detected source type: Raw text")
    return ingest_text(source)


def analyze_content(text: str, client: anthropic.Anthropic) -> dict[str, Any]:
    """
    Use Claude to analyze content and extract key information.

    Args:
        text: Text content to analyze
        client: Anthropic client instance

    Returns:
        Dictionary containing:
        - topics: List of key topics
        - content_type: Type of content (news, research, tutorial, opinion, etc.)
        - complexity_level: Estimated complexity (beginner, intermediate, advanced)
        - main_arguments: List of main arguments or points
        - summary: Brief summary of the content
    """
    logger.info("Analyzing content with Claude...")

    # Truncate if too long to avoid token limits
    max_chars = 50000
    truncated_text = text[:max_chars]
    if len(text) > max_chars:
        truncated_text += "\n\n[Content truncated for analysis...]"

    prompt = f"""Analyze the following content and provide a structured analysis.

Content:
{truncated_text}

Provide your analysis in the following JSON format:
{{
    "topics": ["topic1", "topic2", "topic3"],
    "content_type": "one of: news, research, tutorial, opinion, review, story, interview, documentation, other",
    "complexity_level": "one of: beginner, intermediate, advanced",
    "main_arguments": ["argument1", "argument2"],
    "summary": "A brief 2-3 sentence summary of the content"
}}

Only respond with valid JSON, no additional text."""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        # Extract text from response
        response_text = response.content[0].text

        # Parse JSON response
        # Try to extract JSON from the response
        json_match = re.search(r"\{[\s\S]*\}", response_text)
        if json_match:
            result = json.loads(json_match.group())
        else:
            result = json.loads(response_text)

        logger.info(f"Content analysis complete. Type: {result.get('content_type')}")
        return result

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Claude's response as JSON: {e}")
        return {
            "topics": [],
            "content_type": "unknown",
            "complexity_level": "intermediate",
            "main_arguments": [],
            "summary": "Analysis failed - could not parse response",
            "error": str(e),
        }
    except anthropic.APIError as e:
        logger.error(f"Anthropic API error during analysis: {e}")
        return {
            "topics": [],
            "content_type": "unknown",
            "complexity_level": "intermediate",
            "main_arguments": [],
            "summary": "Analysis failed - API error",
            "error": str(e),
        }


def ingest_folder(
    path: str,
    extensions: Optional[list[str]] = None,
    recursive: bool = True,
) -> list[SourceContent]:
    """
    Ingest all supported files from a folder.

    Args:
        path: Path to the folder
        extensions: Optional list of extensions to filter (e.g., ['.pdf', '.docx'])
                   If None, processes all supported file types
        recursive: Whether to search subdirectories

    Returns:
        List of SourceContent objects for successfully ingested files
    """
    folder_path = Path(path)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {path}")
    if not folder_path.is_dir():
        raise ValueError(f"Path is not a directory: {path}")

    # Default supported extensions
    supported_extensions = extensions or [".pdf", ".docx", ".md", ".markdown", ".txt"]

    logger.info(f"Ingesting folder: {path} (recursive={recursive})")

    results: list[SourceContent] = []
    errors: list[tuple[str, str]] = []

    # Collect files
    if recursive:
        files = list(folder_path.rglob("*"))
    else:
        files = list(folder_path.glob("*"))

    # Filter and process files
    for file_path in files:
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        try:
            content = auto_ingest(str(file_path))
            results.append(content)
        except Exception as e:
            errors.append((str(file_path), str(e)))
            logger.warning(f"Failed to ingest {file_path}: {e}")

    logger.info(
        f"Folder ingestion complete: {len(results)} successful, {len(errors)} failed"
    )

    if errors:
        for file_path, error in errors:
            logger.warning(f"  - {file_path}: {error}")

    return results


def ingest_urls(urls: list[str], max_concurrent: int = 5) -> list[SourceContent]:
    """
    Ingest content from multiple URLs.

    Args:
        urls: List of URLs to ingest
        max_concurrent: Maximum number of concurrent requests (not currently used,
                       but reserved for future async implementation)

    Returns:
        List of SourceContent objects for successfully ingested URLs
    """
    logger.info(f"Ingesting {len(urls)} URLs...")

    results: list[SourceContent] = []
    errors: list[tuple[str, str]] = []

    for url in urls:
        try:
            content = ingest_url(url)
            results.append(content)
        except Exception as e:
            errors.append((url, str(e)))
            logger.warning(f"Failed to ingest URL {url}: {e}")

    logger.info(
        f"URL ingestion complete: {len(results)} successful, {len(errors)} failed"
    )

    if errors:
        for url, error in errors:
            logger.warning(f"  - {url}: {error}")

    return results


def clear_cache() -> int:
    """
    Clear all cached content.

    Returns:
        Number of cache files deleted
    """
    count = 0
    for cache_file in CACHE_DIR.glob("*.json"):
        try:
            cache_file.unlink()
            count += 1
        except OSError as e:
            logger.warning(f"Failed to delete cache file {cache_file}: {e}")

    logger.info(f"Cleared {count} cache files")
    return count


def get_cache_stats() -> dict[str, Any]:
    """
    Get statistics about the cache.

    Returns:
        Dictionary with cache statistics
    """
    cache_files = list(CACHE_DIR.glob("*.json"))
    total_size = sum(f.stat().st_size for f in cache_files)

    return {
        "cache_dir": str(CACHE_DIR),
        "num_entries": len(cache_files),
        "total_size_bytes": total_size,
        "total_size_mb": round(total_size / (1024 * 1024), 2),
    }
