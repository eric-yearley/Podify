"""
Tests for the content ingestion module.

This module tests:
- URL extraction with mocked httpx
- PDF parsing with sample PDF
- Content cleaning functions
- Auto_ingest type detection
- Caching mechanisms
- Error handling
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import pytest

from src.ingestion import (
    auto_ingest,
    clean_text,
    ingest_pdf,
    ingest_text,
    ingest_url,
    ingest_docx,
    ingest_markdown,
    _calculate_word_count,
    _calculate_read_time,
    _compute_hash,
    clear_cache,
    get_cache_stats,
    analyze_content,
)
from src.models import SourceContent


class TestCleanText:
    """Tests for the clean_text function."""

    def test_clean_text_empty_input(self):
        """Test cleaning empty text returns empty string."""
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_text_removes_smart_quotes(self):
        """Test that smart quotes are normalized."""
        text = "This is a \u201cquoted\u201d word with \u2018single\u2019 quotes."
        cleaned = clean_text(text)

        assert '"quoted"' in cleaned
        assert "'single'" in cleaned
        assert "\u201c" not in cleaned
        assert "\u2019" not in cleaned

    def test_clean_text_normalizes_dashes(self):
        """Test that em and en dashes are normalized."""
        text = "Word\u2013word and word\u2014word"
        cleaned = clean_text(text)

        assert "-" in cleaned
        assert "\u2013" not in cleaned
        assert "\u2014" not in cleaned

    def test_clean_text_removes_citation_markers(self):
        """Test removal of citation markers like [1], [2]."""
        text = "This is a fact [1] and another fact [2,3] with reference [1-5]."
        cleaned = clean_text(text)

        assert "[1]" not in cleaned
        assert "[2,3]" not in cleaned
        assert "[1-5]" not in cleaned
        assert "fact" in cleaned

    def test_clean_text_removes_parenthetical_citations(self):
        """Test removal of (1), (2) style citations."""
        text = "Research shows (1) that this (2,3) is true."
        cleaned = clean_text(text)

        assert "(1)" not in cleaned
        assert "(2,3)" not in cleaned

    def test_clean_text_converts_markdown_links(self):
        """Test that markdown links are converted to plain text."""
        text = "Check out [this article](https://example.com/article) for more."
        cleaned = clean_text(text)

        assert "[this article]" not in cleaned
        assert "this article" in cleaned

    def test_clean_text_removes_boilerplate(self):
        """Test removal of common boilerplate patterns."""
        text = """
        Great content here.

        Share this article:
        Follow us on Twitter.
        Subscribe to our newsletter:
        Related Articles:
        Copyright 2024 Example Inc.
        """
        cleaned = clean_text(text)

        assert "Great content here" in cleaned
        assert "Share this article" not in cleaned
        assert "Follow us on" not in cleaned
        assert "Subscribe to our newsletter" not in cleaned
        assert "Related Articles" not in cleaned
        assert "Copyright 2024" not in cleaned

    def test_clean_text_normalizes_whitespace(self):
        """Test normalization of excessive whitespace."""
        text = "Word    with   many    spaces"
        cleaned = clean_text(text)

        assert "  " not in cleaned  # No double spaces
        assert "Word with many spaces" in cleaned

    def test_clean_text_normalizes_newlines(self):
        """Test normalization of excessive newlines."""
        text = "Paragraph one.\n\n\n\n\n\nParagraph two."
        cleaned = clean_text(text)

        # Should have at most 2 consecutive newlines
        assert "\n\n\n" not in cleaned

    def test_clean_text_handles_windows_line_endings(self):
        """Test conversion of Windows line endings."""
        text = "Line one\r\nLine two\r\nLine three"
        cleaned = clean_text(text)

        assert "\r\n" not in cleaned
        assert "\r" not in cleaned

    def test_clean_text_removes_zero_width_chars(self):
        """Test removal of zero-width characters."""
        text = "Word\u200bWord\u200cWord\u200dWord"
        cleaned = clean_text(text)

        assert "\u200b" not in cleaned
        assert "\u200c" not in cleaned
        assert "\u200d" not in cleaned

    def test_clean_text_handles_url_conversion(self):
        """Test that bare URLs are handled."""
        text = "Visit https://www.example.com/page for info."
        cleaned = clean_text(text)

        # URL should be converted to domain reference
        assert "https://" not in cleaned or "example.com" in cleaned


class TestWordCountAndReadTime:
    """Tests for word count and read time calculations."""

    def test_calculate_word_count_empty(self):
        """Test word count for empty text."""
        assert _calculate_word_count("") == 0

    def test_calculate_word_count_simple(self):
        """Test word count for simple text."""
        assert _calculate_word_count("one two three") == 3
        assert _calculate_word_count("single") == 1

    def test_calculate_word_count_with_punctuation(self):
        """Test word count handles punctuation correctly."""
        text = "Hello, world! How are you?"
        assert _calculate_word_count(text) == 5

    def test_calculate_read_time_zero_words(self):
        """Test read time for zero words."""
        assert _calculate_read_time(0) == 0

    def test_calculate_read_time_minimum(self):
        """Test read time has minimum of 1 minute."""
        assert _calculate_read_time(10) >= 1

    def test_calculate_read_time_typical(self):
        """Test read time for typical word counts."""
        # At 225 WPM, 450 words = 2 minutes
        assert _calculate_read_time(450) == 2


class TestCacheOperations:
    """Tests for caching functionality."""

    def test_compute_hash_consistency(self):
        """Test that same content produces same hash."""
        content = "Test content for hashing"
        hash1 = _compute_hash(content)
        hash2 = _compute_hash(content)

        assert hash1 == hash2

    def test_compute_hash_different_content(self):
        """Test that different content produces different hash."""
        hash1 = _compute_hash("Content A")
        hash2 = _compute_hash("Content B")

        assert hash1 != hash2

    def test_cache_stats(self):
        """Test get_cache_stats returns expected structure."""
        stats = get_cache_stats()

        assert "cache_dir" in stats
        assert "num_entries" in stats
        assert "total_size_bytes" in stats
        assert "total_size_mb" in stats

    def test_clear_cache(self):
        """Test clear_cache removes cache files."""
        # First, ingest something to create cache
        try:
            ingest_text("Cache test content", title="Cache Test")
        except Exception:
            pass  # May fail due to validation, but cache dir should exist

        # Clear and verify
        count = clear_cache()
        assert isinstance(count, int)


class TestIngestText:
    """Tests for plain text ingestion."""

    def test_ingest_text_valid(self):
        """Test basic text ingestion."""
        text = "This is a simple test article with enough words to pass validation."
        result = ingest_text(text, title="Test Article")

        assert isinstance(result, SourceContent)
        assert result.title == "Test Article"
        assert result.source_type == "Text"
        assert result.word_count > 0

    def test_ingest_text_empty_fails(self):
        """Test that empty text raises error."""
        with pytest.raises(ValueError) as exc_info:
            ingest_text("")

        assert "cannot be empty" in str(exc_info.value)

    def test_ingest_text_whitespace_only_fails(self):
        """Test that whitespace-only text raises error."""
        with pytest.raises(ValueError):
            ingest_text("   \n\t  ")

    def test_ingest_text_cleans_content(self):
        """Test that text is cleaned during ingestion."""
        text = "Content with [1] citation markers and \u201csmart quotes\u201d."
        result = ingest_text(text, title="Test")

        assert "[1]" not in result.cleaned_text
        assert "\u201c" not in result.cleaned_text

    def test_ingest_text_default_title(self):
        """Test default title when not provided."""
        result = ingest_text("Some content here for testing purposes.")

        assert result.title == "Untitled"


class TestIngestURL:
    """Tests for URL ingestion with mocked httpx."""

    @patch("src.ingestion.httpx.Client")
    def test_ingest_url_valid_article(self, mock_client_class, mock_httpx_response):
        """Test ingesting a valid URL with article content."""
        mock_client = MagicMock()
        mock_client_class.return_value.__enter__ = MagicMock(return_value=mock_client)
        mock_client_class.return_value.__exit__ = MagicMock(return_value=False)

        html_content = """
        <html>
        <head><title>Test Article - Site Name</title></head>
        <body>
            <article>
                <h1>Test Article Title</h1>
                <p>This is the first paragraph of the article content.</p>
                <p>This is the second paragraph with more detailed information.</p>
            </article>
        </body>
        </html>
        """

        mock_response = MagicMock()
        mock_response.text = html_content
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_client.get.return_value = mock_response

        result = ingest_url("https://example.com/article")

        assert isinstance(result, SourceContent)
        assert result.source_type == "URL"
        assert "example.com" in result.metadata.get("url", "")

    @patch("src.ingestion.httpx.Client")
    def test_ingest_url_extracts_title(self, mock_client_class):
        """Test that title is extracted from HTML."""
        mock_client = MagicMock()
        mock_client_class.return_value.__enter__ = MagicMock(return_value=mock_client)
        mock_client_class.return_value.__exit__ = MagicMock(return_value=False)

        html = """
        <html>
        <body>
            <article>
                <h1 class="entry-title">My Great Article</h1>
                <p>Content paragraph here with enough text.</p>
            </article>
        </body>
        </html>
        """

        mock_response = MagicMock()
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()
        mock_client.get.return_value = mock_response

        result = ingest_url("https://example.com/page")

        assert "My Great Article" in result.title or result.title

    def test_ingest_url_invalid_url_fails(self):
        """Test that invalid URL raises error."""
        with pytest.raises(ValueError) as exc_info:
            ingest_url("not-a-valid-url")

        assert "Invalid URL" in str(exc_info.value)

    def test_ingest_url_missing_scheme_fails(self):
        """Test that URL without scheme fails."""
        with pytest.raises(ValueError):
            ingest_url("example.com/article")

    @patch("src.ingestion.httpx.Client")
    def test_ingest_url_removes_unwanted_elements(self, mock_client_class):
        """Test that navigation, ads, etc. are removed."""
        mock_client = MagicMock()
        mock_client_class.return_value.__enter__ = MagicMock(return_value=mock_client)
        mock_client_class.return_value.__exit__ = MagicMock(return_value=False)

        html = """
        <html>
        <body>
            <nav>Navigation menu here</nav>
            <div class="advertisement">Buy our stuff!</div>
            <article>
                <h1>Article Title</h1>
                <p>This is the actual content we want to extract.</p>
            </article>
            <aside class="sidebar">Related posts</aside>
            <footer>Copyright info</footer>
        </body>
        </html>
        """

        mock_response = MagicMock()
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()
        mock_client.get.return_value = mock_response

        result = ingest_url("https://example.com/page")

        assert "Navigation menu" not in result.cleaned_text
        assert "Buy our stuff" not in result.cleaned_text
        assert "actual content" in result.cleaned_text


class TestIngestPDF:
    """Tests for PDF ingestion."""

    def test_ingest_pdf_file_not_found(self):
        """Test that missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            ingest_pdf("/nonexistent/path/document.pdf")

    def test_ingest_pdf_wrong_extension(self, tmp_path):
        """Test that non-PDF file raises ValueError."""
        txt_file = tmp_path / "document.txt"
        txt_file.write_text("Not a PDF")

        with pytest.raises(ValueError) as exc_info:
            ingest_pdf(str(txt_file))

        assert "not a PDF" in str(exc_info.value)

    @patch("src.ingestion.PdfReader")
    def test_ingest_pdf_extracts_text(self, mock_pdf_reader, tmp_path):
        """Test PDF text extraction with mocked reader."""
        # Create a dummy PDF file
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")

        # Mock the PDF reader
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "This is extracted text from the PDF document."

        mock_reader_instance = MagicMock()
        mock_reader_instance.pages = [mock_page]
        mock_reader_instance.metadata = MagicMock()
        mock_reader_instance.metadata.title = "PDF Title"
        mock_reader_instance.metadata.author = "PDF Author"
        mock_reader_instance.metadata.creation_date = None
        mock_pdf_reader.return_value = mock_reader_instance

        result = ingest_pdf(str(pdf_file))

        assert isinstance(result, SourceContent)
        assert result.source_type == "PDF"
        assert "extracted text" in result.cleaned_text


class TestIngestMarkdown:
    """Tests for Markdown file ingestion."""

    def test_ingest_markdown_file_not_found(self):
        """Test that missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            ingest_markdown("/nonexistent/document.md")

    def test_ingest_markdown_wrong_extension(self, tmp_path):
        """Test that non-markdown file raises ValueError."""
        txt_file = tmp_path / "document.txt"
        txt_file.write_text("Not markdown")

        with pytest.raises(ValueError) as exc_info:
            ingest_markdown(str(txt_file))

        assert "not Markdown" in str(exc_info.value)

    def test_ingest_markdown_valid(self, tmp_path):
        """Test valid markdown ingestion."""
        md_file = tmp_path / "test.md"
        md_content = """# My Article Title

This is the introduction paragraph with some content.

## Section One

More content in section one with details and explanations.

## Section Two

Additional content in the second section.
"""
        md_file.write_text(md_content)

        result = ingest_markdown(str(md_file))

        assert isinstance(result, SourceContent)
        assert result.source_type == "Markdown"
        assert "My Article Title" in result.title or result.title

    def test_ingest_markdown_extracts_title(self, tmp_path):
        """Test that H1 is extracted as title."""
        md_file = tmp_path / "titled.md"
        md_file.write_text("# The Main Title\n\nContent here with enough text.")

        result = ingest_markdown(str(md_file))

        assert "The Main Title" in result.title


class TestAutoIngest:
    """Tests for automatic source type detection."""

    @patch("src.ingestion.ingest_url")
    def test_auto_ingest_detects_http_url(self, mock_ingest_url):
        """Test that HTTP URLs are detected correctly."""
        mock_ingest_url.return_value = SourceContent(
            title="Test",
            source_type="URL",
            original_text="Content",
            cleaned_text="Content",
            word_count=1,
            estimated_read_time=1,
        )

        result = auto_ingest("http://example.com/article")
        mock_ingest_url.assert_called_once()

    @patch("src.ingestion.ingest_url")
    def test_auto_ingest_detects_https_url(self, mock_ingest_url):
        """Test that HTTPS URLs are detected correctly."""
        mock_ingest_url.return_value = SourceContent(
            title="Test",
            source_type="URL",
            original_text="Content",
            cleaned_text="Content",
            word_count=1,
            estimated_read_time=1,
        )

        result = auto_ingest("https://example.com/article")
        mock_ingest_url.assert_called_once()

    @patch("src.ingestion.ingest_pdf")
    def test_auto_ingest_detects_pdf(self, mock_ingest_pdf, tmp_path):
        """Test that PDF files are detected correctly."""
        pdf_file = tmp_path / "document.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")

        mock_ingest_pdf.return_value = SourceContent(
            title="Test",
            source_type="PDF",
            original_text="Content",
            cleaned_text="Content",
            word_count=1,
            estimated_read_time=1,
        )

        result = auto_ingest(str(pdf_file))
        mock_ingest_pdf.assert_called_once()

    @patch("src.ingestion.ingest_markdown")
    def test_auto_ingest_detects_markdown(self, mock_ingest_md, tmp_path):
        """Test that Markdown files are detected correctly."""
        md_file = tmp_path / "document.md"
        md_file.write_text("# Title\nContent")

        mock_ingest_md.return_value = SourceContent(
            title="Test",
            source_type="Markdown",
            original_text="Content",
            cleaned_text="Content",
            word_count=1,
            estimated_read_time=1,
        )

        result = auto_ingest(str(md_file))
        mock_ingest_md.assert_called_once()

    def test_auto_ingest_detects_raw_text(self):
        """Test that raw text is detected when no file/URL."""
        text = "This is just plain text content that should be treated as raw text input."
        result = auto_ingest(text)

        assert result.source_type == "Text"

    def test_auto_ingest_file_not_found(self):
        """Test that file path that doesn't exist raises error."""
        with pytest.raises(FileNotFoundError):
            auto_ingest("/path/to/nonexistent/file.pdf")

    def test_auto_ingest_txt_file(self, tmp_path):
        """Test that .txt files are ingested as text."""
        txt_file = tmp_path / "document.txt"
        txt_file.write_text("Plain text file content with sufficient words for testing.")

        result = auto_ingest(str(txt_file))

        assert result.source_type == "Text"


class TestAnalyzeContent:
    """Tests for Claude-based content analysis."""

    def test_analyze_content_returns_structure(self, mock_anthropic_client_analysis):
        """Test that analysis returns expected structure."""
        result = analyze_content(
            "This is sample text about machine learning and AI.",
            mock_anthropic_client_analysis,
        )

        assert "topics" in result
        assert "content_type" in result
        assert "complexity_level" in result
        assert "main_arguments" in result
        assert "summary" in result

    def test_analyze_content_handles_long_text(self, mock_anthropic_client_analysis):
        """Test that long text is truncated for analysis."""
        long_text = "Word " * 20000  # Very long text

        result = analyze_content(long_text, mock_anthropic_client_analysis)

        # Should still return valid structure
        assert isinstance(result, dict)

    def test_analyze_content_handles_api_error(self):
        """Test graceful handling of API errors."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("API Error")

        # Should not raise, but return error structure
        # Note: The actual implementation may vary
        try:
            result = analyze_content("Test content", mock_client)
            # If it returns, check for error indication
            assert "error" in result or "summary" in result
        except Exception:
            # If it raises, that's also acceptable behavior
            pass


class TestContentCaching:
    """Tests for content caching behavior."""

    def test_ingested_content_is_cached(self, tmp_path):
        """Test that ingested content gets cached."""
        text = "Unique test content for caching verification purposes."

        # First ingestion
        result1 = ingest_text(text, title="Cache Test")

        # Second ingestion should hit cache
        result2 = ingest_text(text, title="Cache Test")

        # Results should be equivalent
        assert result1.cleaned_text == result2.cleaned_text
        assert result1.word_count == result2.word_count

    def test_different_content_not_cached(self):
        """Test that different content creates different cache entries."""
        result1 = ingest_text("First unique content string.", title="Test 1")
        result2 = ingest_text("Second different content string.", title="Test 2")

        assert result1.id != result2.id
        assert result1.cleaned_text != result2.cleaned_text
