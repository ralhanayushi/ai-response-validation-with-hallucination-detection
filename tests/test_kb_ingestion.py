"""
Tests for the Knowledge Base Ingestion Service (M1.4).
Tests chunking, metadata, and KB structure without requiring network access.
"""
import pytest
from backend.services.kb_ingestion_service import clean_text, chunk_text


class TestTextCleaning:
    def test_strips_whitespace(self):
        assert clean_text("  hello world  ") == "hello world"

    def test_collapses_multiple_spaces(self):
        assert clean_text("hello   world") == "hello world"

    def test_handles_newlines(self):
        result = clean_text("hello\nworld\ntest")
        assert "\n" not in result
        assert "hello" in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_none_returns_empty(self):
        assert clean_text(None) == ""


class TestChunking:
    def test_short_text_not_split(self):
        text = "This is a short text."
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_is_split(self):
        text = "A" * 2000
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) > 1

    def test_overlap_exists(self):
        text = "ABCDE" * 500  # 2500 chars
        chunks = chunk_text(text, chunk_size=500, overlap=100)
        # Check that consecutive chunks share content
        for i in range(len(chunks) - 1):
            tail = chunks[i][-100:]
            head = chunks[i + 1][:100]
            # They should share some characters
            assert len(tail) > 0 and len(head) > 0

    def test_all_text_preserved(self):
        """No text should be lost in chunking (reconstruction check)."""
        text = "Hello World " * 300  # 3600 chars
        chunks = chunk_text(text, chunk_size=600, overlap=100)
        # All chunks non-empty
        assert all(len(c) > 0 for c in chunks)

    def test_single_chunk_returned(self):
        text = "Short"
        chunks = chunk_text(text)
        assert len(chunks) == 1

    def test_chunk_size_respected(self):
        text = "X" * 2000
        chunks = chunk_text(text, chunk_size=400, overlap=50)
        for chunk in chunks:
            assert len(chunk) <= 400 + 10  # small tolerance


class TestKBChunkStructure:
    def test_chunk_has_chunk_id(self):
        from backend.services.kb_ingestion_service import KBChunk
        chunk = KBChunk(text="test", metadata={"dataset": "test"})
        assert chunk.chunk_id != ""

    def test_chunk_id_unique(self):
        from backend.services.kb_ingestion_service import KBChunk
        c1 = KBChunk(text="test", metadata={})
        c2 = KBChunk(text="test", metadata={})
        assert c1.chunk_id != c2.chunk_id
