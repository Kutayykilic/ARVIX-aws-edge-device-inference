"""Tests for the Fetcher Agent."""

import pytest
from unittest.mock import patch, MagicMock

from src.common.schemas import RawPaperMessage


SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2301.12345v1</id>
    <title>Test Paper Title</title>
    <summary>This is a test abstract about neural networks.</summary>
    <published>2023-01-15T00:00:00Z</published>
    <author><name>Test Author</name></author>
    <arxiv:primary_category term="cs.CV"/>
    <category term="cs.CV"/>
    <category term="cs.AI"/>
    <link title="pdf" href="https://arxiv.org/pdf/2301.12345v1.pdf" rel="related"/>
  </entry>
</feed>"""


class TestArxivClient:
    def test_parse_paper_id(self):
        from src.fetcher_agent.arxiv_client import _extract_paper_id
        assert _extract_paper_id("http://arxiv.org/abs/2301.12345v1") == "2301.12345"
        assert _extract_paper_id("http://arxiv.org/abs/2301.12345") == "2301.12345"

    @patch("src.fetcher_agent.arxiv_client.urllib.request.urlopen")
    def test_fetch_papers(self, mock_urlopen):
        mock_response = MagicMock()
        mock_response.read.return_value = SAMPLE_ARXIV_XML.encode("utf-8")
        mock_response.__enter__ = lambda s: mock_response
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        from src.fetcher_agent.arxiv_client import fetch_papers
        from src.common.config import ArxivSettings
        settings = ArxivSettings(categories=["cs.CV"], max_results=5)

        papers = fetch_papers(settings)

        assert len(papers) == 1
        paper = papers[0]
        assert paper.paper_id == "2301.12345"
        assert paper.title == "Test Paper Title"
        assert "Test Author" in paper.authors
        assert "cs.CV" in paper.categories
        assert paper.pdf_url == "https://arxiv.org/pdf/2301.12345v1.pdf"
        assert paper.trace_id  # should be auto-generated


class TestRawPaperSchema:
    def test_create_message(self, sample_paper_data):
        msg = RawPaperMessage(**sample_paper_data)
        assert msg.paper_id == "2301.12345"
        assert len(msg.authors) == 2
        assert msg.trace_id == "test-trace-001"

    def test_auto_trace_id(self):
        msg = RawPaperMessage(
            paper_id="test",
            title="Test",
            authors=["A"],
            abstract="Test",
            categories=["cs.CV"],
            published_date="2023-01-01",
            pdf_url="https://arxiv.org/pdf/test.pdf",
        )
        assert msg.trace_id  # auto-generated UUID
        assert msg.fetched_at  # auto-generated timestamp

    def test_serialization(self, sample_paper_data):
        msg = RawPaperMessage(**sample_paper_data)
        data = msg.model_dump()
        assert isinstance(data, dict)
        assert data["paper_id"] == "2301.12345"
        # Should round-trip
        msg2 = RawPaperMessage(**data)
        assert msg2.paper_id == msg.paper_id
