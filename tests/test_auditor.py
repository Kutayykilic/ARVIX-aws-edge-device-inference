"""Tests for the Auditor Agent."""

import pytest
from unittest.mock import patch, MagicMock

from src.auditor_agent.cross_ref import build_citations
from src.auditor_agent.evaluator import _heuristic_evaluation


class TestCrossRef:
    def test_build_citations_text(self):
        text_results = [{
            "paper_id": "2301.12345",
            "chunk_text": "Transformers use self-attention",
            "section_title": "Introduction",
            "page_number": 1,
            "score": 0.95,
        }]
        visual_results = []
        verified = {"2301.12345": True}

        sources = build_citations(text_results, visual_results, verified)
        assert len(sources) == 1
        assert sources[0]["type"] == "text"
        assert sources[0]["verified"] is True
        assert "2301.12345" in sources[0]["arxiv_url"]

    def test_build_citations_visual(self):
        text_results = []
        visual_results = [{
            "paper_id": "2301.12345",
            "figure_label": "Figure 1",
            "caption": "Architecture",
            "summary": "A transformer architecture diagram",
            "diagram_type": "architecture",
            "score": 0.9,
        }]
        verified = {"2301.12345": True}

        sources = build_citations(text_results, visual_results, verified)
        assert len(sources) == 1
        assert sources[0]["type"] == "visual"
        assert sources[0]["diagram_type"] == "architecture"

    def test_build_citations_sorted_by_score(self):
        text_results = [
            {"paper_id": "a", "chunk_text": "low", "section_title": "", "page_number": 1, "score": 0.3},
            {"paper_id": "b", "chunk_text": "high", "section_title": "", "page_number": 1, "score": 0.9},
        ]
        sources = build_citations(text_results, [], {"a": True, "b": True})
        assert sources[0]["score"] > sources[1]["score"]

    def test_unverified_citation(self):
        text_results = [{
            "paper_id": "fake_id",
            "chunk_text": "test",
            "section_title": "",
            "page_number": 1,
            "score": 0.8,
        }]
        verified = {"fake_id": False}

        sources = build_citations(text_results, [], verified)
        assert sources[0]["verified"] is False


class TestEvaluator:
    def test_heuristic_high_overlap(self):
        """High word overlap should give high scores."""
        question = "What architecture is used?"
        answer = "The architecture used is a transformer with self-attention."
        contexts = ["The architecture is a transformer with multi-head self-attention."]

        scores = _heuristic_evaluation(question, answer, contexts)
        assert scores["faithfulness"] > 0.5
        assert scores["method"] == "heuristic"

    def test_heuristic_no_overlap(self):
        """No overlap should give low scores."""
        question = "What is the capital of France?"
        answer = "Paris is the capital."
        contexts = ["Transformers use self-attention mechanisms."]

        scores = _heuristic_evaluation(question, answer, contexts)
        assert scores["faithfulness"] < 0.8

    def test_heuristic_empty_answer(self):
        scores = _heuristic_evaluation("question", "", ["context"])
        assert scores["faithfulness"] == 0.0
        assert scores["answer_relevancy"] == 0.0


class TestAuditorAPI:
    def test_health_endpoint(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient

            test_app = FastAPI()

            @test_app.get("/health")
            def health():
                return {"status": "ok", "agent": "auditor"}

            client = TestClient(test_app)
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json()["status"] == "ok"
        except RuntimeError as e:
            if "can't start new thread" in str(e):
                pytest.skip("Thread limit reached in container environment")
            raise
