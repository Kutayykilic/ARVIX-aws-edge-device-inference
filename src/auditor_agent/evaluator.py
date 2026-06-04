"""RAGAS evaluation for RAG quality assessment."""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def evaluate_response(
    question: str,
    answer: str,
    contexts: list[str],
) -> dict:
    """Run RAGAS evaluation metrics on a RAG response.

    Returns dict with faithfulness, answer_relevancy, and context_relevancy scores.
    Falls back to heuristic scoring if RAGAS is not available.
    """
    try:
        from ragas.metrics import faithfulness, answer_relevancy
        from ragas import evaluate
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        })

        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
        )

        scores = {
            "faithfulness": float(result["faithfulness"]),
            "answer_relevancy": float(result["answer_relevancy"]),
            "method": "ragas",
        }
        logger.info(f"RAGAS scores: {scores}")
        return scores

    except Exception as e:
        logger.warning(f"RAGAS evaluation failed, using heuristic: {e}")
        return _heuristic_evaluation(question, answer, contexts)


def _heuristic_evaluation(
    question: str,
    answer: str,
    contexts: list[str],
) -> dict:
    """Simple heuristic evaluation when RAGAS is not available."""
    # Faithfulness: what fraction of answer sentences appear grounded in context
    combined_context = " ".join(contexts).lower()
    answer_words = set(answer.lower().split())
    context_words = set(combined_context.split())

    if not answer_words:
        return {"faithfulness": 0.0, "answer_relevancy": 0.0, "method": "heuristic"}

    overlap = len(answer_words & context_words) / len(answer_words)
    faithfulness_score = min(overlap * 1.5, 1.0)

    # Answer relevancy: keyword overlap between question and answer
    question_words = set(question.lower().split()) - {"what", "how", "is", "the", "a", "an", "of", "in", "for", "to"}
    if question_words:
        relevancy = len(question_words & answer_words) / len(question_words)
    else:
        relevancy = 0.5

    scores = {
        "faithfulness": round(faithfulness_score, 3),
        "answer_relevancy": round(min(relevancy * 1.5, 1.0), 3),
        "method": "heuristic",
    }
    logger.info(f"Heuristic scores: {scores}")
    return scores
