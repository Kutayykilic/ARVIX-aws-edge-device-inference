"""Auditor Agent: FastAPI query endpoint with retrieval, citation, and evaluation."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.common.config import get_settings
from src.common.logging_setup import setup_logging
from src.common.schemas import QueryRequest, QueryResponse
from src.auditor_agent.retriever import retrieve
from src.auditor_agent.cross_ref import verify_arxiv_ids, build_citations
from src.auditor_agent.evaluator import evaluate_response

logger = setup_logging("auditor")

app = FastAPI(
    title="arXiv RAG Auditor",
    description="Query arXiv papers with diagram-aware retrieval and citation verification",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


app.mount("/images", StaticFiles(directory="output/images"), name="images")


@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "agent": "auditor"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Query the RAG system.

    1. Retrieve relevant text chunks and diagram summaries from Milvus
    2. Verify arXiv citations
    3. Build answer from retrieved context
    4. Run RAGAS evaluation
    5. Return answer with sources and quality scores
    """
    logger.info(f"Query received: {request.question[:100]}")

    # Step 1: Retrieve
    results = retrieve(request.question, top_k=request.top_k)
    logger.info(
        f"Step 1/4: Retrieved {len(results['text_results'])} text chunks, "
        f"{len(results['visual_results'])} visual summaries"
    )

    # Step 2: Verify citations
    verified_ids = verify_arxiv_ids(results["all_paper_ids"])
    logger.info(f"Step 2/4: Verified {sum(verified_ids.values())} arXiv IDs")

    # Step 3: Build answer and sources
    sources = build_citations(
        results["text_results"],
        results["visual_results"],
        verified_ids,
    )

    # Build a synthesized answer from the top results
    answer_parts = []
    for source in sources[:5]:
        if source["type"] == "text":
            answer_parts.append(
                f"From paper {source['paper_id']} "
                f"({source['section']}): {source['content']}"
            )
        else:
            answer_parts.append(
                f"From {source['figure_label']} in paper {source['paper_id']} "
                f"({source['diagram_type']}): {source['content']}"
            )

    answer = "\n\n".join(answer_parts) if answer_parts else "No relevant results found."
    logger.info(f"Step 3/4: Built answer from {len(answer_parts)} sources")

    # Step 4: Evaluate
    contexts = [s["content"] for s in sources]
    evaluation = evaluate_response(request.question, answer, contexts)
    logger.info(f"Step 4/4: Evaluation complete")

    # Generate warnings
    warnings = []
    if evaluation.get("faithfulness", 1.0) < 0.5:
        warnings.append(
            "LOW CONFIDENCE: Faithfulness score is below threshold. "
            "Answer may not be well-grounded in the retrieved sources."
        )
    if evaluation.get("answer_relevancy", 1.0) < 0.5:
        warnings.append(
            "LOW RELEVANCE: Answer may not directly address the question. "
            "Consider rephrasing your query."
        )

    unverified = [s["paper_id"] for s in sources if not s.get("verified")]
    if unverified:
        warnings.append(
            f"UNVERIFIED CITATIONS: Could not verify arXiv IDs: {unverified}"
        )

    response = QueryResponse(
        answer=answer,
        sources=sources,
        evaluation=evaluation,
        warnings=warnings,
    )

    logger.info(
        f"Query complete: {len(sources)} sources, "
        f"faithfulness={evaluation.get('faithfulness', 'N/A')}, "
        f"warnings={len(warnings)}"
    )

    return response


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
