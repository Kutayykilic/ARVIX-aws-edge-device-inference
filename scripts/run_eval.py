#!/usr/bin/env python3
"""Evaluate the RAG system against a Q&A dataset.

For each question:
  1. POST to the Auditor /query endpoint
  2. Check: did the ground-truth paper_id appear in top-K sources? (Recall@K)
  3. Compute cosine similarity between the system's answer and the
     ground-truth answer using the local sentence-transformers.
  4. Compute token-overlap F1 as a simple lexical baseline.

Aggregates and prints metrics, writes a per-question JSONL to
data/eval_results.jsonl and a summary to data/eval_summary.json.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, ".")

from src.common.embeddings import embed_texts
from src.common.logging_setup import setup_logging

logger = setup_logging("eval")


def cosine(a, b):
    # Vectors are already normalized from sentence-transformers.
    return float(sum(x * y for x, y in zip(a, b)))


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def f1_score(pred: str, gold: str) -> float:
    p = tokenize(pred)
    g = tokenize(gold)
    if not p or not g:
        return 0.0
    pc, gc = Counter(p), Counter(g)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-file", default="data/eval_qa.jsonl")
    ap.add_argument("--api", default="http://localhost:8000/query")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out-detail", default="data/eval_results.jsonl")
    ap.add_argument("--out-summary", default="data/eval_summary.json")
    ap.add_argument("--limit", type=int, default=0,
                    help="Cap number of questions (0 = all)")
    args = ap.parse_args()

    qa = []
    with open(args.qa_file) as f:
        for line in f:
            qa.append(json.loads(line))
    if args.limit:
        qa = qa[: args.limit]
    logger.info(f"Loaded {len(qa)} questions")

    # Batch-embed gold answers up front (fast).
    gold_vecs = embed_texts([q["answer"] for q in qa])

    results = []
    n_hit_1 = n_hit_5 = n_hit_10 = 0
    total_cos = total_f1 = 0.0
    t0 = time.time()

    with open(args.out_detail, "w") as fout:
        for i, (q, gv) in enumerate(zip(qa, gold_vecs)):
            try:
                r = requests.post(
                    args.api,
                    json={"question": q["question"], "top_k": args.top_k},
                    timeout=60,
                )
                r.raise_for_status()
                data = r.json()
            except Exception as e:
                logger.error(f"query failed [{i}]: {e}")
                continue

            sources = data.get("sources", [])
            retrieved_ids = [s["paper_id"] for s in sources]
            rank = retrieved_ids.index(q["paper_id"]) + 1 \
                if q["paper_id"] in retrieved_ids else None

            hit1 = rank == 1
            hit5 = rank is not None and rank <= 5
            hit10 = rank is not None and rank <= 10
            n_hit_1 += int(hit1)
            n_hit_5 += int(hit5)
            n_hit_10 += int(hit10)

            pred_answer = data.get("answer", "")
            pred_vec = embed_texts([pred_answer])[0]
            cos = cosine(gv, pred_vec)
            f1 = f1_score(pred_answer, q["answer"])
            total_cos += cos
            total_f1 += f1

            row = {
                "idx": i,
                "paper_id": q["paper_id"],
                "question": q["question"],
                "gold_answer": q["answer"],
                "pred_answer": pred_answer[:800],
                "rank": rank,
                "retrieved_ids": retrieved_ids,
                "cosine": round(cos, 4),
                "f1": round(f1, 4),
            }
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            results.append(row)

            if (i + 1) % 25 == 0:
                logger.info(
                    f"[{i+1}/{len(qa)}] "
                    f"Recall@1={n_hit_1/(i+1):.3f} "
                    f"Recall@5={n_hit_5/(i+1):.3f} "
                    f"Recall@10={n_hit_10/(i+1):.3f} "
                    f"cos={total_cos/(i+1):.3f} "
                    f"f1={total_f1/(i+1):.3f}"
                )

    n = len(results)
    if n == 0:
        logger.error("No results — nothing to score")
        sys.exit(1)

    summary = {
        "n_questions": n,
        "recall_at_1": round(n_hit_1 / n, 4),
        "recall_at_5": round(n_hit_5 / n, 4),
        "recall_at_10": round(n_hit_10 / n, 4),
        "avg_answer_cosine": round(total_cos / n, 4),
        "avg_answer_f1": round(total_f1 / n, 4),
        "elapsed_seconds": round(time.time() - t0, 1),
        "per_paper_breakdown": {},
    }
    # Per-paper breakdown
    by_paper = {}
    for r in results:
        by_paper.setdefault(r["paper_id"], []).append(r)
    for pid, rows in by_paper.items():
        hits5 = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 5)
        summary["per_paper_breakdown"][pid] = {
            "n": len(rows),
            "recall_at_5": round(hits5 / len(rows), 3),
            "avg_cosine": round(
                sum(r["cosine"] for r in rows) / len(rows), 3),
        }

    with open(args.out_summary, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"EVAL SUMMARY   (n={n} questions, {args.api})")
    print("=" * 60)
    print(f"  Recall@1          {summary['recall_at_1']:.3f}")
    print(f"  Recall@5          {summary['recall_at_5']:.3f}")
    print(f"  Recall@10         {summary['recall_at_10']:.3f}")
    print(f"  Avg answer cosine {summary['avg_answer_cosine']:.3f}")
    print(f"  Avg answer F1     {summary['avg_answer_f1']:.3f}")
    print(f"  Elapsed           {summary['elapsed_seconds']}s")
    print(f"\nDetail: {args.out_detail}")
    print(f"Summary: {args.out_summary}")


if __name__ == "__main__":
    main()
