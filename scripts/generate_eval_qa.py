#!/usr/bin/env python3
"""Generate a Q&A evaluation set from arXiv PDFs using the local Qwen model.

Picks N recent papers, extracts text, asks Qwen to produce K question/answer
pairs per paper, and writes to data/eval_qa.jsonl.

Output schema (one JSON per line):
    {
      "paper_id": "1802.01286",
      "title": "...",
      "question": "...",
      "answer": "...",
      "source_text": "<excerpt used to generate this Q&A>"
    }
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, ".")

from src.router_agent.pdf_parser import extract_text_blocks
from src.common.logging_setup import setup_logging

logger = setup_logging("eval_gen")

LLM_URL = "http://localhost:8090/v1/chat/completions"
MODEL = "/models/qwen2.5-3b-instruct-q4_k_m.gguf"

SYSTEM_PROMPT = """You are an expert at reading academic papers and generating
evaluation questions. Given an excerpt from an arXiv paper, produce concrete,
fact-based question-answer pairs.

Rules:
- Questions must have specific, verifiable answers grounded in the excerpt.
- Answers must be short (1-3 sentences), factual, self-contained.
- Avoid yes/no questions. Prefer "what", "which", "how", "why".
- Output strictly as JSON: {"qa": [{"q": "...", "a": "..."}, ...]}
- Do not include any commentary outside the JSON.
"""

USER_TEMPLATE = """Generate {n} question-answer pairs from this excerpt of
paper "{title}" (arXiv {pid}).

Excerpt:
---
{excerpt}
---

Return ONLY a JSON object with a single "qa" key containing an array of {n}
objects, each with "q" and "a" fields.
"""


def extract_paper_text(pdf_path: Path, max_chars: int = 8000) -> str:
    with open(pdf_path, "rb") as f:
        blocks = extract_text_blocks(f.read())
    buf = []
    total = 0
    for b in blocks:
        t = b["text"].strip()
        if len(t) < 40:
            continue
        buf.append(t)
        total += len(t)
        if total > max_chars:
            break
    return "\n\n".join(buf)[:max_chars]


def call_llm(system: str, user: str, max_tokens: int = 1400,
             temperature: float = 0.3) -> str:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    r = requests.post(LLM_URL, json=body, timeout=180)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse_qa_json(raw: str) -> list[dict]:
    """Qwen may wrap JSON in prose or code fences; extract it."""
    # Strip code fences
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(),
                 flags=re.MULTILINE)
    # Find the first { ... } block
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    qa = data.get("qa", [])
    if not isinstance(qa, list):
        return []
    out = []
    for item in qa:
        q = (item.get("q") or "").strip()
        a = (item.get("a") or "").strip()
        if q and a and len(q) > 10 and len(a) > 5:
            out.append({"q": q, "a": a})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers-file", default=None,
                    help="Optional file with one paper_id per line. "
                         "If omitted, picks from data/metadata.jsonl at --skip.")
    ap.add_argument("--skip", type=int, default=25000)
    ap.add_argument("--num-papers", type=int, default=25)
    ap.add_argument("--per-paper", type=int, default=8,
                    help="Target Q&A pairs per paper (total ≈ num-papers × per-paper)")
    ap.add_argument("--out", default="data/eval_qa.jsonl")
    ap.add_argument("--pdf-dir", default="data/pdfs")
    args = ap.parse_args()

    # Build candidate list
    candidates = []
    if args.papers_file:
        with open(args.papers_file) as f:
            ids = [line.strip() for line in f if line.strip()]
        # Look up title from metadata
        meta = {}
        with open("data/metadata.jsonl") as f:
            for line in f:
                d = json.loads(line)
                meta[d["paper_id"]] = d
        for pid in ids:
            if pid in meta:
                candidates.append(meta[pid])
    else:
        with open("data/metadata.jsonl") as f:
            for i, line in enumerate(f):
                if i >= args.skip and len(candidates) < args.num_papers * 2:
                    candidates.append(json.loads(line))
                if len(candidates) >= args.num_papers * 2:
                    break

    # Filter to papers we have PDFs for
    pdf_dir = Path(args.pdf_dir)
    viable = []
    for c in candidates:
        safe = c["paper_id"].replace("/", "_")
        p = pdf_dir / f"{safe}.pdf"
        if p.exists() and p.stat().st_size > 10_000:
            viable.append((c, p))
        if len(viable) >= args.num_papers:
            break
    logger.info(f"Selected {len(viable)} papers with PDFs")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with open(out_path, "w") as fout:
        for i, (c, pdf) in enumerate(viable):
            pid = c["paper_id"]
            title = c.get("title", "")
            logger.info(f"[{i+1}/{len(viable)}] {pid}: {title[:60]}")
            try:
                excerpt = extract_paper_text(pdf, max_chars=6000)
            except Exception as e:
                logger.warning(f"  skip — parse failed: {e}")
                continue
            if len(excerpt) < 500:
                logger.warning(f"  skip — short excerpt ({len(excerpt)} chars)")
                continue

            prompt = USER_TEMPLATE.format(
                n=args.per_paper, title=title, pid=pid, excerpt=excerpt
            )
            try:
                raw = call_llm(SYSTEM_PROMPT, prompt)
            except Exception as e:
                logger.error(f"  LLM call failed: {e}")
                continue

            pairs = parse_qa_json(raw)
            if not pairs:
                logger.warning(f"  no valid Q&A parsed (raw: {raw[:200]})")
                continue

            for pair in pairs:
                fout.write(json.dumps({
                    "paper_id": pid,
                    "title": title,
                    "question": pair["q"],
                    "answer": pair["a"],
                    "source_excerpt": excerpt[:1500],
                }) + "\n")
                total += 1
            fout.flush()
            logger.info(f"  + {len(pairs)} Q&A (total {total})")
            time.sleep(0.3)

    logger.info(f"DONE: {total} Q&A pairs saved to {out_path}")


if __name__ == "__main__":
    main()
