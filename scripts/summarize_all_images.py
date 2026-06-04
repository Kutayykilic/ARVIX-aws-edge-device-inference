#!/usr/bin/env python3
"""Aggregate and summarize all processed image sidecars."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main():
    output_dir = Path("output/images")
    if not output_dir.exists():
        print(f"No output dir: {output_dir}")
        sys.exit(1)

    sidecars = list(output_dir.rglob("*_summary.json"))
    print(f"Found {len(sidecars)} image sidecar files\n")

    records = []
    for sc in sidecars:
        try:
            records.append(json.loads(sc.read_text()))
        except Exception as e:
            print(f"Failed to read {sc}: {e}")

    # Aggregate stats
    types = Counter(r["diagram_type"] for r in records)
    by_paper = defaultdict(list)
    for r in records:
        by_paper[r["paper_id"]].append(r)

    inference_times = [r["inference_time_seconds"] for r in records if r["inference_time_seconds"] > 0]
    summary_lens = [len(r["vlm_summary"]) for r in records]
    caption_lens = [len(r["original_caption"]) for r in records]
    models = Counter(r["model_used"] for r in records)

    print("=" * 70)
    print("OVERALL IMAGE PROCESSING SUMMARY")
    print("=" * 70)
    print(f"Total images processed:    {len(records)}")
    print(f"Unique papers:             {len(by_paper)}")
    print(f"Avg figures per paper:     {len(records) / len(by_paper):.1f}")
    print()
    print("Model(s) used:")
    for m, c in models.most_common():
        print(f"  {m}: {c}")
    print()
    print("Inference performance:")
    if inference_times:
        print(f"  Avg inference time: {sum(inference_times)/len(inference_times):.2f}s")
        print(f"  Max inference time: {max(inference_times):.2f}s")
        print(f"  Min inference time: {min(inference_times):.2f}s")
        print(f"  Total GPU time:     {sum(inference_times)/60:.1f} minutes")
    print()
    print("Content stats:")
    print(f"  Avg VLM summary length:     {sum(summary_lens)/len(summary_lens):.0f} chars")
    print(f"  Avg caption length:         {sum(caption_lens)/len(caption_lens):.0f} chars")
    print()

    print("=" * 70)
    print("DIAGRAM TYPE DISTRIBUTION")
    print("=" * 70)
    for t, c in types.most_common():
        pct = 100 * c / len(records)
        bar = "█" * int(pct / 2)
        print(f"  {t:15s} {c:4d} ({pct:5.1f}%)  {bar}")
    print()

    print("=" * 70)
    print("TOP 15 PAPERS BY FIGURE COUNT")
    print("=" * 70)
    top_papers = sorted(by_paper.items(), key=lambda x: -len(x[1]))[:15]
    for paper_id, figs in top_papers:
        types_str = Counter(f["diagram_type"] for f in figs)
        print(f"  {paper_id:30s} {len(figs):3d} figures  "
              f"[{', '.join(f'{t}:{c}' for t, c in types_str.most_common())}]")
    print()

    print("=" * 70)
    print("SAMPLE SUMMARIES BY DIAGRAM TYPE")
    print("=" * 70)
    for dtype in ["architecture", "flowchart", "graph", "table", "equation"]:
        examples = [r for r in records if r["diagram_type"] == dtype][:2]
        if not examples:
            continue
        print(f"\n--- {dtype.upper()} ({types[dtype]} total) ---")
        for ex in examples:
            print(f"\n  Paper:   {ex['paper_id']}  |  {ex['figure_label']}")
            cap = ex["original_caption"][:120].replace("\n", " ")
            print(f"  Caption: {cap}{'...' if len(ex['original_caption']) > 120 else ''}")
            summ = ex["vlm_summary"][:250].replace("\n", " ")
            print(f"  VLM:     {summ}{'...' if len(ex['vlm_summary']) > 250 else ''}")

    # Write full digest to file
    digest_path = Path("output/images_digest.md")
    with open(digest_path, "w") as f:
        f.write(f"# Image Digest — {len(records)} figures from {len(by_paper)} papers\n\n")
        f.write(f"## Type distribution\n")
        for t, c in types.most_common():
            f.write(f"- {t}: {c} ({100*c/len(records):.1f}%)\n")
        f.write(f"\n## By paper\n\n")
        for paper_id, figs in sorted(by_paper.items()):
            f.write(f"### {paper_id} ({len(figs)} figures)\n\n")
            for fg in sorted(figs, key=lambda x: x["image_file"]):
                f.write(f"**{fg['figure_label']}** ({fg['diagram_type']}) "
                        f"— [{fg['image_file']}](images/{paper_id}/{fg['image_file']})\n\n")
                f.write(f"- **Caption:** {fg['original_caption']}\n")
                f.write(f"- **Summary:** {fg['vlm_summary']}\n\n")
    print(f"\nFull digest written to: {digest_path}")


if __name__ == "__main__":
    main()
