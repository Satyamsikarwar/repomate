"""
Retrieval quality evaluation harness.

Runs a labeled test set of (question -> expected chunks) through
search_chunks() and reports standard IR metrics:

  - Hit Rate@k : fraction of questions where ANY expected chunk appears
                 in the top-k retrieved results
  - MRR        : Mean Reciprocal Rank of the first correct hit
                 (1.0 = always ranks first, 0.5 = always second, etc.)
  - Recall     : of all expected chunks for a question, what fraction
                 did we actually retrieve
  - Latency    : wall-clock time per query

Usage:
    cd backend
    python -m eval.run_eval --repo-name my-repo

    # Compare with vs. without call-graph expansion:
    python -m eval.run_eval --repo-name my-repo --no-expand
    python -m eval.run_eval --repo-name my-repo            # (expansion on by default)
"""

import argparse
import json
import time
from pathlib import Path

from app.retrieval import search_chunks


def load_dataset(path: str) -> list[dict]:
    return json.loads(Path(path).read_text())


def _match_key(chunk: dict) -> tuple[str, str]:
    return (chunk["file_path"], chunk["symbol_name"])


def evaluate(dataset: list[dict], repo_name: str, top_k: int, expand_callees: bool, max_depth: int) -> list[dict]:
    results = []
    for item in dataset:
        expected = {(e["file_path"], e["symbol_name"]) for e in item["expected_symbols"]}

        start = time.time()
        chunks = search_chunks(
            repo_name,
            item["question"],
            top_k=top_k,
            expand_callees=expand_callees,
            max_depth=max_depth,
        )
        elapsed = time.time() - start

        retrieved_keys = [_match_key(c) for c in chunks]
        hit_ranks = [i + 1 for i, k in enumerate(retrieved_keys) if k in expected]
        hit = len(hit_ranks) > 0
        reciprocal_rank = 1.0 / hit_ranks[0] if hit_ranks else 0.0
        recall = len(set(retrieved_keys) & expected) / len(expected) if expected else None

        results.append({
            "id": item["id"],
            "question": item["question"],
            "hit": hit,
            "reciprocal_rank": reciprocal_rank,
            "recall": recall,
            "num_retrieved": len(chunks),
            "elapsed_sec": round(elapsed, 3),
        })
    return results


def summarize(results: list[dict]) -> dict:
    n = len(results)
    hit_rate = sum(r["hit"] for r in results) / n
    mrr = sum(r["reciprocal_rank"] for r in results) / n
    recalls = [r["recall"] for r in results if r["recall"] is not None]
    avg_recall = sum(recalls) / len(recalls) if recalls else None
    avg_latency = sum(r["elapsed_sec"] for r in results) / n
    return {
        "n": n,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "avg_recall": avg_recall,
        "avg_latency_sec": avg_latency,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality against a labeled test set")
    parser.add_argument("--repo-name", required=True)
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "dataset.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--no-expand", action="store_true",
                         help="Disable call-graph expansion, to measure baseline similarity-only retrieval")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    expand_callees = not args.no_expand

    results = evaluate(dataset, args.repo_name, args.top_k, expand_callees, args.max_depth)
    summary = summarize(results)

    print(f"\n{'=' * 64}")
    print(f"Eval run: repo={args.repo_name}  top_k={args.top_k}  call_graph_expansion={expand_callees}")
    print(f"{'=' * 64}")
    for r in results:
        status = "HIT " if r["hit"] else "MISS"
        recall_str = f"{r['recall']:.0%}" if r["recall"] is not None else "n/a"
        print(f"[{status}] {r['id']:10s} rr={r['reciprocal_rank']:.2f}  recall={recall_str:5s}  "
              f"{r['elapsed_sec']:.3f}s  — {r['question']}")

    print(f"\n--- Summary ({summary['n']} questions) ---")
    print(f"Hit Rate@{args.top_k}:      {summary['hit_rate']:.1%}")
    print(f"MRR:                {summary['mrr']:.3f}")
    if summary["avg_recall"] is not None:
        print(f"Avg Recall:         {summary['avg_recall']:.1%}")
    print(f"Avg latency/query:  {summary['avg_latency_sec']:.3f}s")

    output_path = args.output or str(Path(__file__).parent / f"report_{int(time.time())}.json")
    Path(output_path).write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"\nFull report saved to: {output_path}")


if __name__ == "__main__":
    main()
