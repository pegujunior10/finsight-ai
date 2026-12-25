"""Run the evaluation set and write per-question results plus a summary.

Every question makes one or more Gemini API calls, which count against your rate limits
(and cost money if billing is on). Try --limit 5 first.

Usage:
  python eval/run_eval.py --mode hybrid --limit 5
  python eval/run_eval.py --all-ablations           # the six setups in the proposal
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from finsight.agent.agent import FinSightAgent
from finsight.config import load_config
from finsight.scoring import score_item

ABLATIONS = [("none", False), ("bm25", False), ("vector", False),
             ("hybrid", False), ("hybrid_rerank", False), ("hybrid_rerank", True)]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def run(mode: str, tools: bool, items: list[dict], out_dir: Path) -> dict:
    agent = FinSightAgent(retrieval_mode=mode, tools_enabled=tools)
    rows = []
    for item in items:
        r = agent.ask(item["question"])
        s = score_item(item, r.answer, r.tool_calls)
        rows.append({"id": item["id"], "type": item["type"], "answer": r.answer, **s,
                     "tool_calls": [{"name": c["name"], "input": c["input"]} for c in r.tool_calls],
                     "latency_s": r.latency_s, "cost_usd": r.cost_usd, "tokens": r.input_tokens + r.output_tokens,
                     "stop_reason": r.stop_reason})
        print(f"  {item['id']}: correct={s['correct']} {r.latency_s}s")
    name = f"{mode}{'_tools' if tools else ''}"
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    lat = sorted(r["latency_s"] for r in rows)
    return {
        "setup": name, "n": len(rows),
        "accuracy": mean([None if r["correct"] is None else float(r["correct"]) for r in rows]),
        "retrieval_recall": mean([r["retrieval_recall"] for r in rows]),
        "citation_precision": mean([r["citation_precision"] for r in rows]),
        "expected_tools_used": mean([float(r["expected_tools_used"]) for r in rows]),
        "latency_p50_s": lat[len(lat) // 2],
        "latency_p95_s": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
        "cost_per_query_usd": mean([r["cost_usd"] for r in rows]),
        "tokens_per_query": mean([r["tokens"] for r in rows]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=None)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--all-ablations", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    with open(cfg["paths"]["eval_questions"], encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()][: args.limit]
    out_dir = cfg["paths"]["eval_results"] / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    setups = ABLATIONS if args.all_ablations else [(args.mode or cfg["retrieval"]["mode"], not args.no_tools)]
    summary = []
    for mode, tools in setups:
        print(f"Setup: retrieval={mode} tools={tools}")
        summary.append(run(mode, tools, items, out_dir))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(s)
    print(f"Results in {out_dir}")


if __name__ == "__main__":
    main()
