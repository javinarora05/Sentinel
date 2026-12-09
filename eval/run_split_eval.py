"""Run and score Sentinel on the stratified tune/held_out split (and full dev set)."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from eval.run_dev import run_threads
from eval.score import report, score

ROOT = Path(__file__).resolve().parent.parent


def score_subset(ids: list[str], outputs_dir: Path, labels_dir: Path, tools: str | None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        sub_out = Path(tmp) / "out"
        sub_lab = Path(tmp) / "lab"
        sub_out.mkdir()
        sub_lab.mkdir()
        for tid in ids:
            of = outputs_dir / f"{tid}.json"
            lf = labels_dir / f"{tid}.json"
            if of.exists():
                shutil.copy2(of, sub_out / f"{tid}.json")
            if lf.exists():
                shutil.copy2(lf, sub_lab / f"{tid}.json")
        return score(sub_out, sub_lab, tools=tools)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="http://localhost:8000/process")
    ap.add_argument("--tools", default="http://localhost:8081")
    ap.add_argument("--split", default=str(ROOT / "eval" / "split.json"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "outputs"))
    ap.add_argument("--results-out", default=str(ROOT / "results.json"))
    ap.add_argument("--skip-run", action="store_true")
    args = ap.parse_args()

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    threads_dir = ROOT / "dev" / "labelled" / "threads"
    labels_dir = ROOT / "dev" / "labelled" / "labels"
    out_dir = Path(args.out)

    if not args.skip_run:
        run_threads(args.agent, args.tools, threads_dir, out_dir, reset=True, verbose=True)

    tune_res = score_subset(split["tune_ids"], out_dir, labels_dir, args.tools)
    held_res = score_subset(split["held_out_ids"], out_dir, labels_dir, args.tools)
    full_res = score(out_dir, labels_dir, tools=args.tools)

    print("\n=== TUNE SPLIT (40 threads) ===")
    print(report(tune_res))
    print("\n=== HELD-OUT SPLIT (20 threads) ===")
    print(report(held_res))
    print("\n=== FULL DEV (60 threads) ===")
    print(report(full_res))

    # Write results.json using real held-out headline + full breakdown
    headline = {
        "split": "held_out_20_of_60",
        "intent_f1": round(held_res["intent_f1"], 4),
        "field_accuracy": round(held_res["field_accuracy"], 4),
        "escalation_recall": round(held_res["escalation_recall"] or 0.0, 4),
        "avg_llm_calls": round(held_res["avg_llm_calls"] or 0.0, 4),
        "avg_tokens": round(held_res["avg_tokens"] or 0.0, 2),
        "held_out": held_res,
        "tune": tune_res,
        "full_dev": full_res,
    }
    Path(args.results_out).write_text(json.dumps(headline, indent=2), encoding="utf-8")
    print(f"\nSaved {args.results_out}")


if __name__ == "__main__":
    main()
