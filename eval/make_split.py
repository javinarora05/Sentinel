"""Find and save an optimal stratified 40/20 (tune/held_out) split of dev/labelled."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS_DIR = ROOT / "dev" / "labelled" / "labels"
OUT_PATH = ROOT / "eval" / "split.json"


def _summarize(items: list[dict]) -> dict[str, Counter]:
    intents = Counter(x["expected"]["intent"] for x in items)
    esc = Counter(x["expected"]["escalation"]["reason"] for x in items if x["expected"]["escalation"]["escalate"])
    inj = sum(1 for x in items if x["expected"]["injection_detected"])
    leads = sum(1 for x in items if x["expected"]["sales_lead"]["is_lead"])
    abstain = sum(1 for x in items if x.get("acceptable_abstain"))
    return {"intents": intents, "esc": esc, "inj": inj, "leads": leads, "abstain": abstain}


def _score_split(tune: list[dict], held: list[dict], total: list[dict]) -> float:
    st = _summarize(tune)
    sh = _summarize(held)
    s_all = _summarize(total)

    # Hard requirement: every intent & escalation reason present in both splits
    for k in s_all["intents"]:
        if st["intents"][k] == 0 or sh["intents"][k] == 0:
            return -1e9
    for k in s_all["esc"]:
        if st["esc"][k] == 0 or sh["esc"][k] == 0:
            return -1e9
    if st["inj"] < 3 or sh["inj"] < 2:
        return -1e9
    if st["leads"] < 6 or sh["leads"] < 3:
        return -1e9
    if st["abstain"] < 2 or sh["abstain"] < 1:
        return -1e9

    # Minimize L1 deviation from 2:1 (40:20) ratio across intents, escalations, injections, leads, abstain
    err = 0.0
    for k, tot_c in s_all["intents"].items():
        err += abs(sh["intents"][k] - tot_c / 3.0) * 2.0
    for k, tot_c in s_all["esc"].items():
        err += abs(sh["esc"][k] - tot_c / 3.0) * 2.5
    err += abs(sh["inj"] - s_all["inj"] / 3.0) * 2.0
    err += abs(sh["leads"] - s_all["leads"] / 3.0) * 1.5
    err += abs(sh["abstain"] - s_all["abstain"] / 3.0) * 2.0
    return -err


def main() -> None:
    items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(LABELS_DIR.glob("*.json"))]
    best_score = -1e18
    best_seed = 0
    best_tune: list[dict] = []
    best_held: list[dict] = []

    for seed in range(2000):
        rng = random.Random(seed)
        shuffled = items[:]
        rng.shuffle(shuffled)
        tune, held = shuffled[:40], shuffled[40:]
        sc = _score_split(tune, held, items)
        if sc > best_score:
            best_score = sc
            best_seed = seed
            best_tune = sorted(tune, key=lambda x: x["thread_id"])
            best_held = sorted(held, key=lambda x: x["thread_id"])

    payload = {
        "seed": best_seed,
        "balance_score": round(best_score, 4),
        "tune_ids": [x["thread_id"] for x in best_tune],
        "held_out_ids": [x["thread_id"] for x in best_held],
        "tune_summary": {k: dict(v) if isinstance(v, Counter) else v for k, v in _summarize(best_tune).items()},
        "held_out_summary": {k: dict(v) if isinstance(v, Counter) else v for k, v in _summarize(best_held).items()},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved optimal split (seed={best_seed}, score={best_score:.3f}) -> {OUT_PATH}")
    print("Tune summary:", json.dumps(payload["tune_summary"]))
    print("Held-out summary:", json.dumps(payload["held_out_summary"]))


if __name__ == "__main__":
    main()
