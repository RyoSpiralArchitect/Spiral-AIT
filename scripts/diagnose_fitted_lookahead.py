#!/usr/bin/env python3
"""Post-hoc schedule-only ablation on the original 83 connector examples."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_active_cyrillic as study
from scripts import verify_active_cyrillic as audit
from spiralreality_AIT_onepass_aifcore_integrated.integrated.fitted_lookahead import FittedLookaheadSession

REPORT = audit.REPORT
MODES = ("fitted", "fixed", "adaptive")
old = study.old


def selected(report):
    cases = study.read(report / "plan.json")["contract"]["cases"]
    scores = [json.loads(line) for line in gzip.decompress((report / "paired_scores.jsonl.gz").read_bytes()).splitlines()]
    return [(case, row) for case, row in zip(cases, scores) if case["group"].endswith("_hyphen")]


def diagnostic_plan(report):
    sources = ("scripts/diagnose_fitted_lookahead.py", old.PACKAGE + "/integrated/fitted_lookahead.py")
    cases = [case["sample_id"] for case, _ in selected(report)]
    return {"parent_receipt": study.read(report / "complete.json"), "modes": list(MODES), "sample_ids": cases,
            "sources": {k: old.file_hash(ROOT / k) for k in sources},
            "protocol": "Post-hoc on all 83 previously inspected connector cases. Restore the fitted decoder at every window. Replay the original immediate fitted control and compare fixed and adaptive scheduling with identical budgets. Require exact control reproduction. Report counts without new gates, timing or selection."}


def summarize(report, pairs):
    result = {}
    cases = selected(report)
    audit.require(len(cases) == len(pairs), "Diagnostic count differs")
    for (case, reference), pair in zip(cases, pairs):
        audit.require(pair["sample_id"] == case["sample_id"] and set(pair["conditions"]) == set(MODES),
                      "Diagnostic identity mismatch")
        control = {k: v for k, v in reference["conditions"]["fitted"].items() if k not in ("elapsed_ns", "peak_bytes")}
        audit.require(pair["conditions"]["fitted"] == control, "Original fitted control did not reproduce")
        for c in pair["conditions"].values():
            audit.require(c["metrics"]["received_chars"] == c["metrics"]["committed_chars"] == case["characters"]
                          and len(c["reads"]) == c["metrics"]["deliberate_acquire_calls"], "Bad read counts")
            for field in ("hyphen", "nonwhite"):
                a, b = c[field], control[field]
                audit.require(a["positions"] == b["positions"] and a["tp"] + a["fn"] == b["tp"] + b["fn"]
                              and min(a["tp"], a["fp"], a["fn"]) >= 0
                              and a["tp"] + a["fp"] + a["fn"] <= a["positions"], "Incorrect counts")
    for group in ("iu_hyphen", "parliament_hyphen"):
        rows = [r["conditions"] for (case, _), r in zip(cases, pairs) if case["group"] == group]
        result[group] = {}
        for mode in MODES:
            scores = [r[mode] for r in rows]
            cell = {"samples": len(rows), "changed": sum(r[mode]["prediction_sha256"] !=
                          r["fitted"]["prediction_sha256"] for r in rows),
                    "mean_wait": sum(s["metrics"]["wait_sum"] for s in scores) /
                                 sum(s["metrics"]["commit_actions"] for s in scores),
                    "requests": dict(Counter(str(e["requested"]) for s in scores for e in s["reads"]))}
            for field in ("hyphen", "nonwhite"):
                counts = {k: sum(s[field][k] for s in scores) for k in ("tp", "fp", "fn", "positions")}
                cell[field] = {**counts, "errors": counts["fp"] + counts["fn"], "micro_f1": audit.f1(**counts)}
            result[group][mode] = cell
    return result


def evaluate(output, report):
    audit.audit(report)
    plan = diagnostic_plan(report)
    old.immutable_json(output / "diagnostic_plan.json", plan)
    if (output / "fitted_lookahead.json").exists():
        return verify(output, report)
    cfg = study.read(study.CONFIG)
    contract = study.read(report / "plan.json")["contract"]
    checkpoint, train, rows, _ = study.inputs(cfg)
    audit.require(old.digest(train) == contract["train_sha256"] and old.digest(rows) == contract["evaluation_sha256"]
                  and study.parent.runtime() == contract["runtime"], "Input or runtime differs")
    evidence = study.HyphenEvidence.fit(r["segments"] for r in train)
    model = study.parent.CyrillicSegmenter(study.read(checkpoint), study.read(study.ADAPTER))
    config = study.ActiveContextConfig(**cfg["active"])
    with (output / "diagnostic_attempt.json").open("x") as f:
        json.dump({"plan_sha256": old.digest(plan)}, f)
    pairs = []
    for row in rows:
        if row["sample_id"] not in plan["sample_ids"]:
            continue
        scores = {}
        for mode in MODES:
            session = FittedLookaheadSession(model, evidence, config, mode=mode)
            result = session.run(study.StringTextSource(row["text"]))
            score = study.score(row, mode, result["tokens"], result, 0)
            del score["elapsed_ns"]
            scores[mode] = score
        pairs.append({"sample_id": row["sample_id"], "conditions": scores})
    summary = summarize(report, pairs)
    old.immutable_json(output / "fitted_lookahead.json", {"plan_sha256": old.digest(plan),
                       "results": summary, "pairs": pairs, "pairs_sha256": old.digest(pairs)})
    return summary


def verify(output, report):
    plan = study.read(output / "diagnostic_plan.json")
    result = study.read(output / "fitted_lookahead.json")
    audit.require(plan == diagnostic_plan(report) and result["plan_sha256"] == old.digest(plan)
                  and result["pairs_sha256"] == old.digest(result["pairs"]), "Changed diagnostic")
    summary = summarize(report, result["pairs"])
    audit.require(summary == result["results"], "Incorrect diagnostic summary")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run once into a local evidence directory. Default verifies public scores.")
    args = parser.parse_args()
    summary = evaluate(args.run, REPORT) if args.run else verify(REPORT, REPORT)
    for group, scores in summary.items():
        for mode, row in scores.items():
            print(group, mode, round(row["nonwhite"]["micro_f1"], 6), row["hyphen"], row["requests"], row["changed"])
