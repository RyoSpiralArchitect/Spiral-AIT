#!/usr/bin/env python3
"""Verify the separate phrase comparison and every earlier control."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_local_meaning as first
from scripts.verify_local_meaning import _count, _hash, _scores, aggregate, digest, read, require

REPORT = first.REPORT / "phrases"
CONFIG = ROOT / "configs/phrase-rules-diagnostic.json"


def summarize(contract, data):
    cfg = contract["config"]
    rows = [{**case, **row} for case, row in zip(contract["cases"], data)]
    groups = {g: [r for r in rows if r["group"] == g] for g in sorted({r["group"] for r in rows})}
    groups["iu_added"] = [r for r in rows if r["group"] in first.PRIMARY]
    stats = {g: {a: aggregate(cases, a) for a in cfg["arms"]} for g, cases in groups.items()}
    paired = {g: {a: first._difference(groups[g], stats[g], a, cfg) for a in cfg["arms"] if a != "adaptive"}
              for g in groups if g not in first.CONTROL}
    same = {g: sum(len({v["prediction_sha256"] for v in r["conditions"].values()}) == 1
                   for r in groups[g]) for g in first.CONTROL}
    primary, limits = paired["iu_added"], cfg["limits"]
    a, fixed, ref = (stats["iu_added"][k] for k in ("adaptive", "fixed", "immediate"))
    gates = {key + "_gain": primary[key]["paired_95_percent"][0] > 0 and primary[key]["hyphen_error_delta"] < 0
             for key in ("original", "surface", "immediate")}
    for g in ("iu_added", "iu_unseen", "iu_replay", "iu_long"):
        gates[g + "_retention"] = paired[g]["no_document"]["delta"] >= -limits["retention_loss"]
    for g in ("parliament", "parliament_dev", "parliament_long"):
        gates[g + "_retention"] = paired[g]["original"]["delta"] >= -limits["retention_loss"]
    gates.update(iu_long=paired["iu_long"]["original"]["delta"] >= 0,
                 fewer_reads=a["reads"] < fixed["reads"], fixed_accuracy=primary["fixed"]["delta"] >= -limits["retention_loss"],
                 control_identity=all(n == len(groups[g]) for g, n in same.items()),
                 wait=a["mean_wait"] - ref["mean_wait"] <= limits["wait_increase"],
                 wall=a["median_ms"] <= ref["median_ms"] * limits["time_ratio"],
                 memory=a["median_peak_bytes"] <= ref["median_peak_bytes"] * limits["memory_ratio"])
    return {"cases": len(rows), "episodes": len(rows) * len(cfg["arms"]),
            "allocation_replays": len(contract["memory_cases"]) * len(cfg["arms"]),
            "groups": stats, "adaptive_minus": paired, "identical": same,
            "relations": {g: first._relations(cases, "adaptive") for g, cases in groups.items() if g not in first.CONTROL},
            "read_effects": {g: {a: first._read_effects(cases, a) for a in ("fixed", "adaptive")}
                             for g, cases in groups.items() if g not in first.CONTROL},
            "evidence": {g: {"prior_hit": sum(bool(r["hits_before"]) for r in cases),
                             "joined_before": sum(r["before"] < .5 for r in cases),
                             "joined_after": sum(r["after"] < .5 for r in cases)}
                         for g, cases in groups.items()},
            "gates": gates, "joint": all(gates.values())}


def audit(directory=REPORT, *, create=False, check_sources=True):
    original = first.audit(check_sources=check_sources)
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, spec = plan["contract"], read(CONFIG)
    base = read(first.REPORT / "plan.json")["contract"]
    require(_hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"]
            == "83f09d35515470ed590967ae15e232cca9d728433d8d483a0e63574bb7c5c486"
            and contract["config"] == spec and contract["active"] == base["active"]
            and contract["memory_cases"] == base["memory_cases"], "Unexpected protocol")
    require(original["contract_sha256"] == spec["parent_contract"]
            and digest((first.REPORT / "complete.json").read_bytes()) == spec["parent_receipt"]
            and original["unchanged_model_sha256"] == receipt["unchanged_model_sha256"]
            and read(directory / "attempt.json") == {"contract_sha256": plan["contract_sha256"]},
            "Different parent, attempt or weights")
    if check_sources:
        for path, sha in contract["sources"].items():
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    require(digest((directory / "paired_scores.jsonl.gz").read_bytes()) == receipt["scores_sha256"],
            "Changed scores")
    cases, scores = contract["cases"], _scores(directory)
    prior = {c["sample_id"]: c for c in base["cases"]}
    stored = {r["sample_id"]: r for r in _scores(first.REPORT)}
    require(len(scores) == len(cases) == len({r["sample_id"] for r in cases}) == len(prior) + sum(spec["extra"].values())
            and Counter(r["group"] for r in cases if r["sample_id"] not in prior) == spec["extra"],
            "Different panels")
    replay = 0
    for case, row in zip(cases, scores):
        first.check_case(case, row, contract, common_arm="adaptive", separate=("plain", "original"),
                         initial=spec["rules"]["prior"])
        require(_count(row["hits_before"]) and _count(row["hits_after"])
                and row["hits_before"] <= row["prior_characters"]
                and 0 <= row["hits_after"] - row["hits_before"] <= row["conditions"]["adaptive"]["rule"]["rule_updates"],
                "Impossible phrase evidence")
        key = case["sample_id"]
        if key in prior:
            reference = stored[key]["conditions"]["adaptive"]
            require(case == prior[key] and stored[key]["prior_characters"] == row["prior_characters"]
                    and all(v == row["conditions"]["original"][k] for k, v in reference.items()
                            if k not in ("elapsed_ns", "peak_bytes")), "Original replay changed")
            replay += 1
        else:
            require(case["characters"] > (192 if case["group"] == "parliament_long" else 384),
                    "Unexpected length")
    require(replay == len(prior), "Missing original cases")
    report = {**receipt, "reproduced": replay, **summarize(contract, scores)}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed phrase summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "phrase episodes. Joint criteria", report["joint"])


if __name__ == "__main__":
    main()
