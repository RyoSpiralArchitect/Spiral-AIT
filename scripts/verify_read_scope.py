#!/usr/bin/env python3
"""Verify the missing cells of the read-stage comparison and all archived controls."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_delivery_offsets as offsets
from scripts.verify_local_meaning import _count, _hash, digest, read, require

CONFIG = ROOT / "configs/read-scope-diagnostic.json"
REPORT = offsets.first.REPORT / "scope"
BASELINES = {"connector": ("adaptive", "immediate"), "completion": ("adaptive", "immediate"),
             "bridge_connector": ("bridge", "bridge_immediate"), "bridge_completion": ("bridge", "bridge_immediate")}


def check_path(arm, score, original, case, active):
    """If the restricted controller never vetoed a purchase, the path must be identical."""
    both, immediate = (original[k] for k in BASELINES[arm])
    want_partial = arm.endswith("completion")
    require(len(score["visible"]) == len(score["reads"]) and all(
        _count(v) and bool(v) == want_partial and v < active["max_window_chars"]
        and v + e["offset"] <= case["characters"] for e, v in zip(score["reads"], score["visible"])),
        "Acquired outside the declared stage")
    if all(bool(v) == want_partial for v in both["visible"]):
        expected = both
    elif not score["reads"]:
        expected = immediate
    else:
        return
    require(all(v == expected[k] for k, v in score.items() if k not in ("elapsed_ns", "offers"))
            and set(score) == set(expected), "Divergent path with no effective action change")


def combine(case, row, reference, study, n, ids):
    offsets.first.check_case(case, row, study, common_arm="connector", separate=(), initial=.9)
    require(row["initial_chars"] == n and all(row[k] == reference[k] for k in (
        "sample_id", "initial_chars", "before", "after", "prior_characters")), "Mismatched context")
    offsets.parent.check_prices(row["conditions"])
    for arm, score in row["conditions"].items():
        check_path(arm, score, reference["conditions"], case, study["active"])
        require(score["rule"] == reference["conditions"]["adaptive"]["rule"], "Different document updates")
    return {**case, **row, "conditions": {**row["conditions"], **reference["conditions"]},
            "document_sha256": ids.get(case["sample_id"], case["document_sha256"])}


def summarize(data, spec):
    arms = [*spec["arms"], "adaptive", "immediate", "bridge", "bridge_immediate"]
    comparisons = {f"{arm}_vs_{ref}": (arm, ref) for arm, refs in BASELINES.items() for ref in refs}
    results = {}
    for panel, groups in offsets.PANELS.items():
        subset = [[r for r in rows if r["group"] in groups] for rows in data]
        by_size = {str(n): {a: offsets.cell(rows, a) for a in arms} for n, rows in zip(spec["initial_chars"], subset)}
        paired = offsets.paired(subset, {**spec, "arms": arms}, comparisons)
        for arm, (full, _) in BASELINES.items():
            entry = paired["comparisons"][f"{arm}_vs_{full}"]
            entry["read_delta"] = [s[arm]["reads"] - s[full]["reads"] for s in by_size.values()]
            entry["useful_reduction"] = all(d < 0 for d in entry["read_delta"]) and min(entry["f1_delta"]) >= -.005
        results[panel] = {"initial": by_size, "sentences": len(subset[0]), **paired}
    identical = {str(n): sum(r["group"] in offsets.first.CONTROL and
                    len({s["prediction_sha256"] for s in r["conditions"].values()}) == 1 for r in rows)
                 for n, rows in zip(spec["initial_chars"], data)}
    return {"panels": results, "identical_within_size": identical, "cases": len(data[0]),
            "control_identity": all(k == results["controls"]["sentences"] for k in identical.values()),
            "episodes": len(data) * len(data[0]) * len(spec["arms"])}


def records(path):
    with gzip.open(path, "rt") as source:
        return list(map(json.loads, source))


def audit(directory=REPORT, *, create=False, check_sources=True):
    reference = offsets.audit(check_sources=check_sources)
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, spec = plan["contract"], read(CONFIG)
    base = read(offsets.parent.REPORT / "plan.json")["contract"]
    links = read(offsets.REPORT / "documents.json")
    require(_hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"] ==
            "df5e89580765a1aeb864cd7b70981ceedb100ec6528d1c4d3a2dc695a42890e7"
            and contract["config"] == spec and _hash(links) == contract["documents_sha256"]
            and set(spec["arms"]) == set(BASELINES), "Unexpected plan or documents")
    modules = {k: v for k, v in contract["sources"].items() if not k.startswith("scripts/")}
    require(_hash({**base, "sources": {**base["sources"], **modules}}) == contract["base_sha256"]
            and reference["contract_sha256"] == spec["parent_contract"]
            and digest((offsets.REPORT / "complete.json").read_bytes()) == spec["parent_receipt"]
            and digest((offsets.REPORT / "summary.json").read_bytes()) == spec["parent_summary"]
            and receipt["unchanged_model_sha256"] == reference["unchanged_model_sha256"]
            and set(receipt["scores_sha256"]) == {f"initial-{n}.jsonl.gz" for n in spec["initial_chars"]}
            and read(directory / "attempt.json") == {"contract_sha256": plan["contract_sha256"]},
            "Different attempt, scores, weights or parent")
    if check_sources:
        for path, sha in contract["sources"].items():
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    ids = offsets.source_documents(base["cases"], links)
    data = []
    for n in spec["initial_chars"]:
        path = directory / f"initial-{n}.jsonl.gz"
        require(digest(path.read_bytes()) == receipt["scores_sha256"][path.name], "Changed score file")
        scores, previous = records(path), records(offsets.REPORT / path.name)
        require(len(scores) == len(base["cases"]) == len(previous), "Incomplete scores")
        study = {"active": {**base["active"], "initial_chars": n}, "memory_cases": [],
                 "config": {**spec, "max_chars": base["config"]["max_chars"]}}
        data.append([combine(c, r, p, study, n, ids) for c, r, p in zip(base["cases"], scores, previous)])
    report = {**receipt, **summarize(data, spec)}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed scope summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "restricted episodes and all preceding comparisons.")
    for name, panel in report["panels"].items():
        print(name, "stable gains", [k for k, v in panel["comparisons"].items() if v["stable"]])


if __name__ == "__main__":
    main()
