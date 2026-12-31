#!/usr/bin/env python3
"""Verify the separate marker comparison and recompute feedback-only controls."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_document_rules as parent
from scripts.verify_document_rules import read, require, digest, interval, summarize_switches

CONFIG = ROOT / "configs/document-markers-diagnostic.json"
REPORT = parent.REPORT / "markers"
ARMS = ("reset", "immediate", "fixed", "adaptive")


def check_controls(controls, cfg, spec):
    """Independently replay the labeled signal using probability arithmetic."""
    s = cfg["switches"]
    hazard, confidence = (cfg["rules"][k] for k in ("hazard", "confidence"))
    size, stride, r = s["section_chars"], s["confirmation_stride"], s["reliability"]
    require([(record["start"], record["swapped"], record["corrupt"]) for record in controls] ==
            [(rule, swap, corrupt) for rule in ("joined", "lexical") for swap in (False, True)
             for corrupt in (False, True)], "Incomplete confirmation controls")
    results = []
    for record in controls:
        start, swap, noisy = (record[k] for k in ("start", "swapped", "corrupt"))
        p, anchor, events = cfg["rules"]["prior"], None, []
        for pos in range(stride, 2 * size + 1, stride):
            correct = (start == "lexical") != (swap and pos > size)
            reversed_label = noisy and pos // stride in spec["corrupted_confirmation_numbers"]
            observed = 1 - r if correct == reversed_label else r
            p = (1 - hazard) * p + hazard * (1 - p)
            p = p * observed / (p * observed + (1 - p) * (1 - observed))
            direction = parent._direction(p, confidence)
            if direction:
                if anchor and anchor != direction:
                    events.append([pos, direction, "confirmation"])
                anchor = direction
            if pos == size:
                middle = p
        require(record["events"] == events and record["confirmations"] == 2 * size // stride
                and record["updates"] == 0 and math.isclose(record["middle"], middle, abs_tol=1e-12, rel_tol=0)
                and math.isclose(record["end"], p, abs_tol=1e-12, rel_tol=0), "Confirmation-only mismatch")
        hits = [t - size for t, d, _ in events if swap and t > size and d != start]
        results.append({"start": start, "swapped": swap, "corrupt": noisy, "alarms": len(events),
                        "first_delay": hits[0] if hits and parent._direction(middle, confidence) == start else None})
    return results


def _scores(directory):
    with gzip.open(directory / "paired_scores.jsonl.gz", "rt") as source:
        return list(map(json.loads, source))


def _merge(contract, records, baseline):
    """Reuse only unmodified baselines. Times for these three belong to the primary run."""
    require(len(contract["cases"]) == len(records) == len(baseline), "Incomplete marker cases")
    merged, paired = [], []
    for case, row, prior in zip(contract["cases"], records, baseline):
        require(row["sample_id"] == prior["sample_id"] and row["prior_characters"] == prior["prior_characters"]
                and set(row["conditions"]) == set(ARMS), "Different order, history or arms")
        original = prior["conditions"]
        values = {**{k: original[k] for k in parent.ARMS if k not in ARMS}, **row["conditions"]}
        current = {**row, "conditions": values}
        parent._check_case(case, current, contract)
        merged.append(current)
        if case["group"] == "iu_unseen":
            paired.append({**case, "conditions": {"adaptive": values["adaptive"], "original": original["adaptive"]}})
    return merged, interval(paired, "original", contract["config"])


def audit(directory, *, create=False, check_sources=True):
    primary = parent.audit(parent.REPORT, check_sources=check_sources)
    base = read(parent.REPORT / "plan.json")["contract"]
    plan = read(directory / "plan.json")
    contract, spec = plan["contract"], read(CONFIG)
    receipt, extra = read(directory / "complete.json"), read(directory / "diagnostic.json")
    cfg = contract["config"]
    require(parent._hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"]
            and spec == contract["diagnostic"] and spec["parent_contract"] == primary["contract_sha256"]
            and list(ARMS) == spec["arms"] and cfg == {**base["config"], "arms": list(ARMS)}, "Different plans")
    require(all(contract[k] == base[k] for k in base if k not in {"config", "sources"})
            and all(contract["sources"].get(k) == v for k, v in base["sources"].items()),
            "Different parent inputs or controls")
    markers = contract["markers"]
    require(markers["style_sha256"] == receipt["style_sha256"]
            and markers["hits"] + markers["background"] == cfg["rules"]["vocabulary"]
            and len(markers["bin_weights"]) == 2 and markers["bin_weights"][0] < 0 < markers["bin_weights"][1]
            and primary["unchanged_model_sha256"] == receipt["unchanged_model_sha256"], "Invalid marker profile")
    files = {"complete.json": extra["receipt_sha256"], "controls.json": extra["controls_sha256"],
             "paired_scores.jsonl.gz": receipt["scores_sha256"], "switches.json": receipt["switches_sha256"]}
    require(digest((parent.REPORT / "complete.json").read_bytes()) == contract["parent_receipt_sha256"],
            "Parent receipt differs")
    for path, sha in files.items():
        require(digest((directory / path).read_bytes()) == sha, "Changed diagnostic " + path)
    if check_sources:
        for path, sha in contract["sources"].items():
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    extra_sections = contract["additional_sections"]
    pairs = contract["section_hashes"] + extra_sections
    require(len(extra_sections) == spec["extra_pairs"] and all(set(p) == {"lexical", "joined"} and
            all(len(x) == 2 and all(map(parent._sha, x)) for x in p.values()) for p in extra_sections)
            and len({h for p in pairs for parts in p.values() for h in parts}) == 4 * len(pairs),
            "Repeated or incomplete sections")
    controls = read(directory / "controls.json")
    extra_config = {**cfg, "switches": {**cfg["switches"], "pairs": spec["extra_pairs"]}}
    checks = {"confirmation_only": check_controls(controls["confirmation_only"], cfg, spec)}
    for name in ("extra_reference", "extra_markers"):
        result, gates = summarize_switches(controls[name], extra_config)
        checks[name] = {"switches": result, "switch_gates": gates}
    scores, paired = _merge(contract, _scores(directory), _scores(parent.REPORT))
    report = parent.summarize(contract, scores, read(directory / "switches.json"))
    report["episodes"] = len(scores) * len(ARMS)
    report["reused_arms"] = [k for k in parent.ARMS if k not in ARMS]
    for group in parent.CONNECTORS:
        a, b = (s["groups"][group]["adaptive"] for s in (report, primary))
        report["adaptive_minus"][group]["original"] = {
            "delta": a["nonwhite"]["micro_f1"] - b["nonwhite"]["micro_f1"],
            "error_delta": a["hyphen"]["errors"] - b["hyphen"]["errors"],
            **(paired if group == "iu_unseen" else {})}
    report = {**receipt, **extra, **report, **checks}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed marker summary")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "diagnostic episodes, disjoint stimuli and feedback controls.",
          "Joint result on original panels", report["joint"])
