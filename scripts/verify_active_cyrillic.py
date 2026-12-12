#!/usr/bin/env python3
"""Audit archived paired decisions or summarize one completed local run."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/active-cyrillic-2026-12-13"
MODES = ("full", "fitted", "immediate", "fixed", "adaptive")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_text())


def f1(tp, fp, fn, **_):
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 1.0


def check_case(case, row, contract):
    key, n = case["sample_id"], case["characters"]
    cfg = contract["config"]
    require(row["sample_id"] == key and set(row["conditions"]) == set(MODES), "Incomplete pair")
    targets = {}
    for name, outcome in row["conditions"].items():
        require(type(outcome["elapsed_ns"]) is int and outcome["elapsed_ns"] > 0, "Invalid timing")
        require(("peak_bytes" in outcome) == (key in contract["memory_cases"])
                and outcome.get("peak_bytes", 1) > 0, "Wrong memory subset")
        for field in ("nonwhite", "hyphen"):
            stats = outcome[field]
            tp, fp, fn, size = [stats[k] for k in ("tp", "fp", "fn", "positions")]
            require(all(type(k) is int and k >= 0 for k in (tp, fp, fn, size))
                    and tp + fp + fn <= size < n, "Impossible counts")
            require(targets.setdefault(field, (tp + fn, size)) == (tp + fn, size), "Target mismatch")
            if field == "nonwhite":
                require(f1(**stats) == stats["f1"], "F1 mismatch")
            else:
                require(size % 2 == 0 and bool(size) == case["group"].endswith("_hyphen")
                        and all(stats[k] <= outcome["nonwhite"][k] for k in stats), "Invalid connector subset")
        if name == "full":
            continue
        m = outcome["metrics"]
        require(n == m["received_chars"] == m["committed_chars"]
                and 0 < m["max_window_chars_seen"] <= cfg["active"]["max_window_chars"]
                and 0 < m["commit_actions"] <= n and m["wait_sum"] >= 0
                and m["model_calls"] >= m["acquire_calls"] >= m["deliberate_acquire_calls"]
                and len(outcome["reads"]) == m["deliberate_acquire_calls"], "Bad session accounting")
        require(name in ("fixed", "adaptive") or not outcome["reads"], "Unexpected read in control")
        for event in outcome["reads"]:
            require(0 < event["received"] <= event["requested"] <= max(cfg["active"]["action_chars"])
                    and 0 < event["offset"] < n and 0 <= event["before"] <= 1 and 0 <= event["after"] <= 1
                    and (event["was_error"] != event["is_error"]) ==
                    ((event["before"] >= .5) != (event["after"] >= .5)), "Invalid read")


def aggregate(rows, name):
    values = [r["conditions"][name] for r in rows]
    cell = {"samples": len(values), "median_ms": median(r["elapsed_ns"] for r in values) / 1e6,
            "total_seconds": sum(r["elapsed_ns"] for r in values) / 1e9}
    for field in ("nonwhite", "hyphen"):
        counts = {k: sum(r[field][k] for r in values) for k in ("tp", "fp", "fn", "positions")}
        cell[field] = {**counts, "errors": counts["fp"] + counts["fn"],
                       "micro_f1": f1(**counts) if counts["positions"] else None}
    peaks = [r["peak_bytes"] for r in values if "peak_bytes" in r]
    if peaks:
        cell.update(memory_samples=len(peaks), median_peak_bytes=median(peaks))
    if name != "full":
        totals = {k: sum(r["metrics"][k] for r in values) for k in
                  ("model_calls", "acquire_calls", "wait_sum", "commit_actions", "forced_splits")}
        events = [e for r in values for e in r["reads"]]
        cell.update(**totals, mean_wait=totals["wait_sum"] / totals["commit_actions"],
                    read_cases=sum(bool(r["reads"]) for r in values), reads=len(events),
                    requested=sum(e["requested"] for e in events), received=sum(e["received"] for e in events),
                    requested_sizes=dict(Counter(str(e["requested"]) for e in events)),
                    truncated=sum(e["received"] < e["requested"] for e in events),
                    corrected=sum(e["was_error"] and not e["is_error"] for e in events),
                    harmed=sum(not e["was_error"] and e["is_error"] for e in events))
    return cell


def interval(rows, control, cfg):
    documents = sorted({r["document_sha256"] for r in rows})
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(len(documents), size=(cfg["bootstrap_samples"], len(documents)))
    def scores(name):
        counts = np.zeros((len(documents), 3), dtype=np.int64)
        for row in rows:
            stats = row["conditions"][name]["nonwhite"]
            counts[documents.index(row["document_sha256"])] += [stats[k] for k in ("tp", "fp", "fn")]
        tp, fp, fn = counts[draws].sum(axis=1).T
        denominator = 2 * tp + fp + fn
        return np.divide(2 * tp, denominator, out=np.ones(len(draws)), where=denominator != 0)
    return {"documents": len(documents), "paired_95_percent": np.quantile(
        scores("adaptive") - scores(control), [.025, .975]).tolist()}


def summary(contract, scores):
    cfg = contract["config"]
    rows = [{**case, **row} for case, row in zip(contract["cases"], scores)]
    groups = {g: [r for r in rows if r["group"] == g] for g in cfg["expected"]}
    groups["iu"] = groups["iu_hyphen"] + groups["iu_other"]
    results = {g: {name: aggregate(cases, name) for name in MODES} for g, cases in groups.items()}
    comparisons = {}
    for g in ("iu_hyphen", "iu"):
        primary = results[g]["adaptive"]
        comparisons[g] = {}
        for control in ("fitted", "immediate", "fixed"):
            reference = results[g][control]
            comparisons[g][control] = {**interval(groups[g], control, cfg),
                "delta": primary["nonwhite"]["micro_f1"] - reference["nonwhite"]["micro_f1"],
                "hyphen_error_delta": primary["hyphen"]["errors"] - reference["hyphen"]["errors"],
                "changed_predictions": sum(r["conditions"]["adaptive"]["prediction_sha256"] !=
                                           r["conditions"][control]["prediction_sha256"] for r in groups[g])}
    pair = comparisons["iu_hyphen"]["immediate"]
    off_script = [r for r in rows if r["group"] in ("en", "ja", "zh")]
    same = sum(len({r["conditions"][m]["prediction_sha256"] for m in MODES[1:]}) == 1 for r in off_script)
    limits = cfg["limits"]
    target, ref = (results["iu_hyphen"][name] for name in ("adaptive", "immediate"))
    parliament = results["parliament_hyphen"]
    gates = {"paired_gain": pair["paired_95_percent"][0] > 0 and pair["delta"] > 0,
             "fewer_hyphen_errors": pair["hyphen_error_delta"] < 0,
             "iu_vs_fitted": comparisons["iu"]["fitted"]["delta"] >= 0,
             "parliament_vs_fitted": parliament["adaptive"]["nonwhite"]["micro_f1"] >=
                                     parliament["fitted"]["nonwhite"]["micro_f1"] - limits["parliament_loss"],
             "off_script": same == len(off_script),
             "wait": target["mean_wait"] - ref["mean_wait"] <= limits["wait_increase_chars"],
             "wall": target["median_ms"] <= limits["wall_ratio"] * ref["median_ms"],
             "memory": target["median_peak_bytes"] <= limits["traced_peak_ratio"] * ref["median_peak_bytes"]}
    return {"cases": len(rows), "evaluations": len(rows) * len(MODES), "same_off_script": same,
            "groups": results, "adaptive_minus": comparisons, "gates": gates, "joint": all(gates.values())}


def audit(directory, *, create=False, check_sources=True):
    plan = read(directory / "plan.json")
    receipt = read(directory / "complete.json")
    contract = plan["contract"]
    cfg = contract["config"]
    raw = json.dumps(contract, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    require(digest(raw) == plan["contract_sha256"] == receipt["contract_sha256"], "Contract differs")
    require(cfg == read(ROOT / "configs/active-cyrillic-pilot.json") and contract["modes"] == list(MODES),
            "Unexpected study configuration")
    require(read(ROOT / "reports/cyrillic-adapter-2026-12-13/plan.json")["contract_sha256"] == cfg["parent_contract"],
            "Parent study mismatch")
    if check_sources:
        for path, expected in {**contract["sources"], **cfg["input_sha256"]}.items():
            require(digest((ROOT / path).read_bytes()) == expected, "Changed source " + path)
    payload = (directory / "paired_scores.jsonl.gz").read_bytes()
    require(digest(payload) == receipt["paired_sha256"], "Changed paired scores")
    scores = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    cases = contract["cases"]
    require(Counter(r["group"] for r in cases) == cfg["expected"] and
            len({r["sample_id"] for r in cases}) == len(cases) == len(scores), "Wrong evaluation population")
    require(contract["memory_cases"] == [r["sample_id"] for r in cases
                                         if r["group"] == "iu_hyphen"][:cfg["memory_cases"]], "Changed peak subset")
    for case, row in zip(cases, scores):
        check_case(case, row, contract)
    report = {**receipt, **summary(contract, scores)}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Summary does not match the paired scores")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true", help="Write a new summary once")
    parser.add_argument("--scores-only", action="store_true", help="Skip source hashes at later revisions")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["evaluations"], "evaluations. Joint result", report["joint"])
