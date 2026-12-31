#!/usr/bin/env python3
"""Verify the frozen public receipts without accessing a model or private text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_document_markers as markers
from scripts.verify_document_markers import parent, read, require, digest, interval, _scores
from scripts.verify_document_rules import _count, _hash, _prob, _sha, aggregate, f1

REPORT = ROOT / "reports/local-meaning-2026-12-31"
CONFIG = ROOT / "configs/local-meaning-pilot.json"
PRIMARY = ("iu_new_document", "iu_shared_document")
CONTROL = ("en", "ja", "zh", "other")
REFERENCE = ("marker", "lexical", "fitted")
ROLES = {"route", "named_unit", "range", "grammatical_unit", "paired_roles", "paired_types",
         "joint_modifier", "compound", "number_suffix", "identifier", "two_capitals", "repeated",
         "unknown", "unresolved", "truncated"}


def _local(arm, score, active):
    counts = score["relations"]
    require(set(counts) <= ROLES and all(len(v) == 4 and all(map(_count, v)) for v in counts.values()),
            "Malformed relation counts")
    for size, gold, cut, errors in counts.values():
        hits = gold + cut - errors
        require(hits % 2 == 0 and 0 <= hits // 2 <= min(gold, cut) and hits // 2 + errors <= size,
                "Impossible relation counts")
    h = score["hyphen"]
    require([sum(v[i] for v in counts.values()) for i in range(4)] ==
            [h["positions"], h["tp"] + h["fn"], h["tp"] + h["fp"], h["fp"] + h["fn"]],
            "Missing or duplicated connector decisions")
    require(len(score["prices"]) == len(score["reads"]), "Missing acquisition prices")
    for event, price in zip(score["reads"], score["prices"]):
        risk, residual, gain, phase, surprise, total = price
        require(all(_prob(x) for x in (risk, residual, gain, phase, surprise))
                and residual <= risk + 1e-12 and gain <= math.log(2) + 1e-12, "Invalid modeled uncertainty")
        drive = active["epistemic_weight"] * (1 + active["phase_gain"] * phase + active["surprise_gain"] * surprise)
        cost = active["call_cost"] + active["char_cost"] * event["requested"]
        require(math.isclose(total, residual + cost - drive * gain, rel_tol=0, abs_tol=1e-12),
                "Incorrect acquisition price")
        if arm == "fixed":
            require(event["requested"] <= min(active["action_chars"]), "Long fixed request")
        else:
            require(residual < risk and total < risk, "Adaptive purchase without positive value")


def check_case(case, row, contract, *, common_arm="marker", separate=("reset",), initial=.5):
    cfg, active = contract["config"], contract["active"]
    n, key = case["characters"], case["sample_id"]
    require(row["sample_id"] == key and set(row["conditions"]) == set(cfg["arms"]), "Incomplete pair")
    require(all(_sha(case[k]) for k in ("source_sha256", "labels_sha256", "sample_id", "document_sha256"))
            and _count(n) and 1 < n <= cfg["max_chars"] and _count(case["index"]), "Invalid sample")
    require(_prob(row["before"]) and _prob(row["after"]) and _count(row["prior_characters"])
            and (case["index"] == 0) == (row["prior_characters"] == 0)
            and (case["index"] or row["before"] == initial), "Bad prior evidence")
    targets = {}
    common = row["conditions"][common_arm]["rule"]
    for arm, score in row["conditions"].items():
        require(_sha(score["prediction_sha256"]) and _count(score["elapsed_ns"]) and score["elapsed_ns"]
                and ("peak_bytes" in score) == (key in contract["memory_cases"])
                and _count(score.get("peak_bytes", 1)) and score.get("peak_bytes", 1), "Invalid cost record")
        for field in ("hyphen", "nonwhite"):
            counts = score[field]
            tp, fp, fn, size = (counts[k] for k in ("tp", "fp", "fn", "positions"))
            require(all(map(_count, (tp, fp, fn, size))) and tp + fp + fn <= size < n
                    and targets.setdefault(field, (tp + fn, size)) == (tp + fn, size), "Different gold counts")
            if field == "hyphen":
                require(size % 2 == 0 and bool(size) == (case["group"] not in CONTROL)
                        and all(counts[k] <= score["nonwhite"][k] for k in counts), "Invalid connector counts")
            else:
                require(f1(**counts) == counts["f1"], "Incorrect F1")
        m, reads = score["metrics"], score["reads"]
        require(all(map(_count, m.values())) and m["received_chars"] == n == m["committed_chars"]
                and 0 < m["max_window_chars_seen"] <= active["max_window_chars"]
                and 0 < m["commit_actions"] <= n and m["forced_splits"] <= m["commit_actions"]
                and m["model_calls"] >= m["acquire_calls"] >= m["deliberate_acquire_calls"] == len(reads)
                and m["wait_sum"] <= m["commit_actions"] * m["max_window_chars_seen"], "Bad episode accounting")
        require(arm != "immediate" or not reads, "Immediate stream made optional purchases")
        for e in reads:
            require(all(_count(e[k]) for k in ("received", "requested", "offset"))
                    and 0 < e["received"] <= e["requested"] <= max(active["action_chars"])
                    and 0 < e["offset"] < n and _prob(e["before"]) and _prob(e["after"])
                    and all(type(e[k]) is bool for k in ("internal", "was_error", "is_error", "final_error"))
                    and (e["was_error"] != e["is_error"]) == ((e["before"] >= .5) != (e["after"] >= .5)),
                    "Impossible focused observation")
        if arm in ("lexical", "fitted"):
            require("rule" not in score, "Unexpected document evidence")
            continue
        r = score["rule"]
        require(_count(r["rule_confirmations"]) and r["rule_confirmations"] == 0 and _prob(r["lexical_probability"])
                and all(_count(r[k]) for k in ("rule_words", "rule_updates", "rule_switches"))
                and r["rule_switches"] <= r["rule_updates"] <= r["rule_words"] <= n, "Bad style update")
        if arm not in separate:
            require(r == common and r["lexical_probability"] == row["after"] and
                    (r["rule_updates"] or row["before"] == row["after"]), "Chunk-dependent final belief")
        if arm not in REFERENCE:
            _local(arm, score, active)


def _relations(rows, arm):
    totals = defaultdict(Counter)
    for row in rows:
        for name, counts in row["conditions"][arm]["relations"].items():
            totals[name].update(dict(zip(("positions", "target_cuts", "cuts", "errors"), counts)))
    return {k: dict(v) for k, v in totals.items()}


def _difference(rows, stats, control, cfg):
    a, b = stats["adaptive"], stats[control]
    return {**interval(rows, control, cfg), "delta": a["nonwhite"]["micro_f1"] - b["nonwhite"]["micro_f1"],
            "hyphen_error_delta": a["hyphen"]["errors"] - b["hyphen"]["errors"],
            "changed_predictions": sum(r["conditions"]["adaptive"]["prediction_sha256"] !=
                                       r["conditions"][control]["prediction_sha256"] for r in rows)}


def _read_effects(rows, arm):
    """Compare first pre-read action and final output once per focused gap."""
    counts = dict(calls=0, unique_gaps=0, initial_errors=0, final_errors=0,
                  corrected=0, harmed=0, unresolved_punctuation=0, nonpositive_prices=0)
    modeled_value = 0.
    for row in rows:
        score = row["conditions"][arm]
        first = {}
        for event, price in zip(score["reads"], score["prices"]):
            key = event["offset"]
            original = first.setdefault(key, event)
            require(original["internal"] == event["internal"]
                    and original["final_error"] == event["final_error"]
                    and ((original["before"] >= .5) != original["was_error"]) ==
                        ((event["before"] >= .5) != event["was_error"]), "Inconsistent read history")
            counts["calls"] += 1
            counts["nonpositive_prices"] += int(price[0] <= price[-1])
            modeled_value += price[0] - price[-1]
        for event in first.values():
            before, after = event["was_error"], event["final_error"]
            counts["unique_gaps"] += 1
            counts["initial_errors"] += int(before)
            counts["final_errors"] += int(after)
            counts["corrected"] += int(before and not after)
            counts["harmed"] += int(after and not before)
            counts["unresolved_punctuation"] += int(not event["internal"])
    return {**counts, "modeled_advantage_sum": modeled_value}


def summarize(contract, scores):
    cfg = contract["config"]
    rows = [{**case, **row} for case, row in zip(contract["cases"], scores)]
    groups = {g: [r for r in rows if r["group"] == g] for g in cfg["expected_cases"]}
    groups["iu_added"] = [r for r in rows if r["group"] in PRIMARY]
    results = {g: {a: aggregate(cases, a) for a in cfg["arms"]} for g, cases in groups.items()}
    paired = {g: {a: _difference(groups[g], results[g], a, cfg) for a in cfg["arms"] if a != "adaptive"}
              for g in ("iu_added", *PRIMARY, "iu_unseen", "iu_replay")}
    same = {g: sum(len({v["prediction_sha256"] for v in r["conditions"].values()}) == 1
                   for r in groups[g]) for g in CONTROL}
    limits, primary = cfg["limits"], results["iu_added"]
    a, fixed, ref = (primary[k] for k in ("adaptive", "fixed", "immediate"))
    gates = {}
    for control in ("marker", "lexical", "surface", "immediate"):
        diff = paired["iu_added"][control]
        gates["gain_vs_" + control] = diff["delta"] > 0 and diff["paired_95_percent"][0] > 0
        gates["fewer_errors_vs_" + control] = diff["hyphen_error_delta"] < 0
    gates.update(new_documents=paired["iu_new_document"]["marker"]["delta"] >= 0,
                 fewer_reads=a["reads"] < fixed["reads"],
                 fixed_accuracy=paired["iu_added"]["fixed"]["delta"] >= -limits["retention_loss"],
                 control_identity=all(n == len(groups[g]) for g, n in same.items()),
                 wait=a["mean_wait"] - ref["mean_wait"] <= limits["wait_increase"],
                 wall=a["median_ms"] <= ref["median_ms"] * limits["time_ratio"],
                 memory=a["median_peak_bytes"] <= ref["median_peak_bytes"] * limits["memory_ratio"])
    for g in ("parliament", "parliament_dev"):
        gates[g] = (results[g]["adaptive"]["nonwhite"]["micro_f1"]
                    >= results[g]["fitted"]["nonwhite"]["micro_f1"] - limits["retention_loss"])
    return {"cases": len(rows), "episodes": len(rows) * len(cfg["arms"]),
            "allocation_replays": len(contract["memory_cases"]) * len(cfg["arms"]),
            "groups": results, "adaptive_minus": paired, "identical": same,
            "relations": {g: _relations(cases, "adaptive") for g, cases in groups.items() if g not in CONTROL},
            "read_effects": {g: {a: _read_effects(cases, a) for a in ("fixed", "adaptive")}
                             for g, cases in groups.items() if g not in CONTROL},
            "gates": gates, "joint": all(gates.values())}


def _check_plan(plan, marker_plan, marker_info, check_sources):
    contract, spec = plan["contract"], read(CONFIG)
    require(_hash(contract) == plan["contract_sha256"] and spec == contract["config"]
            and plan["contract_sha256"] == "30985b713cda229a46c45fa001d657167436a92afab0781a40973dc292f9c886",
            "Different frozen plan")
    require(marker_info["contract_sha256"] == spec["marker_contract"]
            and marker_info["receipt_sha256"] == spec["marker_receipt"]
            and contract["markers"] == marker_plan["markers"]
            and contract["active"] == marker_plan["config"]["active"], "Prior study changed")
    for path, sha in contract["sources"].items():
        if check_sources or path.startswith("configs/"):
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    for name, sha in zip(("retention-guard-2026-11-01", "cyrillic-adapter-2026-12-13"), spec["earlier_plans"]):
        require(digest((ROOT / "reports" / name / "plan.json").read_bytes()) == sha, "Prior exclusion plan changed")
    cases = contract["cases"]
    require(len({c["sample_id"] for c in cases}) == len(cases)
            and Counter(c["group"] for c in cases) == spec["expected_cases"], "Unexpected case inventory")
    require(contract["memory_cases"] == [r["sample_id"] for r in cases if r["group"] in PRIMARY][:spec["memory_pairs"]],
            "Incorrect memory subset")
    by_id = {c["sample_id"]: c for c in cases}
    require(all(by_id.get(r["sample_id"]) == r for r in marker_plan["cases"]), "Original panel changed")
    groups = {g: {r["document_sha256"] for r in cases if r["group"] == g} for g in PRIMARY}
    require(not groups[PRIMARY[0]] & groups[PRIMARY[1]], "New and shared documents overlap")
    training = read(ROOT / "configs/meaning-examples.json")
    profiles = contract["profiles"]
    for name, p in profiles.items():
        require(p["surface_only"] == (name == "surface")
                and p["completions_sha256"] == profiles["adaptive"]["completions_sha256"]
                and p["internal_rate"] == profiles["adaptive"]["internal_rate"]
                and [sum(v[i] for v in p["counts"].values()) for i in range(2)] ==
                    [len(training[k]) for k in ("joined", "split")], "Mismatched profile controls")
    require(profiles["authored"]["roles_sha256"] == profiles["surface"]["roles_sha256"]
            and profiles["authored"]["entries"] < profiles["adaptive"]["entries"], "Unexpected lexicons")


def _compare(reference, current, arm):
    expected = reference["conditions"]["adaptive" if arm == "marker" else arm]
    received = current["conditions"][arm]
    require(all(expected[k] == received[k] for k in expected if k not in ("elapsed_ns", "peak_bytes")),
            "Different archived " + arm + " predictions, evidence or reads")
    if arm == "marker":
        require(all(reference[k] == current[k] for k in ("prior_characters", "before", "after")),
                "Different marker prefix")


def audit(directory=REPORT, *, create=False, check_sources=True):
    marker = markers.audit(markers.REPORT, check_sources=check_sources)
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    _check_plan(plan, read(markers.REPORT / "plan.json")["contract"], marker, check_sources)
    require(receipt["contract_sha256"] == plan["contract_sha256"]
            and receipt["unchanged_model_sha256"] == marker["unchanged_model_sha256"]
            and read(directory / "attempt.json") == {"contract_sha256": plan["contract_sha256"]},
            "Mismatched model or plan receipt")
    require(digest((directory / "paired_scores.jsonl.gz").read_bytes()) == receipt["scores_sha256"],
            "Changed scores")
    contract, scores = plan["contract"], _scores(directory)
    require(len(scores) == len(contract["cases"]), "Incomplete experiment")
    studies = [{row["sample_id"]: row for row in _scores(folder)} for folder in (parent.REPORT, markers.REPORT)]
    reproduced = Counter()
    for case, row in zip(contract["cases"], scores):
        check_case(case, row, contract)
        if case["sample_id"] in studies[0]:
            for arm in REFERENCE:
                _compare(studies[int(arm == "marker")][case["sample_id"]], row, arm)
                reproduced[arm] += 1
    require(all(reproduced[arm] == len(studies[0]) for arm in REFERENCE), "Missing reference replay")
    report = {**receipt, "reproduced": dict(reproduced), **summarize(contract, scores)}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "episodes. Joint criteria", report["joint"])


if __name__ == "__main__":
    main()
