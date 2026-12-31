#!/usr/bin/env python3
"""Check public document decisions, intervention receipts and all frozen gates.

This runs without model weights, training vocabulary, raw text, label sequences
or a network connection. It cannot certify the original source annotations.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_active_cyrillic import aggregate, digest, f1, interval, read, require

REPORT = ROOT / "reports/document-rules-2026-12-31"
PARENT = ROOT / "reports/active-cyrillic-2026-12-13"
CONFIG = ROOT / "configs/document-rules-pilot.json"
ARMS = ("fitted", "lexical", "neutral", "reset", "immediate", "fixed", "adaptive")
CONNECTORS = ("iu_unseen", "iu_replay", "historical", "parliament", "parliament_dev")


def _hash(value):
    return digest(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _prob(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _count(value):
    return type(value) is int and value >= 0


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _check_case(case, row, contract):
    key, n, cfg = case["sample_id"], case["characters"], contract["config"]
    require(key == row["sample_id"] and set(row["conditions"]) == set(ARMS), "Missing or misordered case")
    require(_count(n) and n > 0 and _count(case["index"]) and all(_sha(case[k]) for k in (
        "sample_id", "source_sha256", "labels_sha256", "document_sha256")), "Malformed source receipt")
    require(_prob(row["before"]) and _prob(row["after"]) and _count(row["prior_characters"]),
            "Bad belief receipt")
    require((case["index"] == 0) == (row["prior_characters"] == 0), "Misplaced document reset")
    if not case["index"]:
        require(row["before"] == cfg["rules"]["prior"], "Incorrect document prior")
    targets, common = {}, None
    for name, result in row["conditions"].items():
        require(_count(result["elapsed_ns"]) and result["elapsed_ns"] > 0, "Invalid timing")
        require(("peak_bytes" in result) == (key in contract["memory_cases"])
                and _count(result.get("peak_bytes", 1)) and result.get("peak_bytes", 1) > 0, "Memory mismatch")
        require(_sha(result["prediction_sha256"]), "Missing prediction digest")
        for field in ("nonwhite", "hyphen"):
            counts = result[field]
            tp, fp, fn, size = (counts[k] for k in ("tp", "fp", "fn", "positions"))
            require(all(map(_count, (tp, fp, fn, size))) and tp + fp + fn <= size < n, "Impossible counts")
            require(targets.setdefault(field, (tp + fn, size)) == (tp + fn, size), "Different gold counts")
            if field == "hyphen":
                require(size % 2 == 0 and bool(size) == (case["group"] in CONNECTORS)
                        and all(counts[k] <= result["nonwhite"][k] for k in counts), "Broken hyphen subset")
            else:
                require(f1(**counts) == counts["f1"], "Incorrect F1")
        m, reads = result["metrics"], result["reads"]
        require(all(_count(v) for v in m.values()) and m["received_chars"] == n == m["committed_chars"]
                and 0 < m["max_window_chars_seen"] <= cfg["active"]["max_window_chars"]
                and 0 < m["commit_actions"] <= n and m["forced_splits"] <= m["commit_actions"]
                and m["model_calls"] >= m["acquire_calls"] >= m["deliberate_acquire_calls"] == len(reads)
                and m["wait_sum"] <= m["commit_actions"] * m["max_window_chars_seen"], "Bad episode accounting")
        if name == "immediate":
            require(not reads, "Immediate stream waited voluntarily")
        for e in reads:
            require(all(_count(e[k]) for k in ("received", "requested", "offset"))
                    and 0 < e["received"] <= e["requested"] <= max(cfg["active"]["action_chars"])
                    and 0 < e["offset"] < n and _prob(e["before"]) and _prob(e["after"])
                    and all(type(e[k]) is bool for k in ("internal", "was_error", "is_error", "final_error"))
                    and (e["was_error"] != e["is_error"]) == ((e["before"] >= .5) != (e["after"] >= .5)),
                    "Impossible focused observation")
            if name == "fixed":
                require(e["requested"] <= min(cfg["active"]["action_chars"]), "Invalid fixed read")
        if name in ("fitted", "lexical"):
            require("rule" not in result, "Baseline received document evidence")
            continue
        r = result["rule"]
        require(_count(r["rule_confirmations"]) and r["rule_confirmations"] == 0 and _prob(r["lexical_probability"])
                and all(_count(r[k]) for k in ("rule_words", "rule_updates", "rule_switches"))
                and r["rule_switches"] <= r["rule_updates"] <= r["rule_words"] <= n,
                "Invalid convention updates")
        if name == "neutral":
            require(r["lexical_probability"] == .5 and not r["rule_updates"], "Non-neutral ablation")
        if name in ("adaptive", "immediate", "fixed"):
            if common is None:
                common = r
            require(r["lexical_probability"] == row["after"] and r == common, "Chunk-dependent final belief")
            if r["rule_updates"] == 0:
                require(row["before"] == row["after"], "Belief changed without new evidence")


def _direction(probability, confidence):
    return "lexical" if probability >= confidence else "joined" if 1 - probability >= confidence else None


def summarize_switches(records, cfg):
    settings, limits = cfg["switches"], cfg["limits"]
    size = settings["section_chars"]
    threshold = cfg["rules"]["confidence"]
    require([(r["pair"], r["start"]) for r in records] ==
            [(i, s) for i in range(settings["pairs"]) for s in ("joined", "lexical")], "Mismatched switch pairs")
    output, gates = {}, {}
    for start, end in (("lexical", "joined"), ("joined", "lexical")):
        selected = [r for r in records if r["start"] == start]
        n = len(selected)
        result = {}
        for variant in ("stationary", "swapped", "no_hazard", "confirmed_hidden"):
            anchored = detections = incorrect = before = alarms = extra = 0
            latency = []
            for row in selected:
                observation = row[variant]
                events = observation["events"]
                confirmations = 2 * size // settings["confirmation_stride"] if variant == "confirmed_hidden" else 0
                require(_prob(observation["middle"]) and _prob(observation["end"]) and _count(observation["updates"])
                        and observation["updates"] <= 2 * size and _count(observation["confirmations"])
                        and observation["confirmations"] == confirmations
                        and len(events) <= observation["updates"] + confirmations, "Incorrect detector state")
                previous_offset, previous_direction = 0, None
                for pos, direction, source in events:
                    require(_count(pos) and 0 < pos <= 2 * size and pos % settings["delivery_chars"] == 0
                            and pos >= previous_offset
                            and direction in ("joined", "lexical") and direction != previous_direction
                            and (source == "text" or (source == "confirmation" and confirmations
                                                      and pos % settings["confirmation_stride"] == 0)),
                            "Invalid alarm direction, provenance or delivery")
                    previous_offset, previous_direction = pos, direction
                first = [e for e in events if e[0] <= size]
                for seen, value in ((first, observation["middle"]), (events, observation["end"])):
                    if seen:
                        require(_direction(value, threshold) in (None, seen[-1][1]), "Contradictory confident reversal")
                if variant == "swapped":
                    require(observation["middle"] == row["stationary"]["middle"]
                            and first == [e for e in row["stationary"]["events"] if e[0] <= size],
                            "Different shared prefix")
                initial = _direction(observation["middle"], threshold) == start
                anchored += initial
                calls = [(t, d) for t, d, _ in events if t > size]
                hits = [t - size for t, d in calls if d == end]
                incorrect += sum(d != end for _, d in calls)
                alarms += bool(events)
                before += any(t <= size for t, _, _ in events)
                if initial and hits:
                    latency.append(hits[0])
                    detections += 1
                extra += len(calls) - int(initial and bool(hits))
            result[variant] = {"cases": n, "anchored_at_switch": anchored,
                               "cases_with_alarm": alarms, "early_alarm_cases": before,
                               "reversals_after_midpoint": detections, "no_detect": n - detections,
                               "wrong_direction_events": incorrect, "extra_events": extra,
                               "median_delay_if_detected": median(latency) if latency else None,
                               "within_delay": sum(t <= limits["switch_delay_chars"] for t in latency)}
        # Same text, two targets. Withholding the rule signal makes a hidden
        # reversal indistinguishable from a false positive on the stable input.
        result["hidden_without_signal_detected"] = result["stationary"]["reversals_after_midpoint"]
        result["style_only_false_alarm_cases"] = result["swapped"]["cases_with_alarm"]
        active = result["swapped"]
        gates[start + "_to_" + end] = (active["reversals_after_midpoint"] / n >= limits["switch_detection"]
            and active["median_delay_if_detected"] is not None
            and active["median_delay_if_detected"] <= limits["switch_delay_chars"])
        gates["stable_" + start] = result["stationary"]["cases_with_alarm"] / n <= limits["switch_false_alarm"]
        output[start] = result
    return output, gates


def summarize(contract, scores, records):
    cfg = contract["config"]
    rows = [{**case, **row} for case, row in zip(contract["cases"], scores)]
    groups = {g: [r for r in rows if r["group"] == g] for g in cfg["expected_cases"]}
    table = {g: {m: aggregate(cases, m) for m in ARMS} for g, cases in groups.items()}
    comparisons = {}
    for group in CONNECTORS:
        ref = table[group]
        comparisons[group] = {}
        for name in ARMS[:-1]:
            delta = ref["adaptive"]["nonwhite"]["micro_f1"] - ref[name]["nonwhite"]["micro_f1"]
            changes = sum(r["conditions"]["adaptive"]["prediction_sha256"] !=
                          r["conditions"][name]["prediction_sha256"] for r in groups[group])
            entry = {"delta": delta, "changed": changes, "error_delta":
                     ref["adaptive"]["hyphen"]["errors"] - ref[name]["hyphen"]["errors"]}
            if group.startswith("iu_"):
                entry.update(interval(groups[group], name, cfg))
            comparisons[group][name] = entry
    def unchanged(row):
        return len({v["prediction_sha256"] for v in row["conditions"].values()}) == 1
    same = {g: sum(map(unchanged, groups[g])) for g in ("en", "ja", "zh", "other")}
    belief = {}
    for group in CONNECTORS:
        cases = groups[group]
        belief[group] = {"with_history": sum(bool(r["prior_characters"]) for r in cases),
                         "updated": sum(r["conditions"]["adaptive"]["rule"]["rule_updates"] > 0 for r in cases),
                         "reversals": sum(r["conditions"]["adaptive"]["rule"]["rule_switches"] for r in cases),
                         "end_confidence": dict(Counter(_direction(r["after"], cfg["rules"]["confidence"]) or
                                                        "uncertain" for r in cases))}
    contrasts, limits = comparisons["iu_unseen"], cfg["limits"]
    active, immediate = (table["iu_unseen"][m] for m in ("adaptive", "immediate"))
    gates = {"memory_over_reset": contrasts["reset"]["paired_95_percent"][0] > 0
                                and contrasts["reset"]["error_delta"] < 0,
             "iu_retention": contrasts["lexical"]["delta"] >= -limits["retention_loss"],
             "parliament_retention": comparisons["parliament"]["fitted"]["delta"] >= -limits["retention_loss"],
             "parliament_dev_retention": comparisons["parliament_dev"]["fitted"]["delta"] >= -limits["retention_loss"],
             "off_script": all(same[g] == len(groups[g]) for g in ("en", "ja", "zh")),
             "wait": active["mean_wait"] - immediate["mean_wait"] <= limits["wait_increase"],
             "time": active["median_ms"] <= immediate["median_ms"] * limits["time_ratio"],
             "traced_peak": active["median_peak_bytes"] <= immediate["median_peak_bytes"] * limits["memory_ratio"]}
    switches, switch_gates = summarize_switches(records, cfg)
    return {"cases": len(rows), "episodes": len(rows) * len(ARMS), "groups": table,
            "all_arms_identical": same, "rule_state": belief, "adaptive_minus": comparisons, "gates": gates,
            "switches": switches, "switch_gates": switch_gates, "joint": all(gates.values()) and all(switch_gates.values())}


def _reproduced(scores):
    with gzip.open(PARENT / "paired_scores.jsonl.gz", "rt") as source:
        parent = {r["sample_id"]: r["conditions"]["adaptive"] for r in map(json.loads, source)}
    diagnostic = {r["sample_id"]: r["conditions"]["adaptive"] for r in read(PARENT / "fitted_lookahead.json")["pairs"]}
    count = Counter()
    for row in scores:
        for name, data in (("fitted", diagnostic), ("lexical", parent)):
            ref = data.get(row["sample_id"])
            if ref:
                require(all(ref[k] == row["conditions"][name][k] for k in
                            ("prediction_sha256", "nonwhite", "hyphen", "metrics", "reads")), "Changed parent result")
                count[name] += 1
    require(count["fitted"] == len(diagnostic), "Incomplete prior control replay")
    return dict(count)


def audit(directory, *, create=False, check_sources=True):
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, cfg = plan["contract"], plan["contract"]["config"]
    require(_hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"], "Different contract")
    require(cfg == read(CONFIG) and cfg["arms"] == list(ARMS), "Changed protocol")
    parent = read(PARENT / "plan.json")
    prior = read(PARENT / "complete.json")
    require(_hash(parent["contract"]) == parent["contract_sha256"] == cfg["parent_contract"]
            == prior["contract_sha256"], "Parent mismatch")
    require(receipt["unchanged_model_sha256"] == prior["model_sha256"] and
            contract["inputs"]["training_sha256"] == parent["contract"]["train_sha256"],
            "Different parent model or training set")
    sections = contract["section_hashes"]
    require(len(sections) == cfg["switches"]["pairs"] and all(
        set(pair) == {"lexical", "joined"} and all(len(part) == 2 and all(map(_sha, part))
        for part in pair.values()) for pair in sections), "Incomplete switch panel")
    require(len({x for p in sections for a in p.values() for x in a}) == 4 * len(sections),
            "Repeated switch section")
    require(digest((ROOT / "configs/document-rule-sources.json").read_bytes()) == cfg["sources_sha256"],
            "Changed source manifest")
    require(receipt["style_sha256"] == contract["inputs"]["style_sha256"], "Style profile changed")
    files = {**cfg["pinned"], **(contract["sources"] if check_sources else {})}
    for path, expected in files.items():
        require(digest((ROOT / path).read_bytes()) == expected, "Source mismatch " + path)
    require(digest((PARENT / "paired_scores.jsonl.gz").read_bytes()) == prior["paired_sha256"],
            "Changed parent scores")
    payload = (directory / "paired_scores.jsonl.gz").read_bytes()
    require(digest(payload) == receipt["scores_sha256"], "Changed score archive")
    require(digest((directory / "switches.json").read_bytes()) == receipt["switches_sha256"], "Changed switch results")
    scores = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    cases = contract["cases"]
    require(len({c["sample_id"] for c in cases}) == len(cases) == len(scores) and
            Counter(c["group"] for c in cases) == cfg["expected_cases"], "Cases differ")
    require(contract["memory_cases"] == [r["sample_id"] for r in cases
                                         if r["group"] == "iu_unseen"][:cfg["memory_pairs"]], "Memory panel differs")
    for case, row in zip(cases, scores):
        _check_case(case, row, contract)
    report = {**receipt, "reproduced": _reproduced(scores), **summarize(contract, scores, read(directory / "switches.json"))}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed decision summary")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true", help="Write summary once after completion")
    parser.add_argument("--scores-only", action="store_true", help="Permit future numerical source changes")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "episodes and", 2 * read(CONFIG)["switches"]["pairs"],
          "paired transitions. Joint result", report["joint"])
