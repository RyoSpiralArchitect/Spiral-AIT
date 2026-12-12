#!/usr/bin/env python3
"""Recompute Cyrillic study metrics and decisions from public receipts only.

Run at the study revision. No local checkpoints, corpus, downloads, or model
imports are required. This verifies score arithmetic and consistency, not the
truth of the underlying annotations or unpublished model outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "reports/cyrillic-adapter-2026-12-13"
PREVIOUS = ROOT / "reports/retention-guard-2026-11-01/paired_scores.jsonl"
ORIGINAL = "pre_adaptation"
REPLAY = ("historical_rehearsal", "priority_replay")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    check(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), f"Expected {a}, got {b}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def members(method):
    return [method + "_seed_" + str(s) for s in (5042, 101)] if method in REPLAY else [method]


def verify_cell(rows, name, expected):
    scores = [row["conditions"][name] for row in rows]
    for key in ("nonwhitespace", "boundary"):
        values = [s[key] for s in scores]
        for v in values:
            denominator = 2 * v["tp"] + v["fp"] + v["fn"]
            close(v["f1"], 2 * v["tp"] / denominator if denominator else 1.0)
        total = {k: sum(v[k] for v in values) for k in ("tp", "fp", "fn", "positions")}
        check(all(expected[key][k] == x for k, x in total.items()), "Pooled count mismatch")
        denominator = 2 * total["tp"] + total["fp"] + total["fn"]
        close(expected[key]["micro_f1"], 2 * total["tp"] / denominator if denominator else 1.0)
        close(expected[key]["macro_f1"], mean(v["f1"] for v in values))
    check(len(rows) == expected["samples"] and sum(r["characters"] for r in rows) == expected["characters"],
          "Sample or character count mismatch")
    close(expected["median_inference_ms"], median(s["inference_ms"] for s in scores))
    if name == "fitted_policy":
        check(Counter(s["policy"] for s in scores) == expected["policies"], "Policy counts differ")
    cal = [s["calibration"] for s in scores]
    target = expected["calibration"]
    size = sum(v["positions"] for v in cal)
    check(size == target["positions"] == expected["boundary"]["positions"], "Calibration size mismatch")
    close(target["brier"], sum(v["squared_error_sum"] for v in cal) / size)
    close(target["nll"], sum(v["negative_log_likelihood_sum"] for v in cal) / size)
    check([sum(v["bin_counts"][i] for v in cal) for i in range(10)] == target["bin_counts"], "Bin mismatch")
    close(target["ece"], sum(abs(sum(v["bin_probability_sums"][i] - v["bin_label_sums"][i]
                                      for v in cal)) for i in range(10)) / size)


def verify_intervals(rows, cfg, expected):
    """Use document multiplicities instead of the study's per-draw indexing."""
    docs = sorted({row["document_group"] for row in rows})
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(len(docs), size=(cfg["samples"], len(docs)))
    multiplicity = np.array([np.bincount(draw, minlength=len(docs)) for draw in draws])
    weights = np.vstack([np.ones(len(docs), dtype=int), multiplicity])
    estimates = {}
    for name in rows[0]["conditions"]:
        counts = np.zeros((len(docs), 3), dtype=int)
        for row in rows:
            result = row["conditions"][name]["nonwhitespace"]
            counts[docs.index(row["document_group"])] += [result["tp"], result["fp"], result["fn"]]
        tp, fp, fn = (weights @ counts).T
        denominator = 2 * tp + fp + fn
        estimates[name] = np.where(denominator, 2 * tp / np.maximum(1, denominator), 1.0)
    for pair, interval in expected.items():
        left, right = pair.split("_vs_")
        a, b = [np.mean([estimates[n] for n in members(method)], axis=0) for method in (left, right)]
        diff = a - b
        check(interval["document_groups"] == len(docs), "Document count mismatch")
        close(diff[0], interval["delta"])
        for actual, reference in zip(np.percentile(diff[1:], [2.5, 97.5]), interval["paired_95_percent"]):
            close(actual, reference)


def verify_gates(summary, groups, cfg):
    def value(method, group):
        metric = ("nonwhitespace", "micro_f1") if group.endswith("/uk") else ("boundary", "macro_f1")
        return mean(summary["conditions"][n][group][metric[0]][metric[1]] for n in members(method))

    for method in ("transfer", "fitted"):
        unchanged = summary["unchanged"][method]
        protected = [r for rows in groups.values() for r in rows if not r["has_cyrillic"]]
        check(len(protected) == unchanged["without_cyrillic"], "Script coverage mismatch")
        for key in ("prediction_sha256", "probability_sha256"):
            def differs(r):
                return r["conditions"][ORIGINAL][key] != r["conditions"][method][key]
            count = {group: sum(map(differs, rows)) for group, rows in groups.items()}
            check(unchanged[key] == {"protected_changes": sum(map(differs, protected)),
                                     "all_changes": sum(count.values()), "changes_by_cell": count}, "Output drift")
        tests = {
            "unchanged_off_script": all(
                unchanged[k]["protected_changes"] == 0 for k in ("prediction_sha256", "probability_sha256")),
            "parliament_uk_floor": value(method, "slavic_test/uk") >= cfg["uk_floor_parliament"],
            "previous_iu_uk": value(method, "fresh_test/uk") + cfg["uk_tolerance"] >= value(REPLAY[0], "fresh_test/uk"),
            "previous_simp_zh": value(method, "fresh_test/zh") >= value(REPLAY[0], "fresh_test/zh"),
        }
        for control in REPLAY:
            tests["unscored_uk_vs_" + control] = (
                value(method, "unscored_test/uk") + cfg["uk_tolerance"] >= value(control, "unscored_test/uk"))
        for group in groups:
            lang = group.split("/")[1]
            if lang in cfg["retention_tolerance"]:
                tests[group] = value(method, group) + cfg["retention_tolerance"][lang] >= value(ORIGINAL, group)
        check(summary["gates"][method] == {"criteria": tests, "passed": all(tests.values())}, "Gate mismatch")
    gain = summary["paired_uk_nonwhitespace_micro"]["unscored_test/uk"]["fitted_vs_transfer"]
    enough = gain["delta"] >= cfg["extra_learning_gain"]
    positive = gain["paired_95_percent"][0] > 0
    check(summary["gates"]["added_learning"] == {"one_point_gain": enough, "positive_lower_bound": positive,
                                                 "passed": enough and positive}, "Added learning gate mismatch")


def main(*, scores_only=False):
    plan = json.loads((DIRECTORY / "plan.json").read_bytes())
    summary = json.loads((DIRECTORY / "summary.json").read_bytes())
    contract = plan["contract"]
    cfg = contract["config"]
    canonical = json.dumps(contract, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    check(digest(canonical) == plan["contract_sha256"] == summary["contract_sha256"], "Contract mismatch")
    check(cfg == json.loads((ROOT / "configs/cyrillic-adapter-pilot.json").read_bytes()), "Config mismatch")
    if not scores_only:
        check(all(digest((ROOT / path).read_bytes()) == sha for path, sha in contract["sources"].items()),
              "Source mismatch. Check out the study revision or use --scores-only.")
    check(digest(PREVIOUS.read_bytes()) == cfg["prior_scores_sha256"], "Previous score file mismatch")
    with PREVIOUS.open(encoding="utf-8") as source:
        check(json.loads(next(source))["contract_sha256"] == cfg["prior_contract_sha256"], "Previous plan mismatch")
        earlier = [json.loads(line) for line in source]
    check(len(earlier) == contract["previous_cases"], "Previous count mismatch")
    check(len(earlier) * len(contract["checkpoints"]) == summary["exact_prior_control_reproductions"],
          "Previous control count mismatch")
    check(Counter(row["language"] for row in contract["new_cases"]) == cfg["expected_new"],
          "Unscored case count mismatch")
    previous_docs = {(r["source_id"], r["document_id"]) for r in earlier if r["document_id"] is not None}
    check(not any((r["source_id"], r["document_id"]) in previous_docs for r in contract["new_cases"]),
          "New case overlaps an old provider document")
    training = summary["training"]
    check(training["initial_parameter_sha256"] == training["final_parameter_sha256"]
          and training["training"]["input_examples"] == len(contract["train"]) == cfg["training"]["examples"]
          and training["training"]["steps"] == cfg["training"]["steps"]
          and training["contract_sha256"] == plan["contract_sha256"], "Training receipt mismatch")
    groups, seen = defaultdict(list), set()
    names = set(contract["conditions"])
    check(names == set(summary["conditions"]), "Missing conditions")
    with gzip.open(DIRECTORY / "paired_scores.jsonl.gz", "rt", encoding="utf-8") as source:
        for i, line in enumerate(source):
            r = json.loads(line)
            identity = {k: v for k, v in r.items() if k not in ("conditions", "has_cyrillic")}
            if i < len(earlier):
                prior = earlier[i]
                check(identity == {k: v for k, v in prior.items() if k != "conditions"}, "Previous identity mismatch")
                for name in contract["checkpoints"]:
                    check(all(r["conditions"][name][k] == v for k, v in prior["conditions"][name].items()
                              if k != "inference_ms"), "Previous control mismatch")
            else:
                check(identity == contract["new_cases"][i - len(earlier)], "New identity mismatch")
            check(r["sample_id"] not in seen and set(r["conditions"]) == names, "Duplicate or missing result")
            seen.add(r["sample_id"])
            groups[r["evaluation_role"] + "/" + r["language"]].append(r)
    check(len(seen) == len(earlier) + len(contract["new_cases"]) == summary["cases"], "Case count mismatch")
    check(len(seen) * len(names) == summary["total_evaluations"], "Evaluation count mismatch")
    for name, cells in summary["conditions"].items():
        check(groups.keys() == cells.keys(), "Missing cells")
        for key, rows in groups.items():
            verify_cell(rows, name, cells[key])
    intervals = summary["paired_uk_nonwhitespace_micro"]
    check(set(intervals) == {"slavic_test/uk", "fresh_test/uk", "unscored_test/uk"}
          and all(len(pairs) == 8 for pairs in intervals.values()), "Missing comparisons")
    for group, comparisons in intervals.items():
        verify_intervals(groups[group], cfg["bootstrap"], comparisons)
    verify_gates(summary, groups, cfg)
    print(f"Verified {len(seen)} cases, {len(names) * len(groups)} cells, "
          f"{sum(map(len, intervals.values()))} paired intervals and all gates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-only", action="store_true",
                        help="Allow package sources to evolve after the recorded study.")
    main(scores_only=parser.parse_args().scores_only)
