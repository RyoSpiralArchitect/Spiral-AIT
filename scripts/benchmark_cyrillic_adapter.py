#!/usr/bin/env python3
"""Frozen Cyrillic transfer, residual learning and multilingual retention study."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_retention_guard as prior
from scripts import benchmark_slavic_learning as old
from spiralreality_AIT_onepass_aifcore_integrated.integrated.cyrillic_adapter import (
    CyrillicSegmenter, _CLIP, _DAMPING, _RIDGE, _STEPS, _layout,
)

REPORT = ROOT / "reports/retention-guard-2026-11-01"
CACHE = ROOT / ".cache/retention-guard-pilot-v1"
CONFIG = ROOT / "configs/cyrillic-adapter-pilot.json"
BASE = "pre_adaptation"
METHODS = ("historical_rehearsal", "priority_replay")
CANDIDATES = ("transfer", "fitted")
POLICY = "fitted_policy"
SEEDS = (5042, 101)
SCORES = ("prediction_sha256", "probability_sha256", "boundary", "nonwhitespace", "calibration")
read = prior.read


def fingerprints():
    return {**prior.fingerprints(), str(Path(__file__).resolve().relative_to(ROOT)): old.file_hash(__file__)}


def runtime():
    return {**prior.runtime(), "unicode": unicodedata.unidata_version}


def remaining_rows(records, exclusions, previous):
    """Restrict the previously audited eligible pool by source-scoped identities."""
    denied = {(r["source_id"], r["sentence_id"]) for r in exclusions}
    used = {(r["source_id"], r["sentence_id"]) for r in previous}
    docs = {(r["source_id"], r["document_id"]) for r in previous if r["document_id"] is not None}
    seen = {old.normalized_text(r["text"]) for r in previous}
    counts, selected = Counter(), []
    for row in sorted(records, key=lambda r: (r.source_id, r.sentence_id)):
        key = row.source_id, row.sentence_id
        if key in denied:
            counts["prior_exclusion"] += 1
        elif key in used:
            counts["previously_scored"] += 1
        elif (row.source_id, row.document_id) in docs:
            counts["previous_document"] += 1
        else:
            normalized = old.normalized_text(row.text)
            if normalized in seen or not 2 <= len(row.text) <= 192:
                raise ValueError("Unexpected normalized overlap or length")
            seen.add(normalized)
            group = row.source_id + ":" + (row.document_id or "unresolved-source-file")
            data = SimpleNamespace(**asdict(row), parallel_id=None, upstream_split="test")
            record = old.row_record(data, "test", group)
            record.update(evaluation_role="unscored_test")
            selected.append(record)
    return selected, dict(counts)


def prepare(config):
    if config["training"] != {"language": "uk", "examples": 128, "steps": _STEPS, "ridge": _RIDGE,
                              "damping": _DAMPING, "max_coordinate_step": _CLIP}:
        raise ValueError("Training configuration mismatch")
    previous = read(REPORT / "plan.json")
    contract = previous["contract"]
    if (old.digest(contract) != previous["contract_sha256"]
            or previous["contract_sha256"] != config["prior_contract_sha256"]
            or old.file_hash(REPORT / "summary.json") != config["prior_summary_sha256"]
            or old.file_hash(REPORT / "paired_scores.jsonl") != config["prior_scores_sha256"]
            or any(old.file_hash(ROOT / k) != v for k, v in contract["source_sha256"].items())):
        raise ValueError("Prior evidence or numerical source mismatch")
    cfg = contract["config"]
    payload = read(CACHE / "input.json") if (CACHE / "input.json").exists() else prior.build_inputs(cfg)[0]
    if old.digest(payload) != contract["input_sha256"]:
        raise ValueError("Prior payload mismatch")
    previous_rows = payload["evaluation"]
    train = [r for r in payload["slavic_train"] if r["language"] == "uk"]
    if len(train) != 128 or any(r["role"] != "train" or r["source_id"] != "UD_Ukrainian-ParlaMint" for r in train):
        raise ValueError("Training slice mismatch")
    records, sources = prior.load_heldout_sources(ROOT / cfg["fresh_manifest"], ROOT / ".cache/retention-ood")
    provenance = contract["provenance"]
    if sources != provenance["fresh_sources"]:
        raise ValueError("Pinned source mismatch")
    new, exclusions = remaining_rows(records, provenance["selection"]["exclusions"], previous_rows)
    rows = previous_rows + new
    if (Counter(r["language"] for r in new) != config["expected_new"]
            or len({r["sample_id"] for r in rows}) != len(rows)
            or {old.normalized_text(r["text"]) for r in train} & {old.normalized_text(r["text"]) for r in rows}):
        raise ValueError("Evaluation population mismatch")
    summary = read(REPORT / "summary.json")
    original = read(ROOT / cfg["prior_plan"])["contract"]
    if old.digest(original) != cfg["prior_contract_sha256"]:
        raise ValueError("Original plan mismatch")
    paths = {BASE: ROOT / original["config"]["checkpoint"]}
    expected = {BASE: contract["initial_checkpoint_sha256"], **contract["historical_checkpoint_sha256"]}
    for seed in SEEDS:
        name = f"historical_rehearsal_seed_{seed}"
        paths[name] = ROOT / ".cache/slavic-learning-pilot-v1/checkpoints" / f"slavic_rehearsal_seed_{seed}.json"
        name = f"priority_replay_seed_{seed}"
        paths[name] = CACHE / "checkpoints" / (name + ".json")
        expected[name] = summary["training"][name]["checkpoint_sha256"]
    if {k: old.file_hash(v) for k, v in paths.items()} != expected:
        raise ValueError("Reference checkpoint mismatch")
    frozen = {"config": config, "runtime": runtime(), "sources": fingerprints(), "checkpoints": expected,
              "train_sha256": old.digest(train), "evaluation_sha256": old.digest(rows),
              "conditions": [*paths, *CANDIDATES, POLICY], "train": [old.identity(r) for r in train],
              "new_cases": [old.identity(r) for r in new], "exclusions": exclusions,
              "previous_cases": len(previous_rows), "prior_source_manifest": cfg["fresh_manifest_sha256"]}
    return {"contract": frozen, "contract_sha256": old.digest(frozen)}, paths, train, rows


def checked_base(path, expected):
    if old.file_hash(path) != expected:
        raise ValueError("Checkpoint integrity mismatch")
    return read(path)


def train_worker(output, base):
    import platform
    import resource
    plan = read(output / "plan.json")
    frozen = plan["contract"]
    rows = read(output / "training_input.json")
    if (old.digest(frozen) != plan["contract_sha256"] or old.digest(rows) != frozen["train_sha256"]
            or frozen["runtime"] != runtime() or frozen["sources"] != fingerprints()
            or any(os.environ.get(k) != v for k, v in old.THREADS.items())):
        raise ValueError("Frozen training data or runtime mismatch")
    model = CyrillicSegmenter(checked_base(base, frozen["checkpoints"][BASE]))
    before = old.digest(old.parameter_state(model._model))
    start = time.perf_counter()
    history = model.fit([r["text"] for r in rows], [r["segments"] for r in rows])
    elapsed = time.perf_counter() - start
    after = old.digest(old.parameter_state(model._model))
    if before != after or fingerprints() != frozen["sources"]:
        raise ValueError("Base weights or source changed during fit")
    path = output / "adapter.json"
    old.immutable_json(path, model.adapter_state())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024)
    old.immutable_json(output / "training.json", {
        "contract_sha256": plan["contract_sha256"], "adapter_sha256": old.file_hash(path),
        "adapter_bytes": path.stat().st_size, "initial_parameter_sha256": before,
        "final_parameter_sha256": after, "training": history,
        "fit_seconds": elapsed, "training_worker_peak_rss_bytes": int(peak)})


def validate_training(output, plan, checkpoint, train):
    path = output / "adapter.json"
    sidecar = read(path)
    model = CyrillicSegmenter(checkpoint, sidecar)
    params = old.digest(old.parameter_state(model._model))
    receipt = read(output / "training.json")
    history = receipt["training"]
    config = plan["contract"]["config"]["training"]
    layouts = [_layout(r["text"])[1] for r in train]
    counts = Counter(i for gaps in layouts for i in gaps if i >= 0)
    expected = {k: counts[i] for i, k in enumerate(model.adapter_state()["weights"])}
    if (receipt["contract_sha256"] != plan["contract_sha256"] or receipt["adapter_sha256"] != old.file_hash(path)
            or receipt["adapter_bytes"] != path.stat().st_size or not any(sidecar["weights"].values())
            or params != receipt["initial_parameter_sha256"] or params != receipt["final_parameter_sha256"]
            or history["input_examples"] != len(train) or history["feature_counts"] != expected
            or history["active_examples"] != sum(any(i >= 0 for i in gaps) for gaps in layouts)
            or history["steps"] != config["steps"] or history["ridge"] != config["ridge"]
            or len(history["penalized_nll"]) != config["steps"] + 1
            or any(not math.isfinite(v) or v < 0 for v in
                   [*history["penalized_nll"], receipt["fit_seconds"], receipt["training_worker_peak_rss_bytes"]])):
        raise ValueError("Fit receipt mismatch")
    return sidecar, receipt


def evaluate(model, rows, *, policy=False):
    def state():
        if isinstance(model, CyrillicSegmenter):
            return old.digest([model.adapter_state(), old.parameter_state(model._model)])
        return old.digest(old.parameter_state(model))

    before = state()
    results = []
    for row in rows:
        text = row["text"]
        start = time.perf_counter()
        observation = model.segment_text(text, include_confidence=True, use_aif=policy)
        elapsed = (time.perf_counter() - start) * 1000
        tokens, probs = observation["tokens"], observation["boundary_probabilities"]
        result = {**old.identity(row), "prediction_sha256": old.digest(tokens), "probability_sha256": old.digest(probs),
                  "boundary": old.boundary_counts(text, row["segments"], tokens),
                  "nonwhitespace": old.boundary_counts(text, row["segments"], tokens, exclude_whitespace=True),
                  "calibration": old.probability_sums(probs, old.boundary_targets(text, row["segments"])),
                  "inference_ms": elapsed}
        if policy:
            result["policy"] = observation["chosen_policy"]
        results.append(result)
    if state() != before:
        raise ValueError("Evaluation mutated model parameters")
    return results


def compare_prior(evaluations, frozen):
    """Require exact reproduction of the old five controls apart from timing."""
    with (REPORT / "paired_scores.jsonl").open(encoding="utf-8") as handle:
        if json.loads(next(handle))["contract_sha256"] != frozen["config"]["prior_contract_sha256"]:
            raise ValueError("Invalid prior result header")
        for index in range(frozen["previous_cases"]):
            reference = json.loads(next(handle))
            for name in frozen["checkpoints"]:
                result = evaluations[name][index]
                if (reference["sample_id"] != result["sample_id"]
                        or any(reference["conditions"][name][k] != result[k] for k in SCORES)):
                    raise ValueError("Prior control has drifted: " + name)
        if handle.read().strip():
            raise ValueError("Unexpected prior case count")


def cell(row):
    return row["evaluation_role"] + "/" + row["language"]


def names(method):
    return [f"{method}_seed_{seed}" for seed in SEEDS] if method in METHODS else [method]


def paired_micro(evaluations, target, control, group, bootstrap):
    """Pool counts within each draw and seed before differencing seed means."""
    indices = [i for i, row in enumerate(evaluations[BASE]) if cell(row) == group]
    documents = sorted({evaluations[BASE][i]["document_group"] for i in indices})
    if not group.endswith("/uk") or not documents:
        raise ValueError("Ukrainian document groups required")
    by_doc = {d: i for i, d in enumerate(documents)}
    rng = np.random.default_rng(bootstrap["seed"])
    samples = bootstrap["samples"]
    draws = rng.integers(len(documents), size=(samples, len(documents)))

    def f1(values):
        denom = 2 * values[..., 0] + values[..., 1] + values[..., 2]
        return np.divide(2 * values[..., 0], denom, out=np.ones_like(denom, dtype=float), where=denom != 0)

    def scores(method):
        estimates = []
        for name in names(method):
            counts = np.zeros((len(documents), 3), dtype=np.int64)
            for i in indices:
                row = evaluations[name][i]
                counts[by_doc[row["document_group"]]] += [row["nonwhitespace"][key] for key in ("tp", "fp", "fn")]
            estimates.append(np.r_[f1(counts.sum(axis=0)), f1(counts[draws].sum(axis=1))])
        return np.mean(estimates, axis=0)

    deltas = scores(target) - scores(control)
    return {"delta": float(deltas[0]), "document_groups": len(documents),
            "paired_95_percent": np.quantile(deltas[1:], [0.025, 0.975]).tolist()}


def summarize(evaluations, rows, cfg):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[cell(row)].append(i)
    conditions = {}
    for name, results in evaluations.items():
        conditions[name] = {}
        for key, indices in groups.items():
            subset = [results[i] for i in indices]
            stats = old.aggregate(subset)
            if key in {"fresh_test/ja", "fresh_test/zh", "unscored_test/ja", "unscored_test/zh"}:
                stats["documents"] = None
            if name == POLICY:
                stats["policies"] = dict(Counter(r["policy"] for r in subset))
            conditions[name][key] = stats

    def mean(name, key, *, micro=False):
        group, measure = ("nonwhitespace", "micro_f1") if micro else ("boundary", "macro_f1")
        return statistics.mean(conditions[n][key][group][measure] for n in names(name))

    paired = {}
    for key in ("slavic_test/uk", "fresh_test/uk", "unscored_test/uk"):
        paired[key] = {}
        for target, controls in (("transfer", (BASE, *METHODS)), ("fitted", (BASE, *METHODS, "transfer")),
                                 (POLICY, ("fitted",))):
            for control in controls:
                paired[key][target + "_vs_" + control] = paired_micro(evaluations, target, control, key, cfg["bootstrap"])

    gates, unchanged = {}, {}
    protected = [i for i, r in enumerate(rows) if not _layout(r["text"])[0]]
    for name in CANDIDATES:
        preservation = {"without_cyrillic": len(protected)}
        for metric in ("prediction_sha256", "probability_sha256"):
            mismatch = [evaluations[BASE][i][metric] != evaluations[name][i][metric] for i in range(len(rows))]
            preservation[metric] = {"protected_changes": sum(mismatch[i] for i in protected),
                                    "all_changes": sum(mismatch),
                                    "changes_by_cell": {k: sum(mismatch[i] for i in ids) for k, ids in groups.items()}}
        unchanged[name] = preservation
        criteria = {
            "unchanged_off_script": all(preservation[k]["protected_changes"] == 0 for k in SCORES[:2]),
            "parliament_uk_floor": mean(name, "slavic_test/uk", micro=True) >= cfg["uk_floor_parliament"],
            "previous_iu_uk": mean(name, "fresh_test/uk", micro=True) >=
                              mean(METHODS[0], "fresh_test/uk", micro=True) - cfg["uk_tolerance"],
            "previous_simp_zh": mean(name, "fresh_test/zh") >= mean(METHODS[0], "fresh_test/zh"),
        }
        for control in METHODS:
            criteria["unscored_uk_vs_" + control] = (
                mean(name, "unscored_test/uk", micro=True) >=
                mean(control, "unscored_test/uk", micro=True) - cfg["uk_tolerance"])
        for role in ("retention_test", "fresh_test", "unscored_test"):
            for language, tolerance in cfg["retention_tolerance"].items():
                key = role + "/" + language
                criteria[key] = mean(name, key) >= mean(BASE, key) - tolerance
        gates[name] = {"criteria": criteria, "passed": all(criteria.values())}
    benefit = paired["unscored_test/uk"]["fitted_vs_transfer"]
    gain = benefit["delta"] >= cfg["extra_learning_gain"]
    positive = benefit["paired_95_percent"][0] > 0
    gates["added_learning"] = {"one_point_gain": gain, "positive_lower_bound": positive, "passed": gain and positive}
    return {"conditions": conditions, "paired_uk_nonwhitespace_micro": paired, "unchanged": unchanged, "gates": gates}


def start_attempt(output, name, plan):
    marker = output / "attempts" / (name + ".json")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as handle:
        json.dump({"contract_sha256": plan["contract_sha256"],
                   "started_at_utc": datetime.now(timezone.utc).isoformat()}, handle)


def validate_evaluation(result, plan, name, rows, adapter_sha):
    expected = plan["contract"]["checkpoints"]
    if (result["contract_sha256"] != plan["contract_sha256"] or result["name"] != name
            or result["checkpoint_sha256"] != expected.get(name, expected[BASE])
            or result["adapter_sha256"] != (adapter_sha if name in ("fitted", POLICY) else None)
            or result["results_sha256"] != old.digest(result["results"])):
        raise ValueError("Evaluation receipt mismatch")
    old.validate_results(result["results"], rows)
    for score, row in zip(result["results"], rows):
        keys = set(old.identity(row)) | set(SCORES) | {"inference_ms"}
        if name == POLICY:
            keys.add("policy")
            if score["policy"] not in ("ProbeMotivation", "ProbeReliability", "SeekEvidence", "DecideNow"):
                raise ValueError("Unknown policy")
        if (set(score) != keys or set(score["calibration"]) != {
                "positions", "squared_error_sum", "negative_log_likelihood_sum",
                "bin_counts", "bin_probability_sums", "bin_label_sums"}):
            raise ValueError("Unexpected score fields")
        for k in ("boundary", "nonwhitespace"):
            text = row["text"]
            slots = len(text) - 1 if k == "boundary" else sum(
                not a.isspace() and not b.isspace() for a, b in zip(text, text[1:]))
            if score[k]["positions"] != slots:
                raise ValueError("Wrong boundary count")


def publish(destination, plan, summary, rows, evaluations):
    import gzip
    destination.mkdir(parents=True, exist_ok=False)
    old.immutable_json(destination / "plan.json", plan)
    old.immutable_json(destination / "summary.json", summary)
    with (destination / "paired_scores.jsonl.gz").open("xb") as handle:
        with gzip.GzipFile(fileobj=handle, mode="wb", filename="", mtime=0) as stream:
            for i, row in enumerate(rows):
                scores = {name: {k: v for k, v in results[i].items() if k in (*SCORES, "inference_ms", "policy")}
                          for name, results in evaluations.items()}
                data = {**old.identity(row), "has_cyrillic": bool(_layout(row["text"])[0]), "conditions": scores}
                stream.write((json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode())


def run(output, *, prepare_only=False, destination=None):
    if any(os.environ.get(k) != v for k, v in old.THREADS.items()):
        raise ValueError("Set all three BLAS thread variables to one")
    config = read(CONFIG)
    plan, paths, train, rows = prepare(config)
    frozen = plan["contract"]
    old.immutable_json(output / "plan.json", plan)
    print(json.dumps({"contract_sha256": plan["contract_sha256"], "train": len(train),
                      "evaluation": len(rows), "new": len(frozen["new_cases"])}), flush=True)
    if prepare_only:
        return
    old.immutable_json(output / "training_input.json", train)
    if not (output / "training.json").exists():
        start_attempt(output, "training", plan)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--output", str(output.resolve()),
                        "--train-base", str(paths[BASE].resolve())], cwd=ROOT, check=True,
                       env={**os.environ, "PYTHONHASHSEED": "0"})
    base = checked_base(paths[BASE], frozen["checkpoints"][BASE])
    adapter, training = validate_training(output, plan, base, train)
    print(json.dumps({"fit_verified": True, "adapter_bytes": training["adapter_bytes"]}), flush=True)
    evaluations, checksums = {}, {}
    for name in frozen["conditions"]:
        path = output / "evaluation" / (name + ".json")
        if not path.exists():
            start_attempt(output, name, plan)
            if name in paths:
                model = old.load_model(checked_base(paths[name], frozen["checkpoints"][name]), 5042)
            else:
                model = CyrillicSegmenter(base, None if name == "transfer" else adapter)
            results = evaluate(model, rows, policy=name == POLICY)
            old.immutable_json(path, {
                "contract_sha256": plan["contract_sha256"], "name": name,
                "checkpoint_sha256": frozen["checkpoints"].get(name, frozen["checkpoints"][BASE]),
                "adapter_sha256": training["adapter_sha256"] if name in ("fitted", POLICY) else None,
                "results": results, "results_sha256": old.digest(results)})
        result = read(path)
        validate_evaluation(result, plan, name, rows, training["adapter_sha256"])
        evaluations[name] = result["results"]
        checksums[name] = old.file_hash(path)
        print(json.dumps({"verified": name, "cases": len(rows)}), flush=True)
    compare_prior(evaluations, frozen)
    if (fingerprints() != frozen["sources"] or read(CONFIG) != config
            or {k: old.file_hash(v) for k, v in paths.items()} != frozen["checkpoints"]
            or old.file_hash(output / "adapter.json") != training["adapter_sha256"]):
        raise ValueError("Source or protocol drift during comparison")
    summary = {"contract_sha256": plan["contract_sha256"], "training": training,
               "cases": len(rows), "total_evaluations": len(rows) * len(evaluations),
               "exact_prior_control_reproductions": frozen["previous_cases"] * len(paths),
               "evaluation_receipt_sha256": checksums, **summarize(evaluations, rows, config)}
    old.immutable_json(output / "summary.json", summary)
    if destination:
        publish(destination, plan, summary, rows, evaluations)
    print(json.dumps({"complete": True, "gates": summary["gates"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-base", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_base:
        train_worker(args.output, args.train_base)
    else:
        run(args.output, prepare_only=args.prepare_only, destination=args.publish)
