#!/usr/bin/env python3
"""Replay the marker policy against prefix-constrained optional acquisition."""
from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import diagnose_document_markers as markers
from scripts.diagnose_document_markers import primary, previous, old, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated import prefix_lookahead as prefix

CONFIG = ROOT / "configs/document-reads-diagnostic.json"
PARENT = markers.REPORT / "markers"


def prepare():
    spec = read(CONFIG)
    parent = read(PARENT / "plan.json")
    receipt = read(PARENT / "complete.json")
    previous.verify(PARENT / "complete.json", spec["marker_receipt_sha256"])
    previous.verify(PARENT / "paired_scores.jsonl.gz", receipt["scores_sha256"])
    if old.digest(parent["contract"]) != parent["contract_sha256"] or parent["contract_sha256"] != spec["marker_contract"]:
        raise ValueError("Incorrect marker contract")
    plan, checkpoint, evidence, rules, docs, *_ = markers.prepare()
    base = plan["contract"]
    module = Path(prefix.__file__).resolve()
    added = {str(module.relative_to(ROOT)): old.file_hash(module)}
    if base != {**parent["contract"], "sources": {**parent["contract"]["sources"], **added}}:
        raise ValueError("Different marker profile or source")
    contract = {"config": spec, "sources": {**added, str(Path(__file__).resolve().relative_to(ROOT)): old.file_hash(__file__)}}
    return {"contract": contract, "contract_sha256": old.digest(contract)}, base, checkpoint, evidence, rules, docs


def measure(cls, model, evidence, rules, active, sample, *, memory=False):
    row, before, expected = sample
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        started = time.perf_counter_ns()
        session = cls(model, evidence, rules, active, state=before)
        result = session.run(previous.StringTextSource(row["text"]))
        elapsed = time.perf_counter_ns() - started
        if memory:
            peak = tracemalloc.get_traced_memory()[1]
    finally:
        if memory:
            tracemalloc.stop()
    if not result["done"] or result["metrics"]["trace_truncated"] or session.belief != expected:
        raise ValueError("Different evidence or incomplete stream")
    outcome = previous.score(row, "adaptive", result["tokens"], result, elapsed)
    outcome["skipped"] = result["metrics"].get("no_joined_completion", 0)
    if memory:
        outcome["peak_bytes"] = peak
    return outcome


def evaluate(output, plan, base, checkpoint, evidence, rules, docs):
    cfg = base["config"]
    active = previous.ActiveContextConfig(**cfg["active"])
    lookup = primary.states(docs, rules, base["cases"])
    model = previous.parent.CyrillicSegmenter(read(checkpoint), read(previous.ADAPTER))
    initial = old.digest(model._model.state_dict())
    classes = {"reference": primary.DocumentCyrillicSession, "prefix": prefix.PrefixLookaheadSession}
    rows = []
    with gzip.open(PARENT / "paired_scores.jsonl.gz", "rt") as source, (output / "per_case.jsonl").open("x") as f:
        for i, record in enumerate(map(json.loads, source), 1):
            key = record["sample_id"]
            sample = lookup[key]
            outcomes = {}
            for name in sorted(classes, key=lambda a: old.digest([cfg["seed"], a, key])):
                outcome = measure(classes[name], model, evidence, rules, active, sample)
                if name == "reference" and any(outcome[k] != record["conditions"]["adaptive"][k] for k in
                        ("prediction_sha256", "nonwhite", "hyphen", "metrics", "reads")):
                    raise ValueError("Unreproduced marker result")
                outcomes[name] = outcome
            rows.append({"sample_id": key, "conditions": outcomes})
            f.write(json.dumps(rows[-1], separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, "paired cases", flush=True)
    for record in rows:
        key = record["sample_id"]
        if key in base["memory_cases"]:
            for name, result in record["conditions"].items():
                probe = measure(classes[name], model, evidence, rules, active, lookup[key], memory=True)
                probe["elapsed_ns"] = result["elapsed_ns"]
                result["peak_bytes"] = probe["peak_bytes"]
                if result != probe:
                    raise ValueError("Memory replay mismatch")
    if len(rows) != len(base["cases"]) or initial != old.digest(model._model.state_dict()):
        raise ValueError("Incomplete panel or changed weights")
    scores = output / "paired_scores.jsonl.gz"
    with scores.open("xb") as f:
        payload = "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows)
        f.write(gzip.compress(payload.encode(), mtime=0))
    old.immutable_json(output / "complete.json", {"scores_sha256": old.file_hash(scores),
        "unchanged_model_sha256": initial, "contract_sha256": plan["contract_sha256"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output
    plan, *data = prepare()
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        from scripts.verify_document_reads import audit
        audit(output)
        print("Verified completed prefix comparison. No new inference.")
        return
    with (output / "attempt.json").open("x") as f:
        f.write(plan["contract_sha256"] + "\n")
    evaluate(output, plan, *data)
    print("Completed paired read comparison.")


if __name__ == "__main__":
    main()
