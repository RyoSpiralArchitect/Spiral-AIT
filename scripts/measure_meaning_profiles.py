#!/usr/bin/env python3
"""Measure incremental Python allocations for a shared trained word profile."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_local_meaning as first, meaning_inputs as local
from scripts.benchmark_local_meaning import primary, previous, old, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated.local_meaning import LocalMeaning, MeaningLexicon


def build(observations, extended):
    entries, labels, _ = local.examples()
    if extended:
        entries.extend(local.vocabulary())
    return LocalMeaning.fit(MeaningLexicon(entries), labels, observations=observations)


def measure():
    parent = read(ROOT / "reports/local-meaning-2026-12-31/plan.json")
    _, train, _, _ = previous.inputs(read(primary.PARENT / "plan.json")["contract"]["config"])
    observations = [r["text"] for r in train]
    results = {}
    for key in ("authored", "adaptive"):
        extended = key == "adaptive"
        # Warm the file system, parsers and imports. Hold only the unlabelled
        # training texts when tracing starts. Never time the instrumented run.
        target = parent["contract"]["profiles"][key]
        durations = []
        for i in range(4):
            gc.collect()
            started = time.perf_counter_ns()
            p = build(observations, extended)
            elapsed = time.perf_counter_ns() - started
            if old.tree(first.inventory(p)) != target:
                raise ValueError("Different role profile")
            if i:
                durations.append(elapsed)
            del p
        gc.collect()
        tracemalloc.start()
        try:
            p = build(observations, extended)
            gc.collect()
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if old.tree(first.inventory(p)) != target:
            raise ValueError("Tracing changed fitted state")
        results[key] = dict(retained_bytes=retained, peak_bytes=peak, untraced_ns=durations,
                            entries=target["entries"], profile_sha256=old.digest(target))
        del p
    return {"contract_sha256": parent["contract_sha256"], "script_sha256": old.file_hash(__file__),
            "runtime": previous.parent.runtime(), "profiles": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = measure()
    old.immutable_json(args.output, receipt)
    print(json.dumps(receipt["profiles"], indent=2))


if __name__ == "__main__":
    main()
