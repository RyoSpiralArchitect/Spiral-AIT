#!/usr/bin/env python3
"""Explore slower document evidence under the unchanged completion policy."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import gzip
import json
from pathlib import Path
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_local_meaning as first, phrase_panels as panels
from scripts.benchmark_local_meaning import primary, previous, old, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated.phrase_rules import PhraseCyrillicSession

CONFIG = ROOT / "configs/phrase-rules-diagnostic.json"


def prepare():
    spec = read(CONFIG)
    base, cp, evidence, profiles, rules, cohorts, receipt = panels.collect(spec)
    replay = read(panels.audit.REPORT / "plan.json")["contract"]
    cases = replay["cases"] + cohorts[-1][1]
    if (Counter(c["group"] for c in cohorts[-1][1]) != spec["extra"]
            or len(cases) != len({c["sample_id"] for c in cases})):
        raise ValueError("Unexpected additional cases")
    cases = old.select_rows(cases, len(cases), spec["seed"], "phrase-order")
    paths = [Path(p).resolve() for p in (panels.__file__, __file__)]
    contract = {"config": spec, "active": replay["active"], "runtime": base["runtime"],
                "sources": {**replay["sources"], **base["sources"],
                            **{str(p.relative_to(ROOT)): old.file_hash(p) for p in paths}},
                "memory_cases": replay["memory_cases"], "cases": cases, "inputs": receipt}
    tables = {}
    for name, profile in rules.items():
        table = {}
        for docs, selected in cohorts:
            table.update(primary.states(docs, profile, selected))
        if len(table) != len(cases):
            raise ValueError("Missing or repeated source identity")
        tables[name] = table
    return {"contract": contract, "contract_sha256": old.digest(contract)}, cp, evidence, rules, profiles, tables


def measure(model, evidence, profiles, rules, tables, config, key, arm, *, memory=False):
    style = arm if arm in rules else "adaptive"
    row, before, expected = tables[style][key]
    lexicon = profiles[{"surface": "surface", "extended": "adaptive"}.get(arm, "authored")]
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        started = time.perf_counter_ns()
        if arm == "original":
            result, state = first.predict(model, evidence, rules[style], profiles, config, row["text"], before, "adaptive")
        else:
            session = PhraseCyrillicSession(model, evidence, rules[style], lexicon, config, state=before,
                mode=arm if arm in ("fixed", "immediate") else "adaptive", use_document=arm != "no_document")
            result = session.run(previous.StringTextSource(row["text"]))
            state = session.belief
        elapsed = time.perf_counter_ns() - started
        if memory:
            peak = tracemalloc.get_traced_memory()[1]
    finally:
        if memory:
            tracemalloc.stop()
    if (not result["done"] or result["metrics"]["trace_truncated"] or expected != state
            or "".join(result["tokens"]) != row["text"]):
        raise ValueError("Divergent belief, incomplete trace or loss of text")
    value = previous.score(row, arm, result["tokens"], result, elapsed)
    value.update(first._explain(row, result))
    value["rule"] = {k: result["metrics"][k] for k in ("rule_words", "rule_updates", "rule_switches",
                                                        "lexical_probability", "rule_confirmations")}
    if memory:
        value["peak_bytes"] = peak
    return value


def run(output, plan, cp, evidence, rules, profiles, tables):
    contract = plan["contract"]
    config = previous.ActiveContextConfig(**contract["active"])
    model = previous.parent.CyrillicSegmenter(read(cp), read(previous.ADAPTER))
    model_hash = old.digest(model._model.state_dict())
    spec = contract["config"]
    rows = []
    for i, case in enumerate(contract["cases"], 1):
        key = case["sample_id"]
        _, before, after = tables["adaptive"][key]
        arms = sorted(spec["arms"], key=lambda a: old.digest([spec["seed"], key, a]))
        scores = {a: measure(model, evidence, profiles, rules, tables, config, key, a) for a in arms}
        rows.append({"sample_id": key, "before": before.lexical, "after": after.lexical,
                     "prior_characters": before.characters, "hits_before": before.hits, "hits_after": after.hits,
                     "conditions": scores})
        if i % 50 == 0:
            print(i, "paired cases complete", flush=True)
    print("Tracing separate memory replays", flush=True)
    for row in rows:
        key = row["sample_id"]
        if key in contract["memory_cases"]:
            for arm, stored in row["conditions"].items():
                peak = measure(model, evidence, profiles, rules, tables, config, key, arm, memory=True)
                if {**peak, "elapsed_ns": stored["elapsed_ns"]} != {**stored, "peak_bytes": peak["peak_bytes"]}:
                    raise ValueError("Memory replay differed")
                stored["peak_bytes"] = peak["peak_bytes"]
    if model_hash != old.digest(model._model.state_dict()):
        raise ValueError("Model changed")
    payload = b"".join((json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode() for r in rows)
    path = output / "paired_scores.jsonl.gz"
    with path.open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    old.immutable_json(output / "complete.json", {"contract_sha256": plan["contract_sha256"],
        "unchanged_model_sha256": model_hash, "scores_sha256": old.file_hash(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan, *items = prepare()
    output = args.output
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], len(plan["contract"]["cases"]), "cases", flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        from scripts.verify_phrase_rules import audit
        audit(output)
        print("Verified completed comparison without new predictions")
        return
    with (output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": plan["contract_sha256"]}, f)
    run(output, plan, *items)
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
