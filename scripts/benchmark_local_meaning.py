#!/usr/bin/env python3
"""Frozen local relation and priced-read study, using private text and tables."""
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
from scripts import diagnose_document_markers as markers, meaning_inputs as local, meaning_panels as panels
from scripts.diagnose_document_markers import primary, previous, old, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated.meaning_session import MeaningCyrillicSession

CONFIG = ROOT / "configs/local-meaning-pilot.json"
PARENT = markers.REPORT / "markers"
PRIMARY = ("iu_new_document", "iu_shared_document")
BASELINES = ("marker", "lexical", "fitted")


def inventory(p):
    return {"roles_sha256": old.digest(sorted((w, sorted(t)) for w, t in p.lexicon.entries.items())),
            "entries": len(p.lexicon.entries), "surface_only": p.surface_only,
            "counts": dict(p.counts), "internal_rate": p.internal_rate,
            "completions_sha256": old.digest(sorted(p.completions.items())),
            "completions": sum(len(g) for g in p.completions.values())}


def prepare(*, download=False):
    spec = read(CONFIG)
    parent = read(PARENT / "plan.json")
    previous.verify(PARENT / "complete.json", spec["marker_receipt"])
    previous.verify(PARENT / "paired_scores.jsonl.gz", read(PARENT / "complete.json")["scores_sha256"])
    if old.digest(parent["contract"]) != parent["contract_sha256"] or parent["contract_sha256"] != spec["marker_contract"]:
        raise ValueError("Wrong marker comparison")
    plan, cp, evidence, rules, docs, *_ = markers.prepare()
    base = plan["contract"]
    if ({**base, "sources": parent["contract"]["sources"]} != parent["contract"]
            or any(base["sources"].get(k) != h for k, h in parent["contract"]["sources"].items())):
        raise ValueError("Base weights, inputs or history changed")
    extra, added, observations, info = panels.build(docs, plan, spec)
    profiles = local.profiles(observations, extended=True, download=download)
    cases = base["cases"] + added
    if (Counter(r["group"] for r in cases) != spec["expected_cases"]
            or len(cases) != len({r["sample_id"] for r in cases})):
        raise ValueError("Unexpected case inventory")
    cases = old.select_rows(cases, len(cases), spec["seed"], "meaning-order")
    files = [Path(p).resolve() for p in (local.EXAMPLES, local.VOCABULARY, local.__file__, panels.__file__, __file__)]
    contract = {"config": spec, "sources": {**base["sources"],
                **{str(p.relative_to(ROOT)): old.file_hash(p) for p in files}},
                "runtime": base["runtime"], "active": base["config"]["active"], "markers": base["markers"],
                "cases": cases, "extra": info, "profiles": {k: inventory(p) for k, p in profiles.items()},
                "memory_cases": [r["sample_id"] for r in cases if r["group"] in PRIMARY][:spec["memory_pairs"]]}
    # Replayed and extended streams can share a context sentence. Use
    # separate lookups so a replay never borrows the extended history.
    table = primary.states(docs, rules, base["cases"])
    table.update(primary.states(extra, rules, added))
    if len(table) != len(cases):
        raise ValueError("Missing or repeated source identity")
    return {"contract": contract, "contract_sha256": old.digest(contract)}, cp, evidence, rules, profiles, table


def predict(model, evidence, rules, profiles, config, text, before, arm):
    if arm in BASELINES:
        return primary.predict(model, evidence, rules, before, config, text, "adaptive" if arm == "marker" else arm)
    profile = profiles.get(arm, profiles["adaptive"])
    session = MeaningCyrillicSession(model, evidence, rules, profile, config,
        state=None if arm == "reset" else before, mode=arm if arm in ("fixed", "immediate") else "adaptive",
        use_document=arm != "no_document")
    result = session.run(previous.StringTextSource(text))
    return result, session.belief


def _explain(row, result):
    text = row["text"]
    target = old.boundary_targets(text, row["segments"])
    predicted = old.boundary_targets(text, result["tokens"])
    gaps = previous.parent._layout(text)[1]
    explanations, values = {}, []
    for event in result["trace"]:
        for item in event.get("local_decisions", ()):
            i = item["offset"] - 1
            if (i in explanations or gaps[i] != 2 or (item["cut"] >= .5) != bool(predicted[i])):
                raise ValueError("Decision does not describe the committed gap")
            explanations[i] = item
        if event["reason"] == "modeled_value_of_context":
            if event["risk_model"] != "conditional_completions" or event["matched_forecast"]:
                raise ValueError("Incorrect forecast source")
            candidates = event["candidates"]
            selected = next(c for c in candidates if c["requested_chars"] == event["requested_chars"])
            values.append([candidates[0]["total"], selected["expected_risk"], selected["expected_information_gain"],
                           event["phase_drive"], event["surprise_drive"], selected["total"]])
    # Some commits are irrevocable before the neighbor is visible. Report
    # them too. Never discard such errors from relation-level counts.
    types = {}
    for i, g in enumerate(gaps):
        if g != 2:
            continue
        item = explanations.get(i)
        name = item["relation"] if item else "unresolved"
        counts = types.setdefault(name, [0, 0, 0, 0])
        counts[0] += 1
        counts[1] += int(target[i])
        counts[2] += int(predicted[i])
        counts[3] += int(target[i] != predicted[i])
    return {"relations": types, "prices": values}


def measure(model, evidence, rules, profiles, config, sample, arm, *, memory=False):
    row, before, expected = sample
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        start = time.perf_counter_ns()
        result, state = predict(model, evidence, rules, profiles, config, row["text"], before, arm)
        elapsed = time.perf_counter_ns() - start
        if memory:
            peak = tracemalloc.get_traced_memory()[1]
    finally:
        if memory:
            tracemalloc.stop()
    if not result["done"] or result["metrics"]["trace_truncated"] or "".join(result["tokens"]) != row["text"]:
        raise ValueError("Incomplete stream")
    if arm == "reset":
        expected = rules.observe(rules.initial(), row["text"], end=True).state
    if arm not in ("lexical", "fitted") and state != expected:
        raise ValueError("Document evidence changed across schedules")
    # Gold partitions enter scoring only after the stream has completed.
    score = previous.score(row, arm, result["tokens"], result, elapsed)
    if state is not None:
        score["rule"] = {k: result["metrics"][k] for k in ("rule_words", "rule_updates", "rule_switches",
                                                            "lexical_probability", "rule_confirmations")}
    if arm not in BASELINES:
        score.update(_explain(row, result))
    if memory:
        score["peak_bytes"] = peak
    return score


def run(output, plan, cp, evidence, rules, profiles, table):
    contract = plan["contract"]
    config = previous.ActiveContextConfig(**contract["active"])
    model = previous.parent.CyrillicSegmenter(read(cp), read(previous.ADAPTER))
    model_hash = old.digest(model._model.state_dict())
    spec = contract["config"]
    rows = []
    for i, case in enumerate(contract["cases"], 1):
        key = case["sample_id"]
        sample = table[key]
        _, before, after = sample
        arms = sorted(spec["arms"], key=lambda a: old.digest([spec["seed"], key, a]))
        scores = {a: measure(model, evidence, rules, profiles, config, sample, a) for a in arms}
        rows.append({"sample_id": key, "before": before.lexical, "after": after.lexical,
                     "prior_characters": before.characters, "conditions": scores})
        if i % 25 == 0:
            print(i, "paired cases complete", flush=True)
    print("Tracing separate memory replays", flush=True)
    for row in rows:
        key = row["sample_id"]
        if key in contract["memory_cases"]:
            for arm, stored in row["conditions"].items():
                peak = measure(model, evidence, rules, profiles, config, table[key], arm, memory=True)
                stored["peak_bytes"] = peak.pop("peak_bytes")
                if {**peak, "elapsed_ns": stored["elapsed_ns"], "peak_bytes": stored["peak_bytes"]} != stored:
                    raise ValueError("Memory replay differed")
    if model_hash != old.digest(model._model.state_dict()) or any(
            inventory(p) != contract["profiles"][k] for k, p in profiles.items()):
        raise ValueError("Model or lexical evidence changed")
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
    parser.add_argument("--download-vocabulary", action="store_true",
                        help="Fetch the pinned VESUM research files under CC BY-NC-SA 4.0")
    args = parser.parse_args()
    plan, *items = prepare(download=args.download_vocabulary)
    output = args.output
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], len(plan["contract"]["cases"]), "cases", flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        from scripts.verify_local_meaning import audit
        audit(output)
        print("Verified completed comparison without new predictions")
        return
    with (output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": plan["contract_sha256"]}, f)
    run(output, plan, *items)
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
