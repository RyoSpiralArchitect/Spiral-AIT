#!/usr/bin/env python3
"""Prospective paired streaming and change-detection study on fixed text."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import gzip
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import document_rule_inputs as inputs
from scripts.document_rule_inputs import CONFIG, PARENT, old, previous, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_session import DocumentCyrillicSession
from spiralreality_AIT_onepass_aifcore_integrated.integrated.fitted_lookahead import FittedLookaheadSession


def panels(docs, cfg):
    """Use all earlier eligible sentences for state, score only frozen cases."""
    keep = set()
    for pool in cfg["expected_cases"]:
        if pool in ("en", "ja", "zh", "other"):
            continue
        candidates = [r for d in docs for r in d if r["pool"] == pool and not r["connector"]]
        keep.update(r["sample_id"] for r in old.select_rows(candidates, cfg["other_per_pool"], cfg["seed"], pool))
    cases = []
    for doc in docs:
        for index, row in enumerate(doc):
            group = row["pool"]
            if group not in ("en", "ja", "zh") and not row["connector"]:
                if row["sample_id"] not in keep:
                    continue
                group = "other"
            cases.append({**{k: row[k] for k in ("sample_id", "characters", "source_sha256", "labels_sha256", "pool")},
                          "group": group, "document_sha256": old.digest(row["document_group"]), "index": index})
    order = old.select_rows(cases, len(cases), cfg["seed"], "order")
    if Counter(c["group"] for c in order) != cfg["expected_cases"]:
        raise ValueError("Unexpected panel size")
    return order


def sections(docs, cfg):
    """Nonoverlapping passage pairs, each from within one document."""
    size = cfg["switches"]["section_chars"]
    n = cfg["switches"]["pairs"]
    samples = {}
    for pool, style in (("iu_unseen", "lexical"), ("parliament", "joined")):
        chunks = []
        for doc in docs:
            if doc[0]["pool"] != pool:
                continue
            text = " ".join(r["text"] for r in doc)
            # At most one pair per IU document. The two parliamentary dates
            # supply repeated disjoint sections, never 24 independent dates.
            for start in range(0, len(text) - 2 * size + 1, 2 * size):
                chunks.append((text[start:start + size - 1] + " ", text[start + size:start + 2 * size - 1] + " "))
                if pool == "iu_unseen":
                    break
        if len(chunks) < n:
            raise ValueError("Not enough disjoint sections")
        samples[style] = sorted(chunks, key=lambda x: old.digest([cfg["seed"], x]))[:n]
    return [dict(joined=a, lexical=b) for a, b in zip(samples["joined"], samples["lexical"])]


def prepare(*, download=False):
    cfg = read(CONFIG)
    if any(os.getenv(k) != v for k, v in old.THREADS.items()):
        raise ValueError("Use one thread for OpenMP, OpenBLAS and Accelerate")
    checkpoint, evidence, rules, docs, info = inputs.build(cfg, download=download)
    if read(PARENT / "plan.json")["contract"]["config"]["active"] != cfg["active"]:
        raise ValueError("Parent read budgets changed")
    previous.verify(PARENT / "paired_scores.jsonl.gz", read(PARENT / "complete.json")["paired_sha256"])
    cases = panels(docs, cfg)
    paired = sections(docs, cfg)
    hashes = {**previous.parent.fingerprints(), **{str(p.relative_to(ROOT)): old.file_hash(p)
              for p in (Path(__file__).resolve(), Path(inputs.__file__), Path(previous.__file__))}}
    contract = {"config": cfg, "sources": hashes, "runtime": previous.parent.runtime(), "inputs": info,
                "cases": cases, "section_hashes": [{s: list(map(old.digest, parts)) for s, parts in p.items()} for p in paired],
                "memory_cases": [c["sample_id"] for c in cases if c["group"] == "iu_unseen"][:cfg["memory_pairs"]],
                "model_sha256": old.file_hash(checkpoint), "adapter_sha256": old.file_hash(previous.ADAPTER)}
    return {"contract": contract, "contract_sha256": old.digest(contract)}, checkpoint, evidence, rules, docs, paired


def detect(rules, text, cfg, *, confirmed_start=None):
    """Only the explicit confirmation control has access to a rule label."""
    s = cfg["switches"]
    state = rules.initial()
    stride, size = s["delivery_chars"], s["section_chars"]
    events, middle = [], None
    if len(text) != size * 2 or size % stride or s["confirmation_stride"] % stride:
        raise ValueError("Unaligned switch fixture")
    for pos in range(stride, len(text) + 1, stride):
        update = rules.observe(state, text[pos - stride:pos], end=pos == len(text))
        state = update.state
        events.extend([pos, c.current, c.source] for c in update.changes)
        if confirmed_start and pos % s["confirmation_stride"] == 0:
            end = "joined" if confirmed_start == "lexical" else "lexical"
            update = rules.confirm(state, rule=confirmed_start if pos <= size else end,
                                   observation_id=pos, reliability=s["reliability"])
            state = update.state
            events.extend([pos, c.current, c.source] for c in update.changes)
        if pos == size:
            middle = state.lexical
    return {"middle": middle, "end": state.lexical, "events": events, "updates": state.updates,
            "confirmations": len(text) // s["confirmation_stride"] if confirmed_start else 0}


def switches(rules, pairs, cfg):
    stationary = DocumentRules.from_state({**rules.export_state(), "hazard": 0.0})
    records = []
    for i, pair in enumerate(pairs):
        for start, end in (("joined", "lexical"), ("lexical", "joined")):
            same = "".join(pair[start])
            changed = pair[start][0] + pair[end][1]
            # One prediction serves both sets of reference labels when input
            # is identical. Hidden rule changes contain no new text evidence.
            records.append({"pair": i, "start": start,
                            "stationary": detect(rules, same, cfg),
                            "swapped": detect(rules, changed, cfg),
                            "no_hazard": detect(stationary, changed, cfg),
                            "confirmed_hidden": detect(rules, same, cfg, confirmed_start=start)})
    return records


def states(docs, rules, cases):
    # A pure prefix pass supplies only the state BEFORE each scored sentence.
    # Check the final state against the independent single-delivery reference.
    ids = {case["sample_id"] for case in cases}
    table = {}
    for doc in docs:
        state = rules.initial()
        for row in doc:
            before = state
            update = rules.observe(before, row["text"], end=True)
            state = update.state
            if row["sample_id"] in ids:
                table[row["sample_id"]] = (row, before, state)
    return table


def predict(model, evidence, rules, before, config, text, arm):
    if arm in ("fitted", "lexical"):
        cls = FittedLookaheadSession if arm == "fitted" else previous.ActiveCyrillicSession
        session = cls(model, evidence, config, mode="adaptive")
    else:
        if arm == "neutral":
            rules = DocumentRules({})
        mode = "adaptive" if arm in ("reset", "neutral") else arm
        state = None if arm in ("reset", "neutral") else before
        session = DocumentCyrillicSession(model, evidence, rules, config, mode=mode, state=state)
    result = session.run(previous.StringTextSource(text))
    if not result["done"] or result["metrics"]["trace_truncated"]:
        raise ValueError("Incomplete session")
    return result, getattr(session, "belief", None)


def measure(model, evidence, rules, config, sample, arm, *, memory=False):
    row, before, after = sample
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        started = time.perf_counter_ns()
        result, state = predict(model, evidence, rules, before, config, row["text"], arm)
        elapsed = time.perf_counter_ns() - started
        if memory:
            peak = tracemalloc.get_traced_memory()[1]
    finally:
        if memory:
            tracemalloc.stop()
    # The scorer first sees gold here, after the final commit.
    outcome = previous.score(row, arm, result["tokens"], result, elapsed)
    if state is not None:
        if arm in ("immediate", "fixed", "adaptive") and state != after:
            raise ValueError("Observation order or evidence duplication mismatch")
        if arm == "reset" and state != rules.observe(rules.initial(), row["text"], end=True).state:
            raise ValueError("Sentence reset mismatch")
        if arm == "neutral" and state.lexical != 0.5:
            raise ValueError("Unexpected adaptation under neutral prior")
        outcome["rule"] = {k: result["metrics"][k] for k in ("rule_words", "rule_updates", "rule_switches",
                                                               "lexical_probability", "rule_confirmations")}
    if memory:
        outcome["peak_bytes"] = peak
    return outcome


def references():
    with gzip.open(PARENT / "paired_scores.jsonl.gz", "rt") as f:
        primary = {row["sample_id"]: row["conditions"]["adaptive"] for row in map(json.loads, f)}
    diagnostic = {r["sample_id"]: r["conditions"]["adaptive"] for r in read(PARENT / "fitted_lookahead.json")["pairs"]}
    return {"lexical": primary, "fitted": diagnostic}


def evaluate(output, plan, checkpoint, evidence, rules, docs, paired):
    contract = plan["contract"]
    cfg = contract["config"]
    config = previous.ActiveContextConfig(**cfg["active"])
    model = previous.parent.CyrillicSegmenter(read(checkpoint), read(previous.ADAPTER))
    initial = old.digest(model._model.state_dict())
    lookup = states(docs, rules, contract["cases"])
    changes = switches(rules, paired, cfg)
    old.immutable_json(output / "switches.json", changes)
    prior = references()
    records = []
    started = time.monotonic()
    with (output / "per_case.jsonl").open("x") as handle:
        for index, case in enumerate(contract["cases"], 1):
            key = case["sample_id"]
            sample = lookup[key]
            row, before, after = sample
            modes = sorted(cfg["arms"], key=lambda a: old.digest([cfg["seed"], a, key]))
            record = {"sample_id": key, "before": before.lexical, "after": after.lexical,
                      "prior_characters": before.characters, "conditions": {}}
            for arm in modes:
                stats = measure(model, evidence, rules, config, sample, arm)
                ref = prior.get(arm, {}).get(key)
                if ref and any(ref[k] != stats[k] for k in ("prediction_sha256", "nonwhite", "hyphen", "metrics")):
                    raise ValueError(f"{arm} control failed to reproduce at {key}")
                record["conditions"][arm] = stats
            records.append(record)
            handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            handle.flush()
            if index % 40 == 0:
                print(index, "paired cases complete in", round(time.monotonic() - started, 1), "seconds", flush=True)
    for record in records:
        if record["sample_id"] in contract["memory_cases"]:
            for arm, expected in record["conditions"].items():
                stats = measure(model, evidence, rules, config, lookup[record["sample_id"]], arm, memory=True)
                peak = stats.pop("peak_bytes")
                stats["elapsed_ns"] = expected["elapsed_ns"]
                if stats != expected:
                    raise ValueError("Memory replay mismatch")
                expected["peak_bytes"] = peak
    if initial != old.digest(model._model.state_dict()):
        raise ValueError("Weights changed")
    scores = output / "paired_scores.jsonl.gz"
    with scores.open("xb") as f:
        raw = "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in records)
        f.write(gzip.compress(raw.encode(), mtime=0))
    old.immutable_json(output / "complete.json", {"contract_sha256": plan["contract_sha256"],
        "scores_sha256": old.file_hash(scores), "switches_sha256": old.file_hash(output / "switches.json"),
        "unchanged_model_sha256": initial, "style_sha256": old.digest(rules.export_state())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--download", action="store_true", help="Acquire missing new sources from the pinned manifest")
    args = parser.parse_args()
    plan, *data = prepare(download=args.download)
    output = args.output
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], len(plan["contract"]["cases"]), "cases", flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        receipt = read(output / "complete.json")
        if receipt["contract_sha256"] != plan["contract_sha256"]:
            raise ValueError("Mismatched receipt")
        previous.verify(output / "paired_scores.jsonl.gz", receipt["scores_sha256"])
        previous.verify(output / "switches.json", receipt["switches_sha256"])
        print("Verified completed run. No new inference.")
        return
    with (output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": plan["contract_sha256"]}, f)
    evaluate(output, plan, *data)
    print("Completed frozen comparison.", flush=True)


if __name__ == "__main__":
    main()
