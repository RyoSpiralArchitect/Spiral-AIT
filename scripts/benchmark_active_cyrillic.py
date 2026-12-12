#!/usr/bin/env python3
"""Frozen real-prefix comparison. Never publish text, tokens, or learned forms."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_cyrillic_adapter as parent
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_context import (
    ActiveContextConfig, StringTextSource,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_cyrillic import (
    ActiveCyrillicSession, HyphenEvidence,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.heldout_corpus import parse_heldout_conllu

old, prior, read = parent.old, parent.prior, parent.read
CONFIG = ROOT / "configs/active-cyrillic-pilot.json"
ADAPTER = ROOT / ".cache/cyrillic-adapter-pilot-v1/adapter.json"
MODES = ("full", "fitted", "immediate", "fixed", "adaptive")
FIELDS = ("acquire_calls", "deliberate_acquire_calls", "model_calls", "commit_actions",
          "forced_splits", "max_window_chars_seen", "received_chars", "committed_chars")


def verify(path, expected):
    if old.file_hash(path) != expected:
        raise ValueError("File hash mismatch for " + path.name)


def inputs(cfg):
    previous = read(ROOT / "reports/cyrillic-adapter-2026-12-13/plan.json")
    base = previous["contract"]
    if old.digest(base) != cfg["parent_contract"] or previous["contract_sha256"] != cfg["parent_contract"]:
        raise ValueError("Incorrect parent contract")
    for name, sha in {**base["sources"], **cfg["input_sha256"]}.items():
        verify(ROOT / name, sha)
    verify(ADAPTER, cfg["adapter_sha256"])
    settings = read(ROOT / "configs/slavic-learning-pilot.json")
    checkpoint = ROOT / settings["checkpoint"]
    verify(checkpoint, base["checkpoints"][parent.BASE])
    # Reuse the complete date, duplicate and parallel-role guard before taking
    # any subsets. Lift the training and evaluation caps for this study.
    settings["caps_per_language"] = dict.fromkeys(old.ROLES, sys.maxsize)
    args = SimpleNamespace(legacy_sources=ROOT / "configs/pud-v2.18-sources.json",
                           legacy_cache=ROOT / ".cache/pud", slavic_cache=ROOT / ".cache/slavic-ud", download=False)
    data, _ = old.prepare_inputs(settings, args)
    train = [r for r in data["slavic_train"] if r["language"] == "uk"]
    if not {r["sample_id"] for r in base["train"]} <= {r["sample_id"] for r in train}:
        raise ValueError("Parent training rows missing")
    rows = [dict(r, group="parliament_hyphen") for r in data["evaluation"]
            if r["evaluation_role"] == "slavic_test" and r["language"] == "uk" and 2 in parent._layout(r["text"])[1]]
    if {r["document_id"] for r in rows} & {r["document_id"] for r in train}:
        raise ValueError("Overlapping parliamentary dates")
    legacy, _ = prior.load_pinned_sources(args.legacy_sources, args.legacy_cache)
    slavic, _ = prior.load_slavic_sources(ROOT / settings["slavic_manifest"], args.slavic_cache,
        pud_document_for_parallel={a.parallel_id: a.document_id for a in legacy})
    manifest = ROOT / "configs/retention-ood-v2.18-sources.json"
    cache = ROOT / ".cache/retention-ood"
    held, _ = prior.load_heldout_sources(manifest, cache)
    previous_texts = [a.text for a in [*legacy, *slavic, *held, *prior.iter_samples()]]
    revision = next(s["revision"] for s in read(manifest)["sources"] if s["language"] == "uk")
    dev = cache / "uk" / revision / "uk_iu-ud-dev.conllu"
    verify(dev, cfg["iu_dev"]["sha256"])
    records, rejected = parse_heldout_conllu(dev.read_bytes().decode("utf-8"), "uk", "UD_Ukrainian-IU")
    if rejected or any(not r.document_id for r in records) or (
            {r.document_id for r in records} & {r.document_id for r in held if r.language == "uk"}):
        raise ValueError("IU alignment or supplied document overlap")
    selected, receipt = prior.select_unseen(records, previous_texts, max_chars=settings["max_chars"],
        cap=cfg["expected"]["iu_other"] + cfg["expected"]["iu_hyphen"], seed=cfg["seed"])
    if receipt["available_per_language"]["uk"] != len(selected):
        raise ValueError("Incomplete IU dev evaluation")
    for r in selected:
        source = SimpleNamespace(**asdict(r), parallel_id=None, upstream_split="dev")
        group = "iu_hyphen" if 2 in parent._layout(r.text)[1] else "iu_other"
        rows.append(dict(old.row_record(source, "test", "iu:" + r.document_id), group=group))
    # Off-script diagnostics use previously evaluated cases. Keep the original
    # normalized exclusion and do not train on any of them.
    denied = {old.normalized_text(t["text"]) for t in train}
    for lang in ("en", "ja", "zh"):
        pool = [dict(r, group=lang) for r in base["new_cases"] if r["language"] == lang]
        by_id = {r.sentence_id: r for r in held if r.language == lang and not parent._layout(r.text)[0]}
        eligible = [r for r in pool if r["sentence_id"] in by_id]
        for r in old.select_rows(eligible, cfg["expected"][lang], cfg["seed"], lang):
            source = by_id[r["sentence_id"]]
            if (old.digest(source.segments) != r["labels_sha256"]
                    or hashlib.sha256(source.text.encode()).hexdigest() != r["source_sha256"]
                    or old.normalized_text(source.text) in denied):
                raise ValueError("Unexpected off-script input")
            rows.append(dict(r, text=source.text, segments=list(source.segments)))
    if Counter(r["group"] for r in rows) != cfg["expected"] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Evaluation cases changed")
    rows = old.select_rows(rows, len(rows), cfg["seed"], "episode")
    return checkpoint, train, rows, {"legacy_guard_count": len(previous_texts),
        "iu_exclusions": dict(Counter(r["reason"] for r in receipt["exclusions"]))}


def prepare():
    cfg = read(CONFIG)
    if any(os.getenv(k) != v for k, v in old.THREADS.items()):
        raise ValueError("Use one thread for OpenMP, OpenBLAS and Accelerate")
    checkpoint, train, rows, provenance = inputs(cfg)
    evidence = HyphenEvidence.fit(r["segments"] for r in train)
    cases = [{**{k: r[k] for k in ("sample_id", "source_sha256", "labels_sha256", "characters", "group")},
              "document_sha256": old.digest(r["document_group"])}
             for r in rows]
    contract = {"config": cfg, "runtime": parent.runtime(), "provenance": provenance,
                "sources": {**parent.fingerprints(), str(Path(__file__).relative_to(ROOT)): old.file_hash(__file__)},
                "train": len(train), "train_sha256": old.digest(train), "cases": cases,
                "evaluation_sha256": old.digest(rows), "modes": list(MODES),
                "length_histogram": list(evidence.lengths), "joined_forms": len(evidence.joined),
                "evidence_sha256": old.digest([sorted(evidence.joined), evidence.lengths]),
                "memory_cases": [r["sample_id"] for r in rows if r["group"] == "iu_hyphen"][:cfg["memory_cases"]]}
    return {"contract": contract, "contract_sha256": old.digest(contract)}, checkpoint, evidence, rows


def predict(model, evidence, config, text, mode):
    if mode == "full":
        return model.segment_text(text, use_aif=False), None
    session = ActiveCyrillicSession(model, evidence, config, mode=mode)
    result = session.run(StringTextSource(text))
    if not result["done"] or result["metrics"]["trace_truncated"]:
        raise ValueError("Incomplete episode or truncated trace")
    return result["tokens"], result


def score(row, mode, tokens, result, elapsed):
    text, gold = row["text"], row["segments"]
    target = old.boundary_targets(text, gold)
    predicted = old.boundary_targets(text, tokens)
    cuts = [i for i, key in enumerate(parent._layout(text)[1]) if key == 2]
    values = {"prediction_sha256": old.digest(tokens), "elapsed_ns": elapsed,
              "nonwhite": old.boundary_counts(text, gold, tokens, exclude_whitespace=True),
              "hyphen": {"tp": sum(int(predicted[i] == target[i] == 1) for i in cuts),
                         "fp": sum(int(predicted[i] > target[i]) for i in cuts),
                         "fn": sum(int(predicted[i] < target[i]) for i in cuts), "positions": len(cuts)}}
    if mode != "full":
        m = result["metrics"]
        metrics = {k: m[k] for k in FIELDS}
        metrics["wait_sum"] = sum(int(k) * n for k, n in m["wait_char_histogram"].items())
        events = []
        for t in result["trace"]:
            if t["reason"] == "modeled_value_of_context":
                i = t["focus_offset"] - 1
                events.append({"offset": i + 1, "requested": t["requested_chars"], "received": t["acquired_chars"],
                               "before": t["probability"], "after": t["observed_probability"],
                               "was_error": bool((t["probability"] >= .5) != target[i]),
                               "is_error": bool((t["observed_probability"] >= .5) != target[i]),
                               "final_error": bool(predicted[i] != target[i]), "internal": i in cuts})
        values.update(metrics=metrics, reads=events)
    return values


def evaluate(output, plan, checkpoint, evidence, rows):
    contract = plan["contract"]
    cfg = contract["config"]
    model = parent.CyrillicSegmenter(read(checkpoint), read(ADAPTER))
    before = old.digest(model._model.state_dict())
    config = ActiveContextConfig(**cfg["active"])
    receipts = []
    for index, row in enumerate(rows):
        key = row["sample_id"]
        modes = sorted(MODES, key=lambda m: old.digest([cfg["seed"], key, m]))
        record = {"sample_id": key, "conditions": {}}
        for mode in modes:
            start = time.perf_counter_ns()
            tokens, result = predict(model, evidence, config, row["text"], mode)
            elapsed = time.perf_counter_ns() - start
            record["conditions"][mode] = score(row, mode, tokens, result, elapsed)
            del result
        receipts.append(record)
        if (index + 1) % 100 == 0:
            print(index + 1, "paired cases complete", flush=True)
    for row, record in zip(rows, receipts):
        if row["sample_id"] not in contract["memory_cases"]:
            continue
        for mode, stored in record["conditions"].items():
            gc.collect()
            tracemalloc.start()
            try:
                tokens, result = predict(model, evidence, config, row["text"], mode)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            if score(row, mode, tokens, result, stored["elapsed_ns"]) != stored:
                raise ValueError("Memory replay differed")
            stored["peak_bytes"] = peak
            del result
    if before != old.digest(model._model.state_dict()):
        raise ValueError("Parent model changed")
    payload = b"".join((json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode() for r in receipts)
    with (output / "paired_scores.jsonl.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    old.immutable_json(output / "complete.json", {"contract_sha256": plan["contract_sha256"],
        "model_sha256": before, "paired_sha256": old.file_hash(output / "paired_scores.jsonl.gz")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan, checkpoint, evidence, rows = prepare()
    output = args.output
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], len(rows), "cases", flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        receipt = read(output / "complete.json")
        if receipt["contract_sha256"] != plan["contract_sha256"]:
            raise ValueError("Mismatched receipt")
        verify(output / "paired_scores.jsonl.gz", receipt["paired_sha256"])
        print("Verified completed run without new inference")
        return
    # Exclusive creation retains interrupted attempts and blocks silent retries.
    with (output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": plan["contract_sha256"]}, f)
    evaluate(output, plan, checkpoint, evidence, rows)
    print("Evaluation complete", flush=True)


if __name__ == "__main__":
    main()
