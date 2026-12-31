#!/usr/bin/env python3
"""Separate the effect of document odds, observable context and learned roles."""
from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path
import re
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_context_roles as role, meaning_panels
from scripts import verify_phrase_rules as baseline
from scripts.benchmark_phrase_rules import first, panels, primary, previous, old, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated.observation_value import ValueCyrillicSession

CONFIG = ROOT / "configs/observation-value-diagnostic.json"


def _bridge(folder, cohorts, observations, spec):
    plan, (train, _) = role.prepare(folder)
    if plan["contract_sha256"] != spec["role_contract"]:
        raise ValueError("Role data changed")
    def spans(text):
        key = re.sub(r"\s+", "", old.normalized_text(text))
        return meaning_panels._spans(key)
    blocked = {s for docs, _ in cohorts for doc in docs for row in doc for s in spans(row["text"])}
    excluded = set()
    for path in folder.glob("*/*.txt"):
        key = old.file_hash(path)
        if key in train and any(s in blocked for s in spans(path.read_text())):
            excluded.add(key)
    examples = [item for key, doc in train.items() if key not in excluded for item in doc]
    roles = role.roles.ContextRoles(examples)
    entries, labels, _ = first.local.examples()
    lexicon = role.roles.ContextLexicon(entries, roles)
    model = first.local.LocalMeaning.fit(lexicon, labels, observations=observations)
    return model, {"excluded": len(excluded), "labels": len(examples),
                   "roles_sha256": old.digest(sorted(roles.table.items())), "inventory": first.inventory(model)}


def prepare(folder):
    spec = read(CONFIG)
    parent = read(baseline.REPORT / "plan.json")["contract"]
    previous.verify(baseline.REPORT / "complete.json", spec["parent_receipt"])
    previous.verify(baseline.REPORT / "paired_scores.jsonl.gz", read(baseline.REPORT / "complete.json")["scores_sha256"])
    if old.digest(parent) != spec["parent_contract"]:
        raise ValueError("Unexpected phrase comparison")
    for path, sha in parent["sources"].items():
        previous.verify(ROOT / path, sha)
    base, cp, evidence, profiles, rules, cohorts, info = panels.collect(parent["config"])
    seen = {c["sample_id"] for c in parent["cases"]}
    if (info != parent["inputs"] or sorted(parent["cases"], key=old.digest)
            != sorted([c for _, items in cohorts for c in items], key=old.digest)):
        raise ValueError("Different phrase profile or context")
    _, train, _, _ = previous.inputs(read(primary.PARENT / "plan.json")["contract"]["config"])
    observations = [t["text"] for t in train]
    contrast, _ = primary.inputs._contrast(primary.inputs.extra_files(base["config"])["contrast"],
        [r["text"] for doc in cohorts[0][0] for r in doc] + observations)
    if old.digest(contrast) != base["inputs"]["contrast_sha256"]:
        raise ValueError("Different contrast")
    training = observations + contrast + [t for t, _ in first.local.examples()[1]]
    streams, fresh, extra = panels._extend(cohorts[0][0], {"contract": base}, training, spec)
    fresh = [{**c, "group": "iu_extra_long"} for c in fresh if c["sample_id"] not in seen]
    if len(fresh) != 6 or not all(640 < c["characters"] <= spec["max_chars"] for c in fresh):
        raise ValueError("Different stress test")
    cohorts.append((streams, fresh))
    profiles["bridge"], bridge_info = _bridge(folder, cohorts, observations, spec)
    cases = old.select_rows(parent["cases"] + fresh, len(seen) + len(fresh), spec["seed"], "observation-order")
    table = {}
    for docs, subset in cohorts:
        table.update(primary.states(docs, rules["adaptive"], subset))
    if len(table) != len(cases):
        raise ValueError("Missing or repeated source identity")
    files = [Path(p).resolve() for p in (role.__file__, __file__)]
    contract = {"config": spec, "active": {**parent["active"], "trace_limit": spec["trace_limit"]},
                "sources": {**parent["sources"], **base["sources"],
                            **{str(p.relative_to(ROOT)): old.file_hash(p) for p in files}},
                "runtime": base["runtime"], "memory_cases": parent["memory_cases"],
                "cases": cases, "extra": extra, "bridge": bridge_info}
    return {"contract": contract, "contract_sha256": old.digest(contract)}, cp, evidence, profiles, rules["adaptive"], table


def measure(model, evidence, profiles, rules, config, sample, arm, *, memory=False):
    row, before, expected = sample
    profile = profiles[arm if arm in ("bridge", "surface") else "authored"]
    kwargs = {"mode": arm if arm in ("fixed", "immediate") else "adaptive", "use_document": arm != "no_document",
              "local_odds": 2 if arm in ("original", "value_only") else 9,
              "information_only": arm not in ("original", "odds_only")}
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        started = time.perf_counter_ns()
        session = ValueCyrillicSession(model, evidence, rules, profile, config, state=before, **kwargs)
        result = session.run(previous.StringTextSource(row["text"]))
        elapsed = time.perf_counter_ns() - started
        if memory:
            peak = tracemalloc.get_traced_memory()[1]
    finally:
        if memory:
            tracemalloc.stop()
    if (not result["done"] or result["metrics"]["trace_truncated"] or expected != session.belief
            or "".join(result["tokens"]) != row["text"]):
        raise ValueError("Divergent belief, incomplete trace or loss of text")
    value = previous.score(row, arm, result["tokens"], result, elapsed)
    value.update(first._explain(row, result))
    value["rule"] = {k: result["metrics"][k] for k in ("rule_words", "rule_updates", "rule_switches",
                                                        "lexical_probability", "rule_confirmations")}
    value["offers"] = sum("value_model" in event for event in result["trace"])
    for event in result["trace"]:
        if event["reason"] == "modeled_value_of_context" and event.get("value_model") != (
                "visible_prefix" if kwargs["information_only"] else "action_loss"):
            raise ValueError("Wrong value model")
    if memory:
        value["peak_bytes"] = peak
    return value


def run(output, plan, cp, evidence, profiles, rules, table):
    contract = plan["contract"]
    config = previous.ActiveContextConfig(**contract["active"])
    model = previous.parent.CyrillicSegmenter(read(cp), read(previous.ADAPTER))
    model_hash = old.digest(model._model.state_dict())
    spec = contract["config"]
    rows = []
    for i, case in enumerate(contract["cases"], 1):
        key = case["sample_id"]
        _, before, after = table[key]
        arms = sorted(spec["arms"], key=lambda a: old.digest([spec["seed"], key, a]))
        scores = {a: measure(model, evidence, profiles, rules, config, table[key], a) for a in arms}
        rows.append({"sample_id": key, "before": before.lexical, "after": after.lexical,
                     "prior_characters": before.characters, "conditions": scores})
        if i % 50 == 0:
            print(i, "paired cases complete", flush=True)
    print("Tracing separate memory replays", flush=True)
    for row in rows:
        key = row["sample_id"]
        if key in contract["memory_cases"]:
            for arm, stored in row["conditions"].items():
                peak = measure(model, evidence, profiles, rules, config, table[key], arm, memory=True)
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
    parser.add_argument("--data", type=Path, required=True, help="Local NER-UK v2.0/data directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan, *items = prepare(args.data)
    output = args.output
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], len(plan["contract"]["cases"]), "cases", flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        from scripts.verify_observation_value import audit
        audit(output)
        print("Verified completed comparison without new predictions")
        return
    with (output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": plan["contract_sha256"]}, f)
    run(output, plan, *items)
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
