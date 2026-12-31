#!/usr/bin/env python3
"""Complete the connector by word-completion factorial with the same four inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_delivery_offsets as offsets, verify_delivery_offsets as parent
from scripts.benchmark_delivery_offsets import first, old, previous, read, study
from scripts.delivery_documents import crosswalk
from spiralreality_AIT_onepass_aifcore_integrated.integrated import selective_context as policy

CONFIG = ROOT / "configs/read-scope-diagnostic.json"


def prepare(folder):
    spec = read(CONFIG)
    archive = read(parent.REPORT / "plan.json")
    previous.verify(parent.REPORT / "complete.json", spec["parent_receipt"])
    previous.verify(parent.REPORT / "summary.json", spec["parent_summary"])
    for path, sha in read(parent.REPORT / "complete.json")["scores_sha256"].items():
        previous.verify(parent.REPORT / path, sha)
    if (archive["contract_sha256"] != spec["parent_contract"] or old.digest(archive["contract"]) != spec["parent_contract"]
            or archive["contract"]["script_sha256"] != old.file_hash(offsets.__file__)
            or spec["initial_chars"] != archive["contract"]["config"]["initial_chars"]):
        raise ValueError("Changed offset plan")
    source, *bundle = study.prepare(folder)
    base = source["contract"]
    # Reconstruct the prior manifest and bind the one new module separately.
    module = str(Path(policy.__file__).resolve().relative_to(ROOT))
    original = {**base, "sources": {k: v for k, v in base["sources"].items() if k != module}}
    if (old.tree(original) != read(parent.parent.REPORT / "plan.json")["contract"]
            or old.digest(original) != archive["contract"]["config"]["parent_contract"]
            or base["sources"].get(module) != old.file_hash(policy.__file__)):
        raise ValueError("Changed inputs or unexpected source change")
    links = read(parent.REPORT / "documents.json")
    if any(links[k] != v for k, v in crosswalk(base["cases"], bundle[-1]).items()):
        raise ValueError("Changed source documents")
    contract = {"config": spec, "sources": {module: base["sources"][module],
                str(Path(__file__).resolve().relative_to(ROOT)): old.file_hash(__file__)},
                "base_sha256": source["contract_sha256"], "documents_sha256": old.digest(links)}
    return {"contract": contract, "contract_sha256": old.digest(contract)}, base, bundle


def measure(model, evidence, profiles, rules, config, sample, arm):
    row, before, expected = sample
    scope = arm.split("_")[-1]
    profile = profiles["bridge" if arm.startswith("bridge") else "authored"]
    start = time.perf_counter_ns()
    session = policy.SelectiveCyrillicSession(model, evidence, rules, profile, config, state=before,
                                             read_scope=scope)
    result = session.run(previous.StringTextSource(row["text"]))
    elapsed = time.perf_counter_ns() - start
    if (not result["done"] or result["metrics"]["trace_truncated"] or expected != session.belief
            or "".join(result["tokens"]) != row["text"]):
        raise ValueError("Different context, truncated trace or incomplete output")
    score = previous.score(row, arm, result["tokens"], result, elapsed)
    score.update(first._explain(row, result))
    score["rule"] = {k: result["metrics"][k] for k in ("rule_words", "rule_updates", "rule_switches",
                                                     "lexical_probability", "rule_confirmations")}
    score["offers"] = sum("value_model" in event for event in result["trace"])
    score["visible"] = [offsets.visible_right_length(e, row["text"]) for e in result["trace"]
                        if e["reason"] == "modeled_value_of_context"]
    if any(bool(v) != (scope == "completion") for v in score["visible"]):
        raise ValueError("Purchase outside selected stage")
    return score


def run_offset(folder, n, checksum):
    plan, base, (cp, evidence, profiles, rules, table) = prepare(folder)
    if plan["contract_sha256"] != checksum:
        raise ValueError("Worker saw different inputs")
    model = previous.parent.CyrillicSegmenter(read(cp), read(previous.ADAPTER))
    model_hash = read(parent.REPORT / "complete.json")["unchanged_model_sha256"]
    if old.digest(model._model.state_dict()) != model_hash:
        raise ValueError("Different initial weights")
    spec = plan["contract"]["config"]
    config = previous.ActiveContextConfig(**{**base["active"], "initial_chars": n})
    results = []
    for i, case in enumerate(base["cases"], 1):
        key = case["sample_id"]
        _, before, after = table[key]
        arms = sorted(spec["arms"], key=lambda a: old.digest([spec["seed"], key, a]))
        scores = {a: measure(model, evidence, profiles, rules, config, table[key], a) for a in arms}
        results.append({"sample_id": key, "before": before.lexical, "after": after.lexical,
                        "prior_characters": before.characters, "initial_chars": n, "conditions": scores})
        if i % 200 == 0:
            print("Initial", n, "paired sentences", i, flush=True)
    if old.digest(model._model.state_dict()) != model_hash:
        raise ValueError("Weights changed")
    payload = b"".join((json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode() for r in results)
    print("Initial", n, "completed", len(results), "sentences", flush=True)
    return gzip.compress(payload, mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local NER-UK v2.0/data directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    output = args.output
    plan, base, bundle = prepare(args.data)
    del bundle
    old.immutable_json(output / "plan.json", plan)
    spec = plan["contract"]["config"]
    checksum = plan["contract_sha256"]
    print(checksum, len(base["cases"]), "paired sentences", flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        from scripts.verify_read_scope import audit
        audit(output)
        print("Verified prior comparison")
        return
    with (output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": checksum}, f)
    hashes = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as workers:
        futures = {n: workers.submit(run_offset, args.data, n, checksum) for n in spec["initial_chars"]}
        for n, future in futures.items():
            path = output / f"initial-{n}.jsonl.gz"
            payload = future.result()
            with path.open("xb") as f:
                f.write(payload)
            hashes[path.name] = old.file_hash(path)
    old.immutable_json(output / "complete.json", {"contract_sha256": checksum, "scores_sha256": hashes,
        "unchanged_model_sha256": read(parent.REPORT / "complete.json")["unchanged_model_sha256"]})
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
