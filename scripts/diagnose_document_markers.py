#!/usr/bin/env python3
"""Separate post-hoc training-only marker profile and confirmation controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_document_rules as primary
from scripts.benchmark_document_rules import old, read, previous, inputs, DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated import marker_rules

CONFIG = ROOT / "configs/document-markers-diagnostic.json"
REPORT = ROOT / "reports/document-rules-2026-12-31"


def fit(cfg, spec, docs, expected):
    _, train, _, _ = previous.inputs(read(inputs.PARENT / "plan.json")["contract"]["config"])
    surfaces = [r["text"] for doc in docs for r in doc] + [r["text"] for r in train]
    contrast, _ = inputs._contrast(inputs.extra_files(cfg)["contrast"], surfaces)
    if old.digest(contrast) != expected["contrast_sha256"] or old.digest(train) != expected["training_sha256"]:
        raise ValueError("Different training pools")
    groups = defaultdict(list)
    for row in train:
        groups[row["document_id"]].append(row["text"])
    return marker_rules.fit_marker_rules(groups.values(), contrast, lift=spec["lift"],
                                         min_length=spec["min_length"], **cfg["rules"])


def prepare():
    spec = read(CONFIG)
    parent = read(REPORT / "plan.json")
    if parent["contract_sha256"] != spec["parent_contract"] or old.digest(parent["contract"]) != spec["parent_contract"]:
        raise ValueError("Different primary comparison")
    receipt = read(REPORT / "complete.json")
    previous.verify(REPORT / "paired_scores.jsonl.gz", receipt["scores_sha256"])
    plan, checkpoint, evidence, reference, docs, replay = primary.prepare()
    base = plan["contract"]
    if {k: v for k, v in base.items() if k != "sources"} != {
            k: v for k, v in parent["contract"].items() if k != "sources"}:
        raise ValueError("Different inputs, panels or runtime")
    for path, sha in parent["contract"]["sources"].items():
        if base["sources"].get(path) != sha:
            raise ValueError("Primary numerical sources changed")
    cfg = {**base["config"], "arms": spec["arms"]}
    rules = fit(cfg, spec, docs, base["inputs"])
    n = cfg["switches"]["pairs"]
    extended = {**cfg, "switches": {**cfg["switches"], "pairs": n + spec["extra_pairs"]}}
    pairs = primary.sections(docs, extended)
    if pairs[:n] != replay:
        raise ValueError("Switch stimuli changed")
    extra = pairs[n:]
    contract = {**base, "config": cfg, "diagnostic": spec,
                "parent_receipt_sha256": old.file_hash(REPORT / "complete.json"),
                "sources": {**base["sources"], str(Path(__file__).resolve().relative_to(ROOT)): old.file_hash(__file__)},
                "additional_sections": [{s: list(map(old.digest, parts)) for s, parts in p.items()} for p in extra],
                "markers": {"style_sha256": old.digest(rules.export_state()),
                            "hits": sum(v < 0 for v in rules.log_ratios.values()),
                            "background": sum(v > 0 for v in rules.log_ratios.values()),
                            "bin_weights": sorted(set(rules.log_ratios.values()))}}
    return {"contract": contract, "contract_sha256": old.digest(contract)}, checkpoint, evidence, rules, docs, replay, extra, reference


def confirmation_control(cfg, spec, pair):
    """Keep the text constant. Only a separate, controlled label channel speaks."""
    s = cfg["switches"]
    size, stride = s["section_chars"], s["confirmation_stride"]
    rules = DocumentRules({}, **{k: cfg["rules"][k] for k in ("confidence", "prior", "hazard")})
    rows = []
    for start, end in (("joined", "lexical"), ("lexical", "joined")):
        text = "".join(pair[start])
        for swapped in (False, True):
            for corrupt in (False, True):
                state = rules.initial()
                events = []
                for i, pos in enumerate(range(stride, len(text) + 1, stride), 1):
                    state = rules.observe(state, text[pos - stride:pos], end=pos == len(text)).state
                    inverted = corrupt and i in spec["corrupted_confirmation_numbers"]
                    label = end if (swapped and pos > size) != inverted else start
                    result = rules.confirm(state, rule=label, observation_id=pos, reliability=s["reliability"])
                    state = result.state
                    events.extend([c.offset, c.current, c.source] for c in result.changes)
                    if pos == size:
                        middle = state.lexical
                rows.append(dict(start=start, swapped=swapped, corrupt=corrupt, middle=middle, end=state.lexical,
                                 confirmations=len(text) // stride, updates=state.updates, events=events))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan, checkpoint, evidence, rules, docs, replay, extra, reference = prepare()
    output, contract = args.output, plan["contract"]
    old.immutable_json(output / "plan.json", plan)
    print(plan["contract_sha256"], contract["markers"], flush=True)
    if args.prepare_only:
        return
    if (output / "complete.json").exists():
        from scripts.verify_document_markers import audit
        audit(output)
        print("Verified completed diagnostic. No new inference.")
        return
    with (output / "attempt.json").open("x") as f:
        f.write(plan["contract_sha256"] + "\n")
    spec, cfg = contract["diagnostic"], contract["config"]
    # With all text weights zero, only confirmations can move the belief.
    # Require identical decisions across every passage and store one copy.
    controls = confirmation_control(cfg, spec, replay[0])
    if not all(confirmation_control(cfg, spec, pair) == controls for pair in replay[1:] + extra):
        raise ValueError("Text leaked into confirmation-only decisions")
    supplement = {"extra_reference": primary.switches(reference, extra, cfg),
                  "extra_markers": primary.switches(rules, extra, cfg), "confirmation_only": controls}
    old.immutable_json(output / "controls.json", supplement)
    primary.evaluate(output, plan, checkpoint, evidence, rules, docs, replay)
    old.immutable_json(output / "diagnostic.json", {"controls_sha256": old.file_hash(output / "controls.json"),
                                                    "receipt_sha256": old.file_hash(output / "complete.json")})
    print("Completed marker diagnostic.", flush=True)


if __name__ == "__main__":
    main()
