#!/usr/bin/env python3
"""Watch a small authored example revise its hyphen decisions while reading."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_context import ActiveContextConfig, StringTextSource
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_cyrillic import HyphenEvidence
from spiralreality_AIT_onepass_aifcore_integrated.integrated.cyrillic_adapter import CyrillicSegmenter
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_session import DocumentCyrillicSession
from spiralreality_AIT_onepass_aifcore_integrated.integrated.onepass_ait import OnePassAIT, StudentTrainingConfig

PROBE = "Київ-Львів"
EXAMPLE = ("Шановні колеги, прошу голосувати.", PROBE, "Ліс і річка. Дім, вітер, зорі, дощ і озеро.", PROBE)


def authored_model():
    """Train a tiny base and sidecar locally. Neither observes the probe."""
    examples = [
        ["Blue", "-", "yellow", "."], ["forest", " ", "and", " ", "rain", "."],
        ["green", "-", "black"], ["a", "!", "b", "?", "c", "!"], ["light", " ", "wind", "."],
        ["East", "-", "West", "."], ["Київ", " ", "і", " ", "Львів", "."],
        ["Крим", "-", "Одеса", "."], ["Ліс", " ", "і", " ", "річка", "."],
    ]
    joined = [["синьо-жовтий"], ["будь-який"], ["чорно-білий", " ", "кіт", "."],
              ["північно-західний", " ", "вітер", "."]]
    model = OnePassAIT(latent_dim=8, encoder_layers=1, encoder_heads=2, encoder_backend="numpy", seed=23)
    model.train_student(["".join(r) for r in examples], examples, StudentTrainingConfig(
        lexical_buckets=64, epochs=25, phase_lr=0, validation_split=0))
    segmenter = CyrillicSegmenter(model.state_dict())
    segmenter.fit(["".join(r) for r in joined], joined)
    return segmenter, HyphenEvidence.fit(joined)


def replay(segmenter, evidence, *, mode="adaptive", call_cost=.002, reset=False):
    # These deliberately strong word weights illustrate how the mechanism
    # works. The research comparison fits its profiles on separate text.
    rules = DocumentRules({"шановні": -1.5, "колеги": -1.5, "голосувати": -1.5, "ліс": 1.5,
                           "річка": 1.5, "дім": 1.5, "вітер": 1.5, "зорі": 1.5, "дощ": 1.5, "озеро": 1.5})
    cfg = ActiveContextConfig(initial_chars=5, horizon=1, learn_dynamics=False, call_cost=call_cost)
    state = rules.initial()
    rows = []
    for text in EXAMPLE:
        before = rules.initial() if reset else state
        session = DocumentCyrillicSession(segmenter, evidence, rules, cfg, state=before, mode=mode)
        result = session.run(StringTextSource(text))
        state = session.belief
        if not result["done"] or "".join(result["tokens"]) != text or result["metrics"]["trace_truncated"]:
            raise RuntimeError("Incomplete example")
        if state != rules.observe(before, text, end=True).state:
            raise RuntimeError("A delivery changed the evidence")
        reads = []
        start = 0
        for event in result["trace"]:
            if event["action"] != "Acquire":
                continue
            end = event["received_chars"]
            reads.append({"input": text[start:end], "requested": event["requested_chars"], "received": end - start,
                          "purpose": event["reason"], "lexical": event["lexical_after"],
                          "updates": event["rule_updates"], "changes": event["rule_changes"]})
            start = end
        rows.append({"text": text, "before": before.lexical, "after": state.lexical, "anchor": state.anchor,
                     "reads": reads, "optional": result["metrics"]["deliberate_acquire_calls"],
                     "tokens": result["tokens"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("adaptive", "immediate", "fixed"), default="adaptive")
    parser.add_argument("--reset", action="store_true", help="Forget the previous sentence before every input")
    parser.add_argument("--call-cost", type=float, default=.002)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = replay(*authored_model(), mode=args.mode, call_cost=args.call_cost, reset=args.reset)
    if args.json:
        print(json.dumps({"authored_example": True, **vars(args), "sentences": rows}, ensure_ascii=False, indent=2))
        return
    print("Authored example with explicit word weights. No corpus required.")
    for row in rows:
        print(f"\n{row['text']}    initial P(lexical) {row['before']:.3f}")
        for event in row["reads"]:
            changes = "".join("    switch → " + e["current"] for e in event["changes"])
            print(f"  {event['received']:>2}/{event['requested']:<2}  {event['input']!r:<12}"
                  f" {event['lexical']:.3f}   {event['purpose']}{changes}")
        print("  →", " | ".join(row["tokens"]), f"    optional reads {row['optional']}")


if __name__ == "__main__":
    main()
