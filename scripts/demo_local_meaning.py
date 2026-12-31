#!/usr/bin/env python3
"""Compare identical compounds under different authored contextual roles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import meaning_inputs
from scripts.demo_document_rules import ActiveContextConfig, DocumentRules, StringTextSource, authored_model
from spiralreality_AIT_onepass_aifcore_integrated.integrated.meaning_session import MeaningCyrillicSession


def probes(segmenter, evidence, profile, *, mode="adaptive", prior=.5, call_cost=.002):
    """No downloads or natural annotations. Score only the two connector gaps."""
    cfg = ActiveContextConfig(initial_chars=8, horizon=1, learn_dynamics=False, call_cost=call_cost)
    rules = DocumentRules({}, prior=prior)
    rows = []
    for split, joined, word in meaning_inputs.examples()[2]:
        for cue in (split, joined):
            text = cue + " " + word
            session = MeaningCyrillicSession(segmenter, evidence, rules, profile, cfg, mode=mode)
            result = session.run(StringTextSource(text))
            if not result["done"] or "".join(result["tokens"]) != text or result["metrics"]["trace_truncated"]:
                raise RuntimeError("Incomplete example")
            cuts, n = set(), 0
            for part in result["tokens"]:
                n += len(part)
                cuts.add(n)
            j = text.index("-")
            labels = [i in cuts for i in (j, j + 1)]
            decisions = [d for e in result["trace"] for d in e.get("local_decisions", [])]
            reads = []
            for event in result["trace"]:
                if event.get("risk_model") != "conditional_completions":
                    continue
                chosen = next(c for c in event["candidates"] if c["requested_chars"] == event["requested_chars"])
                reads.append({"prefix": text[:event["received_chars"] - event["acquired_chars"]],
                              "requested": event["requested_chars"], "delivered": event["acquired_chars"],
                              "before": event["probability"], "after": event["observed_probability"],
                              "modeled_advantage": event["candidates"][0]["total"] - chosen["total"]})
            rows.append(dict(text=text, tokens=result["tokens"], decisions=decisions,
                             correct=labels == [cue == split] * 2, reads=reads))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("adaptive", "immediate", "fixed"), default="adaptive")
    parser.add_argument("--prior", type=float, default=.5)
    parser.add_argument("--call-cost", type=float, default=.002)
    parser.add_argument("--surface-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    profile = meaning_inputs.profiles()["surface" if args.surface_only else "authored"]
    rows = probes(*authored_model(), profile, mode=args.mode, prior=args.prior, call_cost=args.call_cost)
    if args.json:
        print(json.dumps({"authored": True, **vars(args), "examples": rows}, ensure_ascii=False, indent=2))
        return
    print("Authored convention probes. Only the two hyphen gaps are scored.")
    for row in rows:
        print(f"{'ok' if row['correct'] else 'miss':>4}   {row['text']}  →  {' | '.join(row['tokens'])}")
        for read in row["reads"]:
            print(f"       {read['prefix']!r}  +{read['delivered']}/{read['requested']}  "
                  f"cut {read['before']:.2f} → {read['after']:.2f}  "
                  f"modeled advantage {read['modeled_advantage']:+.3f}")
    print(f"{sum(r['correct'] for r in rows)}/{len(rows)} matched. "
          f"{sum(len(r['reads']) for r in rows)} optional reads.")


if __name__ == "__main__":
    main()
