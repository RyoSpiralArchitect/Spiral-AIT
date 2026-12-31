#!/usr/bin/env python3
"""Replay an authored route or name after the same optional document history."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import meaning_inputs
from scripts.demo_document_rules import ActiveContextConfig, StringTextSource, authored_model
from spiralreality_AIT_onepass_aifcore_integrated.integrated.phrase_rules import PhraseRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.selective_context import SelectiveCyrillicSession

HISTORY = "Шановні колеги, прошу голосувати."
PROBE = "Київ-Львів"
OBSERVATIONS = ("Одеса-Львів", "Луцьк-Львів")


def tiny_profile(*, observed_forms=False, surface_only=False):
    """Same small role inventory as the README, without a labelled probe compound."""
    places = ["Київ", "Львів", "Одеса", "Суми", "Луцьк", "Харків"]
    words = meaning_inputs.MeaningLexicon([(city, "place") for city in places] +
                                         [("потяг", "route_cue"), ("готель", "name_cue")])
    labels = [(f"{cue} Київ-{city}", cue == "потяг") for city in places[2:]
              for cue in ("потяг", "готель")]
    return meaning_inputs.LocalMeaning.fit(words, labels, observations=OBSERVATIONS if observed_forms else (),
                                           surface_only=surface_only)


def replay(segmenter, evidence, meaning, cue, *, history=0, call_cost=.002, mode="adaptive", read_scope="both",
           use_document=True, information_only=True, local_odds=9., initial_chars=None):
    """By default stop the first delivery just after the hyphen for each cue."""
    rules = PhraseRules([("шановні", "колеги"), ("прошу", "голосувати")])
    before = rules.initial()
    text = cue + " " + PROBE
    if initial_chars is None:
        initial_chars = text.index("-") + 1
    cfg = ActiveContextConfig(initial_chars=initial_chars, horizon=1, learn_dynamics=False, call_cost=call_cost)
    for sentence in [HISTORY] * history + [text]:
        session = SelectiveCyrillicSession(segmenter, evidence, rules, meaning, cfg, state=before,
                                            mode=mode, use_document=use_document, local_odds=local_odds,
                                            information_only=information_only, read_scope=read_scope)
        result = session.run(StringTextSource(sentence))
        if not result["done"] or "".join(result["tokens"]) != sentence or result["metrics"]["trace_truncated"]:
            raise RuntimeError("Incomplete example")
        if session.belief != rules.observe(before, sentence, end=True).state:
            raise RuntimeError("Mismatched evidence")
        if sentence == HISTORY:
            before = session.belief
    offers, skipped = [], []
    decisions = []
    for event in result["trace"]:
        decisions.extend(event.get("local_decisions", []))
        if event["reason"] == "outside_read_scope":
            skipped.append(event["focus_offset"])
        if "value_model" not in event:
            continue
        n = event.get("acquired_chars", 0)
        end = event["received_chars"]
        offers.append(dict(prefix=text[:end - n], delivered=text[end - n:end], action=event["action"],
                           requested=event["requested_chars"], offset=event["focus_offset"],
                           model=event["value_model"], options=event["candidates"]))
    return dict(text=text, tokens=result["tokens"], history=history, phrase_hits=before.hits,
                lexical_before=before.lexical, lexical_after=session.belief.lexical,
                reads=result["metrics"]["deliberate_acquire_calls"], offers=offers, decisions=decisions,
                skipped=skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=int, choices=range(4), default=0,
                        help="Number of preceding sentences with repeated parliamentary phrases")
    parser.add_argument("--mode", choices=("adaptive", "immediate", "fixed"), default="adaptive")
    parser.add_argument("--read-scope", choices=("both", "connector", "completion"), default="both",
                        help="Allow optional reads at a trailing hyphen, on a partial word or both")
    parser.add_argument("--local-odds", type=float, default=9.)
    parser.add_argument("--call-cost", type=float, default=.002)
    parser.add_argument("--initial-chars", type=int, help="Override the initial delivery length for both cues")
    parser.add_argument("--tiny", action="store_true", help="Use only the README role examples")
    parser.add_argument("--observed-forms", action="store_true",
                        help="Include two unlabelled examples of the right word in other compounds")
    parser.add_argument("--no-document", action="store_true")
    parser.add_argument("--surface-only", action="store_true")
    parser.add_argument("--action-loss", action="store_true", help="Use the earlier action-loss price")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    base, evidence = authored_model()
    if args.tiny:
        meaning = tiny_profile(observed_forms=args.observed_forms, surface_only=args.surface_only)
    else:
        profiles = meaning_inputs.profiles(OBSERVATIONS if args.observed_forms else ())
        meaning = profiles["surface" if args.surface_only else "authored"]
    rows = [replay(base, evidence, meaning, cue, history=args.history, mode=args.mode,
                   call_cost=args.call_cost, local_odds=args.local_odds, use_document=not args.no_document,
                   information_only=not args.action_loss, initial_chars=args.initial_chars, read_scope=args.read_scope)
            for cue in ("потяг", "готель")]
    if args.json:
        print(json.dumps({"history_text": HISTORY, "authored": True, **vars(args), "examples": rows},
                         ensure_ascii=False, indent=2))
        return
    print("Authored example. Cost units and decision scores are model estimates.")
    print(f"Prior sentences {args.history} × {HISTORY}    P(lexical) {rows[0]['lexical_before']:.3f}")
    for row in rows:
        print(row["text"])
        if row["skipped"]:
            print("  Outside the selected read scope at gaps", *row["skipped"])
        for offer in row["offers"]:
            prices = "   ".join(f"+{c['requested_chars']} chars {c['total']:.3f}" for c in offer["options"])
            print(f"  Gap {offer['offset']}    {offer['prefix']!r}    {prices}"
                  f"   → {offer['action']} {offer['delivered']!r}")
        for d in row["decisions"]:
            print(f"  Gap {d['offset']}    {d['relation']}   local {d['local']:.3f}"
                  f"   weight {d['weight']:.3f}   cut {d['cut']:.3f}")
        print("  →", " | ".join(row["tokens"]), f"    optional reads {row['reads']}")


if __name__ == "__main__":
    main()
