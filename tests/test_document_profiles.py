from copy import deepcopy
import json
import math

import pytest

from scripts import demo_document_rules as demo
from scripts import diagnose_document_feedback as feedback
from scripts import verify_document_markers as diagnostic
from scripts import verify_document_reads as reads
from scripts import verify_document_rules as primary
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.marker_rules import fit_marker_rules


def test_recurring_marker_and_background_bins_are_order_independent():
    groups = [["шановні колеги " * 7 + "перший " * 20], ["шановні депутати " * 6]]
    other = ["ліс річка вітер " * 12]
    model = fit_marker_rules(groups, other)
    assert model == fit_marker_rules(reversed(groups), other)
    assert model == DocumentRules.from_state(json.loads(json.dumps(model.export_state())))
    assert [w for w, v in model.log_ratios.items() if v < 0] == ["шановні"]
    assert model.log_ratios["ліс"] > 0
    assert len(set(model.log_ratios.values())) == 2
    state = model.initial()
    assert model.observe(state, "НЕВІДОМЕ ", end=True).state.lexical == state.lexical
    changed = model.observe(state, "шановні " * 3 + "ліс " * 120)
    assert len(changed.changes) == 1 and changed.state.anchor == "lexical"


@pytest.mark.parametrize("kwargs", [
    {"min_length": True}, {"lift": 1.0}, {"lift": math.inf}, {"vocabulary": 1}, {"min_count": 0},
])
def test_bad_marker_settings(kwargs):
    with pytest.raises(ValueError):
        fit_marker_rules([["шановні " * 9], ["шановні " * 9]], ["ліс " * 10], **kwargs)


def test_one_date_or_one_off_phrase_is_insufficient():
    with pytest.raises(ValueError, match="recurring"):
        fit_marker_rules([["шановні " * 9], ["колеги " * 9]], ["ліс " * 10])
    with pytest.raises(ValueError, match="recurring"):
        fit_marker_rules([["шановні " * 9]], ["ліс " * 10])
    with pytest.raises(TypeError):
        fit_marker_rules(["шановні", "колеги"], ["ліс " * 10])


def test_authored_demo_is_causal_and_does_not_need_artifacts():
    model, evidence = demo.authored_model()
    sample = demo.replay(model, evidence)
    reset = demo.replay(model, evidence, reset=True)
    priced = demo.replay(model, evidence, call_cost=10)
    assert sample[1]["tokens"] == [demo.PROBE]
    assert sample[3]["tokens"] == ["Київ", "-", "Львів"]
    assert reset[1] == reset[3]
    assert sum(r["optional"] for r in priced) == 0
    assert sum(r["optional"] for r in sample) > 0
    assert len([e for r in sample for d in r["reads"] for e in d["changes"]]) == 1
    for row in sample:
        assert "".join(r["input"] for r in row["reads"]) == row["text"] == "".join(row["tokens"])
        assert all(0 < r["received"] <= r["requested"] for r in row["reads"])


def test_auditor_rejects_mismatched_counters_leaks_and_digests():
    plan = primary.read(primary.REPORT / "plan.json")["contract"]
    record = diagnostic._scores(primary.REPORT)[0]
    case = plan["cases"][0]
    primary._check_case(case, record, plan)
    for field, update in [
        ("metrics", {"received_chars": case["characters"] + 1}),
        ("hyphen", {"positions": 1}),
        ("nonwhite", {"tp": True}),
        ("rule", {"rule_confirmations": 1}),
        ("rule", {"lexical_probability": -1}),
    ]:
        broken = deepcopy(record)
        broken["conditions"]["adaptive"][field].update(update)
        with pytest.raises(ValueError):
            primary._check_case(case, broken, plan)
    broken = deepcopy(record)
    broken["conditions"]["fixed"]["prediction_sha256"] = "g" * 64
    with pytest.raises(ValueError, match="digest"):
        primary._check_case(case, broken, plan)


def test_auditor_rejects_lookahead_and_unlabeled_alarms():
    cfg = primary.read(primary.CONFIG)
    records = primary.read(primary.REPORT / "switches.json")
    altered = deepcopy(records)
    altered[0]["swapped"]["middle"] = .5
    with pytest.raises(ValueError, match="shared prefix"):
        primary.summarize_switches(altered, cfg)
    records[0]["stationary"]["events"] = [[64, "joined", "confirmation"]]
    with pytest.raises(ValueError, match="provenance"):
        primary.summarize_switches(records, cfg)


def test_feedback_auditor_recomputes_clean_and_corrupt_controls():
    cfg = primary.read(primary.CONFIG)
    spec = primary.read(diagnostic.CONFIG)
    controls = primary.read(diagnostic.REPORT / "controls.json")["confirmation_only"]
    summary = diagnostic.check_controls(controls, cfg, spec)
    assert all(r["first_delay"] == (128 if r["swapped"] else None) for r in summary)
    controls[0]["end"] = .5
    with pytest.raises(ValueError, match="Confirmation-only mismatch"):
        diagnostic.check_controls(controls, cfg, spec)


def test_hindsight_never_assigns_independent_rules_to_same_document():
    def case(index, gold, a, b):
        def outcomes(fp, fn):
            return dict(positions=2, tp=gold-fn, fp=fp, fn=fn)
        return {"document_sha256": "same", "index": index, "fitted": outcomes(0, a),
                "lexical": outcomes(b, 0), "adaptive": outcomes(0, 0), "markers": outcomes(0, 0)}

    score = reads.hindsight([case(5, 0, 0, 2), case(1, 2, 2, 0)])
    assert score["documents"] == 1 and score["document_labels"] == {"mixed": 1}
    assert score["best_of_two_per_sentence"] == 0 and score["best_of_two_per_document"] == 2
    assert score["first_case_errors"]["fitted"] == score["later_errors"]["lexical"] == 2


def test_review_changes_only_later_decisions_and_a_tie_spends_the_budget():
    def item(index, left, right, agree=False):
        def result(key, errors):
            return {"prediction_sha256": key, "hyphen": {"fp": errors, "fn": 0}}
        return {"index": index, "conditions": {"markers": result("m", 1), "fitted": result("a", left),
                                                 "lexical": result("a" if agree else "b", right)}}
    for left, right, choice in [(0, 1, "fitted"), (1, 0, "lexical"), (1, 1, "tie")]:
        rows = list(feedback.route([item(8, 0, 1), item(3, left, right), item(0, 1, 1, True), item(5, 1, 0)]))
        assert [r["feedback"] for r in rows] == [None, choice, None, None]
        assert [r["selected"] for r in rows] == ["markers"] * 2 + ["markers" if choice == "tie" else choice] * 2
        assert rows[1]["conditions"]["adaptive"] is rows[1]["conditions"]["markers"]
        assert all(r["conditions"]["adaptive"] is r["conditions"][r["selected"]] for r in rows)
