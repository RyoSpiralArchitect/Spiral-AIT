from copy import deepcopy
from dataclasses import replace

import pytest

from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_context import (
    ActiveContextConfig, StringTextSource, TextObservation, marginal_tokens,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_cyrillic import (
    ActiveCyrillicSession, HyphenEvidence,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.cyrillic_adapter import CyrillicSegmenter
from spiralreality_AIT_onepass_aifcore_integrated.integrated.fitted_lookahead import FittedLookaheadSession
from spiralreality_AIT_onepass_aifcore_integrated.integrated.onepass_ait import OnePassAIT, StudentTrainingConfig


@pytest.fixture
def segmenter():
    m = OnePassAIT(latent_dim=8, encoder_layers=1, encoder_heads=2, encoder_backend="numpy", seed=23)
    m.train_student(["ab cd."], [["ab", " ", "cd", "."]], StudentTrainingConfig(
        lexical_buckets=16, epochs=1, phase_lr=0, validation_split=0))
    state = m.state_dict()
    sidecar = CyrillicSegmenter(state).adapter_state()
    sidecar["weights"].update(letters=-20, hyphen=-20, punctuation=20)
    return CyrillicSegmenter(state, sidecar)


CFG = ActiveContextConfig(initial_chars=6, horizon=1, learn_dynamics=False)
EVIDENCE = HyphenEvidence.fit([["синьо-жовтий"], ["будь-який"]])


def test_training_evidence_scoped_by_digits_casefold_and_unanimity():
    evidence = HyphenEvidence.fit([["10-й"], ["а-й"], ["а", "-", "Й"], ["А‑Бб"], ["а‐ввв"]])
    assert evidence.joined == {(True, "й"), (False, "бб"), (False, "ввв")}
    assert evidence.completion(0, 1) == (0, 5)
    assert evidence.completion(1, 1) == (3 / 5, 5)
    assert evidence.completion(2, 2) == (1, 2)
    assert evidence.completion(5, 4) == (0, 0)
    for bad in ([], ["не-те"], [[""]], [["см"]]):
        with pytest.raises(ValueError):
            HyphenEvidence.fit(bad)


@pytest.mark.parametrize("sign", "-‐‑")
def test_same_prefix_can_commit_differently_after_real_delivery(segmenter, sign):
    start = "синьо" + sign
    before = deepcopy(segmenter._model.state_dict())
    plans, outputs = [], []
    for tail in ("жовтий", " інше"):
        session = ActiveCyrillicSession(segmenter, EVIDENCE, CFG)
        source = StringTextSource(start + tail)
        session.step(source)
        d = session.plan()
        assert d == session.plan() and d.reason == "modeled_value_of_context"
        assert d.focus_offset == 5 and d.requested_chars == 16
        assert session.metrics["acquired_chars"] == len(start)
        plans.append(d)
        session.execute(d, source)
        with pytest.raises(ValueError, match="stale"):
            session.execute(d, source)
        result = session.run(source)
        outputs.append(result["tokens"][0])
        assert "".join(result["tokens"]) == start + tail
        assert result["metrics"]["deliberate_acquire_calls"] == 1
        assert result["metrics"]["forecast_evaluations"] == 0
        assert result["metrics"]["channel_boundary_updates"] == 0
        event = result["trace"][1]
        assert not event["matched_forecast"] and not event["forecast_full_extension"]
        assert event["risk_model"] == "optimistic_head_resolution"
        assert event["observed_probability"] < .5 if tail == "жовтий" else event["observed_probability"] > .5
    assert plans[0] == plans[1] and outputs == [start + "жовтий", "синьо"]
    assert before == segmenter._model.state_dict()


@pytest.mark.parametrize("mode,changes,expected", [
    ("immediate", {}, "Commit"), ("fitted", {}, "Commit"), ("fixed", {"call_cost": 20}, "Acquire"),
    ("adaptive", {"call_cost": 20}, "Commit"), ("adaptive", {"max_acquisitions_per_commit": 1}, "Commit"),
    ("adaptive", {"max_window_chars": 11, "context_chars": 0, "action_chars": (8,)}, "Acquire"),
])
def test_cost_budget_and_capacity(segmenter, mode, changes, expected):
    config = replace(CFG, **changes)
    session = ActiveCyrillicSession(segmenter, EVIDENCE, config, mode=mode)
    source = StringTextSource("синьо-жовтий.")
    session.step(source)
    action = session.plan()
    assert action.action == expected and action.requested_chars <= config.max_window_chars - 6
    if mode == "fixed":
        assert action.requested_chars == 4
    assert "".join(session.run(source)["tokens"]) == "синьо-жовтий."


def test_inspection_matches_fitted_and_shares_encoder(segmenter, monkeypatch):
    text = "Їжа ‐ синьо-жовтий!"
    p = segmenter.segment_text(text, include_confidence=True)["boundary_probabilities"]
    fitted = ActiveCyrillicSession(segmenter, EVIDENCE, mode="fitted")
    assert fitted._inspect(text)["tokens"] == marginal_tokens(text, p)
    session = ActiveCyrillicSession(segmenter, EVIDENCE)
    student = session.model.student
    orig, calls = student._forward_sequence, []
    def forward(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)
    monkeypatch.setattr(student, "_forward_sequence", forward)
    observation = session._inspect(text)
    assert len(calls) == 1 and observation["raw_boundary_probabilities"] == pytest.approx(p)
    j = text.index("-")
    assert observation["boundary_probabilities"][j - 1:j + 1] == [sum(p[j - 1:j + 1]) / 2] * 2


def test_failed_read_processing_keeps_exact_receipt(segmenter, monkeypatch):
    s = ActiveCyrillicSession(segmenter, EVIDENCE, CFG)
    source = StringTextSource("синьо-жовтий")
    s.step(source)
    plan, inspect = s.plan(), s._inspect
    monkeypatch.setattr(s, "_inspect", lambda text: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        s.execute(plan, source)
    assert s.plan() == plan
    monkeypatch.setattr(s, "_inspect", inspect)
    with pytest.raises(ValueError, match="different observation"):
        s.execute(plan, observation=TextObservation(plan.observation_id, "інше", True))
    s.execute(plan)
    assert s.run(source)["tokens"] == ["синьо-жовтий"]


@pytest.mark.parametrize("text", ["", "ї", "синьо-", "New-york. A-1", "1-23. 空白 東京。", "a-K", "ä‑ü"])
def test_no_unneeded_reads_or_off_script_drift(segmenter, text):
    runs = [ActiveCyrillicSession(segmenter, EVIDENCE, CFG, mode=m).run(StringTextSource(text))
            for m in ("fitted", "immediate", "fixed", "adaptive")]
    assert all(r["tokens"] == runs[0]["tokens"] and "".join(r["tokens"]) == text for r in runs)
    assert all(r["metrics"]["deliberate_acquire_calls"] == 0 for r in runs)


def test_deliberation_does_not_read_past_earlier_visible_cut(segmenter):
    session = ActiveCyrillicSession(segmenter, EVIDENCE)
    source = StringTextSource("я синьо-жовтий")
    session.step(source)
    plan = session.plan()
    assert plan.action == "Commit" and plan.focus_offset < 7
    assert session.metrics["acquired_chars"] == 8
    assert "".join(session.run(source)["tokens"]) == "я синьо-жовтий"


def test_disagreement_after_one_visible_right_letter_and_partial_eof(segmenter):
    # Make the bypass predict a cut for a short, as yet unrecognized right
    # prefix. Verify the decision can change on the newly delivered suffix.
    segmenter._model.student.b_out = 10.0
    session = ActiveCyrillicSession(segmenter, EVIDENCE, replace(CFG, initial_chars=7))
    source = StringTextSource("синьо-жовтий")
    session.step(source)
    d = session.plan()
    assert d.action == "Acquire" and d.focus_offset == 5 and d.probability > .5
    assert d.conditioning_probability < .5
    result = session.run(source)
    assert result["tokens"] == ["синьо-жовтий"]
    assert result["trace"][1]["acquired_chars"] == 5
    assert result["trace"][1]["observed_probability"] < .5


def test_no_repricing_after_eof_and_config_errors(segmenter):
    with pytest.raises(ValueError):
        ActiveCyrillicSession(segmenter, EVIDENCE, mode="unknown")
    with pytest.raises(ValueError):
        ActiveCyrillicSession(segmenter, EVIDENCE, ActiveContextConfig(horizon=2))
    with pytest.raises(ValueError):
        ActiveCyrillicSession(segmenter, EVIDENCE, replace(CFG, observation_model="bayesian_regime"))
    session = ActiveCyrillicSession(segmenter, EVIDENCE, CFG)
    session.step(StringTextSource("синьо-"))
    assert session.plan().reason == "observed_eof"


def test_schedule_only_preserves_fitted_head_on_unknown_forms(segmenter):
    segmenter._model.student.b_out = 10.0
    text = "синьо-чорний"
    control = FittedLookaheadSession(segmenter, EVIDENCE, CFG)
    result = control.run(StringTextSource(text))
    assert result["metrics"]["deliberate_acquire_calls"] == 1
    assert result["tokens"] == [text]
    assert control._inspect(text)["boundary_probabilities"] == control._inspect(text)["raw_boundary_probabilities"]
    switched = ActiveCyrillicSession(segmenter, EVIDENCE, CFG)
    assert switched.run(StringTextSource(text))["tokens"] == ["синьо", "-", "чорний"]


def test_read_size_can_change_with_cost(segmenter):
    evidence = HyphenEvidence.fit([["а-й"]] * 15 + [["синьо-жовтий"]])
    choices = []
    for price in (0, .01, .2):
        session = ActiveCyrillicSession(segmenter, evidence, replace(CFG, char_cost=price))
        session.step(StringTextSource("синьо-жовтий"))
        choices.append(session.plan().requested_chars)
    assert choices == [16, 4, 0]
