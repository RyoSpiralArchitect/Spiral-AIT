from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import math
import random

import pytest

from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_context import (
    ActiveContextConfig, ActiveSessionError, StringTextSource, TextObservation,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_cyrillic import ActiveCyrillicSession, HyphenEvidence
from spiralreality_AIT_onepass_aifcore_integrated.integrated.cyrillic_adapter import CyrillicSegmenter
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules, RuleBelief
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_session import DocumentCyrillicSession
from spiralreality_AIT_onepass_aifcore_integrated.integrated.onepass_ait import OnePassAIT, StudentTrainingConfig

RULES = DocumentRules({"так": 1.5, "ні": -1.5, "ї": 1.2, "хвиля": 0.7})
EVIDENCE = HyphenEvidence.fit([["синьо-жовтий"], ["будь-який"]])
CFG = ActiveContextConfig(initial_chars=6, horizon=1, learn_dynamics=False, max_acquisitions_per_commit=6)


@pytest.fixture()
def segmenter():
    model = OnePassAIT(latent_dim=8, encoder_layers=1, encoder_heads=2, encoder_backend="numpy", seed=23)
    model.train_student(["ab cd."], [["ab", " ", "cd", "."]], StudentTrainingConfig(
        lexical_buckets=16, epochs=1, phase_lr=0, validation_split=0))
    checkpoint = model.state_dict()
    sidecar = CyrillicSegmenter(checkpoint).adapter_state()
    sidecar["weights"].update(letters=-20, hyphen=-20, punctuation=20)
    segmenter = CyrillicSegmenter(checkpoint, sidecar)
    segmenter._model.student.b_out = 10.0
    return segmenter


def test_filter_exact_hazard_and_log_likelihood_update():
    model = DocumentRules({"так": math.log(3), "ні": -math.log(3)}, prior=.8, hazard=.1)
    first = model.observe(model.initial(), "так").state
    assert first.lexical == .8 and first.fragment == "так" and first.updates == 0
    prior = .8 * .9 + .2 * .1
    expected = (prior * 3) / (prior * 3 + 1 - prior)
    second = model.observe(first, "—ще").state
    assert second.lexical == pytest.approx(expected)
    assert model.observe(second, "  невідоме!").state.lexical == second.lexical
    assert first == model.observe(model.initial(), "так").state


def test_change_hysteresis_and_reversals_within_one_read():
    text = "так " * 7 + "ні " * 10 + "так " * 10
    result = RULES.observe(RULES.initial(), text, end=True)
    assert [c.current for c in result.changes] == ["joined", "lexical"]
    assert result.changes[0].offset < result.changes[1].offset
    assert result.state.switches == 2 and result.state.updates == 27
    assert result.state.anchor == "lexical"
    neutral = RULES.observe(RULES.initial(), "так ні " * 200)
    assert neutral.state.switches == 0 and neutral.state.anchor is None


def test_no_delivery_schedule_dependence_and_overflow_is_skipped():
    text = "Ї! так. " * 7 + "ю" * 1000 + "ні, " + "НІ‐" * 12 + "Хвиля"
    ref = RULES.observe(RULES.initial(), text, end=True)
    assert ref.state.words == 27
    for seed in range(25):
        rng = random.Random(seed)
        state, changes, offset = RULES.initial(), [], 0
        while offset < len(text):
            extra = text[offset:offset + rng.randrange(1, 21)]
            update = RULES.observe(state, extra)
            offset += len(extra)
            state = update.state
            changes.extend(update.changes)
            assert len(state.fragment) <= 48
        final = RULES.observe(state, "", end=True)
        assert tuple(changes) + final.changes == ref.changes
        assert final.state == ref.state
        assert RULES.observe(final.state, "", end=True).state == ref.state


def test_fit_frozen_detached_reversible_and_private():
    train = ["Шановні колеги! " * 9, "Будь ласка. " * 3]
    other = ["Птахи гори природа. " * 8]
    left = DocumentRules.fit(train, other, vocabulary=4)
    right = DocumentRules.fit(reversed(train), other, vocabulary=4)
    assert left == right == DocumentRules.from_state(json.loads(json.dumps(left.export_state())))
    assert len(left.log_ratios) == 4 and left.observe(left.initial(), "Птахи гори природа.").state.lexical > .5
    exported = left.export_state()
    exported["log_ratios"].clear()
    assert left == right
    with pytest.raises(TypeError):
        left.log_ratios["так"] = 2.
    with pytest.raises(FrozenInstanceError):
        left.hazard = 0


@pytest.mark.parametrize("value", [True, math.nan, math.inf, -.1, 1.1])
def test_bad_priors(value):
    with pytest.raises(ValueError):
        DocumentRules({}, prior=value)
    with pytest.raises(ValueError):
        RuleBelief(lexical=value)


@pytest.mark.parametrize("field,value", [
    ("version", "v2"), ("hazard", .51), ("confidence", .5), ("confidence", 1),
    ("log_ratios", {"word": 1.}), ("log_ratios", {"а": math.nan}), ("log_ratios", {"Так": 1.}),
    ("log_ratios", {"і": 9}), ("log_ratios", {"я" * 49: 1.}), ("junk", 0),
])
def test_reject_invalid_state(field, value):
    with pytest.raises(ValueError):
        DocumentRules.from_state({**RULES.export_state(), field: value})


def test_confirmation_is_independent_and_requires_new_ids():
    model = DocumentRules({}, hazard=.05)
    state = model.initial()
    update = model.confirm(state, rule="joined", observation_id=4)
    assert update.state.lexical == pytest.approx(.05)
    assert not update.changes and not update.state.updates
    for i in [3, 4, True, 4.5]:
        with pytest.raises(ValueError):
            model.confirm(update.state, rule="lexical", observation_id=i)
    with pytest.raises(ValueError):
        model.confirm(update.state, rule="joined", observation_id=5, reliability=1)
    with pytest.raises(ValueError):
        model.confirm(state, rule="agree", observation_id=1)
    for i in (5, 6):
        update = model.confirm(update.state, rule="lexical", observation_id=i)
    assert update.changes[0].source == "confirmation" and update.state.lexical > .9
    assert update.state.characters == 0 and state == model.initial()


def test_session_uses_only_delivered_prefix_and_confirmed_evidence(segmenter):
    text = "синьо-чорний"
    session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG)
    other = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG)
    source = StringTextSource(text)
    session.step(source)
    other.step(StringTextSource("синьо- жовте"))
    plan = session.plan()
    assert plan == other.plan() == session.plan() and plan.requested_chars == 4
    before = session.belief
    session.confirm(rule="lexical", observation_id=1, reliability=.99)
    with pytest.raises(ValueError, match="stale"):
        session.execute(plan, source)
    assert session.belief.characters == before.characters == 6
    result = session.run(source)
    assert result["tokens"] == ["синьо", "-", "чорний"]
    assert result["metrics"]["rule_confirmations"] == 1
    assert result["metrics"]["rule_updates"] == 0
    assert result["trace"][1]["action"] == "Confirm"
    assert result["metrics"]["forecast_evaluations"] == 0
    assert result["metrics"]["deliberate_acquire_calls"] > 0
    assert other.belief == before


def test_persistent_belief_reaches_decoder_and_reset_is_clean(segmenter):
    text = "синьо-чорний"
    initial = RULES.initial()
    outcomes = []
    for intro in ("так " * 8, "ні " * 8):
        head = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG)
        assert head.belief == initial
        head.run(StringTextSource(intro))
        second = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG, state=head.belief)
        result = second.run(StringTextSource(text))
        assert second.belief == RULES.observe(head.belief, text, end=True).state
        outcomes.append(result["tokens"])
    assert outcomes == [["синьо", "-", "чорний"], [text]]
    assert RULES.initial() == initial


def test_reframes_and_trace_eviction_do_not_duplicate_evidence(segmenter):
    text = "так " * 5 + "ні " * 8 + "так " * 9 + "Ї"
    config = replace(CFG, action_chars=(3, 6), max_window_chars=12, context_chars=2, trace_limit=2)
    session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, config)
    result = session.run(StringTextSource(text))
    assert "".join(result["tokens"]) == text and result["done"]
    assert result["metrics"]["model_calls"] > result["metrics"]["observations"]
    assert session.belief == RULES.observe(RULES.initial(), text, end=True).state
    assert result["metrics"]["rule_switches"] == 2
    assert result["metrics"]["trace_truncated"] > 0 and len(session.trace) == 2
    assert "fragment" not in json.dumps(session.trace)


def test_empty_eof_flush_and_truncated_run(segmenter):
    session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, replace(CFG, initial_chars=3))
    session.execute(session.plan(), observation=TextObservation(1, "так", False))
    assert session.belief.updates == 0
    while session.plan().action == "Commit":
        session.execute(session.plan())
    decision = session.plan()
    assert decision.action == "Acquire"
    session.execute(decision, observation=TextObservation(2, "", True))
    assert session.belief == RULES.observe(RULES.initial(), "так", end=True).state
    assert session.run(None)["done"]
    assert session.metrics["observations"] == 1
    assert session.metrics["rule_updates"] == 1
    blank = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG)
    assert blank.run(StringTextSource(""))["tokens"] == []
    assert blank.belief == RULES.initial()


def test_retry_failure_after_inspection_is_transactional(segmenter, monkeypatch):
    s = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG)
    source = StringTextSource("так ні так")
    plan = s.plan()
    original = s.model.observe_transition
    monkeypatch.setattr(s.model, "observe_transition", lambda *args, **kwargs: 1 / 0)
    with pytest.raises(ActiveSessionError) as failure:
        s.run(source)
    assert not failure.value.partial_result["done"]
    assert s.belief == RULES.initial() and s.plan() == plan
    assert s.trace == [] and s.metrics["acquired_chars"] == 0
    with pytest.raises(RuntimeError, match="retained"):
        s.confirm(rule="joined", observation_id=1)
    monkeypatch.setattr(s.model, "observe_transition", original)
    s.execute(plan)
    assert s.belief == RULES.observe(RULES.initial(), "так ні").state
    s.run(source)
    assert s.belief == RULES.observe(RULES.initial(), "так ні так", end=True).state


@pytest.mark.parametrize("mode", ["adaptive", "immediate", "fixed"])
def test_mode_bounds_off_script_and_immutable_parameters(segmenter, mode):
    snapshot = deepcopy(segmenter._model.state_dict())
    for text in ("A-tokyo. 日本語です。", "123-45", "a-b-c", "北京欢迎你。", "а", "‘я’"):
        session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG, mode=mode)
        control = ActiveCyrillicSession(segmenter, EVIDENCE, CFG, mode="fitted")
        result = session.run(StringTextSource(text))
        assert result["tokens"] == control.run(StringTextSource(text))["tokens"]
        assert result["metrics"]["deliberate_acquire_calls"] == 0
    assert segmenter._model.state_dict() == snapshot


def test_optional_reads_require_disagreement_and_respect_cost(segmenter):
    for mode, price, read in (("adaptive", 0.002, True), ("fixed", 100, True),
                              ("immediate", 0, False), ("adaptive", 100, False)):
        session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, replace(CFG, call_cost=price), mode=mode)
        session.step(StringTextSource("синьо-жовтий"))
        assert (session.plan().action == "Acquire") == read
    segmenter._weights[2] = segmenter._weights[3]
    session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG)
    session.step(StringTextSource("синьо-жовтий"))
    assert session.plan().action == "Commit"


def test_reject_unfinished_or_unrelated_state(segmenter):
    with pytest.raises(ValueError):
        DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG, mode="fitted")
    with pytest.raises(TypeError):
        DocumentCyrillicSession(segmenter, EVIDENCE, None, CFG)
    partial = RULES.observe(RULES.initial(), "так").state
    with pytest.raises(ValueError):
        DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG, state=partial)


def test_confirming_a_reversal_only_changes_pending_tokens(segmenter):
    rules = DocumentRules({}, prior=.01, hazard=.1)
    cfg = replace(CFG, initial_chars=16)
    session = DocumentCyrillicSession(segmenter, EVIDENCE, rules, cfg)
    source = StringTextSource("так Київ-Львів")
    session.step(source)
    emitted = []
    while not session.pending_text.startswith("Київ"):
        assert session.plan().action == "Commit"
        emitted.extend(session.step(source)["tokens"])
    committed = tuple(emitted)
    old = session.plan()
    before = session.belief
    update = session.confirm(rule="lexical", observation_id=4, reliability=.999)
    assert session.belief.characters == before.characters and update.changes[0].source == "confirmation"
    assert session.belief.words == before.words and session.belief.updates == 0
    with pytest.raises(ValueError, match="stale"):
        session.execute(old)
    with pytest.raises(ValueError):
        session.confirm(rule="joined", observation_id=4)
    remaining = session.run(source)
    assert remaining["tokens"] == ["Київ", "-", "Львів"]
    assert tuple(emitted) == committed and "".join(emitted) == "так "
    assert "".join(emitted + remaining["tokens"]) == "так Київ-Львів"
    assert session.belief.switches == 1


@pytest.mark.parametrize("word,expect", [("жо", "Acquire"), ("ЖО", "Acquire"), ("чу", "Commit")])
def test_known_prefix_controls_only_optional_reads(segmenter, word, expect):
    from spiralreality_AIT_onepass_aifcore_integrated.integrated.prefix_lookahead import PrefixLookaheadSession

    prefix = "синьо-" + word
    cfg = replace(CFG, initial_chars=len(prefix))
    text = prefix + "втий"
    rules = DocumentRules({}, prior=.99)
    reference = DocumentCyrillicSession(segmenter, EVIDENCE, rules, cfg)
    check = PrefixLookaheadSession(segmenter, EVIDENCE, rules, cfg)
    ref_source, source = StringTextSource(text), StringTextSource(text)
    reference.step(ref_source)
    check.step(source)
    assert reference.plan().reason == "modeled_value_of_context"
    frozen = deepcopy(check.metrics)
    decision = check.plan()
    assert decision.action == expect and decision == check.plan() and check.metrics == frozen
    if expect == "Commit":
        assert decision.reason == "no_joined_completion" and decision.requested_chars == 0
        assert [c.action for c in decision.candidates] == ["Commit"]
    else:
        assert decision == reference.plan()
    result = check.run(source)
    assert result["done"] and "".join(result["tokens"]) == text
    assert (result["metrics"]["no_joined_completion"] > 0) == (expect == "Commit")


def test_prefix_filter_keeps_unseen_neighbor_and_schedule_controls(segmenter):
    from spiralreality_AIT_onepass_aifcore_integrated.integrated.prefix_lookahead import PrefixLookaheadSession

    for mode in ("adaptive", "immediate", "fixed"):
        a = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, CFG, mode=mode)
        b = PrefixLookaheadSession(segmenter, EVIDENCE, RULES, CFG, mode=mode)
        for instance in (a, b):
            instance.step(StringTextSource("синьо-чорний"))
        assert a.plan() == b.plan()
        assert a.belief == b.belief
        assert b.metrics["no_joined_completion"] == 0


def test_repeated_streams_preserve_boundaries_on_budget_pressure(segmenter):
    rng = random.Random(9134)
    samples = ("так", "ні", "i", "阿", "ї", "Львів", "4", "жовтий", "пʼять", "𐐒", "̈", " ", "-", "‐", "‑", ".")
    for _ in range(10):
        text = "".join(rng.choice(samples) for _ in range(rng.randint(9, 28)))
        cfg = replace(CFG, initial_chars=rng.randint(1, 7), max_window_chars=12,
                      context_chars=rng.randrange(7), max_acquisitions_per_commit=rng.randint(1, 3),
                      action_chars=(1, 4), trace_limit=4)
        expected = RULES.observe(RULES.initial(), text, end=True)
        for mode in ("adaptive", "immediate", "fixed"):
            session = DocumentCyrillicSession(segmenter, EVIDENCE, RULES, cfg, mode=mode)
            source = StringTextSource(text)
            built = ""
            for step in range(2 * len(text) + 2):
                previous = session.belief
                plan = session.plan()
                assert previous == session.belief and session.plan() == plan
                response = session.execute(plan, source)
                built += "".join(response["tokens"])
                assert text.startswith(built + session.pending_text)
                assert session.belief.characters == len(built + session.pending_text)
                if plan.action != "Acquire":
                    assert previous == session.belief
                if response["done"]:
                    break
            assert built == text and session.belief == expected.state
            assert session.metrics["max_window_chars_seen"] <= cfg.max_window_chars
