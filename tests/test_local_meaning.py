from dataclasses import FrozenInstanceError, replace
import json
import math

import pytest

from scripts import demo_local_meaning as demo, meaning_inputs
from spiralreality_AIT_onepass_aifcore_integrated.integrated.active_context import (
    ActiveContextConfig, StringTextSource, TextObservation,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.local_meaning import (
    LocalMeaning, MeaningLexicon, frame_at,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.meaning_session import (
    MeaningCyrillicSession, _Outcome, _price,
)


@pytest.fixture(scope="module")
def setup():
    return *demo.authored_model(), meaning_inputs.profiles()


def session(setup, *, rules=None, mode="adaptive", state=None, use_document=True, **kwargs):
    m, e, p = setup
    cfg = ActiveContextConfig(horizon=1, learn_dynamics=False, **kwargs)
    return MeaningCyrillicSession(m, e, rules or DocumentRules({}), p["authored"], cfg,
                                   mode=mode, state=state, use_document=use_document)


def test_scoped_context_normalization_and_collisions():
    words = [("П’ять", "quantity"), ("пʼять", "name"), ("сім", "quantity"), ("пароль", "code_cue")]
    lexicon = MeaningLexicon(words)
    words.clear()
    text = "Пароль «П'ЯТЬ‑сі́м»"
    frame = frame_at(text, text.index("‑"))
    assert frame.right == "сім" and frame.left == "п'ять" and frame.cue == "пароль"
    assert lexicon.entries[frame.left] == {"quantity", "name"}
    assert lexicon.relation(frame) == "named_unit"
    assert lexicon.relation(frame, surface_only=True) == "unknown"
    assert lexicon.relation(frame_at(text, text.index("‑"), cropped=True)) == "range"
    assert frame_at("код. Два-три", 8).cue == ""
    with pytest.raises(TypeError):
        lexicon.entries["зміна"] = "animal"
    with pytest.raises(FrozenInstanceError):
        lexicon.entries = {}
    assert "п'ять" not in repr(lexicon)


@pytest.mark.parametrize("word,role", [("", "human"), ("сон", "bogus"), ("-", "name"),
                                       ("а" * 49, "name"), ("три слова", "name")])
def test_bad_entry(word, role):
    with pytest.raises(ValueError):
        MeaningLexicon([(word, role)])


@pytest.mark.parametrize("examples", [[], [("раз-два", False)], [("раз-два-три", True)],
                                      [("ніч", True)], [("раз-два", 1)], [("a-b", True)]])
def test_bad_examples(examples):
    with pytest.raises(ValueError):
        LocalMeaning.fit(MeaningLexicon(), examples)


def test_label_counts_and_completion_inventory_are_separate():
    lex = MeaningLexicon([("сім", "quantity"), ("три", "quantity")])
    labels = [("сім-три", True), ("5-й", False)]
    p = LocalMeaning.fit(lex, labels, observations=["два-три два-три", "Десь- там"])
    assert p.internal_rate == .6
    frame = frame_at("сім-три", 3)
    assert p.estimate(frame, .5) == ("range", pytest.approx(2 / 3))
    assert p.estimate(replace(frame, left="час"), .75) == ("unknown", .75)
    assert p.candidates(replace(frame, right="т")) == (("три", 3),)
    assert not p.candidates(replace(frame, right="та"))
    assert "три" not in repr(p)
    with pytest.raises(TypeError):
        p.counts["range"] = (9, 0)
    with pytest.raises(TypeError):
        LocalMeaning()
    with pytest.raises(TypeError):
        LocalMeaning.fit(lex, labels, observations="рядок")


def test_conditional_loss_is_current_action_loss_with_partial_resolution():
    cases = (_Outcome(3., .1, 2), _Outcome(1., .9, 6))
    loss, future, info = _price(.7, cases, lambda n: float(n <= 4))
    assert loss == pytest.approx(.7) and future == pytest.approx(.1)
    assert 0 < info < math.log(2)
    assert _price(.7, cases, lambda _: 0) == pytest.approx((.7, .7, 0))
    loss, future, _ = _price(.3, cases, lambda _: .5)
    assert loss == pytest.approx(.3) and future == pytest.approx(.2)


def test_same_compound_changes_with_context_and_cost(setup):
    model, evidence, profiles = setup
    def render(name="authored", **kw):
        return demo.probes(model, evidence, profiles[name], **kw)
    normal, expensive = render(), render(call_cost=2)
    fixed, immediate = render(mode="fixed"), render(mode="immediate")
    assert all(r["correct"] for r in normal)
    assert sum(r["correct"] for r in render("surface")) < len(normal)
    assert immediate == expensive and any(not r["correct"] for r in immediate)
    assert 0 < sum(len(r["reads"]) for r in normal) < sum(len(r["reads"]) for r in fixed)
    assert all(x["modeled_advantage"] > 0 for r in normal for x in r["reads"])
    assert [r["decisions"][0]["relation"] for r in normal[:2]] == ["route", "named_unit"]
    assert normal[0]["tokens"][-3:] == ["Київ", "-", "Львів"]
    assert normal[1]["tokens"][-1] == "Київ-Львів"


def test_prior_evidence_changes_policy_without_affecting_the_compound(setup):
    text = "потяг Київ-Львів"
    rules = DocumentRules({"шановні": -1.5})
    before = rules.observe(rules.initial(), "Шановні колеги!", end=True).state
    def run(**kw):
        s = session(setup, rules=rules, initial_chars=len(text), **kw)
        value = s.run(StringTextSource(text))
        assert s.belief == rules.observe(kw.get("state", rules.initial()), text, end=True).state
        return value["tokens"]
    assert run()[-3:] == ["Київ", "-", "Львів"]
    assert run(state=before)[-1] == "Київ-Львів"
    assert run(state=before, use_document=False) == run()


def test_plan_only_uses_visible_prefix_and_acquires_one_receipt(setup):
    prefix = "пароль два-т"
    a, b = [session(setup, initial_chars=len(prefix)) for _ in range(2)]
    streams = [StringTextSource(prefix + suffix) for suffix in ("ри", "екст")]
    for s, stream in zip((a, b), streams):
        s.step(stream)
        while s.pending_text != "два-т":
            assert s.step(stream)["decision"].action == "Commit"
    plan = a.plan()
    assert a.plan() == plan == b.plan()
    assert plan.requested_chars == 16 and plan.reason == "modeled_value_of_context"
    assert plan.candidates[1].expected_risk == plan.candidates[0].expected_risk
    assert a.belief.characters == len(prefix) and len(a.trace) == 3
    a.execute(plan, streams[0])
    assert a.belief.characters == len(prefix) + 2
    assert a.trace[-1]["risk_model"] == "conditional_completions"
    assert not a.trace[-1]["matched_forecast"] and not a.metrics["forecast_evaluations"]
    assert a.run(streams[0])["tokens"] == ["два-три"]
    assert b.run(streams[1])["tokens"][:2] == ["два", "-"]
    assert all(t not in json.dumps(a.trace, ensure_ascii=False) for t in ("пароль", "два", "три"))


def test_retries_confirmations_and_empty_eof(setup, monkeypatch):
    s = session(setup, rules=DocumentRules({"потяг": .1}), initial_chars=16)
    text = "потяг Київ-Львів"
    source = StringTextSource(text + ".")
    saved = s._decode
    def fail(*args):
        saved(*args)
        raise RuntimeError("interrupted")
    monkeypatch.setattr(s, "_decode", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        s.step(source)
    assert not s.belief.characters and not s.trace
    with pytest.raises(RuntimeError, match="retained"):
        s.confirm(rule="joined", observation_id=1)
    monkeypatch.setattr(s, "_decode", saved)
    s.step(source)
    assert s.belief.characters == len(text) and s.belief.updates == 1
    before = s.plan()
    s.confirm(rule="joined", observation_id=1, reliability=.99)
    with pytest.raises(ValueError, match="stale"):
        s.execute(before, source)
    assert s.run(source)["tokens"][-2:] == ["Київ-Львів", "."]
    assert s.belief.characters == len(text) + 1 and s.belief.updates == 1
    assert s.metrics["rule_confirmations"] == 1
    s = session(setup, initial_chars=5, rules=DocumentRules({"море": -1.}))
    s.execute(s.plan(), observation=TextObservation(1, "м-мор", False))
    while s.pending_text:
        decision = s.plan()
        if decision.action == "Acquire":
            s.execute(decision, observation=TextObservation(decision.observation_id, "", True))
            break
        s.execute(decision)
    assert s.belief.characters == 5 and not s.belief.fragment


@pytest.mark.parametrize("mode", ["adaptive", "immediate", "fixed"])
def test_budget_pressure_and_silent_tracing(setup, mode):
    text = "потяг Київ-Львів і будь-який приклад. 4-літня. 日本語 a-b"
    s = session(setup, mode=mode, trace_limit=0, context_chars=3, initial_chars=5,
                action_chars=(4,), max_window_chars=9, max_acquisitions_per_commit=1)
    r = s.run(StringTextSource(text))
    assert r["done"] and "".join(r["tokens"]) == text and not r["trace"]
    assert r["metrics"]["max_window_chars_seen"] <= 9
    assert s.belief == DocumentRules({}).observe(DocumentRules({}).initial(), text, end=True).state
