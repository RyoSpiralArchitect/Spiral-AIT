from dataclasses import replace
import math

import pytest

from scripts import demo_context_value as demo
from scripts.verify_observation_value import check_prices, check_replay
from spiralreality_AIT_onepass_aifcore_integrated.integrated.meaning_session import _Outcome
from spiralreality_AIT_onepass_aifcore_integrated.integrated.observation_value import (
    ValueCyrillicSession, _partition,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.phrase_rules import PhraseRules


@pytest.fixture(scope="module")
def setup():
    return *demo.authored_model(), demo.meaning_inputs.profiles()["authored"]


def test_equal_prefixes_keep_the_same_decision_until_the_first_difference():
    outcomes = (_Outcome(2, .8, 4), _Outcome(2, .2, 4))
    suffixes = ("іва", "іво")
    assert _partition(outcomes, suffixes, 2) == pytest.approx((.5, .5, 0))
    now, after, gain = _partition(outcomes, suffixes, 3)
    assert (now, after) == pytest.approx((.5, .2))
    assert 0 < gain < math.log(2)
    assert _partition(outcomes, suffixes, 16) == pytest.approx((now, after, gain))
    assert _partition(outcomes, ("ів", "іва"), 2) == pytest.approx((.5, .5, 0))
    assert _partition(outcomes, ("ів", "іва"), 3) == pytest.approx((now, after, gain))
    assert _partition(outcomes, (None, None), 16) == pytest.approx((.5, .5, 0))
    with pytest.raises(ValueError):
        _partition(outcomes, (None,), 4)


def test_weighted_risk_never_uses_an_unobservable_class():
    outcomes = (_Outcome(3, .1, 3), _Outcome(1, .9, 3), _Outcome(.5, .1, None), _Outcome(.5, .9, None))
    now, after, gain = _partition(outcomes, ("ла", "ол", None, None), 2)
    assert (now, after) == pytest.approx((1.7 / 5, .9 / 5))
    assert gain > 0
    assert _partition(outcomes[::-1], (None, None, "ол", "ла"), 1) == pytest.approx((now, after, gain))


def make(setup, **options):
    model, e, local = setup
    cfg = demo.ActiveContextConfig(initial_chars=len("потяг Київ-"), learn_dynamics=False, horizon=1)
    return ValueCyrillicSession(model, e, PhraseRules([]), local, cfg, **options)


@pytest.mark.parametrize("odds", [None, .0001, math.inf, math.nan, 0, True, 2000])
def test_bad_options(setup, odds):
    with pytest.raises(ValueError):
        make(setup, local_odds=odds)
    with pytest.raises(TypeError):
        make(setup, information_only=1)


def test_weight_crossing_uses_document_belief(setup):
    episode = make(setup)
    neutral = replace(episode.belief, lexical=.1)
    assert episode._weight(neutral) == pytest.approx(.5)
    assert make(setup, local_odds=2)._weight(neutral) == pytest.approx(2 / 11)
    assert make(setup, use_document=False)._weight(neutral) == 1.


def test_distinct_hidden_suffixes_make_identical_offers(setup):
    first, second = make(setup), make(setup)
    sources = [demo.StringTextSource("потяг Київ-" + suffix) for suffix in ("Львів", " Черкаси")]
    for session, source in zip((first, second), sources):
        session.step(source)
        while session.pending_text != "Київ-":
            assert session.step(source)["decision"].action == "Commit"
    plan = first.plan()
    assert first.plan() == plan == second.plan()
    assert plan.action == "Acquire" and plan.requested_chars == 4
    assert plan.candidates[0].total <= .5 and plan.candidates[1].total < plan.candidates[0].total
    assert first.belief == second.belief and len(first.trace) == 3
    for session, source in zip((first, second), sources):
        session.execute(session.plan(), source)
        assert session.trace[-1]["value_model"] == "visible_prefix"
        assert not session.trace[-1]["matched_forecast"]
        assert session.belief.characters == len("потяг Київ-") + 4
    assert first.pending_text != second.pending_text


def test_history_role_price_and_an_irreversible_commit(setup):
    route = demo.replay(*setup, "потяг")
    name = demo.replay(*setup, "готель")
    expensive = demo.replay(*setup, "готель", call_cost=1.)
    prior = demo.replay(*setup, "потяг", history=2)
    free = demo.replay(*setup, "потяг", history=2, use_document=False)
    assert route["decisions"][-1]["relation"] == "route" and route["tokens"][-3:] == ["Київ", "-", "Львів"]
    assert name["decisions"][-1]["relation"] == "named_unit" and name["tokens"][-1] == demo.PROBE
    assert name["reads"] == 1 and name["offers"][0]["delivered"] == "Льві"
    assert expensive["reads"] == 0 and expensive["tokens"][-2:] == ["Київ", "-Львів"]
    assert expensive["lexical_after"] == name["lexical_after"]
    assert prior["phrase_hits"] == 4 and prior["lexical_before"] < .1 and prior["tokens"][-1] == demo.PROBE
    assert free["tokens"] == route["tokens"] and prior["lexical_after"] == free["lexical_after"]
    assert demo.replay(*setup, "готель", information_only=False)["offers"][0]["model"] == "action_loss"
    assert demo.replay(*setup, "готель", mode="immediate")["offers"] == []


@pytest.mark.parametrize("text", ["No hyphens on this line. " * 4, "漢字かな交じり文。", "місто навесні " * 4, ""])
def test_no_connector_no_offer(setup, text):
    s = make(setup)
    r = s.run(demo.StringTextSource(text))
    assert r["done"] and "".join(r["tokens"]) == text
    assert not any("value_model" in event for event in r["trace"])


def test_score_validation_rejects_bad_risk_and_changed_prior():
    score = {"metrics": {"commit_actions": 2}, "reads": [{}], "prices": [[.5, .1, 0, 0, 0, .11]], "offers": 1}
    check_prices({"adaptive": score})
    with pytest.raises(ValueError, match="risk"):
        check_prices({"adaptive": {**score, "prices": [[.6, .1, 0, 0, 0, .11]]}})
    with pytest.raises(ValueError, match="offers"):
        check_prices({"adaptive": {**score, "offers": 0}})
    same = {"before": .9, "after": .8, "prior_characters": 20}
    previous = {**same, "conditions": {"adaptive": {"reads": [{}]}}}
    row = {**same, "conditions": {"original": {"reads": [{}], "offers": 1}}}
    check_replay({}, row, {}, previous)
    with pytest.raises(ValueError, match="context"):
        check_replay({}, {**row, "before": .8}, {}, previous)
    with pytest.raises(ValueError, match="decisions"):
        check_replay({}, {**row, "conditions": {"original": {"reads": [], "offers": 1}}}, {}, previous)


def test_unlabelled_observations_change_completion_support_only(setup):
    base, evidence, _ = setup
    alone, seen = demo.tiny_profile(), demo.tiny_profile(observed_forms=True)
    assert alone.counts == seen.counts and alone.lexicon == seen.lexicon
    assert alone.completions != seen.completions
    def names(model):
        return [demo.replay(base, evidence, model, "готель", initial_chars=n)["tokens"][-1]
                for n in (7, 8, 9, 10)]
    assert names(seen) == [demo.PROBE] * 4
    assert names(alone).count(demo.PROBE) == 1


def test_read_diagnostic_excludes_undelivered_suffix():
    from scripts.benchmark_delivery_offsets import visible_right_length
    event = {"focus_offset": 4, "received_chars": 9, "acquired_chars": 4}
    for future in ("Львів", " сума"):
        assert visible_right_length(event, "Київ-" + future) == 0
    assert visible_right_length({**event, "received_chars": 10}, "Київ-Львів") == 1
    assert visible_right_length({**event, "received_chars": 10, "focus_offset": 5}, "Київ-Львів") == 1
    with pytest.raises(ValueError):
        visible_right_length(event, "Київ та область")


def test_offline_schedule_knows_only_the_prior():
    from scripts.verify_delivery_offsets import effects, route
    choices = {"bridge": 1, "bridge_immediate": 2, "adaptive": 3, "immediate": 4}
    for p, expected in ((.1, (1, 3)), (.11, (2, 4)), (.9, (2, 4))):
        selected = route({"before": p, "after": 1-p, "conditions": choices})["conditions"]
        assert (selected["bridge_joined_only"], selected["joined_only"]) == expected
        assert "joined_only" not in choices
    first = {"offset": 4, "was_error": True, "final_error": False}
    score = {"reads": [first, {**first, "was_error": False}], "visible": [0, 4],
             "prices": [[.1, .099], [.4, .1]]}
    by_type = effects([{"before": .1, "conditions": {"adaptive": score}}], "adaptive")
    assert by_type["trailing_hyphen"] == dict(reads=1, gaps=1, corrected=1, harmed=0,
                                             below_one_short_request=1, joined_prior=1)
    assert by_type["partial_word"] == {"reads": 1}


def test_paired_resampling_keeps_a_document_together_across_offsets():
    from scripts.verify_delivery_offsets import COMPARISONS, paired
    arms = sorted({arm for pair in COMPARISONS.values() for arm in pair})
    def result(errors):
        return {"nonwhite": dict(tp=1, fp=errors, fn=0), "hyphen": dict(fp=errors, fn=0)}
    def record(doc, wrong):
        return {"document_sha256": doc, "conditions": {
            a: result(int(wrong == a.endswith("immediate"))) for a in arms}}
    spec = dict(seed=20261231, arms=arms, bootstrap_samples=500)
    a = [record("x", True), record("y", False)]
    b = [record("x", False), record("y", True)]
    stats = paired([a, b, b, a], spec)
    assert stats["documents"] == 2
    assert stats["comparisons"]["price"]["paired_95_percent"] == pytest.approx((0, 0))
    assert not stats["comparisons"]["price"]["stable"]
    same = [record("x", True), record("y", True)]
    assert paired([same] * 4, spec)["comparisons"]["price"]["stable"]


def test_one_source_document_across_short_and_long_archives():
    from scripts.delivery_documents import crosswalk
    from scripts.verify_delivery_offsets import source_documents
    cases = [{"group": "parliament" + suffix, "sample_id": f"id{i}", "source_sha256": str(i),
              "labels_sha256": str(i), "document_sha256": f"old{i}", "characters": 10+i}
             for i, suffix in enumerate(("", "_long"))]
    table = {c["sample_id"]: ({**c, "source_id": "uk", "document_id": "one"},) for c in cases}
    links = crosswalk(cases, table)
    assert len(set(source_documents(cases, links).values())) == 1
    with pytest.raises(ValueError, match="membership"):
        source_documents(cases, {**links, "aliases": {}})
    table["id1"][0]["source_sha256"] = "changed"
    with pytest.raises(ValueError, match="Mismatched"):
        crosswalk(cases, table)


def test_read_stages_answer_different_questions(setup):
    base, evidence, _ = setup
    m = demo.tiny_profile(observed_forms=True)
    def run(scope, n):
        return demo.replay(base, evidence, m, "готель", initial_chars=n, read_scope=scope)
    for n, helpful, other in ((12, "connector", "completion"), (7, "completion", "connector")):
        both = run("both", n)
        yes, no = run(helpful, n), run(other, n)
        assert yes["reads"] and no["skipped"]
        assert all(offer["prefix"].endswith("-") == (helpful == "connector") for offer in yes["offers"])
        assert all(offer["prefix"].endswith("-") == (other == "connector") for offer in no["offers"])
        assert both["lexical_after"] == yes["lexical_after"] == no["lexical_after"]
    assert run("completion", 7)["tokens"][-1] == demo.PROBE
    assert run("connector", 7)["tokens"][-1] != demo.PROBE
    assert demo.replay(*setup, "готель", read_scope="connector")["tokens"][-1] == demo.PROBE
    assert demo.replay(*setup, "готель", read_scope="completion")["tokens"][-1] == "-Львів"
    with pytest.raises(ValueError, match="connector"):
        run("unknown", 7)


@pytest.mark.parametrize("scope", ["both", "connector", "completion"])
def test_scopes_leave_mandatory_reads_and_private_belief_intact(setup, scope):
    from spiralreality_AIT_onepass_aifcore_integrated.integrated.selective_context import SelectiveCyrillicSession
    base, evidence, local = setup
    rules = PhraseRules([("шановні", "колеги")])
    text = "Шановні колеги! Київ-Львів. " + "довгий" * 6
    cfg = demo.ActiveContextConfig(initial_chars=4, max_window_chars=12, action_chars=(4,),
                                   context_chars=3, horizon=1, learn_dynamics=False, max_acquisitions_per_commit=2)
    s = SelectiveCyrillicSession(base, evidence, rules, local, cfg, read_scope=scope)
    ref = ValueCyrillicSession(base, evidence, rules, local, cfg)
    r = s.run(demo.StringTextSource(text))
    assert r["done"] and "".join(r["tokens"]) == text
    assert s.belief == rules.observe(rules.initial(), text, end=True).state
    assert any(e["reason"] == "unobserved_token_end" for e in r["trace"])
    assert r["metrics"]["max_window_chars_seen"] <= 12
    if scope == "both":
        expected = ref.run(demo.StringTextSource(text))
        assert r["tokens"] == expected["tokens"] and r["metrics"] == expected["metrics"]
        assert r["trace"] == expected["trace"]


def test_restricted_score_audit_rejects_wrong_stage_or_a_changed_path():
    from scripts.verify_read_scope import check_path
    yes = dict(visible=[0], reads=[{"offset": 1}], offers=1, prediction_sha256="a")
    no = dict(visible=[], reads=[], offers=0, prediction_sha256="b")
    original = {"adaptive": yes, "immediate": no}
    def check(arm, score):
        check_path(arm, score, original, {"characters": 10}, {"max_window_chars": 96})
    check("connector", yes)
    check("completion", no)
    with pytest.raises(ValueError, match="stage"):
        check("completion", yes)
    with pytest.raises(ValueError, match="Divergent"):
        check("connector", no)
