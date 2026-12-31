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
