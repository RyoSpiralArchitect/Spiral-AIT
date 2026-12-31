from dataclasses import replace
import json
import random

import pytest

from scripts import benchmark_context_roles as benchmark
from scripts import demo_local_meaning as demo, meaning_inputs
from spiralreality_AIT_onepass_aifcore_integrated.integrated.context_roles import ContextRoles, ContextLexicon
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.local_meaning import LocalMeaning, frame_at
from spiralreality_AIT_onepass_aifcore_integrated.integrated.phrase_rules import (
    PhraseBelief, PhraseRules, PhraseCyrillicSession,
)


def test_phrases_have_cross_group_support_and_no_contrast_hit():
    groups = [["шановні колеги", "мій друже", "у лісі"] * 4,
              ["шановні колеги", "у лісі"] * 2]
    rules = PhraseRules.fit(groups, ["у лісі сонце"])
    assert rules.phrases == {("шановні", "колеги")}
    assert rules == PhraseRules.from_state(json.loads(json.dumps(rules.export_state())))
    assert rules == PhraseRules.fit(reversed(groups), ["у лісі сонце"])
    assert "колеги" not in repr(rules)
    with pytest.raises(ValueError):
        PhraseRules.fit(groups, ["у лісі шановні колеги"])
    with pytest.raises(ValueError):
        PhraseRules.fit([["шановні", "колеги"]] * 6, ["у лісі сонце"])
    with pytest.raises(ValueError):
        PhraseRules.from_state({**rules.export_state(), "version": "bad"})


@pytest.mark.parametrize("value", [(("а",),), (("Два", "три"),), (("а", "б" * 49),), ["аб"]])
def test_bad_phrases(value):
    with pytest.raises(ValueError):
        PhraseRules(value)


def test_all_chunkings_preserve_history_and_omit_overflow():
    rules = PhraseRules([("шановні", "колеги"), ("лїд", "тане")], spelling=True)
    text = ("шановні " + "а" * 76 + " колеги. " + "шановні колеги! " * 3 +
            "лїд тане сьвіт ся " + "річка озеро " * 600)
    expected = rules.observe(rules.initial(), text, end=True)
    assert expected.state.hits == 7
    assert [c.current for c in expected.changes] == ["joined", "lexical"]
    for seed in range(6):
        rng = random.Random(seed)
        state, offset, changes = rules.initial(), 0, []
        while offset < len(text):
            chunk = text[offset:offset + rng.randrange(1, 21)]
            update = rules.observe(state, chunk)
            state = update.state
            changes.extend(update.changes)
            offset += len(chunk)
        update = rules.observe(state, "", end=True)
        assert tuple(changes) + update.changes == expected.changes
        assert update.state == expected.state
    a = rules.observe(rules.initial(), "шановні ", end=True).state
    assert not a.previous and not rules.observe(a, "колеги", end=True).state.hits
    with pytest.raises(ValueError):
        PhraseBelief(hits=1)
    with pytest.raises(TypeError):
        rules.observe(DocumentRules({}).initial(), "")


def test_spelling_and_confirmation_are_independently_optional():
    model = PhraseRules([], spelling=True)
    text = "Сьвіт, лїд, ся."
    updated = model.observe(model.initial(), text, end=True)
    assert updated.state.hits == 3
    assert PhraseRules([]).observe(model.initial(), text, end=True).state.hits == 0
    more = model.confirm(updated.state, rule="lexical", observation_id=4)
    assert more.state.hits == updated.state.hits and more.state.confirmation_id == 4
    with pytest.raises(ValueError):
        model.confirm(more.state, rule="joined", observation_id=4)


def test_phrase_history_affects_same_pending_connector():
    model, evidence = demo.authored_model()
    p = meaning_inputs.profiles()["authored"]
    rules = PhraseRules([("шановні", "колеги")])
    text = "потяг Київ-Львів"
    cfg = demo.ActiveContextConfig(initial_chars=16, horizon=1, learn_dynamics=False)
    first = PhraseCyrillicSession(model, evidence, rules, p, cfg)
    assert first.run(demo.StringTextSource(text))["tokens"][-3:] == ["Київ", "-", "Львів"]
    state = rules.observe(first.belief, "шановні колеги " * 5, end=True).state
    again = PhraseCyrillicSession(model, evidence, rules, p, cfg, state=state)
    result = again.run(demo.StringTextSource(text))
    assert result["tokens"][-1] == "Київ-Львів"
    assert again.belief == rules.observe(state, text, end=True).state
    assert first.belief.hits == 0 and state.hits == 5
    with pytest.raises(ValueError):
        PhraseCyrillicSession(model, evidence, rules, p, cfg,
                              state=rules.observe(rules.initial(), "шановні ").state)
    with pytest.raises(TypeError):
        PhraseCyrillicSession(model, evidence, DocumentRules({}), p, cfg)


def test_context_role_distribution_and_unseen_backoff():
    rows = [("місто", "Явір", "LOC"), ("пан", "Явір", "PERS"),
            ("посада", "редактор", "JOB"), ("компанія", "Ліс-Ріка", "ORG")] * 8
    model = ContextRoles(rows)
    assert model.classify("місто", "Явір") == "LOC"
    assert model.classify("пан", "Явір") == "PERS"
    assert model.probabilities("пан", "Явір", context=False) == model.probabilities("місто", "Явір", context=False)
    assert sum(model.probabilities("місто", "Коло")) == pytest.approx(1)
    assert model.probabilities("новий", "Коло") == model.probabilities("", "Коло")
    assert model == ContextRoles(reversed(rows)) and "явір" not in repr(model)
    with pytest.raises(TypeError):
        model.table[()] = ()
    with pytest.raises(ValueError):
        ContextRoles(rows[:1])
    with pytest.raises(ValueError):
        ContextRoles([("", "ріка", "bad")])
    with pytest.raises(ValueError):
        model.probabilities("", "два слова")
    with pytest.raises(TypeError):
        model.probabilities("", "слово", context=1)


def test_context_lexicon_only_applies_to_seen_forms_and_respects_ablation():
    rows = [("", "Олег", "PERS"), ("місто", "Рівне", "LOC"),
            ("пан", "перекладач", "JOB"), ("компанія", "Ліс-Ріка", "ORG")] * 8
    lexicon = ContextLexicon([], ContextRoles(rows))
    phrase = frame_at("компанія Ліс-Ріка", 12)
    assert lexicon.relation(phrase) == "named_unit"
    assert lexicon.relation(phrase, surface_only=True) == "two_capitals"
    assert lexicon.relation(replace(phrase, left="луг")) == "two_capitals"
    assert lexicon.relation(frame_at("перекладач-музикант", 10)) == "paired_roles"
    profile = LocalMeaning.fit(lexicon, [("Ліс-Ріка", False), ("перекладач-музикант", True)])
    assert profile.estimate(phrase, .5)[1] < .5
    assert profile.estimate(replace(phrase, left="перекладач", capitals=False), .5)[1] > .5


def test_span_alignment_multiline_ambiguity_and_sentence_context():
    text = "місто Львів\nКиїв і Дніпро"
    ann = ("T1\tLOC\t6\t11\tЛьвів\nT2\tLOC\t12\t16\tКиїв\nT3\tPERS\t19\t25\tДніпро\n"
           "T4\tLOC\t19\t25\tДніпро\nT5\tORG\t6\t16\tЛьвів\nКиїв\n")
    examples, n, repeated = benchmark.parse(text, ann)
    assert n == 5 and repeated == 1
    assert examples == [("місто", "Львів", "LOC"), ("", "Київ", "LOC")]
    with pytest.raises(ValueError, match="offset"):
        benchmark.parse(text, ann.replace("6\t11", "6\t12"))
