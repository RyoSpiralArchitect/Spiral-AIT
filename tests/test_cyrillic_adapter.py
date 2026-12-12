from copy import deepcopy
import json

import numpy as np
import pytest

from spiralreality_AIT_onepass_aifcore_integrated.integrated.cyrillic_adapter import (
    CyrillicSegmenter, _layout, _objective,
)
from spiralreality_AIT_onepass_aifcore_integrated.integrated.onepass_ait import (
    OnePassAIT, StudentTrainingConfig,
)


def checkpoint(dtype="float64"):
    model = OnePassAIT(latent_dim=8, encoder_layers=1, encoder_heads=2, encoder_backend="numpy", seed=23)
    model.train_student(["ab cd."], [["ab", " ", "cd", "."]], StudentTrainingConfig(
        dtype=dtype, lexical_buckets=16, epochs=1, phase_lr=0, validation_split=0))
    return model.state_dict()


def fit(adapter):
    parts = [["Пам’ять", "."], ["синьо-жовтий", "!"], ["Є", " ", "ґанок", "."]]
    return adapter.fit(["".join(row) for row in parts], parts)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_training_only_changes_four_weights_and_roundtrips(dtype):
    source = checkpoint(dtype)
    snapshot = deepcopy(source)
    segmenter = CyrillicSegmenter(source)
    base = deepcopy(segmenter._model.state_dict())
    initial = segmenter.adapter_state()
    report = fit(segmenter)
    assert report["penalized_nll"][0] > report["penalized_nll"][-1]
    assert report["active_examples"] == report["input_examples"] == 3
    assert report["feature_counts"]["apostrophe"] == report["feature_counts"]["hyphen"] == 2
    assert len(report["penalized_nll"]) == report["steps"] + 1 == 17
    assert fit(segmenter) == report
    assert segmenter._model.state_dict() == base and source == snapshot
    state = segmenter.adapter_state()
    assert initial != state and initial["student_sha256"] == state["student_sha256"]
    assert len(state["weights"]) == 4
    restored = CyrillicSegmenter(source, json.loads(json.dumps(state)))
    state["weights"].clear()
    source["student"]["b_out"] += 55
    assert segmenter.adapter_state() == restored.adapter_state()
    for text in ["", "Ї", "об'єкт — пам’ять, звʼязок.", "Київ Tokyo 東京 中文!\tї\u0301\n"]:
        for policy in (False, True):
            output = restored.segment_text(text, use_aif=policy, include_confidence=True)
            assert output == segmenter.segment_text(text, use_aif=policy, include_confidence=True)
            assert output["tokens"] == restored.segment_text(text, use_aif=policy)
            assert "".join(output["tokens"]) == text
            assert len(output["boundary_probabilities"]) == max(0, len(text) - 1)
            assert all(0 <= p <= 1 for p in output["boundary_probabilities"])


def test_residual_gradient_matches_finite_differences():
    adapter = CyrillicSegmenter(checkpoint())
    student = adapter._model.student
    text = "Її-ім’я!"
    logits, gaps = adapter._emissions(text)
    examples = [(logits, gaps, student._segments_to_boundaries(text, [text[:-1], "!"]))]
    weights = np.array([0.42, -0.29, 0.81, -1.1])
    _, gradient, _ = _objective(student, examples, weights)
    for key, shift in enumerate(np.eye(len(weights)) * 1e-5):
        plus = _objective(student, examples, weights + shift)[0]
        minus = _objective(student, examples, weights - shift)[0]
        assert gradient[key] == pytest.approx((plus - minus) / 2e-5, abs=1e-8)


def test_layout_preserves_quote_edges_marks_and_script_scope():
    for apostrophe in "'’ʼ":
        assert _layout("а" + apostrophe + "ї")[1] == [1, 1]
        assert _layout(apostrophe + "ї" + apostrophe)[1] == [3, 3]
    for hyphen in "-‐‑":
        assert _layout("3" + hyphen + "й")[1] == [2, 2]
        assert _layout("а" + hyphen + "б")[1] == [2, 2]
    assert _layout("І\u0308жа.") == ([0, 1, 2, 3], [0, 0, 0, 3])
    assert _layout("Я 一-CJK 1-2, a’b")[1] == [-1] * (len("Я 一-CJK 1-2, a’b") - 1)
    assert _layout("Łódź a\u0301 東京") == ((), ())


@pytest.mark.parametrize("policy", [False, True])
def test_no_cyrillic_matches_original_including_posterior(policy):
    model = OnePassAIT(latent_dim=8, encoder_layers=1, encoder_heads=2, encoder_backend="numpy")
    source = checkpoint()
    model.load_state_dict(source)
    adapter = CyrillicSegmenter(source)
    fit(adapter)
    for text in ("", "!", "北京欢迎你。", "あア漢字！", "café a\u0301", "I'm ready.", "Český język.", "🌀🐈‍⬛"):
        expected = model.segment_text(text, include_confidence=True, use_aif=policy)
        actual = adapter.segment_text(text, include_confidence=True, use_aif=policy)
        assert all(value == expected[key] for key, value in actual.items())


def test_one_encoder_forward_for_policy_confidence_and_fit(monkeypatch):
    adapter = CyrillicSegmenter(checkpoint())
    encoder = adapter._model.encoder
    calls = []
    forward = encoder.forward

    def count(*args, **kwargs):
        calls.append(1)
        return forward(*args, **kwargs)

    monkeypatch.setattr(encoder, "forward", count)
    fit(adapter)
    assert len(calls) == 3
    result = adapter.segment_text("Це добре.", use_aif=True, include_confidence=True)
    assert len(calls) == 4
    assert result["aif"]["selected_risk"] <= result["aif"]["baseline_risk"]


@pytest.mark.parametrize("key", ["version", "unicode", "student_sha256", "missing", "extra", "bool", "nan", "inf", "extreme"])
def test_corrupt_sidecar_is_rejected(key):
    source = checkpoint()
    state = CyrillicSegmenter(source).adapter_state()
    if key in ("version", "unicode", "student_sha256"):
        state[key] = "different"
    elif key == "missing":
        del state["weights"]["letters"]
    elif key == "extra":
        state["weights"]["unused"] = 1
    else:
        state["weights"]["letters"] = {"bool": True, "nan": np.nan, "inf": np.inf, "extreme": 33}[key]
    with pytest.raises(ValueError):
        CyrillicSegmenter(source, state)


@pytest.mark.parametrize("key", ["owner", "phase", "encoder", "base", "nonfinite"])
def test_mismatched_student_is_rejected(key):
    source = checkpoint()
    state = CyrillicSegmenter(source).adapter_state()
    if key == "owner":
        source["student"]["fitted_backend"] = "compiled"
    elif key == "phase":
        source["phase"]["AB"][0][0] += 1
    elif key == "encoder":
        source["encoder"]["Wq"][0][0][0] += 1
    elif key == "base":
        source["student"]["b_out"] += 0.1
    else:
        source["student"]["b_out"] = np.inf
    with pytest.raises(ValueError):
        CyrillicSegmenter(source, state)


def test_invalid_training_preserves_previous_sidecar():
    adapter = CyrillicSegmenter(checkpoint())
    fit(adapter)
    state = adapter.adapter_state()
    for text, segments in [("Київ", ["Киів"]), ("a", ["a"]), ("Łódź", ["Łódź"]), ("Її", ["Її", ""])]:
        with pytest.raises(ValueError):
            adapter.fit([text], [segments])
        assert adapter.adapter_state() == state
    with pytest.raises(TypeError):
        adapter.segment_text(b"ab")
