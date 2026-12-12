from copy import deepcopy
import gzip
import json

import pytest

from scripts import benchmark_cyrillic_adapter as study
from spiralreality_AIT_onepass_aifcore_integrated.integrated.heldout_corpus import HeldoutSentence


def test_remaining_excludes_prior_source_scoped_sentences_and_documents():
    def row(source, sentence, doc, text):
        return HeldoutSentence("uk", source, sentence, doc, text, (text,))

    previous = [{"source_id": "a", "sentence_id": "1", "document_id": "X", "text": "old"},
                {"source_id": "a", "sentence_id": "2", "document_id": None, "text": "older"}]
    records = [row("a", "1", "X", "old"), row("a", "3", "X", "unseen"),
               row("b", "1", "X", "other"), row("a", "4", None, "indeterminate"),
               row("b", "8", "T", "rejected")]
    kept, counts = study.remaining_rows(records, [{"source_id": "b", "sentence_id": "8"}], previous)
    assert [item["text"] for item in kept] == ["indeterminate", "other"]
    assert kept[0]["document_id"] is None
    assert counts == {"prior_exclusion": 1, "previously_scored": 1, "previous_document": 1}
    with pytest.raises(ValueError, match="overlap"):
        study.remaining_rows([row("b", "9", "Q", " OLD ")], [], previous)


def test_paired_document_resampling_pools_counts_before_averaging_seeds():
    def result(doc, tp, fp, fn):
        return {"document_group": doc, "language": "uk", "evaluation_role": "test",
                "nonwhitespace": {"tp": tp, "fp": fp, "fn": fn}}

    base = [result("X", 3, 0, 0), result("X", 0, 0, 1), result("Y", 0, 0, 2)]
    perfect = [result("X", 3, 0, 0), result("X", 1, 0, 0), result("Y", 2, 0, 0)]
    data = {study.BASE: base, "priority_replay_seed_5042": perfect,
            "priority_replay_seed_101": base}
    interval = study.paired_micro(data, "priority_replay", study.BASE, "test/uk", {"samples": 500, "seed": 9})
    assert interval["document_groups"] == 2
    assert interval["delta"] == pytest.approx(1 / 6)
    assert interval["paired_95_percent"] == pytest.approx([1 / 14, .5])


def test_study_fit_evaluate_publish_and_fail_closed(tmp_path, monkeypatch):
    for key, value in study.old.THREADS.items():
        monkeypatch.setenv(key, value)
    base = study.old.OnePassAIT(latent_dim=4, encoder_layers=1, encoder_heads=2, encoder_backend="numpy")
    state = base.state_dict()
    base_path = tmp_path / "base.json"
    study.old.immutable_json(base_path, state)
    rows = [{"text": "Мій ґанок.", "segments": ["Мій", " ", "ґанок", "."], "language": "uk",
             "sample_id": "case", "characters": len("Мій ґанок."), "document_group": "u1", "evaluation_role": "test"}]
    contract = {"sources": study.fingerprints(), "runtime": study.runtime(),
                "train_sha256": study.old.digest(rows), "checkpoints": {study.BASE: study.old.file_hash(base_path)},
                "config": study.read(study.CONFIG)}
    plan = {"contract": contract, "contract_sha256": study.old.digest(contract)}
    study.old.immutable_json(tmp_path / "plan.json", plan)
    study.old.immutable_json(tmp_path / "training_input.json", rows)
    study.start_attempt(tmp_path, "training", plan)
    with pytest.raises(FileExistsError):
        study.start_attempt(tmp_path, "training", plan)
    study.train_worker(tmp_path, base_path)
    adapter, training = study.validate_training(tmp_path, plan, state, rows)
    segmenter = study.CyrillicSegmenter(state, adapter)
    scores = study.evaluate(segmenter, rows, policy=True)
    record = {"name": study.POLICY, "contract_sha256": plan["contract_sha256"],
              "checkpoint_sha256": study.old.file_hash(base_path),
              "adapter_sha256": training["adapter_sha256"],
              "results": scores, "results_sha256": study.old.digest(scores)}
    study.validate_evaluation(record, plan, study.POLICY, rows, training["adapter_sha256"])
    for key in ("adapter_sha256", "checkpoint_sha256", "results_sha256", "name"):
        with pytest.raises(ValueError, match="receipt"):
            study.validate_evaluation({**record, key: "bad"}, plan, study.POLICY, rows, training["adapter_sha256"])
    invalid = deepcopy(record)
    invalid["results"][0]["text"] = "private"
    invalid["results_sha256"] = study.old.digest(invalid["results"])
    with pytest.raises(ValueError, match="fields"):
        study.validate_evaluation(invalid, plan, study.POLICY, rows, training["adapter_sha256"])
    study.publish(tmp_path / "public", plan, {}, rows, {study.POLICY: scores})
    with gzip.open(tmp_path / "public/paired_scores.jsonl.gz", "rt") as handle:
        result = json.loads(handle.read())
        assert result["has_cyrillic"] and "text" not in result and "segments" not in result
        assert "tokens" not in result["conditions"][study.POLICY]
    (tmp_path / "training.json").write_text(json.dumps({**training, "final_parameter_sha256": "bad"}))
    with pytest.raises(ValueError, match="receipt"):
        study.validate_training(tmp_path, plan, state, rows)


def test_posthoc_diagnosis_only_counts_exact_prediction_hash_matches():
    from scripts.diagnose_cyrillic_hyphens import audit

    row = {"sample_id": "u", "labels_sha256": "labels", "text": "Київ-Львів!",
           "segments": ["Київ", "-", "Львів", "!"]}
    score = {"sample_id": "u", "labels_sha256": "labels", "conditions": {"fitted": {
        "prediction_sha256": study.old.digest(["Київ-Львів", "!"]), "nonwhitespace": {"fn": 2}}}}
    result = audit([(row, score)])
    assert result["connectors"] == {"letters_cuts_2": 1}
    assert result["confirmed_hyphen_fn_lower_bound"] == 2
    score["conditions"]["fitted"]["prediction_sha256"] = study.old.digest(["Київ-Львів!"])
    assert audit([(row, score)])["confirmed_hyphen_fn_lower_bound"] == 0
    with pytest.raises(ValueError, match="Mismatched"):
        audit([(row, {**score, "sample_id": "wrong"})])
