"""A small supervised Cyrillic emission adapter for a frozen Python segmenter.

Only the categorical input of the window MLP borrows the Latin letter class.
The original text still drives the lexical, phase and transformer features.
The CRF sees one sequence, including on mixed-script inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata

import numpy as np

from .boundary import _char_category
from .checkpoint_blend import _load_python
from .onepass_ait import SegmentationAIFConfig

_VERSION = "cyrillic-window-crf-v1"
_KEYS = ("letters", "apostrophe", "hyphen", "punctuation")
_LATIN = _char_category("a")
_STEPS = 16
_RIDGE = 0.01
_DAMPING = 0.5
_CLIP = 2.0


def _layout(text):
    """Return letter positions and one optional residual index per gap.

    Combining marks extend their preceding Cyrillic letter. Treat apostrophes
    and hyphens as connectors only inside a word, never at an open quote.
    Both sides of a connector share one learned coefficient.
    """
    letters = []
    for i, ch in enumerate(text):
        if ch.isalpha() and unicodedata.name(ch, "").startswith("CYRILLIC "):
            letters.append(i)
        elif letters and letters[-1] == i - 1 and unicodedata.category(ch).startswith("M"):
            letters.append(i)
    if not letters:
        return (), ()
    positions = set(letters)
    gaps = [-1] * (len(text) - 1)
    for i in letters:
        if i + 1 in positions:
            gaps[i] = 0
        for j in (i - 1, i + 1):
            if not 0 <= j < len(text) or j in positions:
                continue
            ch = text[j]
            if unicodedata.category(ch).startswith("P") or ch == "ʼ":
                gaps[min(i, j)] = 3
    for j in range(1, len(text) - 1):
        if text[j] in "'’ʼ" and j - 1 in positions and j + 1 in positions:
            gaps[j - 1] = gaps[j] = 1
        elif text[j] in "-‐‑" and (
            (j - 1 in positions and (j + 1 in positions or text[j + 1].isdigit()))
            or (j + 1 in positions and text[j - 1].isdigit())
        ):
            gaps[j - 1] = gaps[j] = 2
    return letters, gaps


def _shift(logits, gaps, weights):
    if not gaps:
        return logits
    return [score if key < 0 else score + float(weights[key])
            for score, key in zip(logits, gaps)]


def _objective(student, examples, weights):
    """Penalized sequence NLL, exact gradient and diagonal scaling proxy."""
    loss = 0.5 * _RIDGE * float(weights @ weights)
    gradient = _RIDGE * weights
    scale = np.full(len(weights), _RIDGE)
    for logits, gaps, targets in examples:
        scores = _shift(logits, gaps, weights)
        nll, _, _, marginals = student._crf_loss(scores, targets, compute_gradients=False)
        loss += nll
        for i, key in enumerate(gaps):
            if key >= 0:
                p = float(marginals[i][1])
                gradient[key] += p - targets[i]
                scale[key] += p * (1.0 - p)
    if not math.isfinite(loss) or not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(scale)):
        raise ValueError("Nonfinite Cyrillic adapter objective")
    return loss, gradient, scale


class CyrillicSegmenter:
    """Load a private frozen NumPy model and an optional four-weight sidecar.

    With no sidecar this applies the category transfer alone. Each fit resets
    the four coefficients to zero and changes no shared weights. The sidecar
    is JSON-compatible and bound to the exact loaded student (including the
    phase basis and encoder) and Unicode database version.
    """

    def __init__(self, checkpoint, adapter=None):
        student = checkpoint.get("student", {})
        if student.get("fitted_backend") != "python":
            raise ValueError("Cyrillic adaptation requires explicit Python weight ownership")
        if not checkpoint.get("phase") or student.get("_phase", {}).get("basis") != checkpoint["phase"]:
            raise ValueError("Inconsistent checkpoint phase copies")
        self._model = _load_python(checkpoint)
        payload = json.dumps(self._model.student.export_state(), sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
        self._identity = {"version": _VERSION, "unicode": unicodedata.unidata_version,
                          "student_sha256": hashlib.sha256(payload).hexdigest()}
        self._weights = np.zeros(len(_KEYS))
        if adapter is not None:
            if (not isinstance(adapter, dict) or set(adapter) != {*self._identity, "weights"}
                    or any(adapter[key] != value for key, value in self._identity.items())):
                raise ValueError("Adapter version, Unicode database or base student mismatch")
            values = adapter["weights"]
            if (not isinstance(values, dict) or set(values) != set(_KEYS)
                    or any(type(v) not in (float, int) or not -_CLIP * _STEPS <= v <= _CLIP * _STEPS
                           for v in values.values())):
                raise ValueError("Invalid Cyrillic adapter weights")
            self._weights = np.array([values[key] for key in _KEYS], dtype=float)

    def adapter_state(self):
        """Return a detached sidecar. Keep the original base checkpoint separately."""
        return {**self._identity, "weights": dict(zip(_KEYS, self._weights.tolist()))}

    def _emissions(self, text):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        student = self._model.student
        letters, gaps = _layout(text)
        if not letters or len(text) < 2:
            return student._python_logits(text), ()
        sequence = student._inference_sequence(text)
        sequence.categories[letters] = _LATIN
        logits, _ = student._forward_sequence(sequence, retain_boundary_cache=False)
        return logits, gaps

    def fit(self, texts, segments):
        """Fit fixed-step CRF residuals from exact surface partitions.

        One frozen encoder pass per example, then 16 deterministic full-batch
        updates on cached emissions. Gaps outside the feature set have zero
        direct gradient. Marginal variances provide a preconditioner, not the
        full CRF Hessian. The previous sidecar survives failed fits.
        """
        student = self._model.student
        student._validate_training_data(texts, segments)
        examples = []
        counts = np.zeros(len(_KEYS), dtype=int)
        for text, parts in zip(texts, segments):
            logits, gaps = self._emissions(text)
            if any(key >= 0 for key in gaps):
                examples.append((logits, gaps, student._segments_to_boundaries(text, parts)))
                counts += np.bincount([key for key in gaps if key >= 0], minlength=len(_KEYS))
        if not examples:
            raise ValueError("Training requires at least one supported Cyrillic boundary")
        weights = np.zeros(len(_KEYS))
        history = []
        for step in range(_STEPS + 1):
            loss, gradient, scale = _objective(student, examples, weights)
            history.append(loss)
            if step < _STEPS:
                weights -= np.clip(_DAMPING * gradient / scale, -_CLIP, _CLIP)
        self._weights = weights
        return {"steps": _STEPS, "ridge": _RIDGE, "input_examples": len(texts),
                "active_examples": len(examples), "feature_counts": dict(zip(_KEYS, counts.tolist())),
                "penalized_nll": history}

    def segment_text(self, text, *, include_confidence=False, use_aif=False, aif_cfg=None):
        """Decode directly, or score AIT policy biases from the same emissions.

        Return tokens, or tokens and CRF marginals with include_confidence.
        A text without supported letters has the original logits exactly.
        The CRF can propagate changes within a mixed-script sequence.
        """
        logits, gaps = self._emissions(text)
        logits = _shift(logits, gaps, self._weights)
        student = self._model.student
        bias = 0.0
        result = {}
        if use_aif:
            cfg = aif_cfg or SegmentationAIFConfig()
            selection = self._model._select_policy_from_logits(text, logits, cfg)
            policy = selection["chosen_policy"]
            bias = float(cfg.logit_bias_by_policy.get(policy, 0.0))
            result.update(chosen_policy=policy, aif=selection)
        tokens = student.decode_with_logit_bias(text, bias, logits=logits)["tokens"]
        if not include_confidence:
            return tokens
        probs = student.boundary_probs_with_logit_bias(text, bias, logits=logits)
        return {**result, "tokens": tokens, "boundary_probabilities": probs.tolist()}


__all__ = ["CyrillicSegmenter"]
