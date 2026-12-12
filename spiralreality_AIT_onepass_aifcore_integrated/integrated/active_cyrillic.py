"""Opt-in, pull-only Cyrillic segmentation with bounded hyphen lookahead.

A training histogram estimates how much of a right-hand word a read can
resolve. A separate, deliberately optimistic two-hypothesis calculation
prices that read. Only the newly delivered text can change the decoder.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
import unicodedata

import numpy as np

from .acquisition import ContextAcquisitionModel
from .active_context import (
    AcquisitionCandidate, ActiveContextConfig, ActiveTextSession, _entropy, marginal_tokens,
)
from .cyrillic_adapter import CyrillicSegmenter, _LATIN, _layout, _shift

_HYPHENS = "-‐‑"


def _right(text, j):
    end = j + 1
    while end < len(text) and (text[end].isalnum() or unicodedata.category(text[end]).startswith("M")):
        end += 1
    return text[j + 1:end].casefold(), end


@dataclass(frozen=True)
class HyphenEvidence:
    """Private training evidence. No inference-time text is added to this table."""

    joined: frozenset[tuple[bool, str]]
    lengths: tuple[int, ...]

    @classmethod
    def fit(cls, partitions):
        """Count right forms with unanimous join labels and right word lengths.

        Each input is an exact token partition, including spaces. Lengths are
        measured in original characters, independent of case folding.
        """
        joined, split, lengths = set(), set(), Counter()
        for parts in partitions:
            if isinstance(parts, str):
                raise ValueError("Expected token partitions")
            parts = tuple(parts)
            if not parts or any(not isinstance(p, str) or not p for p in parts):
                raise ValueError("Expected nonempty surface tokens")
            text = "".join(parts)
            cuts, offset = set(), 0
            for part in parts:
                offset += len(part)
                cuts.add(offset)
            _, gaps = _layout(text)
            for j, key in enumerate(gaps):
                if key == 2 and text[j] in _HYPHENS:
                    right, end = _right(text, j)
                    target = split if j in cuts or j + 1 in cuts else joined
                    target.add((text[j - 1].isdigit(), right))
                    lengths[end - j - 1] += 1
        if not lengths:
            raise ValueError("At least one internal Cyrillic hyphen is required")
        return cls(frozenset(joined - split), tuple(lengths[i] for i in range(max(lengths) + 1)))

    def completion(self, visible, count):
        # A delimiter also consumes one character. An early EOF can resolve
        # the word sooner. Do not extrapolate beyond observed length support.
        support = sum(self.lengths[visible:])
        return (sum(self.lengths[visible:visible + count]) / support if support else 0.0), support


def _risk(p):
    return min(p, 1.0 - p)


class ActiveCyrillicSession(ActiveTextSession):
    """One private session per stream, with the usual plan/execute/run API.

    fitted uses the original adapter. immediate, fixed and adaptive share the
    same decoder. Only the last two can delay a visible cut. The prior label
    channel of an unadapted model is inapplicable to these observations.
    """

    def __init__(self, segmenter: CyrillicSegmenter, evidence: HyphenEvidence, config=None, *, mode="adaptive"):
        if mode not in ("fitted", "immediate", "fixed", "adaptive"):
            raise ValueError("Unknown hyphen acquisition mode")
        if not isinstance(segmenter, CyrillicSegmenter) or not isinstance(evidence, HyphenEvidence):
            raise TypeError("Expected a CyrillicSegmenter and HyphenEvidence")
        if config is None:
            config = ActiveContextConfig(horizon=1, learn_dynamics=False)
        if not isinstance(config, ActiveContextConfig):
            raise TypeError("config must be ActiveContextConfig")
        if config.observation_model != "fixed_channel" or config.horizon != 1 or config.model_epistemic_weight:
            raise ValueError("Hyphen acquisition requires one-step planning without a regime model")
        # Keep replay, phase, transient encoder state and the adapter private.
        # An empty channel disables standard fitted-channel acquisitions.
        super().__init__(deepcopy(segmenter._model), ContextAcquisitionModel(config.action_chars), config)
        self._weights = segmenter._weights.copy()
        self._evidence = evidence
        self._mode = mode

    def _inspect(self, text):
        letters, gaps = _layout(text)
        if not letters or len(text) < 2:
            return {**super()._inspect(text), "open_hyphen": None}
        student = self.model.student
        seq = student._inference_sequence(text)
        seq.categories[letters] = _LATIN
        logits, caches = student._forward_sequence(seq, include_context_summary=True, retain_boundary_cache=False)
        context = np.asarray(caches[0]["context_summary"], dtype=float)
        if context.shape != (self.model.latent_dim,) or not np.all(np.isfinite(context)):
            raise ValueError("Malformed contextual observation")
        scores = _shift(logits, gaps, self._weights)
        fitted = student.boundary_probs_with_logit_bias(text, logits=scores).tolist()
        probabilities = fitted.copy()
        opened = None
        if self._mode != "fitted":
            # Both alternatives use the same encoder. Substitute marginals only
            # at the two gaps beside an internal hyphen, never neighboring cuts.
            if 2 in gaps:
                bypass = [v if key != 2 else raw for v, raw, key in zip(scores, logits, gaps)]
                other = student.boundary_probs_with_logit_bias(text, logits=bypass).tolist()
                for j, key in enumerate(gaps):
                    if key != 2 or text[j] not in _HYPHENS:
                        continue
                    right, end = _right(text, j)
                    # With a shared cut decision the mean minimizes summed
                    # binary error. These are decision scores, not joint CRF
                    # probabilities. The fitted control retains raw marginals.
                    keep = (text[j - 1].isdigit(), right) in self._evidence.joined
                    selected = fitted if keep else other
                    probabilities[j - 1:j + 1] = [sum(selected[j - 1:j + 1]) / 2] * 2
                    if end == len(text):
                        opened = (j, end - j - 1, sum(fitted[j - 1:j + 1]) / 2,
                                  sum(other[j - 1:j + 1]) / 2)
            if text[-1] in _HYPHENS and gaps[-1] == 3:
                # Still punctuation at this prefix. Price the alternative
                # connector hypothesis without inventing a future character.
                internal = scores[:-1] + [logits[-1] + self._weights[2]]
                other = student.boundary_probs_with_logit_bias(text, logits=internal).tolist()
                opened = (len(text) - 1, 0, fitted[-1], other[-1])
        return {"tokens": marginal_tokens(text, probabilities), "boundary_probabilities": probabilities,
                "raw_boundary_probabilities": fitted, "context_vector": context,
                "world_beliefs": None, "open_hyphen": opened}

    def _filter_extension(self, observation, text, requested_chars, actual_chars, focus_index=None):
        # Re-evaluate from the delivered window. No independent-label update
        # from two strongly overlapping prefixes.
        return observation, 0, None

    def plan(self):
        decision = super().plan()
        if self._mode not in ("adaptive", "fixed") or decision.reason != "commit_has_lower_cost":
            return decision
        opened = self._observation["open_hyphen"]
        if opened is None:
            return decision
        j, visible, p, q = opened
        start = len(self._context)
        end = start + len(self._first_pending_token(self._observation, start))
        # Only a gap in the token about to be irrevocably committed matters.
        indices = range(max(start, j - 1), min(end, j + 1))
        if not indices:
            return decision
        i = indices.start
        mix = (p + q) / 2
        risk = _risk(mix)
        reducible = max(0.0, risk - (_risk(p) + _risk(q)) / 2)
        information = max(0.0, _entropy(mix) - (_entropy(p) + _entropy(q)) / 2)
        _, weight = self._drives()
        options = [AcquisitionCandidate("Commit", 0, risk, risk, 0.0, 0, True)]
        capacity = self.config.max_window_chars - start - len(self._pending)
        # Optimistic proxy: completing the word reveals which head to trust.
        # Length support is not supervised evidence of a correct forecast.
        for count in sorted({min(n, capacity) for n in self.config.action_chars}):
            chance, support = self._evidence.completion(visible, count)
            residual = risk - chance * reducible
            gain = chance * information
            score = residual + self.config.char_cost * count + self.config.call_cost - weight * gain
            options.append(AcquisitionCandidate("Acquire", count, score, residual, gain, support, False))
        best = options[1] if self._mode == "fixed" else min(options, key=lambda a: (a.total, a.requested_chars))
        return replace(decision, action=best.action, requested_chars=best.requested_chars,
                       reason="modeled_value_of_context" if best.requested_chars else "commit_has_lower_cost",
                       focus_index=i, focus_offset=self._committed - start + i + 1,
                       probability=self._observation["boundary_probabilities"][i],
                       conditioning_probability=self._observation["raw_boundary_probabilities"][i],
                       age=start + len(self._pending) - i - 1, candidates=tuple(options))

    def _event(self, decision, **outcome):
        # Distinguish counterfactual scores from delivered observations and
        # from the superclass's supervised channel forecasts.
        if any(c.action == "Acquire" and c.support for c in decision.candidates):
            outcome["hyphen_mode"] = self._mode
            outcome["risk_model"] = "optimistic_head_resolution"
        super()._event(decision, **outcome)


__all__ = ["ActiveCyrillicSession", "HyphenEvidence"]
