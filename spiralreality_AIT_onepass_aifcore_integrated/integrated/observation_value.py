"""Price only the decision information visible in a requested prefix."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math

from .active_context import AcquisitionCandidate, _entropy
from .active_cyrillic import _risk
from .local_meaning import frame_at
from .phrase_rules import PhraseCyrillicSession


def _partition(outcomes, suffixes, count):
    """Expected Bayes risk after observing at most count normalized symbols.

    A known word ending within the request exposes a delimiter. Two
    continuations that look the same remain one outcome. The unknown
    alternatives stay pooled and cannot reveal each other's latent class.
    """
    if len(outcomes) != len(suffixes):
        raise ValueError("Missing completion")
    groups = defaultdict(lambda: [0., 0.])
    for outcome, suffix in zip(outcomes, suffixes):
        key = None if suffix is None else (suffix[:count], len(suffix) < count)
        groups[key][0] += outcome.mass
        groups[key][1] += outcome.mass * outcome.cut
    mass = math.fsum(v[0] for v in groups.values())
    mean = math.fsum(v[1] for v in groups.values()) / mass
    risk = _risk(mean)
    residual = math.fsum(n * _risk(cut / n) for n, cut in groups.values()) / mass
    expected = math.fsum(n * _entropy(cut / n) for n, cut in groups.values()) / mass
    return risk, min(risk, residual), max(0., _entropy(mean) - expected)


class ValueCyrillicSession(PhraseCyrillicSession):
    """A conservative price and configurable odds of using local evidence.

    The acquisition comparison uses the best action before versus after
    a hypothetical observation. The actual decoder still commits only its
    delivered-frame decision. The model price is a proxy for that benefit.
    """

    def __init__(self, segmenter, evidence, rules, meaning, config=None, *,
                 state=None, mode="adaptive", use_document=True, local_odds=9., information_only=True):
        if type(local_odds) not in (int, float) or not math.isfinite(local_odds) or not 1e-3 <= local_odds <= 1e3:
            raise ValueError("Expected bounded positive local odds")
        if type(information_only) is not bool:
            raise TypeError("Expected boolean information_only")
        self._odds = float(local_odds)
        self._information_only = information_only
        super().__init__(segmenter, evidence, rules, meaning, config, state=state,
                         mode=mode, use_document=use_document)

    def _weight(self, state):
        if self._odds == 2:
            return super()._weight(state)
        if not self._use_document:
            return 1.
        w = state.lexical
        numerator = self._odds * w
        return numerator / (numerator + (1 - w))

    def _focused(self, decision):
        if (self._schedule == "immediate" or not self._observation or not decision.candidates
                or decision.reason not in ("commit_has_lower_cost", "modeled_value_of_context")):
            return False
        opened = self._observation["open_hyphen"]
        if opened is None:
            return False
        start = len(self._context)
        j = opened[0]
        end = start + len(self._first_pending_token(self._observation, start))
        return max(start, j - 1) < min(end, j + 1)

    def plan(self):
        plan = super().plan()
        # The parent handles all stream bounds and identifies an irrevocable
        # connector focus. Supervised-channel candidates never enter here.
        if not self._information_only or not self._focused(plan):
            return plan
        opened = self._observation["open_hyphen"]
        j, visible, _, _ = opened
        outcomes = self._outcomes(opened, plan.probability)
        if not visible:
            # One character suffices for the punctuation question.
            suffixes = ("P", "I")
        elif len(outcomes) == 1:
            suffixes = (None,)
        else:
            text = self._context + self._pending
            frame = frame_at(text, j, cropped=self._committed > len(self._context))
            prefix = len(frame.right)
            suffixes = tuple(word[prefix:] for word, _ in self._meaning.candidates(frame)) + (None, None)
        _, drive = self._drives()
        options = []
        for candidate in plan.candidates[1:]:
            n = candidate.requested_chars
            risk, residual, gain = _partition(outcomes, suffixes, n)
            if not options:
                options.append(AcquisitionCandidate("Commit", 0, risk, risk, 0., 0, True))
            total = residual + self.config.call_cost + n * self.config.char_cost - drive * gain
            support = sum(int(o.mass) for o, s in zip(outcomes, suffixes) if s is not None) if visible else 0
            options.append(AcquisitionCandidate("Acquire", n, total, residual, gain, support, False))
        if self._schedule == "fixed":
            best = options[1]
        else:
            best = min((v for v in options if not v.requested_chars or v.expected_risk < risk - 1e-12),
                       key=lambda v: (v.total, v.requested_chars))
        return replace(plan, action=best.action, requested_chars=best.requested_chars,
                       reason="modeled_value_of_context" if best.requested_chars else "commit_has_lower_cost",
                       candidates=tuple(options))

    def _execute_current(self, decision, source=None, *, observation=None):
        focused = self._focused(decision)
        result = super()._execute_current(decision, source, observation=observation)
        if self._trace and focused:
            self._trace[-1]["value_model"] = "visible_prefix" if self._information_only else "action_loss"
        return result


__all__ = ["ValueCyrillicSession"]
