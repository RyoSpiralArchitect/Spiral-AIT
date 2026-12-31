"""Document evidence, local relations and priced observations in one stream."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .active_context import AcquisitionCandidate, ActiveTextSession, _entropy, marginal_tokens
from .active_cyrillic import _HYPHENS, _risk
from .cyrillic_adapter import _layout
from .document_session import DocumentCyrillicSession
from .local_meaning import LocalMeaning, _letter, frame_at


@dataclass(frozen=True)
class _Outcome:
    mass: float
    cut: float
    remaining: int | None


def _price(current, outcomes, completion):
    """Expected loss of the actual action against a mixture of possible futures.

    An unresolved observation leaves the action in place. Resolving a
    completion reveals its model score, never a future gold boundary.
    """
    mass = sum(o.mass for o in outcomes)
    mean = sum(o.mass * o.cut for o in outcomes) / mass
    loss = 1 - mean if current >= .5 else mean
    saved = information = revealed = resolved_mean = 0.
    for o in outcomes:
        w = o.mass / mass * completion(o.remaining)
        saved += w * ((1 - o.cut if current >= .5 else o.cut) - _risk(o.cut))
        revealed += w
        resolved_mean += w * o.cut
        information += w * _entropy(o.cut)
    if 1 - revealed > 1e-12:
        information += (1 - revealed) * _entropy((mean - resolved_mean) / (1 - revealed))
    return loss, max(0., loss - saved), max(0., _entropy(mean) - information)


class MeaningCyrillicSession(DocumentCyrillicSession):
    """Opt-in local model, shared read-only across independent streams.

    A delivered receipt updates document state once through the parent
    transaction. Only internal connector pairs get new decision scores.
    Set use_document=False for the purely local decoder. In every mode
    the document observer still runs, so its state can be checked.
    """

    def __init__(self, segmenter, evidence, rules, meaning, config=None, *,
                 state=None, mode="adaptive", use_document=True):
        if not isinstance(meaning, LocalMeaning) or type(use_document) is not bool:
            raise TypeError("Expected LocalMeaning and boolean use_document")
        super().__init__(segmenter, evidence, rules, config, state=state, mode=mode)
        self._meaning = meaning
        self._use_document = use_document

    def _weight(self, state):
        # A word can license a cut even at a neutral style prior. The
        # 2:1 tilt still lets a strongly joined document suppress it.
        w = state.lexical if self._use_document else 1.
        return 2 * w / (1 + w)

    def _decode(self, observed, text, state):
        if not any(c in text for c in _HYPHENS):
            return observed
        raw, lexical = observed["raw_boundary_probabilities"], observed["lexical_scores"]
        probabilities = raw.copy()
        local = {}
        opened = observed["open_hyphen"]
        cropped = state.characters - self._initial.characters > len(text)
        weight = self._weight(state)
        for j, key in enumerate(_layout(text)[1]):
            if key != 2 or text[j] not in _HYPHENS:
                continue
            frame = frame_at(text, j, cropped=cropped)
            fitted = (raw[j - 1] + raw[j]) / 2
            if cropped and all(_letter(ch) or ch in "'’" for ch in text[:j]):
                relation, score = "truncated", lexical[j]
            else:
                relation, score = self._meaning.estimate(frame, lexical[j])
            # An internal apostrophe can leave the right word unfinished.
            # The older head ends its run at that punctuation. Keep its
            # scores and price the longer span without a second encoder pass.
            tail = text[j + 1:]
            if (opened is None and any(ch in "'’" for ch in tail)
                    and all(_letter(ch) or ch in "'’" for ch in tail)):
                opened = (j, len(tail), fitted, lexical[j])
            value = (1 - weight) * fitted + weight * score
            probabilities[j - 1:j + 1] = [value, value]
            local[j] = dict(relation=relation, lexical=lexical[j], fitted=fitted,
                            local=score, weight=weight, cut=value)
        return {**observed, "local": local, "open_hyphen": opened, "boundary_probabilities": probabilities,
                "tokens": marginal_tokens(text, probabilities)}

    def _outcomes(self, opened, current):
        j, visible, p, q = opened
        if not visible:
            # One more character distinguishes punctuation from a connector.
            # q is the inherited counterfactual internal marginal.
            r = self._meaning.internal_rate
            return (_Outcome(1 - r, p, 1), _Outcome(r, q, 1))
        frame = frame_at(self._context + self._pending, j, cropped=self._committed > len(self._context))
        if self._observation["local"][j]["relation"] == "truncated":
            return (_Outcome(1., current, None),)
        weight = self._weight(self.belief)
        known = self._meaning.candidates(frame)
        options = []
        for word, count in known:
            # Both predictions share this encoder frame. Match the frozen
            # right-form rule as though this candidate had just finished.
            base = p if (frame.left[-1:].isdigit(), word) in self._evidence.joined else q
            _, score = self._meaning.estimate(replace(frame, right=word), base)
            options.append(_Outcome(count, (1 - weight) * p + weight * score,
                                    len(word) - len(frame.right) + 1))
        # One unseen type. Split its mass between the current analysis
        # and a continuation that loses the provisional whole-word match.
        options.extend((_Outcome(.5, current, None),
                        _Outcome(.5, (1 - weight) * p + weight * q, None)))
        return tuple(options)

    def plan(self):
        # Preserve the receipt, token-end, pressure and budget rules. Bypass
        # both legacy optional acquisition policies, which price other heads.
        decision = ActiveTextSession.plan(self)
        if self._schedule == "immediate" or decision.reason != "commit_has_lower_cost":
            return decision
        observed = self._observation
        opened = observed["open_hyphen"]
        if opened is None:
            return decision
        j, visible, _, _ = opened
        start = len(self._context)
        i = max(start, j - 1)
        end = start + len(self._first_pending_token(observed, start))
        if i >= min(end, j + 1):
            return decision
        current = observed["boundary_probabilities"][i]
        outcomes = self._outcomes(opened, current)
        capacity = self.config.max_window_chars - start - len(self._pending)
        options = []
        _, drive = self._drives()
        for count in sorted({min(capacity, n) for n in self.config.action_chars}):
            chance, support = self._evidence.completion(visible, count) if visible else (1., 0)
            loss, future, gain = _price(current, outcomes,
                lambda n: chance if n is None else float(n <= count))
            if not options:
                options.append(AcquisitionCandidate("Commit", 0, loss, loss, 0., 0, True))
            price = self.config.call_cost + self.config.char_cost * count
            value = future + price - drive * gain
            # Only permit a paid observation with a possible action change.
            # These scores have no supervised-channel calibration.
            options.append(AcquisitionCandidate("Acquire", count, value, future, gain, support, False))
        if self._schedule == "fixed":
            best = options[1]
        else:
            best = min((o for o in options if not o.requested_chars or o.expected_risk < loss - 1e-12),
                       key=lambda o: (o.total, o.requested_chars))
        return replace(decision, action=best.action, requested_chars=best.requested_chars,
                       reason="modeled_value_of_context" if best.requested_chars else "commit_has_lower_cost",
                       focus_index=i, focus_offset=self._committed - start + i + 1,
                       probability=current, conditioning_probability=observed["raw_boundary_probabilities"][i],
                       age=start + len(self._pending) - i - 1, candidates=tuple(options))

    def _execute_current(self, decision, source=None, *, observation=None):
        # Keep the pre-action explanation even when the frame is replaced.
        prior = self._observation
        start = len(self._context)
        offset = self._committed - start
        result = super()._execute_current(decision, source, observation=observation)
        if self._trace and not result["done"] and prior:
            event = self._trace[-1]
            if decision.reason == "modeled_value_of_context":
                event["risk_model"] = "conditional_completions"
            if decision.action == "Commit" and prior.get("local"):
                # One explanation per irrevocable gap, no dictionary strings.
                event["local_decisions"] = [
                    dict(offset=offset + i + 1, **values)
                    for j, values in prior["local"].items() for i in (j - 1, j)
                    if start <= i < start + event["token_chars"]]
        return result


__all__ = ["MeaningCyrillicSession"]
