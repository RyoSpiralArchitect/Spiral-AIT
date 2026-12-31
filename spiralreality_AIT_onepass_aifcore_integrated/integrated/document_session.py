"""Prefix-only document-aware segmentation on the two frozen Cyrillic heads."""
from __future__ import annotations

from dataclasses import asdict, replace

from .active_context import AcquisitionCandidate, ActiveTextSession, _entropy, marginal_tokens
from .active_cyrillic import ActiveCyrillicSession, _risk
from .document_rules import DocumentRules, RuleBelief


class DocumentCyrillicSession(ActiveCyrillicSession):
    """One bounded stream with optional state carried from the previous sentence.

    Use a fresh belief at real document boundaries. Observations are staged
    during inspection and applied only after successful delivery. State never
    advances on planning, overlapping re-inspection, or failed processing.
    """

    def __init__(self, segmenter, evidence, rules, config=None, *, state=None, mode="adaptive"):
        if not isinstance(rules, DocumentRules):
            raise TypeError("Expected DocumentRules")
        if state is not None and (not isinstance(state, RuleBelief) or state.fragment or state.overflow):
            raise ValueError("Carry a completed sentence belief without a pending word")
        if mode not in ("immediate", "adaptive", "fixed"):
            raise ValueError("Expected immediate, adaptive or fixed")
        # Always expose both original heads from a single contextual pass.
        super().__init__(segmenter, evidence, config, mode="immediate")
        self._schedule = mode
        self._rules = rules
        self._belief = rules.initial() if state is None else state
        self._initial = self._belief

    @property
    def belief(self):
        return self._belief

    @property
    def metrics(self):
        state = self.belief
        return {**super().metrics, "lexical_probability": state.lexical, "rule_anchor": state.anchor,
                "rule_updates": state.updates - self._initial.updates,
                "rule_confirmations": self._metrics["rule_confirmations"],
                "rule_switches": state.switches - self._initial.switches,
                "rule_words": state.words - self._initial.words}

    def confirm(self, *, rule, observation_id, reliability=0.95):
        """Incorporate an independent convention signal before the next plan.

        This revises only pending decisions. Text receipt IDs and convention
        confirmation IDs belong to separate monotone sequences. Callers must
        not infer confirmations from model predictions.
        """
        self._check_owner()
        if self._retry is not None:
            raise RuntimeError("Process the retained text receipt before confirming a rule")
        update = self._rules.confirm(self.belief, rule=rule, observation_id=observation_id, reliability=reliability)
        if self._observation is not None:
            self._observation = self._decode(self._observation, self._context + self._pending, update.state)
        self._version += 1
        self._metrics["rule_confirmations"] += 1
        self._events += 1
        self._trace.append({"event": self._events, "action": "Confirm", "confirmation_id": observation_id,
                            "received_chars": self._received, "committed_chars": self._committed,
                            "lexical_before": self.belief.lexical, "lexical_after": update.state.lexical,
                            "rule_changes": [asdict(c) for c in update.changes]})
        self._belief = update.state
        return update

    @staticmethod
    def _decode(observed, text, state):
        lexical = observed["lexical_scores"]
        fitted = observed["raw_boundary_probabilities"]
        if fitted == lexical:
            return observed
        w = state.lexical
        probabilities = [a if a == b else (1 - w) * a + w * b for a, b in zip(fitted, lexical)]
        return {**observed, "boundary_probabilities": probabilities,
                "tokens": marginal_tokens(text, probabilities)}

    def _inspect(self, text):
        observed = super()._inspect(text)
        observed["lexical_scores"] = observed["boundary_probabilities"]
        state = self.belief
        # The base loop retains the validated receipt before inspection. On
        # Commit a reframe has no such receipt and must not teach the filter.
        if self._retry is not None:
            _, receipt = self._retry
            update = self._rules.observe(state, receipt.text, end=receipt.eof)
            observed["rule_update"] = update
            state = update.state
        return self._decode(observed, text, state)

    def plan(self):
        decision = super().plan()
        if self._schedule == "immediate" or decision.reason != "commit_has_lower_cost":
            return decision
        opened = self._observation["open_hyphen"]
        if opened is None:
            return decision
        j, visible, p, q = opened
        start = len(self._context)
        end = start + len(self._first_pending_token(self._observation, start))
        i = max(start, j - 1)
        if i >= min(end, j + 1):
            return decision
        # Before the first right character both conventions face the same
        # punctuation/connector question. Later, only the lexical convention
        # can use the bypass head. Give its two possibilities equal mass.
        bypass = 0.5 if not visible else 0.5 * self.belief.lexical
        mix = (1 - bypass) * p + bypass * q
        risk = _risk(mix)
        reducible = max(0.0, risk - ((1 - bypass) * _risk(p) + bypass * _risk(q)))
        information = max(0.0, _entropy(mix) - ((1 - bypass) * _entropy(p) + bypass * _entropy(q)))
        _, weight = self._drives()
        options = [AcquisitionCandidate("Commit", 0, risk, risk, 0.0, 0, True)]
        capacity = self.config.max_window_chars - start - len(self._pending)
        for count in sorted({min(capacity, n) for n in self.config.action_chars}):
            # One delivered neighbor reveals whether the hyphen is internal.
            # For a partial run only its ending is modeled. Resolution of the
            # preferred head is optimistic and is never a calibrated forecast.
            chance, support = self._evidence.completion(visible, count) if visible else (1.0, 0)
            future, gain = risk - chance * reducible, chance * information
            total = future + self.config.call_cost + count * self.config.char_cost - weight * gain
            options.append(AcquisitionCandidate("Acquire", count, total, future, gain, support, False))
        best = min(options, key=lambda a: (a.total, a.requested_chars))
        if self._schedule == "fixed":
            best = options[1]
        elif (p >= 0.5) == (q >= 0.5) or bypass == 0:
            best = options[0]
        return replace(decision, action=best.action, requested_chars=best.requested_chars,
                       reason="modeled_value_of_context" if best.requested_chars else "commit_has_lower_cost",
                       focus_index=i, focus_offset=self._committed - start + i + 1,
                       probability=self._observation["boundary_probabilities"][i],
                       conditioning_probability=self._observation["raw_boundary_probabilities"][i],
                       age=start + len(self._pending) - i - 1, candidates=tuple(options))

    def _event(self, decision, **outcome):
        # The inherited transaction calls this once, after all fallible model
        # work and receipt validation. Do not retain word fragments in traces.
        if decision.action == "Acquire":
            if outcome["acquired_chars"]:
                update = self._observation.pop("rule_update")
            else:
                # A pull source may signal EOF separately on an empty read.
                update = self._rules.observe(self.belief, "", end=True)
                if self._observation is not None:
                    self._observation = self._decode(self._observation, self._context + self._pending, update.state)
                    if decision.focus_index is not None:
                        p = self._observation["boundary_probabilities"][decision.focus_index]
                        outcome.update(observed_probability=p,
                                       realized_entropy_reduction=_entropy(decision.probability) - _entropy(p))
            outcome.update(lexical_before=self.belief.lexical, lexical_after=update.state.lexical,
                           rule_updates=update.state.updates - self.belief.updates,
                           rule_changes=[asdict(c) for c in update.changes])
            self._belief = update.state
        if decision.reason == "modeled_value_of_context":
            outcome.update(hyphen_mode=self._schedule, risk_model="optimistic_document_mixture")
        ActiveTextSession._event(self, decision, **outcome)


__all__ = ["DocumentCyrillicSession"]
