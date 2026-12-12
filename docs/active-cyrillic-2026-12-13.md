# When does reading past a Ukrainian hyphen help?

On **51 Ukrainian IU sentences with internal hyphens**, waiting before
committing reduces hyphen errors from 48 to 34 and raises non-whitespace
boundary micro F1 from **89.68% to 91.85%** with the same decoder. Seven
sentences change. Repeated four-character reads give exactly the same
predictions as the cost-based policy across all 666 cases. The latter
uses fewer requests and waits longer.

**The joint criterion fails.** The experimental decoder over-splits
compounds on the parliamentary test dates. It scores 81.42% there, compared
with 97.35% using the original fitted adapter in a stream. The original
model, adapter, active controller and defaults are unchanged. Both experiments
below are optional. See the [API example](../README.md).

## What AIT observes

The [previous experiment](cyrillic-adapter-2026-12-13.md) identified missed
cuts near hyphens. Scoring another policy on the same window could not
supply new evidence. A stream can end its current window at an ambiguous
place. After receiving `синьо-`, the controller can request real characters
before deciding. An ensuing space and the continuation `жовтий` provide
different evidence. The decision to request a read has no access to either.

The [session](../spiralreality_AIT_onepass_aifcore_integrated/integrated/active_cyrillic.py)
uses the existing [active context loop](active-context-2026-10-27.md),
including monotone request IDs, retained receipts on processing failures,
bounded context, phase and surprise tracking, and irrevocable commits.
Only the current token can trigger an optional read. End of input, window
pressure and the acquisition budget have priority. A mandatory read to
find an unobserved token end is counted separately. An accepted read
recomputes decisions from actual input. No runtime pseudo-label enters
the training table. Pretrained weights and online dynamics fitting stay
frozen during this study.

### Decoder

One contextual encoder pass supplies both CRF alternatives. For an
internal hyphen the first uses the [fitted adapter](cyrillic-adapter-2026-12-13.md).
The second removes its internal hyphen offset throughout the window.
For either choice the two adjacent cut scores are averaged, giving a
shared binary decision for the visible pair. Committed cuts cannot be
revised. With a Cyrillic letter followed by a trailing hyphen, the decoder
still sees punctuation. The planner also prices the connector alternative
at the last gap. A trailing digit and hyphen alone cannot establish Cyrillic
scope and do not initiate a speculative read.

The training table counts the case-folded right-hand run of letters, digits
and combining marks, keyed also by whether the left neighbor is a digit.
If all training occurrences join at both gaps, a matching visible run uses
the fitted scores. Otherwise the decoder uses the alternative scores.
A partial run may match or cease to match as more text arrives. Neither
script detection nor this rule uses the corpus name. Unknown forms can
therefore incur a substantial penalty on sources that mostly join words.

### Read decision

With an incomplete right run and a visible proposed cut, the planner
compares Commit and bounded Acquire actions. Let `p` and `q` be the two
scores, `m = (p + q) / 2`, `R(p) = min(p, 1-p)`, and `H` binary entropy
in nats. Let `c` be the training fraction of runs at least as long as the
visible prefix that would end with room for a delimiter in the requested
extension. Unsupported lengths give zero. The one-step calculation uses

```text
Commit  = R(m)
Acquire = R(m) - c * [R(m) - (R(p) + R(q)) / 2]
          + call_cost + n * char_cost
          - weight * c * [H(m) - (H(p) + H(q)) / 2]
```

Phase mixing and recent prediction error adjust the information weight.
This is an optimistic heuristic. Completion may reveal which hypothesis to
trust, but the corpus only estimates lengths. The scores are decision
scores and the information term is a proxy. These reads never count as
matched forecasts from a supervised observation channel. The original
trilingual channel is disabled, and overlapping posteriors are never
multiplied. The fixed control takes the smallest available read regardless
of price at these same opportunities.

## Primary, frozen comparison

The [protocol](../configs/active-cyrillic-pilot.json) fixes the weights,
source checksums, roles, budgets, outcome and tolerances. The
[plan](../reports/active-cyrillic-2026-12-13/plan.json) records the inputs
before scoring. The base model and four scores come from the previous
experiment. The new table uses the full **2,828** eligible Ukrainian
training rows from the same guarded ParlaMint dates, including the earlier
128. It contains 228 connector observations and 95 unanimously joined
keys. This is additional supervised exposure.

For evaluation we parsed the official IU development file at the same
pinned revision as the earlier test file. Of 673 aligned sentences, 12
overlap normalized text in the 16,202 prior source rows and 63 exceed
the length limit. All 598 remaining sentences are included. No supplied
IU document identifier overlaps the prior test identifiers. Document
identifiers cannot establish fully independent content across splits.
The previous IU test outcomes informed the question. IU supplied no
training examples, thresholds or tuning labels. The other controls use
every internal-hyphen sentence on two held-out parliamentary dates and
12 previously evaluated off-script cases each from English, Japanese and
Chinese. No sentence or token text, fitted forms or checkpoints are in
the public records.

All table entries below are pooled F1 percentages for gaps with no
adjacent whitespace. The hyphen column counts errors at **122** eligible
gaps on the 51 IU sentences. The scores on 598 sentences include those 51.

| Condition | IU hyphen, 51 | Hyphen FP / FN | All IU, 598 | Parliament hyphen, 32 |
| --- | ---: | ---: | ---: | ---: |
| Full-text fitted Viterbi reference | 85.12 | 0 / 56 | 96.76 | 100.00 |
| Fitted stream, immediate | 86.06 | 8 / 49 | 96.77 | 97.35 |
| Experimental decoder, immediate | 89.68 | 48 / 0 | 97.09 | 76.03 |
| Same decoder, repeated 4 | 91.85 | 34 / 0 | 97.46 | 81.42 |
| Same decoder, priced reads | 91.85 | 34 / 0 | 97.46 | 81.42 |

The primary comparison uses the last and third rows. The difference is
**+2.18 points** with a paired 95% percentile interval of **+0.41 to
+4.24** over 5,000 resamples of 30 supplied document IDs. All 14 fewer
errors are false cuts. Relative to the earlier fitted stream, the
difference is +5.80 points with a wider interval of **−0.28 to +12.56**.
Across all IU cases the latter difference is +0.69 points, interval
−0.24 to +1.70. No broad gain over the old adapter follows from those
comparisons. All four streams give identical token hashes on the other
547 IU cases and on the 36 off-script controls.

On the parliamentary subset every one of the 68 eligible gaps is labeled
join. The new decoder with priced reads makes 42 false cuts versus four
in the fitted stream. The loss exceeds the allowed 0.5 points. The
[summary](../reports/active-cyrillic-2026-12-13/summary.json) records all
eight criteria, seven passed and one failed. These are segmentation
results with source-dependent supervision.

### Cost of waiting

The stream starts with eight characters. It retains 32 left characters,
uses at most 96 characters per window and permits six acquisitions per
commit. Waiting counts characters already received beyond an emitted
token end, averaged over tokens. Times include session construction,
private model copy, reading, decoding and trace export. The model and
evidence table are already loaded. Conditions are interleaved in a seeded
order per sentence.

| IU hyphen, 51 | Optional reads | All reads | Mean wait | Median ms / sentence | Median traced peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitted stream | 0 | 1,472 | 2.42 | 67.00 | 864.5 |
| Experimental immediate | 0 | 1,472 | 2.44 | 70.73 | 873.6 |
| Repeated 4 | 73 | 1,472 | 2.69 | 68.61 | 877.3 |
| Priced reads | 41 | 1,359 | 3.48 | 67.95 | 864.8 |

On this subset every priced optional request selected 16 characters.
Six ended early at EOF. In 39 sentences these requests brought 607
characters forward, compared with 285 under fixed reads. All controllers
consume each original character once. Seven focused decisions changed
from wrong to right immediately after acquisition, zero in the opposite
direction. Final paired scores count both gaps independently.

The cost limits were +2 wait characters and 1.15× immediate median
time and traced peak. Peak allocation uses a separate replay of eight
predeclared IU hyphen sentences, with exact output and metric checks.
Python tracing excludes untracked native allocations and the existing
model. This single local run gives no platform speedup or resident memory
guarantee.

## Post-hoc control on the same 83 sentences

After seeing the failed retention criterion, we froze a
[diagnostic](../reports/active-cyrillic-2026-12-13/diagnostic_plan.json)
that restores the original fitted marginal decoder at every window while
retaining the request policy. All 83 immediate fitted controls reproduced
their previous outputs, counts and session metrics. The
[249 diagnostic episodes](../reports/active-cyrillic-2026-12-13/fitted_lookahead.json)
give the following results.

| Decoder held at the previous fitted rule | IU hyphen F1 | IU hyphen errors | Parliament F1 | Parliament hyphen errors |
| --- | ---: | ---: | ---: | ---: |
| Immediate | 86.06 | 57 | 97.35 | 4 |
| Repeated 4 | 84.96 | 61 | 99.46 | 0 |
| Priced reads | 84.96 | 61 | 99.46 | 0 |

With the fitted rule, newly visible internal hyphens strongly favor
joining. Waiting removes parliamentary false cuts but loses seven true
IU cuts while removing three false ones. A next study should separate
the source's tokenization convention from lexical novelty and include
both joined and split forms in training. This analysis reuses inspected
cases and does not replace the failed primary outcome.

## Verification and replay

The [paired scores](../reports/active-cyrillic-2026-12-13/paired_scores.jsonl.gz)
retain prediction digests, counts, elapsed times and focused read
receipts. Public checks verify arithmetic, hashes and control consistency.
Original annotations and unpublished weights cannot be recovered from them.

```bash
python scripts/verify_active_cyrillic.py
python scripts/diagnose_fitted_lookahead.py
```

For a fresh primary run use revision `65d47db`, which predates the extra
diagnostic module in the package-wide source fingerprint. Restore the
[prior local caches and model](cyrillic-adapter-2026-12-13.md), including
`.cache/cyrillic-adapter-pilot-v1/adapter.json`. Put the pinned IU dev
file beside its test file under `.cache/retention-ood/uk/<revision>/`.
Use the recorded Python 3.12.6, NumPy 2.5.3 and Unicode 15.0.0 environment
on macOS arm64 for the runtime-bound diagnostic.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_active_cyrillic.py --output .cache/active-cyrillic-replay --prepare-only
python scripts/benchmark_active_cyrillic.py --output .cache/active-cyrillic-replay
python scripts/verify_active_cyrillic.py --directory .cache/active-cyrillic-replay --create
```

At the current revision, run the post-hoc control against the archived
primary experiment with `python scripts/diagnose_fitted_lookahead.py --run .cache/active-cyrillic-diagnostic`.
Interrupted attempts block automatic retries. No evaluation requires
a network call once the caches are present.

The [IU README](https://github.com/UniversalDependencies/UD_Ukrainian-IU/blob/0d5ed088e959ccfbd933d768114d8503c32c9b37/README.md)
credits the Institute for Ukrainian, Natalia Kotsyba, Bohdan Moskalevskyi,
Mykhailo Romanenko and the IU contributors. The IU material is evaluation
only and retains CC BY-NC-SA 4.0 terms. The [prior source and attribution notes](cyrillic-adapter-2026-12-13.md#sources-and-credit)
apply to ParlaMint, EWT, GSD, GSDSimp, PUD and the earlier fixtures.
