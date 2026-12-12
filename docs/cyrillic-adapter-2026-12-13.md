# Cyrillic adaptation while preserving the original segmenter

A frozen model with four learned boundary scores **passes all 15 joint
criteria**. On 106 previously unscored Ukrainian sentences it reaches **95.33%
non-whitespace micro F1**, up 2.46 percentage points over Chinese-priority
rehearsal. Direct predictions and boundary marginals match the original on
**2,557 out of 2,557** inputs without supported Cyrillic letters, including
all 593 Chinese cases.

Most of the Ukrainian improvement comes from how letters enter the model.
**Category transfer alone reaches 95.43%** on the same 106 sentences. Learning
the four scores improves precision and hurts recall. The separate criterion
for a benefit from additional learning fails. The new API is opt-in and the
default segmenter, training code and checkpoint format are unchanged.

## What changed

The original window classifier groups Cyrillic letters with other uncategorized
characters. A diagnostic on the **training slice only** found 7,028 false
cuts at 7,037 Cyrillic letter pairs. Reusing the existing Latin letter category
in the window classifier removed those errors on that slice. This motivated a
standalone category-transfer control before the evaluation plan was frozen.

[`CyrillicSegmenter`](../spiralreality_AIT_onepass_aifcore_integrated/integrated/cyrillic_adapter.py)
loads a private copy of the original Python student with its NumPy encoder.
The category switch uses Unicode alphabetic characters whose names start with
`CYRILLIC `, together with their following combining marks. It keeps the
original text, lexical hashes, phase features and transformer inputs. There
is no transliteration, language-label input, second prediction model or
inference ensemble. Neighboring emissions and CRF decisions can still change
within a mixed-script sentence. Other Cyrillic languages were not evaluated.

The learned version adds a scalar to each eligible gap before CRF decoding.
The four disjoint features cover consecutive letters, an internal apostrophe,
a hyphen between letters or a letter and a digit, and adjacent punctuation.
Both sides of an internal connector share its coefficient. The three apostrophes
are U+0027, U+2019 and U+02BC. Hyphens are U+002D, U+2010 and U+2011.
All other gaps have zero direct residual. The same emissions drive token
decoding, confidence and optional policy selection. See the [API example](../README.md).

Only the four coefficients learn. One encoder pass per example caches frozen
emissions. For 16 full-batch steps, the gradient sums CRF marginal minus gold
label for each active feature and adds the ridge gradient. The objective uses
summed sequence negative log likelihood plus 0.005 times the squared weight
norm. The update divides the gradient by the sum of marginal variances plus
0.01, multiplies by 0.5 and clips each step to ±2. This diagonal scaling
omits covariance between gaps. There is no shuffle or validation selection.
All fits start from zero. Training reduced penalized loss from 119.658 to 20.746.

## Frozen comparison

The [protocol](../configs/cyrillic-adapter-pilot.json) and [plan](../reports/cyrillic-adapter-2026-12-13/plan.json)
bind the runtime, 48 source files, old study, checkpoints, training and
evaluation identities. The contract hash is
`9864ee9250ba031b42817e0c1dc428f4a96ef7ce92a19b5583059c777bef4137`.

There was **one new fit** on the same 128 Ukrainian ParlaMint training
sentences as the [Slavic study](slavic-ukrainian-2026-10-29.md), with no
replay. One shared pretrained model and the four saved rehearsal checkpoints
were loaded from the [retention study](retention-guard-2026-11-01.md).
Each rehearsal column averages two shuffle orders (5042 and 101) from the
same initialization. Those earlier fits used 672 examples per epoch for
four epochs and updated the head and encoder. The new intervention has a
different training budget. This comparison cannot isolate the effect of
changing the budget, data mix and architecture between studies.

There were **23,328 evaluations** across eight conditions on 2,916 cases.
All 5,875 historical control results reproduced exactly for token and
probability hashes, counts and calibration sums. The original 1,175 cases
remain inspected controls. The additional 1,741 cases come from the same
previously pinned evaluation-only corpora. These are newly scored sentences
from those corpora, with no claim of a new corpus or official benchmark score.

| Evaluation-only source | Newly scored | Distinct supplied IDs | Previously scored |
| --- | ---: | ---: | ---: |
| Ukrainian IU | 106 | 36 | 128 |
| English EWT | 850 | 229 | 128 |
| Japanese GSD | 413 | 413 sentence-like units | 128 |
| Chinese GSDSimp | 372 | unavailable | 128 |

From 4,018 aligned sentences we preserved all 362 earlier exclusions,
removed the 512 earlier case identities, then excluded 1,403 further rows
sharing a supplied document with those earlier cases. We took every remaining
eligible row. Keys include the source, since separate treebanks can reuse
sentence IDs. The previous normalized overlap guard covered 12,184 earlier
source and fixture rows. Exact normalized matching cannot rule out translation
relationships or semantic duplicates. The Japanese IDs equal sentence IDs
and original Chinese document IDs are unavailable. Document independence
remains unresolved there and no document intervals are reported for them.

## Ukrainian results

Non-whitespace micro F1 excludes gaps touching whitespace. We pooled true
positives, false positives and false negatives within each model before taking
any seed average.

| Ukrainian split | Original | Rehearsal | Priority replay | Transfer only | Fitted | Fitted + policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ParlaMint, inspected 64 | 7.3458% | 98.2384% | 98.8327% | 96.9697% | 98.8417% | 98.8417% |
| IU, inspected 128 | 9.0485% | 91.9359% | 91.8564% | 92.4177% | 94.0476% | 94.2051% |
| IU, newly scored 106 | 8.3690% | 92.0323% | 92.8705% | 95.4296% | 95.3307% | 95.3307% |

On the newly scored IU documents the fitted change against priority replay
is **+2.4602 points** with paired 95% interval **[+0.1726, +5.0158]**. Against
transfer alone it is **−0.0989 points [−2.5708, +2.2214]**. The intervals use
5,000 paired document draws with replacement, pooled counts within each
draw, and the same draws for both shuffle orders. They are conditional on
the supplied units and fixed initialization. The old parliamentary test
has only two dates. No population, general fluency or deployment claim follows.

| New IU cases | TP | Extra cuts | Missed cuts | Precision | Recall | Raw marginal NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transfer only | 261 | 20 | 5 | 92.88% | 98.12% | 0.01512 |
| Fitted | 245 | 3 | 21 | 98.79% | 92.11% | 0.02071 |

The scores improve precision at a cost to recall and raw marginal likelihood.
Brier score also worsens from 0.00326 to 0.00340. These raw marginals have
no fitted calibration. Full-boundary sentence-macro F1 on the 106 sentences
is 99.3569% with transfer and 99.1245% with the fitted adapter.

### Retention and policy diagnostic

The table uses full-boundary **sentence-macro F1** for the newly scored
retention cases. Both direct adapters match the original in every row.

| Language | Original | Rehearsal | Priority replay | Transfer only | Fitted | Fitted + policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 96.8974% | 96.7063% | 96.6903% | 96.8974% | 96.8974% | 96.9303% |
| Japanese | 92.3945% | 92.0563% | 92.0262% | 92.3945% | 92.3945% | 92.4704% |
| Chinese | 82.9398% | 81.8793% | 82.3464% | 82.9398% | 82.9398% | 83.2324% |

The old Chinese PUD loss of 0.5097 points and the inspected GSDSimp loss
of 0.4474 points under priority replay both fall to zero with the direct
adapter. Exact off-script preservation includes 1,071 English, 634 Japanese,
593 Chinese, 128 Polish, 128 Czech and three Ukrainian cases. This restores
the original Polish and Czech baseline, including the loss of any small
gains from Slavic rehearsal.

Optional posterior-risk policy selection used the same fitted emissions.
It selected zero bias on all 106 new Ukrainian cases. Its Chinese macro F1
rose by 0.2926 points on the newly scored set, but fell by 0.2247 points
on the old PUD set. Policy selection changes the decoding rule even outside
Cyrillic. It was diagnostic only and did not drive model selection. This
study used full-text observations and did not test active acquisition.

### Predeclared decisions

- **Fitted passes 15/15.** Both direct candidates preserve every off-script
  tokenization and marginal. Both meet the original English/Japanese 0.5-point
  and Chinese 0.25-point retention tolerances on all three sets. Both meet
  the inspected IU and Chinese rehearsal comparisons and stay within 0.5
  points of both rehearsal means on new Ukrainian cases.
- **Transfer alone fails 1/15** because 96.9697% misses the 97% parliamentary
  floor. We retained the original threshold.
- **Additional learning fails both checks.** The required gain of at least
  one point and a positive lower paired bound over transfer alone are absent
  on the new IU set. The promising comparison against priority rehearsal
  does not establish a benefit from the four learned scores.

### Post-hoc diagnosis

The [connector audit](../reports/cyrillic-adapter-2026-12-13/hyphens-posthoc.json)
was added after scoring. All 15 eligible training hyphens had joined labels.
Of the 13 eligible hyphens in the 106 newly scored sentences, nine required
cuts on both sides and four stayed joined. In eight sentences, removing
only the gold cuts around eligible hyphens reproduces the complete fitted
prediction hash. That confirms **at least 16 of 21 missed cuts** at hyphens.
Cases with additional errors cannot be resolved by that hash check.
This small label shift motivates a separate comparison of context-sensitive
connector handling on untouched material. No rules or weights were adjusted
after observing these scores.

## Resources and verification

The head, encoder and phase parameter hashes agree before and after the fit.
Its four float64 coefficients use 32 bytes of numeric values. The serialized
JSON sidecar, including the base-student fingerprint, version and Unicode
database version, is **286 bytes**. The original checkpoint (495,904 bytes)
is still required. The wrapper loads a private model, so keeping another live
model alongside it can duplicate memory. The isolated fit worker peaked at
53.08 MiB RSS and the fit took 31.59 seconds on a heavily loaded machine.
Per-case timings include differing metadata work across APIs. There is no
matched speedup or resident-memory claim.

Local checks passed 657 tests with one skip and nine subtests. The source
distribution and wheel built in isolation. Installed-wheel checks ran outside
the checkout. A completed resume verified the stored fit and scores without
new training or inference. The public check independently recomputes all
136 aggregate cells, 24 paired intervals and all criteria.

- [Summary, gates and receipts](../reports/cyrillic-adapter-2026-12-13/summary.json)
- [Paired rows with counts, raw marginal summaries and output digests](../reports/cyrillic-adapter-2026-12-13/paired_scores.jsonl.gz)
- [Evaluation-only source manifest](../configs/retention-ood-v2.18-sources.json)

Verify the public records at this revision with Python and NumPy alone.

```bash
python scripts/verify_cyrillic_report.py
```

For the full study restore the prior pinned caches, original checkpoint and
four rehearsal checkpoints. The score archive cannot reconstruct unpublished
weights. The original run used Python 3.12.6, NumPy 2.5.3 and Unicode 15.0.0
on macOS arm64. Use a new directory for a separate run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_cyrillic_adapter.py --output .cache/cyrillic-adapter-pilot-v1 --prepare-only
python scripts/benchmark_cyrillic_adapter.py --output .cache/cyrillic-adapter-pilot-v1
python scripts/diagnose_cyrillic_hyphens.py
```

The last command uses local data and the published hashes without rescoring.
Use `--publish` with a new directory to export a completed comparison. Missing
receipts after an attempted fit or evaluation block silent retries. Public
records omit raw text, token sequences, fitted weights and local paths.

### Sources and credit

The [Slavic attribution](slavic-ukrainian-2026-10-29.md#attribution-and-scope)
and [evaluation source notes](retention-guard-2026-11-01.md#fresh-sources-exclusions-and-attribution)
apply. Training used [Ukrainian ParlaMint](https://github.com/UniversalDependencies/UD_Ukrainian-ParlaMint/tree/dfa85dba5c2254f5e1a71b2fa8a7316b76bf18b9)
under CC BY-SA 4.0, with credit to Maria Shvedova, Arsenii Lukashevskyi and
the ParlaMint-UA/UD contributors. Ukrainian IU (Institute for Ukrainian and
its annotation team, CC BY-NC-SA 4.0) was evaluation-only. English EWT,
Japanese GSD and Chinese GSDSimp retain their CC BY-SA 4.0 notices and
underlying source caveats. The earlier PUD and fixture terms remain separate
from the Apache-2.0 code license.
