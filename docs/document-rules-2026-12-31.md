# Can a stream learn a document's hyphen convention?

**Remembering earlier words helped in one follow-up, but the joint
criteria failed.** On 290 Ukrainian IU sentences with internal hyphens,
the first document filter scored **83.33%**. A follow-up using recurring
markers scored **87.79%** with history and **84.16%** without it. The
[previous lexical decoder](active-cyrillic-2026-12-13.md) still led on
IU at **90.78%**. Both document filters reached **99.46%** on the
32 parliamentary test sentences where the lexical decoder scored 81.42%.

The central problem is identifying a convention from style. In 42 of
136 IU documents, the evaluated hyphen positions included both positive
and negative boundary labels. Three historical articles had **no** gold
cuts beside the selected connectors, even though their prose differs
from parliamentary speech. The original model, frozen adapter and
ordinary segmentation defaults remain unchanged.

## Try the four changes

```bash
python scripts/demo_document_rules.py
python scripts/demo_document_rules.py --reset
python scripts/demo_document_rules.py --mode immediate
python scripts/demo_document_rules.py --json
```

The [demo](../scripts/demo_document_rules.py) uses a tiny local model,
authored text and explicit weights to isolate the mechanism. In the example
the same `Київ-Львів` is initially kept together, then split into
`Київ`, `-` and `Львів`. At the second occurrence the previous output
is already irrevocable. These are illustrative decisions, independent
of the evaluation. See the [API example](../README.md#carry-evidence-across-a-document).

1. **Represent uncertainty over two rules.** A
   [document belief](../spiralreality_AIT_onepass_aifcore_integrated/integrated/document_rules.py)
   retains the probability `w` of the lexical rule, the last confident rule,
   a bounded incomplete word and counters. The fitted rule uses the old
   adapter marginal `a`. The lexical rule uses the previous study's decision
   score `b`. For a known unanimously joined right form it averages the
   original two gap scores. For other forms it averages the two scores
   obtained without the internal hyphen offset. The
   [session](../spiralreality_AIT_onepass_aifcore_integrated/integrated/document_session.py)
   uses `(1-w)a + wb` at changed gaps. Because the original marginals are
   per gap, this mixture need not give a symmetric cut. The encoder runs
   once per inspected window. Scores outside the changed gaps stay intact.
2. **Update only on actual evidence.** One recognized, completed Cyrillic
   word with log weight `l` predicts `u = h + (1 - 2h)w`, then updates to
   `u exp(l) / (u exp(l) + 1 - u)`. The initial prior is 0.5 and the
   switch hazard `h` is 0.005 per informative event. The primary table uses
   1,024 contrastive words, relative counts balanced to the smaller pool,
   additive smoothing 0.5, tempering 0.55 and a cap of ±1.5. Unknown words
   leave the probability alone. The scanner preserves combining marks,
   discards runs above 48 case-folded characters and flushes on EOF.
   Replanning, overlapping windows and retries never re-count a word.
   Separate sentences carry the finished belief. Reset at a new document.
3. **Pay for context only at an open disagreement.** At the current token
   a trailing hyphen can still be punctuation. Before a right neighbor
   arrives, the two possibilities each get mass 0.5. For a visible partial
   right run the alternative head gets mass `w/2`. Let `p,q` be the two
   scores and `x` the alternative mass. For `m = (1-x)p + xq` and either
   binary risk `R` or entropy `H`, define
   `D(f) = max(0, f(m) - (1-x)f(p) - xf(q))`. The price of a read of
   `n` characters relative to immediate commitment is
   `call_cost + n × char_cost - c × [D(R) + drive × D(H)]`.
   The length histogram estimates the probability `c` of reaching a
   delimiter. For an unseen neighbor it is one. Phase and surprise adjust
   the information drive. This is an optimistic proxy for the value of
   resolving the ambiguity. It has no calibrated forecast of future labels.
   Optional adaptive requests require opposing decisions and a lower price.
   Mandatory reads to find a token end, budget limits, EOF and window
   pressure retain priority. A read always consumes fresh source text.
4. **Report confident reversals.** An initial assignment at 0.9 or 0.1
   establishes an anchor. Reaching the opposite threshold records the
   document offset, direction, weight and evidence source. A trace contains
   the offset of the word boundary and the delivery that revealed it.
   The switch benchmark measures the latter. An optional independent
   confirmation with reliability `r` contributes ±`log(r/(1-r))`. Its ID
   must strictly increase in this document. It invalidates an outstanding
   plan and can revise only pending decisions. A prediction, an agreement
   between heads or a single ambiguous label is insufficient evidence of
   a rule. No natural comparison uses confirmations.

The session inherits the original bounds, pure plan and retained receipt
logic. Its counters distinguish text evidence, external confirmations and
reversals. Text receipts belong to a separate ID sequence. The exported
word profile and an incomplete word can contain private text. Keep them
local. An empty `DocumentRules({})` can isolate the confirmation channel.

## Frozen primary study

The [protocol](../configs/document-rules-pilot.json), [input manifest](../configs/document-rule-sources.json)
and [plan](../reports/document-rules-2026-12-31/plan.json) specify the
eligibility rules, parent checksums, budgets, split order and success
criteria. The comparison covered **564 sentences × 7 policies = 3,948
episodes**. The scorer saw labels after the final commit. Original
predictions, focused read receipts and counts reproduced across 83
fitted-lookahead and 135 lexical control cases. All policies matched
on 80 Ukrainian nonconnector controls and 12 each in English, Japanese
and Chinese. A small off-script control does not measure broad retention.

| Source | Eligible context | Document groups | Connector cases |
| --- | ---: | ---: | ---: |
| Previously unused IU material | 3,711 | 423 | 290 |
| IU development replay | 598 | 59 | 51 |
| Parliamentary test replay | 1,149 | 2 | 32 |
| Further parliamentary development rows | 1,280 | 1 | 30 |
| Historical articles | 256 | 3 | 45 |

The 7,030 context rows include 36 off-script controls. Eligible earlier
sentences in the same document contribute text in file order. A prefix
pass stores the belief **before** each scored sentence. The final state of
each carry-over stream must equal the independent one-delivery calculation.
No decoder receives a source name, document identifier or gold partition.
The panel includes all 448 connector sentences and 16 deterministic
nonconnector examples from each Ukrainian pool. The 30 extra parliamentary
cases are new sentences on a previously inspected date.

The base, four adapter scores, supervised table of 95 unanimously joined
keys and histogram of 228 lengths come from the previous work. The style
contrast uses the same 2,828 eligible training sentences across three
parliamentary dates and 837 long, distinct Cyrillic-dominant outputs from
a separately pinned Wikipedia-derived collection. It excludes prompts,
short or URL-containing fields, duplicates and shared normalized
64-character spans with training or evaluation surfaces. The collection
has heterogeneous prompts and outputs. Neither source supplies a label
for the latent style-to-rule association.

The IU file is named `train` upstream. For this experiment it is evaluation
only. Of 5,521 rows, nine overlapping document identifiers removed 1,378
rows. Length filtering removed 378, normalized duplicates removed 27 and
overlap with prior material removed 27. Of 348 historical sentences, 92
exceeded the limit. No examples from either evaluation file were fitted.
The later diagnostics reuse these inspected panels.

### Non-whitespace boundary micro F1

All entries are percentages. Whitespace-adjacent gaps are excluded.
Connector errors below count the two neighboring binary decisions separately.
Both old baselines use their own priced reads. The neutral control fixes
`w=0.5`. Reset starts the filter anew for every sentence. The last three
rows hold the document decoder constant across schedules.

| Policy | IU 290 | IU replay 51 | Parliament 32 | Parliament 30 | Historical 45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitted lookahead | 80.97 | 84.96 | 99.46 | 97.78 | 97.64 |
| Lexical lookahead | 90.78 | 91.85 | 81.42 | 77.19 | 88.15 |
| Neutral mixture | 80.93 | 84.96 | 99.46 | 97.78 | 97.64 |
| Sentence reset | 83.11 | 86.22 | 98.40 | 97.78 | 96.99 |
| Document, immediate | 84.33 | 88.26 | 97.35 | 92.96 | 90.34 |
| Document, repeated 4 | 83.40 | 87.74 | 99.46 | 98.51 | 95.71 |
| Document, priced | 83.33 | 87.52 | 99.46 | 97.78 | 95.71 |

On IU, priced document memory over reset gave **+0.22 points** with a
paired 95% interval of **−0.76 to +1.23** and **one more** connector
error. There were 68 false cuts and 291 missed cuts versus 177 and 17
under the lexical decoder. The IU retention tolerance was 0.5 points.
The loss was 7.45 points. Against document immediate, priced reads added
17 errors and lost 0.99 points, interval −1.75 to −0.24. At the moment
of acquisition the focused gap improved 18 times and worsened 38 times.
These counts can differ from final predictions across both gaps.

On Parliament, priced document inference matched fitted lookahead in both
slices with zero and two connector errors. On the 32 test examples it
removed all 42 errors of the lexical policy. One forced split remained
in the stream. The [primary summary](../reports/document-rules-2026-12-31/summary.json)
records six of eight natural criteria passing. The strict memory and IU
retention tests failed. All IU intervals use 5,000 paired document
resamples with the supplied identifiers. The few parliamentary dates and
historical articles do not support comparable source-level inference.

## Follow-up 1 · What if recurring markers matter more than individual words?

The initial model rarely established the IU convention before a simulated
switch. After seeing that result and preliminary segmentation losses, we
[specified a separate comparison](../configs/document-markers-diagnostic.json).
The [new profile](../spiralreality_AIT_onepass_aifcore_integrated/integrated/marker_rules.py)
uses words of four or more characters, at least four occurrences across
at least two training dates and at least fourfold smoothed relative
frequency. It assigns **470 markers** the same negative log weight
(−1.2611). The **554 most frequent remaining types** under balanced
frequency get a smaller positive weight (+0.2195). Unlisted words give
no evidence. The two weights come from smoothed hit rates within the
selected vocabulary, using the same tempering and cap.

The [marker comparison](../reports/document-rules-2026-12-31/markers/summary.json)
added 2,256 episodes on the same natural panel. The three historical
baseline rows are reused. The four schedules below were run again.

| Marker policy | IU 290 | IU replay 51 | Parliament 32 | Parliament 30 | Historical 45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sentence reset | 84.16 | 85.44 | 97.35 | 94.96 | 94.46 |
| Document, immediate | 87.40 | 86.33 | 97.35 | 92.96 | 78.80 |
| Document, repeated 4 | 87.63 | 87.20 | 99.46 | 98.51 | 89.23 |
| Document, priced | 87.79 | 86.78 | 99.46 | 97.78 | 89.23 |

* **Memory.** The new IU difference over reset was +3.62 points, interval
  +1.74 to +5.40, with 73 fewer connector errors. Compared with the first
  document policy, 145 missed cuts were recovered at a cost of 49 extra
  false cuts. The net improvement was 96 errors. The comparison remains
  exploratory because the panels were inspected.
* **Reading.** Against immediate decisions, priced reads saved 19 connector
  errors. The F1 difference was +0.39 points, interval −0.38 to +1.13.
  Against repeated four-character reads the difference was +0.16 points,
  interval 0.00 to +0.38. Only three sentence predictions differed.
* **Retention.** The lexical baseline still led on IU by 3.00 points.
  Both parliamentary criteria passed. Historical connector errors rose
  from six in the first profile to 28. The historical pool has no positive
  cut beside the selected connectors, yet 37 of the 45 marker beliefs
  ended above the lexical confidence threshold. Seven of the original
  eight natural criteria passed. Historical performance is diagnostic.

### Changes hidden by or confused with style

We paired disjoint 768-character sections from 24 IU documents with
sections from two parliamentary test dates. They retain the order of
eligible text within each document. The last character of each section
is replaced by a space. Each pair is used in both directions. The marker
diagnostic added the next 13 pairs in the same digest order, with fresh
IU documents for the switch stimuli. These extra surfaces came from
the same natural source pools. The resulting passages are controlled
splices. They do not show that an annotator changed rules in the wild.

A hit requires a correct probability of at least 0.9 at character 768
and a confident reversal in the target direction afterwards. A missed
initial assignment counts against the full denominator. Delay is the
first **delivery** containing a hit, in 16-character increments. The
stable control counts every stream with any false alarm, including
events before the midpoint. The criterion requires at least 75% hits
and a conditional median delay of at most 384 characters per direction,
plus at most 10% alarms per stable style.

| Profile and panel | Direction | Correct at midpoint | Hits | Median delay on hits | Stable false alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| First, 24 | IU → Parliament | 5 | 5 | 176 | 5 |
| First, 24 | Parliament → IU | 24 | 11 | 608 | 1 |
| Markers, 24 | IU → Parliament | 17 | 16 | 176 | 2 |
| Markers, 24 | Parliament → IU | 19 | 14 | 520 | 3 |
| First, extra 13 | IU → Parliament | 2 | 2 | 96 | 2 |
| First, extra 13 | Parliament → IU | 13 | 4 | 448 | 0 |
| Markers, extra 13 | IU → Parliament | 7 | 6 | 160 | 2 |
| Markers, extra 13 | Parliament → IU | 9 | 9 | 544 | 4 |

In the first panel the two text filters detected 16 and 30 changes out
of 48. With hazard zero they detected seven and 17 respectively. With
the marker profile only 15 of 48 were detected within 384 characters.
Both profiles fail the joint detection criterion. On the extra panel
the increase from 6/26 to 15/26 comes with more stable false alarms,
from 2/26 to 6/26.

The [switch records](../reports/document-rules-2026-12-31/switches.json)
reuse the very same predictions under alternate targets.

* When a convention changes invisibly and the surface stays the same,
  each detection would also be a false alarm under the stationary
  target. Neither text profile detected any such change in the initial
  48 correctly scored trials, counting missing anchors as misses.
* When style changes but the convention stays fixed, any alarm is false.
  There were 23/48 streams with alarms in the first profile and 41/48
  under markers. A strong style detector can be particularly misleading.
* In a separate control, a **simulated correct convention signal** with
  assumed reliability 0.98 arrived every 64 characters. Both profiles
  detected all 48 hidden changes. Conflicting text still produced 14 and
  seven wrong-direction events respectively after the midpoint on
  Parliament-style streams.
* In the [confirmation-only control](../reports/document-rules-2026-12-31/markers/controls.json)
  all text weights are zero. With either clean signals or the fourth
  signal of each section inverted, reversals occurred at the second
  post-change confirmation (128 characters). Stable controls were quiet.
  These deterministic traces were identical across passages. The small
  number of prescribed fault patterns gives no empirical reliability
  estimate for human feedback.

### Does one correction settle the document?

The [hindsight audit](../reports/document-rules-2026-12-31/reads/summary.json)
compares the two archived lookahead baselines. Using gold to pick fewer
connector errors per document would leave 111 errors on IU. Picking per
sentence would leave 44. These are restricted oracle choices among two
complete outputs. They are unavailable at inference. The 290 sentences
include 169 with all relevant cuts, 110 with none and 11 mixed. Of 136
documents, 73 had only one eligible connector sentence.

An [offline diagnostic](../reports/document-rules-2026-12-31/markers/delayed_feedback.json)
then simulated one review per document, at the first scored connector
sentence where the two baseline outputs differ. The current prediction
remains the marker result. A simulated reviewer selects the baseline with
fewer connector errors on that sentence. Only **later** sentences use
that baseline. A tie spends the review without changing the policy.
This reuses stored predictions and privileged labels. It is separate
from the live `confirm` API, which updates a belief without locking it.

| Source | Reviews | Documents with a later choice | Errors before | Errors after |
| --- | ---: | ---: | ---: | ---: |
| IU 290 | 123 | 56 | 263 | 276 |
| IU replay 51 | 25 | 7 | 58 | 53 |
| Parliament 32 | 2 | 2 | 0 | 0 |
| Parliament 30 | 1 | 1 | 2 | 2 |
| Historical 45 | 3 | 3 | 28 | 4 |

The historical gains concern only three articles. On IU the 141 later
sentences affected by the rule had 118 errors versus 105 for continued
marker inference. This cautions against locking an entire document to the
first resolved disagreement. A useful next test would condition a local
decision on independently labeled joined **and** split examples, keep
document evidence soft, and reserve fresh documents for evaluation.

## Follow-up 2 · Can a dictionary prefix save work?

The [prefix policy](../spiralreality_AIT_onepass_aifcore_integrated/integrated/prefix_lookahead.py)
keeps the marker mixture and declines optional extensions when the visible
right run cannot begin any of the 95 joined forms with the same numeric
left-neighbor class. It still requests context when the right neighbor
is absent. The [paired replay](../reports/document-rules-2026-12-31/reads/summary.json)
added 1,128 episodes, reproducing all 564 reference outputs, focused reads
and session metrics. The protocol is [separate](../configs/document-reads-diagnostic.json).

| IU 290, grouped by run | Optional reads | All pulls | Model calls | Wait | Median ms | Median peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary immediate | 0 | 7,641 | 14,483 | 2.43 | 151.97 | 623.9 |
| Primary fixed 4 | 184 | 7,641 | 14,451 | 2.53 | 155.67 | 623.8 |
| Primary priced | 135 | 7,433 | 14,242 | 2.82 | 155.42 | 623.7 |
| Marker immediate | 0 | 7,641 | 14,604 | 2.43 | 87.53 | 629.8 |
| Marker fixed 4 | 354 | 7,641 | 14,571 | 2.66 | 88.21 | 625.0 |
| Marker priced | 230 | 7,180 | 14,107 | 3.25 | 84.90 | 651.6 |
| Marker reference rerun | 230 | 7,180 | 14,107 | 3.25 | 141.53 | 649.7 |
| Prefix restriction | 131 | 7,446 | 14,377 | 2.75 | 141.41 | 650.0 |

The prefix rule reduced optional reads by 43% and wait by 0.50 characters.
All pulls increased by 266 and model calls by 270. A skipped long read
can result in several short mandatory reads. IU F1 moved from 87.79% to
87.73%, paired difference −0.05 points (−0.26 to +0.17). IU connector
errors rose from 263 to 264 and historical errors from 28 to 36. Both
parliamentary slices were unchanged. The restriction **failed** its
accuracy criteria. Dictionary exclusion alone cannot rule out useful
changes in the contextual scores.

Wait is the number of characters already received beyond a token at
commit, averaged over tokens. All original characters are consumed once.
The primary and marker comparisons required at most two additional wait
characters and ratios of at most 1.25 for median time and peak against
immediate. Both passed these cost limits. Times include constructing a
private session, delivering, decoding and exporting the trace. They
exclude profile fitting, loading and the common inter-sentence prefix
pass. Schedules are interleaved once per sentence in a seeded order.
Separate memory replays on the same first 12 IU cases verify exact
outputs and count Python allocations with `tracemalloc`. Those peaks
exclude the loaded base and untracked native allocations. Machine load
varied substantially, as the identical marker reference shows. Only
compare timing within each run. These figures do not establish a general
speedup or a reduction in resident memory.

## Reproduction and limits

The public archives retain hashes, counts and numeric observation
receipts. They omit original sentences, token sequences, learned words,
model weights and local cache paths. The online training or review of a
real user's text is outside this experiment. Run the following from the
repository root without network or research caches.

```bash
python scripts/verify_document_reads.py
python scripts/diagnose_document_feedback.py
python -m pytest -q tests/test_document_rules.py tests/test_document_profiles.py
```

The first command also verifies both parent document comparisons.
The verifiers reconstruct paired intervals, alarm counts, costs and
decisions. A reported false research criterion is a valid verified
outcome. Use `--scores-only` when later source edits prevent exact source
checks. The public data cannot independently reconstruct or certify the
original model predictions or annotations.

A new numerical run needs the [previous caches and fitted adapter](active-cyrillic-2026-12-13.md#verification-and-replay),
including the pinned IU development file. Use the recorded Python 3.12.6,
NumPy 2.5.3, Unicode 15.0.0 and macOS arm64 runtime. In each revision
use the same local caches and a new output directory. Set the three
thread variables below. Whole-package fingerprints include subsequently
added modules. Use revision `d85c762` for the first comparison,
`bdc2b71` for markers and `2325483` for the prefix comparison.
Each has both the matching numerical sources and its verifier.
`--download` on the first preparation fetches only missing additions
and checks the [pinned sizes and digests](../configs/document-rule-sources.json).
Omit it for a fully local run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# At d85c762
python scripts/benchmark_document_rules.py --output .cache/new-document --download --prepare-only
python scripts/benchmark_document_rules.py --output .cache/new-document
python scripts/verify_document_rules.py --directory .cache/new-document --create
# At bdc2b71
python scripts/diagnose_document_markers.py --output .cache/new-markers --prepare-only
python scripts/diagnose_document_markers.py --output .cache/new-markers
python scripts/verify_document_markers.py --directory .cache/new-markers --create
# At 2325483
python scripts/diagnose_document_reads.py --output .cache/new-reads --prepare-only
python scripts/diagnose_document_reads.py --output .cache/new-reads
python scripts/verify_document_reads.py --directory .cache/new-reads --create
```

The three plans freeze data, runtime and numerical sources before scoring.
Interrupted attempts cannot silently restart. Completed comparisons can
be checked without new inference. Follow-ups bind the archived parent
receipts and their decisions. New timings naturally change file hashes.
Local tests also cover private session copies with both optional boundary
modules compiled on CPU. The segmentation experiments use Python-owned
weights throughout. No GPU execution is claimed.

### Sources and credit

* The [prior attribution notes](cyrillic-adapter-2026-12-13.md#sources-and-credit)
  cover ParlaMint-UA, PUD, EWT, GSD, GSDSimp and other prior fixtures.
* [Ukrainian IU](https://github.com/UniversalDependencies/UD_Ukrainian-IU/blob/0d5ed088e959ccfbd933d768114d8503c32c9b37/README.md)
  is credited to the Institute for Ukrainian, Natalia Kotsyba, Bohdan
  Moskalevskyi, Mykhailo Romanenko and the IU contributors. Its
  CC BY-NC-SA 4.0 materials are evaluation only.
* [Ukrainian Zhelekhivka](https://github.com/UniversalDependencies/UD_Ukrainian-Zhelekhivka/blob/59421982beebe92fd69913e67dfb39cbb86ccc7e/README.md),
  Maria Shvedova, Arsenii Lukashevskyi and contributors, CC BY-SA 4.0,
  supplies the historical evaluation only.
* [ukr-wiki-events](https://huggingface.co/datasets/hausmer/ukr-wiki-events/blob/95f768bf8b0ed1db026d0550a7c1710f3fc52bc8/README.md)
  by hausmer and Ukrainian Wikipedia contributors, CC BY-SA 4.0,
  supplies filtered output fields for the weak style contrast.
  All downloaded materials retain their own licenses.
