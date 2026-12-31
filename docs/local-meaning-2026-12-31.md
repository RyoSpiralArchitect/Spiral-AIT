# Document evidence, local relations and the price of reading

The controller has three decisions to make at a Ukrainian hyphen. Which
convention has this document been following? Does the current word pair
suggest a route, a name or some other relation? What could the next few
characters resolve before the first boundary becomes irreversible?

The implementation is opt-in. The frozen Python student, adapter and the
default segmentation path are unchanged. The document comparisons use
the same [streaming and evidence contracts](document-rules-2026-12-31.md).
All scores below come from new local runs. Earlier failures remain in
their own records.

On 244 additional Ukrainian IU sentences the first test raises boundary
F1 from 91.10% to 93.22% over the previous document policy. Subsequent
exploratory changes reach 95.67% at the same delivery length. The
clearest benefit of waiting appears when input stops right at a hyphen
in parliamentary and historical text. In IU, paying to finish a
partially visible word sometimes hurts. See the [stage comparison](#where-does-waiting-help)
for the costs and exceptions.

## Try it without research data

```bash
python scripts/demo_context_value.py
python scripts/demo_context_value.py --history 2
python scripts/demo_context_value.py --call-cost 1
python scripts/demo_context_value.py --surface-only --json
python scripts/demo_local_meaning.py
python scripts/demo_context_value.py --tiny --initial-chars 7
python scripts/demo_context_value.py --tiny --initial-chars 7 --observed-forms
```

The first four commands train a tiny model on authored strings, stop the
initial delivery just after the hyphen and run the complete controller.
The same pair of places gets two readings. The returned space token is
omitted in this display.

| Context and price | Train `потяг` | Hotel `готель` |
| --- | --- | --- |
| New document, standard | `Київ · - · Львів` | `Київ-Львів` |
| Two prior sentences with four parliamentary cues | `Київ-Львів` | `Київ-Львів` |
| New document, high call cost | `Київ · - · Львів` | `Київ · -Львів` |

At the standard price the controller requests four more characters,
receives `Льві` and can wait for the word to end. At the high price it
commits the first cut before it knows the right word. The hotel example
then ends up with an asymmetric split. A strong prior can also override
a useful route cue. Neither failure gets silently repaired.

The `demo_local_meaning.py` command exercises the earlier price on eight contrast pairs
with a neutral document prior. It matches the authored convention on both
gaps of 16/16 strings with seven optional reads. Immediate gets 11/16,
fixed gets 15/16 with 14 reads and the surface-only control gets 8/16.
The probes were designed with the role table. No probe compound appears
in the 119 labelled examples. These counts describe the mechanism only.

The final two commands isolate completion support on a much smaller
eight-example table. The first uses no unlabelled observations. The
second adds `Одеса-Львів` and `Луцьк-Львів` without boundary labels.
Both have the same relation counts. Across initial deliveries of
7, 8, 9 and 10 characters the hotel name stays together at one of
four sizes in the first case and all four sizes in the second. These
observations also change the punctuation prior. This is a designed
example of a missing completion, with no estimate of real-world coverage.

## What happens at a boundary

1. **Document history.** `PhraseRules.fit` counts pairs of adjacent
   completed Cyrillic words across groups of training sentences.
   A candidate needs at least five occurrences in at least two groups
   and zero in a separate contrast. The study learns 172 pairs from
   2,828 sentences across three parliamentary dates and 837 contrasting
   texts. Starting at a lexical probability of 0.9, each eligible pair
   applies a symmetric transition rate of 0.00005 and adds −1.5 to the
   log odds for a match or +0.01 for a miss. One optional spelling
   heuristic recognizes `ся`, `сьв` and some uses of `ї` after a
   consonant. It is off by default. The historical comparison explicitly
   switches it on and includes a control without it. It draws on the
   description of the evaluation orthography and is exploratory.
   The last word clears at a sentence boundary. Start a fresh belief
   at every new document.
2. **Local evidence.** `MeaningLexicon` maps normalized forms to one or
   more roles. `LocalMeaning.fit` counts 59 joined and 60 split
   [authored examples](../configs/meaning-examples.json). A bounded
   frame uses the preceding cue, the two sides, the compound and case.
   A relation with counts `J,S` and neural lexical score `q` receives
   `L = (S + 2q) / (J + S + 2)`. An unknown relation falls back to `q`.
   Its surface-only control keeps structural features, such as a number
   followed by a suffix. The decoder recalculates both still-visible
   hyphen gaps using `(1 − w) fitted + w L`, where
   `w = k p / (1 − p + k p)`, `p` is the document probability and
   `k` the local odds multiplier. At `k = 9`, a 90% belief in joining
   gives the two heads equal weight. `use_document=False` sets `w = 1`
   while keeping the evidence observer active. These are decision
   scores and carry no probability calibration guarantee.
3. **Value of an observation.** A trailing hyphen might still be
   punctuation. One character can resolve that question. Otherwise
   the visible right prefix selects candidate completions by its first
   character and whether the left side is numeric. The archive uses 197
   distinct entries, capped at 128 per bucket. Frequencies use authored
   forms and the unlabelled parliamentary training text. One unit of
   unseen mass covers keeping and losing the provisional match. No
   predicted or gold boundary is fed back. The two pricing policies
   below differ only in their hypothetical analysis. Both inspect the
   real delivered window again after a purchase.

The first price compares the current hard decision's expected loss with
the cost after possible completion. For an unseen completion, the
existing 228-length histogram estimates how likely the request is to
reach a delimiter. This can attach a high value to reversing a mistaken
provisional score even when the new text is uninformative.

The second price uses the best modeled action on each side of a read.
Write `R(x) = min(x, 1 − x)`. Pool known completions that expose the
same next `n` normalized symbols, including a delimiter if visible.
Keep both unseen outcomes together. Let `m` be the prior mean cut
score and `m_g` the conditional mean in group `g`. Conditional risk is
`Σ P(g) R(m_g)` and information gain is
`H(m) − Σ P(g) H(m_g)` in nats. Compare `R(m)` with the conditional
risk plus call and character costs minus weighted information gain.
Require both a strict risk reduction and a lower total price. Equal
choices favor a shorter request. This is a one-step proxy. It assumes
the unknown bucket can be distinguished from known completions and
uses normalized lengths. The decoder acts on the delivered frame,
which can disagree with the hypothetical best action. Negative prices
are possible because the objective credits information.

The measured controller starts with eight characters. Each commit
allows up to six acquisitions with 4 or 16 characters, a 96-character
window and 32 characters of left context. Each request costs 0.002
plus 0.002 per requested character. The information weight is
`0.05 × (1 + 0.5 phase + 0.25 surprise)`. Mandatory requests to find
a token end and pressure limits have priority. The policy never
inspects a hidden suffix. A retained receipt is counted once even
after failure or replanning. Only successfully finished sentence
beliefs can carry over. No study uses external confirmations or
online dynamics learning.

## Primary comparison

The [frozen primary plan](../configs/local-meaning-pilot.json) compares
ten policies on 837 sentences. All 564 earlier cases reproduce the
marker, lexical and fitted predictions, acquired context and counters.
The other 273 are 244 newly scored IU sentences and 29 historical
sentences with internal hyphens, at most 384 characters long. Selection
excludes prior IDs and surfaces, normalized duplicate groups and
normalized 64-character overlap with the training material. The input
streams retain earlier eligible sentences from the same document within
an upstream file. No IU gold enters fitting. Earlier observations informed
the example design. This is a focused evaluation of difficult sentences.

Only 11 of the 244 come from previously unrepresented document IDs
(10 documents). The other 233 share document IDs with earlier material.
The score pools IU train, development and test files as evaluation data
(164, 17 and 63 cases). Reported differences use 5,000 paired resamples
of 113 document IDs, clustering across splits. The archived name
`iu_unseen` refers to 290 sentences already evaluated in the previous
study. These are replays throughout this report.

| IU 244, first comparison | Non-whitespace micro F1 | Errors at hyphen gaps |
| --- | ---: | ---: |
| Fitted | 85.76% | 406 |
| Previous marker policy | 91.10% | 252 |
| Previous lexical policy | 93.75% | 163 |
| Surface only | 92.52% | 197 |
| Authored roles | 93.50% | 157 |
| Extended roles without document weight | 95.61% | 83 |
| Extended roles resetting each sentence | 93.08% | 173 |
| Extended roles, immediate | 93.35% | 164 |
| Extended roles, fixed | 93.11% | 171 |
| Extended roles, priced | **93.22%** | **167** |

The extended policy gains 2.12 percentage points over the marker
(95% interval +1.19 to +3.17) and 0.70 over surface features
(+0.09 to +1.37). On the 11 new-document sentences the gain over
the marker is 5.22 points. Parliament retains 99.46% on 32 sentences
and 97.78% on 30. The extended policy trails the earlier lexical and
immediate controls on both main metrics. Priced observations change
nine initially wrong decisions for the better and twelve initially
correct ones for the worse on 102 distinct observed gaps. Four of
17 requirements fail. See the [complete scores](../reports/local-meaning-2026-12-31/summary.json).

## Phrase follow-up

The [next comparison](../configs/phrase-rules-diagnostic.json) replays
all 837 earlier cases, preserves the price and tests phrase evidence
with the smaller role table. The first policy changes on two dimensions,
so the extended-vocabulary control isolates vocabulary size within the
new filter. These are exploratory follow-ups on already inspected cases.

| IU 244 | Micro F1 | Hyphen errors | Optional reads |
| --- | ---: | ---: | ---: |
| Previous extended policy | 93.22% | 167 | 105 |
| Phrase evidence with extended roles | 95.11% | 101 | 114 |
| Phrase evidence with structural features | 94.39% | 131 | 129 |
| Authored roles without document weight | 95.89% | 73 | 119 |
| Immediate | 95.36% | 93 | 0 |
| Fixed | 95.28% | 95 | 379 |
| Priced | **95.33%** | **93** | **114** |

The gain over the original is 2.11 points (+1.15 to +3.32). The gain
over structural features is 0.94 (+0.45 to +1.45). Against immediate,
the difference is −0.03 points with the same number of connector
errors. Loss against local-only is 0.555 points, just beyond the
0.5-point limit. Two of 17 criteria fail. In the 64 newly scored longer
sentences the score rises from 94.24% to 97.27% on 22 IU sentences
and holds at 97.53% on 39 parliamentary cases and 94.29% on three
historical cases. Some documents or dates overlap earlier panels.
The spelling option moves historical F1 from 94.46% to 97.64% on
45 replays and 89.67% to 93.79% on the 29 additions. It changes no
predictions on the primary 244. See the [phrase results](../reports/local-meaning-2026-12-31/phrases/summary.json).

## What the preceding word adds

A separate [four-class test](../configs/context-roles-diagnostic.json)
asks which role a **supplied single-word span** plays. The model
interpolates shape, suffixes of length 2–4 and exact word counts.
A tempered likelihood ratio from the preceding word on the same line
updates this distribution. Training uses 6,241 eligible spans from
380 of 391 DEV documents. TEST supplies 3,002 spans in 160 of 169
documents. All 21,993 annotation offsets align. Nine repeated spans
among the four classes are excluded, including one conflicting pair.

| Macro F1 | Spans | Word only | Rotated cue | Actual cue |
| --- | ---: | ---: | ---: | ---: |
| All | 3,002 | 72.95% | 73.02% | **74.71%** |
| Seen forms | 1,028 | 97.10% | 96.70% | 97.16% |
| Unseen forms | 1,974 | 55.77% | 56.23% | 58.90% |
| Seen with multiple training roles | 23 | 68.84% | 59.38% | 68.84% |
| Hyphenated | 118 | 62.76% | 61.50% | 71.57% |

The paired document interval on all spans is +0.76 to +2.88 points
over word only and +0.64 to +2.79 over a one-place rotation of cues.
All three criteria pass. Absent classes contribute zero in each subset.
The contextual class F1 values are 75.14% person, 73.17% location,
75.17% organization and 75.36% occupation. This test assumes the
correct spans and cannot establish entity detection or open-text
boundary quality. See the [full confusion matrices](../reports/local-meaning-2026-12-31/roles/summary.json).

## Separating the price from the decoder

The [crossed comparison](../configs/observation-value-diagnostic.json)
replays all 901 phrase cases and adds six IU stress cases of 646–997
characters. Trace capacity rises from 512 to 4,096 for every arm.
The compact authored table and the spelling option remain fixed.
The additional role condition fits `ContextRoles` on the same 6,241
DEV spans. A scan against all eligible evaluation streams found no
shared whitespace-stripped 64-character sequence requiring a DEV
document to be dropped. This check cannot exclude shorter matches,
repeated entities or related sources. No TEST labels enter the decoder.

`ContextLexicon` supplements unseen relations and capitalized pairs.
Only a form previously observed in DEV qualifies. A score of at least
0.8 for a person, place or organization on the whole form supports
a name. The same threshold for an occupation on the left supports
paired roles. This check uses the current visible text. The known-span
task and this open-text use have different input distributions.

| IU 244, phrase evidence | Micro F1 | Hyphen errors | Optional reads | Requested characters |
| --- | ---: | ---: | ---: | ---: |
| 2× local odds, action loss | 95.33% | 93 | 114 | 1,128 |
| 2× local odds, visible prefix | 95.33% | 93 | 124 | 496 |
| 9× local odds, action loss | 95.56% | 85 | 117 | 1,176 |
| 9× local odds, visible prefix | **95.56%** | **85** | **128** | **512** |
| With extra role evidence | 95.67% | 81 | 122 | 488 |
| Surface only | 94.47% | 129 | 143 | 572 |
| Local only | 95.89% | 73 | 130 | 520 |
| Immediate | 95.51% | 88 | 0 | 0 |
| Fixed | 95.50% | 87 | 388 | 1,552 |

At each odds multiplier the two prices lead to identical output on all
907 sentences. The change in odds accounts for the F1 difference.
The 9× visible-prefix policy gains 1.09 points over the structural
control (+0.49 to +1.71) and trails the local-only policy by 0.33.
It retains 99.46%, 97.78% and 97.53% on the three parliamentary
slices where local-only reaches 87.62%, 86.27% and 93.35%.
The 290 IU replays fall from 93.64% to 93.31% and the 45 historical
replays from 97.64% to 96.35% when moving from 2× to 9×. The
additional role evidence changes only two of 244 outputs, avoiding
four errors (+0.11 points, paired interval 0.00 to +0.30), and
four of the 290 earlier outputs. All six changes are on IU.
The six stress cases score 96.84% with seven connector errors.

The new price corrects 11 and harms seven of the 116 unique gaps
it observes in the 244. The fixed control corrects 11 and harms eight
of 189. These counts compare the first pre-read action with the final
gap. The full-sentence comparison against immediate shows three fewer
connector errors and a change of +0.05 points (−0.30 to +0.41).
Two of 14 criteria fail. The interval crosses zero and the new
price purchases more often than the old price at the same odds.
See [scores and estimates](../reports/local-meaning-2026-12-31/value/summary.json).

Of the 85 remaining connector errors, 56 are assigned to an unknown
relation, 18 to two capitals, nine to a gap committed before resolution
and two to repetitions. The extra role model brings unknown errors
down to 52. This inventory suggests a concrete coverage problem.
It gives no independent evidence for general word-sense understanding.

## Time, waiting and memory

| IU 244, 9× odds | All pulls | Model calls | Wait | Median ms | Median peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate | 11,842 | 24,189 | 2.46 | 136.45 | 1,144.8 |
| Fixed | 11,842 | 24,164 | 2.64 | 138.64 | 1,153.2 |
| Action loss | 11,670 | 23,994 | 2.64 | 137.46 | 1,147.6 |
| Visible prefix | 11,842 | 24,166 | 2.51 | 137.81 | 1,148.0 |
| With extra role evidence | 11,842 | 24,168 | 2.51 | 136.68 | 1,147.6 |

Wait counts characters already received beyond a token when it is
committed, averaged across tokens. Optional pulls drop by 67% from
fixed to visible prefix. Total pulls stay equal because the controller
must still reach each token end. All of its optional requests use
four characters. Action loss also makes 59 requests of 16 characters.
That policy takes 172 fewer total pulls and waits longer. Every policy
consumes the entire original text. The requested character column
above is for optional acquisitions only.

Only compare times within the same interleaved run. Each episode includes
the private session copy, delivery, decoding and trace export. Loading,
fitting and the shared document prefix pass are outside the timer.
Separate `tracemalloc` passes on 12 fixed primary cases per arm check
unchanged outputs. These peaks exclude shared tables, loaded weights
and untracked native allocations. Neither a speedup nor a reduction
in process memory is established.

| Shared local profile | Forms | Retained | Build peak | Median build ms |
| --- | ---: | ---: | ---: | ---: |
| Authored | 138 | 53.6 KiB | 136.1 KiB | 13.40 |
| Extended | 51,582 | 5.70 MiB | 13.41 MiB | 546.88 |

The [shared allocation measurement](../reports/local-meaning-2026-12-31/allocations.json)
includes fitting the local model and its 197 completion entries after
warm-up, with three untraced times and a separate allocation pass.
Phrase, neural and supervised role models are excluded. The smaller
table is a practical starting point. The large dictionary showed no
clear advantage on these cases.

## Does the initial delivery matter?

The [offset comparison](../configs/delivery-offsets-diagnostic.json)
changes only the initial delivery length within each role and schedule
combination. Each of the 907 sentences is processed from the same
document history at lengths 7, 8, 9 and 10. The three overlapping
eight-character conditions reproduce 2,721 previous decisions and
their resource counters. All 116 controls agree across policies at
each size, including 12 English, 12 Japanese, 12 Chinese and 80
other cases. The underlying stream itself can depend on delivery
length. On 32 controls the output changes across sizes for every
policy.

For each panel the table compares the priced policy to immediate
commitment with the same compact role table. The first four columns
show the change in hyphen errors. Negative numbers are better.
The last column reports the mean change in non-whitespace micro F1
in percentage points with a 95% paired interval. A bootstrap draw
keeps all four lengths and all policies for the same document together.

| Panel | 7 | 8 | 9 | 10 | Mean F1 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| IU 244 | +8 | −3 | −2 | −4 | −0.03 [−0.40, +0.32] |
| IU 290 | −8 | +5 | 0 | −1 | −0.02 [−0.48, +0.36] |
| IU 51 | −4 | −4 | −5 | −1 | +0.59 [−0.07, +1.43] |
| Parliament 101 | −26 | −15 | −22 | −23 | **+2.08 [+1.77, +3.28]** |
| Historical 77 | −32 | −26 | −19 | −11 | **+2.53 [+0.19, +3.17]** |

The pooled parliamentary and historical slices each contain just three
source documents or dates. The first aggregation used archive identifiers
from two naming schemes, inadvertently counting six in each. We matched
all 178 cases to original source IDs and checked the surface and label
hashes. The [mapping](../reports/local-meaning-2026-12-31/offsets/documents.json)
links six aliases to the same underlying sources before resampling.
Predictions and per-size counts are unchanged. Interpret those intervals
as descriptive given the very small number of independent clusters.

On the 244 IU sentences, 140 outputs under immediate and 90 under
priced acquisition vary across sizes. The supervised role model avoids
four additional hyphen errors at each size when reading is enabled,
with a mean gain of 0.11 points and a lower bound of zero. It gives no
gain under immediate commitment on this panel. In the 290 replays the
same combination avoids eight errors at each size with a mean gain of
0.28 points and a lower bound of zero. This concentration of the gains
limits the evidence for transfer.

A post hoc replay selects the full priced path only when the document
already assigns at least 90% to joining at sentence start. It uses
otherwise identical immediate decisions for every other sentence.
At eight characters it reduces optional reads on the 244 from 128 to
one (95.56% to 95.53%, two more errors), retains all 15 fixes in the
parliamentary slices and loses four correct decisions on IU 51.
This replay uses complete stored paths and adds no training or inference.

The stage of the read matters. Across all four deliveries, 86 of 87
parliamentary purchases correct a first error at a trailing hyphen.
On the historical slices there are 88 corrections on 91 such gaps.
At the original eight-character delivery, every parliamentary and
historical purchase improves its focused gap although each modeled
advantage is smaller than the cost of one short request (0.01).
The advantage is already net of the cost. On IU 244 the first read
at a trailing hyphen corrects 49 and harms 26 across 251 gap
observations. When part of the word is already visible the counts
are 10 and 20 across 254 gaps. These are first-to-final comparisons
within a stream, with repeated purchases counted once per gap and
delivery size. They motivate a direct intervention. See the [complete
offset analysis](../reports/local-meaning-2026-12-31/offsets/summary.json).

## Where does waiting help?

The [last intervention](../configs/read-scope-diagnostic.json) limits
optional reads to a trailing hyphen (`read_scope="connector"`) or to a
partially visible right word (`"completion"`). The default `"both"` for
this optional session preserves the previous controller. Vetoing an
optional purchase commits the current decision. Mandatory input
requests still run. The two restrictions are each crossed with the two
role models on the same 907 sentences and four initial lengths. We reuse
the archived unrestricted and immediate paths, with the same weights,
prices, prefix history and input order. This is exploratory.

| IU 244, four lengths | Mean micro F1 | Hyphen errors | Optional reads | Model calls |
| --- | ---: | ---: | ---: | ---: |
| Immediate | 95.68% | 340 | 0 | 96,637 |
| Both stages | 95.64% | 339 | 563 | 96,515 |
| Trailing hyphen only | **95.82%** | **315** | **251** | 96,577 |
| Partial word only | 95.51% | 362 | 312 | 96,580 |
| Both, with extra roles | 95.75% | 323 | 543 | 96,523 |
| Trailing hyphen, with extra roles | 95.82% | 315 | 251 | 96,577 |
| Partial word, with extra roles | 95.61% | 348 | 292 | 96,587 |

Each row totals 976 episodes on 244 distinct sentences. F1 is the mean
of four separately pooled scores. Every row makes 47,229 total input
requests. With the compact table, allowing reads only at a trailing
hyphen saves 55% of optional reads and removes 24 errors compared with
both stages. The mean change is +0.18 points (−0.11 to +0.47). At
eight characters the same change moves F1 from 95.56% to 95.63%,
errors from 85 to 83 and optional reads from 128 to 54. The number of
model calls rises slightly. With extra roles this restriction loses two
correct decisions at eight characters. The benefit of extra roles on
this panel is confined to the partial-word stage.

Against immediate commitment the trailing-hyphen policy changes errors
by 0, −5, −8 and −12 on the 244. The mean F1 gain of 0.144 points
(+0.005 to +0.287) fails the requirement of fewer errors at **every**
length. On the 290 IU replays errors fall at each length but the
interval includes zero (+0.167 points, −0.025 to +0.357). On the
six longest IU cases, blocking completion reads costs two errors at
each length relative to allowing both stages, a mean loss of 0.68
points. Restricting observations would therefore lose useful evidence
on some inputs.

The trailing-hyphen policy preserves all the parliamentary and
historical gains shown above, with either role model. The partial-word
policy alone has zero gain on these panels. At eight characters each of
the eight policies still records two forced splits on parliamentary
text. All 116 controls match across policies within each delivery
length. [The full results](../reports/local-meaning-2026-12-31/scope/summary.json)
include both decision criteria for every panel. The remaining question
is whether the controller can identify useful partial-word evidence
before purchasing it on documents held out from policy design.

## Verification and reproduction

The entire study uses 52,765 newly executed streaming episodes across
five comparisons (8,370 + 7,208 + 8,163 + 14,512 + 14,512). The first three
also perform 324 separate allocation replays. The classification study
is separate. These totals count repeated cases and control conditions.
They do not represent independent documents. Predictions are scored
on non-whitespace gaps. Hyphen errors count the two neighboring binary
decisions separately. All comparisons retain early commitments,
mistakes and incomplete word recognition. The experimental procedures
cannot certify general transfer, production safety or semantic fluency.

Public records include plan fingerprints, numeric decisions, counts
and score hashes. They omit real sentences, output token strings,
private tables and checkpoints. Use the normal Python environment
with NumPy. The following commands need no research caches or network.

```bash
python scripts/verify_read_scope.py
python -m pytest -q tests/test_local_meaning.py tests/test_phrase_and_role_evidence.py tests/test_observation_value.py
```

Verification reconstructs all five comparisons and the role test,
including document resampling, earlier decisions, allocation receipts,
price arithmetic, token counts and research criteria. A negative criterion
is a valid outcome. The public records cannot independently recreate
the private predictions. `--scores-only` allows later numerical source
changes while checking the archived scores. Compare fresh timing and
memory records independently. Their digests will vary.

Numerical reproduction requires the [pinned earlier caches and
checkpoint](document-rules-2026-12-31.md#reproduction-and-limits),
including the marker training inputs. The measured runtime used Python
3.12.6, NumPy 2.5.3, Unicode 15.0.0 and macOS arm64. Share the ignored
`.cache` between revision-specific checkouts. Freeze the plan before
scoring, use a fresh output directory and keep interrupted attempts.
The source checks cover the whole numerical package. Later additions
change the fingerprint, so use the indicated revision for each run.
Each follow-up binds the **archived** parent receipt. The optional
download commands are needed only to populate missing inputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# At 1dcfc71, numerical sources frozen at f11e219
python scripts/benchmark_local_meaning.py --output .cache/run-meaning --download-vocabulary --prepare-only
python scripts/benchmark_local_meaning.py --output .cache/run-meaning
python scripts/verify_local_meaning.py --directory .cache/run-meaning --create

# At 8ff9a0e
python scripts/benchmark_phrase_rules.py --output .cache/run-phrases --prepare-only
python scripts/benchmark_phrase_rules.py --output .cache/run-phrases

# At 6bda6e3, which also supplies the phrase verifier
python scripts/verify_phrase_rules.py --directory .cache/run-phrases --create
python scripts/measure_meaning_profiles.py --output .cache/new-allocations.json
git clone --no-checkout https://github.com/lang-uk/ner-uk.git .cache/ner-uk
git -C .cache/ner-uk checkout 7279c5e92e73c8e9b675909af7394dcbeaeffdd7 -- v2.0/data
NER=.cache/ner-uk/v2.0/data
python scripts/benchmark_context_roles.py --data "$NER" --output .cache/run-roles --prepare-only
python scripts/benchmark_context_roles.py --data "$NER" --output .cache/run-roles
python scripts/verify_context_roles.py --directory .cache/run-roles --create

# At 583db9b, numerical sources frozen at 52e5a31
NER=.cache/ner-uk/v2.0/data
python scripts/benchmark_observation_value.py --data "$NER" --output .cache/run-value --prepare-only
python scripts/benchmark_observation_value.py --data "$NER" --output .cache/run-value
python scripts/verify_observation_value.py --directory .cache/run-value --create

# At 72e5b71, offset script frozen at 877915a
NER=.cache/ner-uk/v2.0/data
python scripts/benchmark_delivery_offsets.py --data "$NER" --output .cache/run-offsets --prepare-only
python scripts/benchmark_delivery_offsets.py --data "$NER" --output .cache/run-offsets --workers 4
python scripts/delivery_documents.py --data "$NER" --output .cache/run-offsets/documents.json
python scripts/verify_delivery_offsets.py --directory .cache/run-offsets --create

# At this revision, stage restriction frozen at 71cdd4a
NER=.cache/ner-uk/v2.0/data
python scripts/benchmark_read_scope.py --data "$NER" --output .cache/run-scope --prepare-only
python scripts/benchmark_read_scope.py --data "$NER" --output .cache/run-scope --workers 4
python scripts/verify_read_scope.py --directory .cache/run-scope --create
```

The NER input check requires exactly 1,121 files with the pinned names
and hashes. `--workers 1` is available for sequential offset checks.
Run `--create` once on a completed new directory. Omitting that flag
checks the existing summary without replacing it. The tests cover the
optional native boundary modules compiled for CPU. This study uses
Python-owned weights throughout.

## Sources and credit

- The [prior attribution notes](document-rules-2026-12-31.md#sources-and-credit)
  cover Ukrainian IU, ParlaMint-UA, Zhelekhivka, ukr-wiki-events and
  the earlier multilingual controls. The optional historical cues use
  the [Zhelekhivka description](https://github.com/UniversalDependencies/UD_Ukrainian-Zhelekhivka/blob/59421982beebe92fd69913e67dfb39cbb86ccc7e/README.md).
- A. Rysin and V. Starko, [Large Electronic Dictionary of Ukrainian
  (VESUM), version 6.7.8](https://github.com/brown-uk/dict_uk/blob/d97a9f1edb2159dcfe9314af5e9e6ddb0ea0491c/README.md),
  2005–2026. The optional research vocabulary uses the
  [pinned sources](../configs/meaning-vocabulary.json) and a small
  subset of [semantic tags](https://elex.link/elex2025/wp-content/uploads/eLex2025-47-StarkoRysin.pdf).
  Dictionary data is CC BY-NC-SA 4.0. No upstream program is bundled.
- D. Chaplynskyi and M. Romanyshyn (2024). [Introducing NER-UK
  2.0](https://aclanthology.org/2024.unlp-1.4/). UNLP, pp. 23–29.
  The [NER-UK data](https://github.com/lang-uk/ner-uk/blob/7279c5e92e73c8e9b675909af7394dcbeaeffdd7/README_en.md)
  is CC BY-NC-SA 4.0. Source material and fitted tables stay local.
  All external materials retain their own licenses.
