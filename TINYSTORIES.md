# TinyStories generation study

How do the released next-concept and next-token systems compare on short
TinyStories passages? This study measures generation throughput, predictability
under GPT-2, diversity and repeated words. The Sudoku runs
remain archived separately. There is no unique correct completion to verify
here, so neither system retries, reranks, or sees a reference story.

### Paired decoder adaptation

**December 30, 2026.** Prepared a two-T4 [notebook builder](kaggle/package_identity.py)
for the [paired decoder study](JMLR_PLAN.md#paired-decoder-adaptation).
The [runner](kaggle/identity.py) updates only
the token decoder. Both trained copies minimize token cross-entropy.
One also minimizes four times the negative log probability of the
correct token conditional on its name or pronoun group, summed over
eligible positions and divided by all positions. This targets confusions
within a group. The extra computation is confined to training.

With the private coupling and editor checkpoints available, install
`nbformat` and run `python kaggle/package_identity.py` followed by
`python tests/check_identity.py`. Import `NCM-identity-T4x2.ipynb` from
`results/tinystories/identity-kit` and attach `ncm-identity-input.zip`
privately. Enable Internet and two T4s. The notebook checks both hashes
before loading the weights and verifies graph replay before training.
The training deadline is 9 h 45 min from setup, with a worker time limit
of 11 h 30 min including evaluation. Keep `identity-v1.zip` for audit.
It contains the fitted weights, histories, controlled outputs, free
passages, timing records and per-replica estimates.

### Paired decoder results

**December 31 audit. Keep frozen nine.** On the same 1,024 validation
openings, each pair required every tracked name in the correct order
in both the original and renamed versions. The two fits used independent
sampling draws. The primary endpoint used six encoded and three sampled
levels, two edits and cleanup. Intervals resample source pairs 10,000
times within each fit. Differences are percentage points.

| T4 | Frozen | Ordinary | Extra loss | Extra minus ordinary (95%) | Extra minus frozen (95%) |
|---|---:|---:|---:|---:|---:|
| 0 | 842 | 830 | 833 | +0.29 [−0.39, 1.07] | −0.88 [−2.34, 0.59] |
| 1 | 849 | 847 | 849 | +0.20 [−0.49, 0.88] | 0.00 [−1.46, 1.56] |

Extra loss won 9 and lost 6 discordant pairs against ordinary training
on T4 0 and won 7 and lost 5 on T4 1. Neither interval excludes zero.
The first fit fell below frozen, failing the advance rule. No new
blinded comparison of this candidate is planned.

**Where the lead disappeared.** Before editing, ordinary training
already beat frozen on both cards. At six encoded levels, editing
and cleanup rescued 148 and 110 frozen pairs and lost 11 and 10.
With extra loss they rescued 100 and 89 and lost 9 and 9. These
counts describe different pools of errors. They cannot isolate the
editor from cleanup or establish a change in narrative continuity.

| Encoded levels | T4 | Names raw | Names final | Pronouns raw | Pronouns final |
|---|---:|---|---|---|---|
| 5 | 0 | 451/465/459 | 516/531/523 | 363/371/372 | 395/400/400 |
| 5 | 1 | 440/465/463 | 524/529/531 | 355/350/353 | 373/369/372 |
| 6 | 0 | 705/744/742 | 842/830/833 | 662/665/673 | 718/718/724 |
| 6 | 1 | 749/777/769 | 849/847/849 | 676/703/699 | 724/732/732 |
| 7 | 0 | 814/834/836 | 929/915/916 | 825/842/843 | 868/872/872 |
| 7 | 1 | 804/837/836 | 913/920/917 | 832/839/832 | 872/870/873 |

Each triple lists frozen, ordinary and extra loss. Pronoun counts
use 1,023 pairs. Of 57,765 and 56,106 attempted updates, 16 and 14
were skipped. The fits ran for 34,121 and 34,122 seconds. Both
histories report the same split digest and 2,581,548 training windows.

**Free generation.** Each system produced 4,096 attempts per T4,
32,768 overall. The extra-loss arm reached 10,093 and 9,841 words/s,
4.297× [4.242, 4.359] and 4.183× [4.126, 4.247] cached GPT-Neo.
Frozen reached 10,111 and 9,845 words/s. Extra-loss GPT-2 perplexity
was 14.900 and 14.924 versus frozen 14.913 and 14.915. Across the two
fits the worst 95% bounds versus frozen were 1.00412 for the perplexity
ratio, −0.00144 for block Distinct-3 difference and +0.000114 for the
space-repeat rate difference. Minimum scoring coverage was 4,094/4,096.
All engineering checks passed using 10,000 resamples of 16 timing blocks.

Run `python tests/analyze_identity.py PATH/identity-v1.zip` on the private
archive (SHA-256 `b2546c014dd0d030f61f01ae6f63c719e9f3698867834052c8a46cda139aaf9c`).
The [audit](tests/analyze_identity.py) regenerates the validation panel,
decodes saved outputs, checks the study source and recorded configuration,
and recomputes the decision from timings, passages and logged GPT-2 losses.
It does not rerun training or neural scoring. One secondary bootstrap
endpoint differed locally, 4.01 versus 4.11 points for the upper bound on
raw pronouns versus frozen on T4 1 at six levels. Counts, primary intervals
and all decisions reproduced.

### Timing sensitivity after review

**December 31, exploratory.** We revisited the [three-budget experiment](#refinement-budget-results)
with the 13 original controls. For each scorer, find the minimum mean time
at which any mixture matches or improves learned loss, then subtract learned
time. This allows the competing mixture to use test means. It is a sensitivity
analysis, separate from the frozen calibration test. Positive margins favor
learning. Refit the frontier in 10,000 paired resamples of 640 test batches.

| Checkpoint | Selected | GPT-2 margin, ms (95%) | Pythia margin, ms (95%) |
|---|---:|---:|---:|
| TinyStories | 4 | 0.74 [0.20, 1.26] | 0.27 [−0.27, 0.79] |
| TinyStories | 8 | −1.51 [−2.09, −0.92] | −1.74 [−2.33, −1.16] |
| TinyStories | 12 | 1.46 [0.67, 2.23] | 1.63 [0.89, 2.38] |
| LM1B small | 4 | 1.87 [1.03, 2.71] | 2.04 [1.19, 2.88] |
| LM1B small | 8 | 0.55 [−0.53, 1.61] | 1.05 [−0.02, 2.10] |
| LM1B small | 12 | 8.58 [7.30, 9.81] | 9.52 [8.27, 10.73] |

For [XSum](#xsum-results), resampling the 28 calibration batches separately
from the 189 test batches on each T4 gives ROUGE-L gains of 0.167
[0.071, 0.311] and 0.304 [0.216, 0.840] points over the refitted whole-batch
schedule. The pooled interval widens to [0.176, 0.515]. Calibration chose
the 7/9 mix in 85.49% and 64.41% of draws. The controls still lack subsets.
Run `python reproduction/timing_sensitivity.py` with the public aggregates.

### Matching TinyStories diversity and time

**December 31, retrospective.** Does the FP32 advantage survive a
requirement to preserve word variety? We used the same 640 held-out
TinyStories batches as the [three-count comparison](#refinement-budget-results).
For each batch, take the first 80 words of each passage and divide the
number of unique word triples by 1,248 (16 × 78). Never form triples
across passages. All 10,240 passages reached 80 words under every policy.
The [exporter](tests/export_diversity.py) verified paired seeds, draft
hashes, timings, GPT-2 losses and the original pooled Distinct-3 values.
The new measure averages within-batch fractions, so schedule weights
combine them linearly. The earlier pooled statistic counts a triple
shared by two batches only once.

Entropy at twelve reached 89.1648% mean batch Distinct-3 in 383.52 ms.
The corresponding learned rule reached 89.1548% in 384.04 ms. We held
the entropy time cap fixed across three comparisons. Both menus
included the same seven whole-batch policies. Controls added random
and entropy at 4, 8 and 12. The learned menu added predicted gain at
those counts. We also tested the union of both menus. We allowed
each menu to optimize its mixture on the test means separately per
scorer. This estimates achievable tradeoffs in the recorded session.
It gives no prospective policy or reader preference estimate.

| Diversity requirement | GPT-2 gain (95%) | Pythia gain (95%) |
|---|---:|---:|
| None | +0.00390 [0.00107, 0.00674] | +0.00472 [0.00190, 0.00759] |
| At least entropy at twelve | −0.00548 [−0.02191, 0.00506] | −0.00488 [−0.02145, 0.00587] |
| Exactly entropy at twelve | −0.00548 | −0.00488 |

Positive numbers mean lower learned loss in nats per token. In 10,000
paired draws, recompute the reference budget, diversity and both optima.
The time and diversity constraints permit solutions with up to three
settings. Exact equality was infeasible for the learned menu in 961
draws, so no interval is reported for that row. All draws supported the
minimum. At either diversity target, adding learned selection to the
entire control menu left its optimum unchanged at entropy with twelve
passes. The stricter time cap alone preserved the advantage. Requiring
lexical variety removed the evidence for it. Neither a causal explanation
nor a reliable advantage for the reverse comparison follows from the data.
See the [reproduction instructions](reproduction/README.md#matching-diversity).

### Predicting the refinement budget

**December 31, 2026.** Which width gives the largest advantage over
the competing schedules available at its own mean time? This objective
differs from minimizing loss under one externally specified deadline.
The [prediction rule](reproduction/predict_budget.py) uses GPT-2 for
calibration. Each passage contributes its mean loss per scored token.

For a batch of B drafts, let g be the direct loss minus the loss after a
level-twelve mean pass. Sort by the frozen selector score, highest first,
breaking ties by input order. Let m_j be the calibration mean of g at
rank j. The predicted loss at width k is

    L(k) = mean direct loss − (m_1 + ... + m_k) / B.

This follows by summing the changes on the k selected rows and assigning
zero change to skipped rows. It assumes the subset pass reproduces the
full-pass branch on those rows. Precision and batch shape can violate
this assumption. Use actual decoded text for all test losses.

Let C(t) be the minimum calibration loss of a content-independent mixture
of controls taking at most t on average. One probability constraint and
one time limit suffice, so an optimum uses at most two controls. Measure
the complete routed time T(k) separately at every width. Define

    A(k) = C(T(k)) − L(k).
    A(k+1) − A(k) = m_(k+1) / B − [C(T(k)) − C(T(k+1))].

An extra row helps when its expected contribution exceeds the improvement
the controls can buy with the change in time. GPU times can be irregular.
Enumerate all widths, choose the largest A, and break ties toward the
smaller width. Recommend using the selector only if this maximum is
positive. Keep the best width for testing even after a negative forecast.

**Retrospective check.** The [FP32 results](#refinement-budget-results)
were already known. We used only the 80 calibration batches to forecast
the three widths against 13 controls. We then recomputed C separately
for each scorer on the 640 test batches using actual times and losses.
These are test-frontier comparisons in nats per token. The earlier
frozen-mixture comparison uses different weights.

| Checkpoint | k/16 | Forecast GPT-2 | Test GPT-2 (95%) | Test Pythia (95%) |
|---|---:|---:|---:|---:|
| TinyStories | 4 | 0.00372 | 0.00341 [0.00094, 0.00581] | 0.00126 [−0.00124, 0.00367] |
| TinyStories | 8 | 0.00020 | −0.00697 [−0.00967, −0.00428] | −0.00813 [−0.01087, −0.00543] |
| TinyStories | 12 | 0.00474 | 0.00465 [0.00211, 0.00721] | 0.00544 [0.00294, 0.00802] |
| LM1B small | 4 | 0.01019 | 0.00503 [0.00276, 0.00725] | 0.00590 [0.00347, 0.00828] |
| LM1B small | 8 | 0.01128 | 0.00148 [−0.00144, 0.00432] | 0.00304 [−0.00006, 0.00604] |
| LM1B small | 12 | 0.03209 | 0.01852 [0.01557, 0.02138] | 0.02224 [0.01914, 0.02533] |

Both forecasts picked 12, the best observed width on both scorers.
Always choosing three quarters would have done equally well. The rule
missed the sign at TinyStories 8 and overstated every LM1B gain.
In 10,000 paired calibration resamples, TinyStories chose 12 in 65.84%,
4 in 29.27%, 8 in 2.88% and no selector in 2.01%. LM1B chose 12 in
all draws. These frequencies condition on one fitted model per corpus.

**Cost of choosing the width.** We held the 640 test batches fixed
and looked up each resample's best forecast width, including the
2.01% of TinyStories draws that advised against using the selector.
This isolates the width decision. Each width competes with its own
matched-time frontier. On TinyStories the mean advantage fell from
0.004654 to 0.003941 nats per token under GPT-2 and from 0.005436 to
0.003783 under Pythia compared with always selecting twelve.
The width lost to its frontier in 2.93% of draws under both scorers.
On LM1B small all draws tied the fixed rule. These are conditional
replays of one session per checkpoint. They give no evidence yet
that tuning the width improves on three quarters.

**Planning for 32.** We paired consecutive batches from the earlier
[replication](#smaller-fit-results) and reranked their 32 rows together,
giving 260 groups per corpus. The largest GPT-2 gain over *equal-count
random* occurred at 18 on TinyStories and 19 on LM1B. At 24 the gains
were 0.02907 and 0.02266. A schedule mixing only direct and mean12
would match this ranked loss by refining 79.84% [79.46%, 80.21%] and
80.24% [79.73%, 80.77%] of batches respectively. This ratio divides
the captured gain by the positive full gain. A larger control menu
can reach that loss sooner. No 32-row execution time enters this replay.

#### Prospective batch 32 test

Freeze the rule above before observing fresh results. Use two separate
T4×2 sessions with new independent 4,096-pair fits and calibration sets
per checkpoint and session. Swap checkpoint assignments in session two.
Use the original full ridge penalties and the fixed latent penalties
[below](#ranking-controls-for-optimized-execution). Use the optimized
timing boundary, FP16 and verified graph replay. Measure all widths
1–31 and 100 controls (seven whole-batch and 31 each for random,
entropy and latent-only). Freeze seeds, batch counts and order in the
run manifest before launch. Size the sessions from the optimized run.

Before test generation, save the calibration hashes, rankings, paired
gains, control means, times, all 31 predictions and mixtures, chosen
width and use decision. Reject incomplete or infeasible panels. Execute
the frozen comparison schedule for the predicted width and for 24,
sharing the comparison when identical. Keep every actual routed width
for a test-frontier check. Report exact best-width hits, forecast sign,
loss regret (best observed A minus chosen A) and the difference in A
versus always choosing 24. Report GPT-2 first and Pythia separately.
These test maxima are noisy and can overstate regret.

Use 10,000 paired batch resamples within each session, recomputing the
frontier per draw. Show both sessions and their spread separately.
Apply the [optimized gate](#optimized-allocation-protocol) at the locked
width in each session. Claim an advantage for predicting the width over
always using 24 only if the paired lower 95% bound on that difference
is positive in every checkpoint, session and scorer. A tie gives no
evidence of an improvement. Report incremental fitting and calibration
seconds F relative to the comparator. With a positive matched-loss
time saving d seconds per batch, recovering F costs ceil(F/d) batches.
If d is nonpositive there is no positive time saving to amortize.

**Implementation status.** The [builder](kaggle/package_batch32.py)
creates a separate upload for each session. Build both with
`python kaggle/package_batch32.py --rotations 2` and exercise their
embedded code with `python -I tests/check_batch32.py`. Each rotation
has 133 batches when the prediction is 24 and 134 otherwise, including
the January 1 addition below. Each session uses 128 FP32 fit batches and
131 calibration batches per checkpoint. Generation for calibration
and test uses FP16 autocast. One GPU processes each checkpoint.
Session two swaps their assignments. In each session and worker,
fit, calibration and test start at 3,300,000 plus 100,000 per preceding
session, 10,000 per worker index and 0, 20,000 or 40,000 by phase.
The preflight, permutation and bootstrap seeds are separate.
The [CPU rehearsal](tests/check_batch32.py) passed on reduced models
at widths 7 and 24, including shared schedules, all subset sizes and
the paired comparison. See the [first session](#batch-32-session-1).
The summary's full setup cost includes fitting and the entire calibration
panel. Use incremental costs when reporting amortization against a
comparator that also requires calibration.

**January 1, session 1 preflight failure.** Both workers logged 128
training batches. At 422 seconds the LM1B worker failed during eager
verification with 44.81 MiB free on its 14.56 GiB T4. PyTorch reported
11.82 GiB in private pools. The launcher stopped the other worker.
The partial archive provides no paired test result.

Use the `-T4x2-v2.ipynb` builds for both sessions. Each worker now
captures the 31 subset and four whole-batch refinement graphs on one
stream with a shared memory pool. A policy runs at most one refinement
and the decoder copies its output before the next replay. Draft, ranking
and decoder graphs retain separate pools. Preflight checks all paths
against eager FP16 in forward, reverse and forward order, then logs free
device memory. The measured rotations, seeds, schedules and decision
rules are unchanged. Confirm memory use and equivalence on both T4s
before interpreting any results.

For a completed v2 output, run `python -I tests/audit_batch32.py batch32-s1.zip`
in the project environment with the cached TinyStories vocabulary and
BERT tokenizer. Supply both ZIPs in one invocation to check for reused
drafts across sessions. The [audit](tests/audit_batch32.py) pins the
notebook payload, refits both rankings, checks decoded outputs and
saved scores, reconstructs the calibration schedules and checks the
reported intervals with a supporting-line calculation. It does not
rerun the scorers or measure new elapsed times. A partial ZIP has
no completed screen. Report the latent-only decision separately.

**January 1 amendment before batch-32 testing.** The batch-16 results
motivated a separate comparison at 24/32. Calibrate a GPT-2 schedule at
the latent-only selector's time using the seven whole-batch alternatives
and random and entropy rankings at each width (69 controls). Execute this
additional path on every test batch using the same permutation. Apply
the original coverage, time-ratio and three interval checks to this
comparison separately, requiring both sessions, checkpoints and scorers.
The original predictor still faces all 100 controls. Report both decisions
even if they disagree. The notebook's joint screen concerns the original
predictor only. The separate result is stored under `latent_24`.

The slower batch-16 worker took about 5 h 24 min from payload creation
to report. Its 60,552 test calls averaged 193 ms. With two rotations,
batch 32 needs at most 131² + 2 × 134² = 53,073 timed calls per worker.
Doubling the observed per-call time gives about 5.7 hours for generation.
Three rotations would take about 7.6 hours under that assumption.
We chose two to leave time for fitting, preflight, scoring, serialization
and runtime variation under the 11 h 30 min watchdog. The estimate is
for planning and excludes those costs.

### Batch 32 session 1

**January 1, first of two planned sessions.** The full predictor failed
the primary comparison. The latent-only predictor passed the separate
24/32 comparison on both checkpoints. Its comparator excludes learned
rankings. These are different questions. See the [joint decision](#batch-32-session-2)
after the second independent session.

The [audit](tests/audit_batch32.py) verified the v2 archive (SHA-256
`1314ab63c6e819e74bc96e8b445ceab3463987452e499f9808358186a41b8239`).
Both T4s passed graph verification with 8.90 and 7.15 GiB free after
preflight. Each used 4,096 fresh fitting pairs, 131 calibration batches
and two rotations of 134 test policies on 268 batches of 32. This gives
8,576 held-out drafts per checkpoint. Each draft contributes to all
policies. Intervals resample paired batches 10,000 times within session.
We reconstructed losses from stored scores without rerunning the scorers.

Positive gains mean lower loss in nats/token. The executed comparator
uses the GPT-2 calibration schedule. The time-matched comparator
optimizes the mixture separately for each scorer on test means.
The margin is the extra time the best control mixture needs to match
the selector's loss. The full predictor faces 100 controls including
latent rankings, and latent faces 69 without learned rankings.

| Checkpoint | Selector | Scorer | Gain vs executed (95%) | Gain at time (95%) | Margin in ms (95%) |
|---|---|---|---:|---:|---:|
| TinyStories | Full 25 | GPT-2 | −.00642 [−.01384, .00083] | −.00599 [−.00796, −.00443] | −.985 [−1.306, −.729] |
| | | Pythia | −.00680 [−.01448, .00071] | −.00611 [−.00814, −.00454] | −.969 [−1.294, −.716] |
| | Latent 24 | GPT-2 | .00973 [.00399, .01526] | .00882 [.00623, .01106] | 1.314 [.924, 1.648] |
| | | Pythia | .01102 [.00489, .01682] | .00987 [.00736, .01213] | 1.422 [1.061, 1.736] |
| LM1B small | Full 25 | GPT-2 | −.00280 [−.00459, −.00112] | −.00391 [−.00564, −.00215] | −1.333 [−1.910, −.719] |
| | | Pythia | −.00291 [−.00474, −.00117] | −.00426 [−.00609, −.00239] | −1.323 [−1.901, −.727] |
| | Latent 24 | GPT-2 | .00698 [.00315, .01066] | .00837 [.00475, .01194] | 2.318 [1.338, 3.251] |
| | | Pythia | .00800 [.00405, .01183] | .00958 [.00591, .01321] | 2.465 [1.540, 3.354] |

Calibration predicted that the best full width was 25 on both tasks
and that neither should use it. Both sign decisions held on both
scorers. The best observed full width was 25 for TinyStories and 31
for LM1B. Regret was zero and .00037/.00077 (GPT-2/Pythia), respectively.
Improvement in time-matched advantage over fixed 24 was .01028
[.00837, .01218] and .01057 [.00859, .01251] on TinyStories, .01731
[.01589, .01877] and .01859 [.01702, .02023] on LM1B. The forecast
reduced a disadvantage. Even the best observed width lost on both tasks.

| Checkpoint | Policy | Mean ms | p95 ms | Pooled Distinct-3 (%) | Passages with repeats |
|---|---|---:|---:|---:|---:|
| TinyStories | Full 25 / schedule | 274.87 / 276.44 | 277.70 / 294.44 | 41.00 / 40.96 | 7,514 / 7,506 |
| | Latent 24 / schedule | 271.90 / 273.02 | 274.49 / 293.31 | 41.04 / 41.14 | 7,580 / 7,594 |
| LM1B small | Full 25 / schedule | 380.13 / 381.16 | 385.31 / 390.66 | 71.66 / 71.70 | 1,700 / 1,657 |
| | Latent 24 / schedule | 379.36 / 377.88 | 383.18 / 384.83 | 71.77 / 71.89 | 1,747 / 1,652 |

The latent comparator used entropy at 23 on 241 TinyStories batches
and random at 25 on 262 LM1B batches, otherwise whole-batch mean
refinement. Mean time ratios were .99590 and 1.00390. The full comparator
used latent at 23 on 195 TinyStories batches and whole-batch mean on 73.
On LM1B it used latent at 25 on 245 batches and at 28 on 23. The full
ratios were .99433 and .99728. Lower latent loss came with slightly
lower pooled diversity on both tasks and 95 more affected LM1B passages.
There is no reader preference or equal-quality speed claim here.

Fitting both rankings took 197.83 and 237.81 seconds. The entire research
calibration panel took 4,713.36 and 6,492.50 seconds. Incremental cost
relative to separately calibrating the control schedule was not timed.
Charging the joint fit alone and treating calibration as shared would
require 150,594 and 102,592 batches to recover that cost at the GPT-2
latent margins (139,090 and 96,482 under Pythia). These are scenarios,
not observed payback periods. The full predictor has no positive margin.

**Sensitivity to subset arithmetic.** The selected rows matched the
rankings. FP16 subset outputs sometimes differed from the corresponding
whole-batch refinement. For latent 24 the counts were 36 and 292 out
of 6,432 selected rows. For full 25 they were 37 and 297 out of 6,700.
In a post hoc replay we replaced every subset policy's selected rows
with the saved whole-batch refined outputs and kept unselected drafts,
calibration choices and times fixed. We recomputed the control mixtures
at matched time. Latent gains were .00880/.00986 on TinyStories and
.00833/.00955 on LM1B (GPT-2/Pythia). All eight matched-time point
estimates across the two predictors moved by less than .00004 nats/token.
This checks the observed signs without claiming exact row invariance.

#### How much credit comes from drafts with more repeats?

**January 1, exploratory.** Compare latent 24 with its executed
69-control schedule on the same drafts. Count adjacent equal word pairs
in each complete output, including overlaps. The original counter allows
punctuation and digits between words. The stricter counter allows only
spaces or tabs. Flag a draft if the latent output has more such pairs
than the schedule under either definition. This differs from asking
whether a passage has any repeat. There were 956 flagged drafts on
TinyStories and 725 on LM1B small, each out of 8,576.

For each draft let g be schedule loss minus latent loss. Replace g by
min(g, 0) on flagged drafts. Retain every draft in the average. This
deliberately charges all losses and withholds positive credit on
flagged drafts. Intervals use the same 10,000 paired batch draws as
the original executed comparison. Values are nats per scored token.

| Checkpoint | Scorer | Original gain | Gain after withholding credit (95%) |
|---|---|---:|---:|
| TinyStories | GPT-2 | .00973 | .00923 [.00344, .01479] |
| TinyStories | Pythia | .01102 | .01050 [.00441, .01633] |
| LM1B small | GPT-2 | .00698 | −.00054 [−.00435, .00309] |
| LM1B small | Pythia | .00800 | .00028 [−.00357, .00404] |

TinyStories retained about 95% of the gain. On LM1B both intervals
included zero, also when each counter was used separately. On LM1B
the original counter found 1.108 percentage points more passages
with repeats [.420, 1.819]. With spaces or tabs only the difference
was .047 points [−.292, .385]. Even this stricter counter flagged
120 individual drafts with more pairs, since increases and decreases
can cancel in the overall rate.

Flagged drafts contributed a **negative** net GPT-2 gain to the original
average on both tasks (−.05630 and −.01765). The stress test preserves
that group's losses while removing its wins. The result gives no causal
estimate of the role of repetition and no reader preference estimate.
It applies to the executed schedule only. We repeated the same
[calculation](reproduction/batch32_quality.py) as a secondary diagnostic.

### Batch 32 session 2

**January 2, joint decision.** Neither predictor passed its
[two-session test](#prospective-batch-32-test). The full predictor lost
against 100 controls in both sessions. Latent 24 beat the best mixture
of 69 controls without trained rankings at matched mean time on both
checkpoints under both scorers in both sessions. Its matched-loss time
margins also remained positive. But all four session 2 intervals against
the independently executed schedule included zero. That comparison
was required. We retain the original paired bootstrap for the decision.

The [joint audit](tests/audit_batch32.py) verified the second v2 archive
(SHA-256 `d6a95beced46192eba00fee030f9eb18992021261a22c19b0f6f96c2109a3fcb`)
alongside session 1. No fitting, calibration or test batch hash recurred.
Worker 0 ran LM1B small and worker 1 ran TinyStories. Both passed graph
verification with 7.15 and 8.90 GiB free, respectively. Each refit used
4,096 new pairs, 131 calibration batches and 268 test batches with 134
timed policies. The two sessions cover 34,304 test drafts. We checked
the stored scores, schedules and timings without rerunning generation
or the scorers. As in [session 1](#batch-32-session-1), all intervals
use 10,000 paired batch draws within session. Positive values favor
the selector. Gains are nats per scored token.

| Checkpoint | Selector | Scorer | Gain vs executed (95%) | Gain at time (95%) | Margin in ms (95%) |
|---|---|---|---:|---:|---:|
| TinyStories | Full 17 | GPT-2 | −.00431 [−.01132, .00314] | −.00861 [−.01100, −.00636] | −1.375 [−1.750, −1.020] |
| | | Pythia | −.00450 [−.01161, .00301] | −.00904 [−.01135, −.00689] | −1.411 [−1.773, −1.075] |
| | Latent 24 | GPT-2 | .00980 [−.00451, .02436] | .01195 [.00895, .01432] | 1.844 [1.383, 2.213] |
| | | Pythia | .01017 [−.00468, .02536] | .01209 [.00889, .01457] | 1.804 [1.325, 2.174] |
| LM1B small | Full 31 | GPT-2 | −.00683 [−.01012, −.00473] | −.00643 [−.00746, −.00538] | −2.219 [−2.608, −1.820] |
| | | Pythia | −.00667 [−.00987, −.00454] | −.00633 [−.00748, −.00515] | −2.154 [−2.562, −1.728] |
| | Latent 24 | GPT-2 | .00814 [−.01306, .03076] | .00848 [.00561, .01129] | 1.825 [1.208, 2.433] |
| | | Pythia | .00965 [−.01299, .03380] | .00994 [.00685, .01300] | 2.006 [1.381, 2.627] |

From session 1 to 2, latent matched-time gains changed by +.00313
and +.00222 on TinyStories and +.00011 and +.00036 on LM1B
(GPT-2 then Pythia). These differences describe two fits and sessions.
The intervals above do not estimate uncertainty across hardware or fits.

**Forecast.** The rule recommended against using the full predictor
in all four checkpoint sessions. Every observed full width lost on
both scorers. The forecast hit the observed best width in two of four
GPT-2 comparisons and one of four Pythia comparisons. In session 2
TinyStories peaked at 17 and 10, with regret 0 and .00010 for the
chosen 17. LM1B peaked at 25 under both scorers, with regret .00161
and .00174 for the chosen 31. Improvement over always choosing 24
was .00201 [−.00065, .00461] and .00171 [−.00090, .00436] on
TinyStories, .00659 [.00434, .00881] and .00699 [.00452, .00943]
on LM1B. The TinyStories intervals prevent a joint claim that the
forecast improves on 24. This test includes no positive use decision.

| Checkpoint | Policy | Mean ms | p95 ms | Pooled Distinct-3 (%) | Passages with repeats |
|---|---|---:|---:|---:|---:|
| TinyStories | Full 17 / schedule | 265.72 / 266.10 | 269.28 / 273.10 | 41.48 / 41.49 | 7,901 / 7,908 |
| | Latent 24 / schedule | 284.10 / 284.88 | 287.52 / 304.58 | 41.14 / 41.16 | 7,604 / 7,534 |
| LM1B small | Full 31 / schedule | 367.25 / 366.92 | 371.24 / 369.70 | 71.29 / 71.22 | 1,269 / 1,201 |
| | Latent 24 / schedule | 346.02 / 346.20 | 349.70 / 370.12 | 71.80 / 71.84 | 1,785 / 1,697 |

Full mean time ratios were .99855 and 1.00092. The TinyStories
control used latent 19 on 201 batches and latent 12 on 67. LM1B used
mean refinement on 267 batches and sampling at twelve on one.
Latent ratios were .99726 and .99946. Joint fits took 209.01 and
215.25 seconds, and complete research calibration took 4,937.23
and 5,958.58 seconds. Charging the fits alone and assuming shared
calibration gives 113,328 and 117,973 batches to break even using
GPT-2 latent margins (115,857 and 107,311 under Pythia). Neither
session measured incremental setup cost against the comparator.

**Why did uncertainty grow?** The original resampling lets the
proportions of the executed schedule vary. The experiment fixed the
counts and shuffled their order. On TinyStories, latent 24 gained
.13514 under GPT-2 against entropy 17 on 125 batches and lost .09977
against random 31 on 143. On LM1B it gained .34393 against direct
decoding on 59 batches and lost .08666 against mean refinement on 209.
Differences between the two component means accounted for 96.2% and
97.9% of the observed variance in paired batch gains, up from 83.4%
and 20.5% in session 1.

In a **post hoc** check we resampled paired batches within each
component, keeping its original weight. This holds the schedule counts
fixed and leaves point estimates unchanged. GPT-2 intervals became
[.00702, .01260] and [.00505, .01125], Pythia [.00729, .01305] and
[.00642, .01293]. This conditional result explains the sensitivity
to the resampling scheme. It cannot change the planned decision.

**Repetition.** The [same penalty](#how-much-credit-comes-from-drafts-with-more-repeats)
flagged 1,273 TinyStories and 704 LM1B drafts. Withholding positive
credit on flagged drafts gave .00904 [−.00522, .02356] and .00943
[−.00536, .02448] on TinyStories, .00027 [−.01944, .02117] and
.00102 [−.02000, .02346] on LM1B. Even holding component counts fixed,
both penalized LM1B intervals included zero. The original counter found
70 and 88 more affected passages, respectively. Requiring spaces or
tabs between words changed those differences to +50 and −8. Both
checkpoints lost some pooled diversity in both sessions. These are
external loss comparisons, with no evidence here of reader preference.

**FP16 replay.** For latent 24, 20 and 260 selected rows out of 6,432
differed from whole-batch refinement. For full selection the counts
were 34/4,556 and 858/8,308. Substituting whole-batch rows as in
session 1 moved all eight matched-time gains by less than .00018
nats/token, with no sign changes.

### Can a repetition penalty improve ranking?

**January 2, exploratory CPU replay.** Keep the existing latent ranking.
On TinyStories, rewarding the removal of the last repeated pair from
a passage reduced the number of affected passages by 23 but increased
the total number of adjacent repeated pairs by 103. GPT-2 loss rose.
On LM1B small none of these changes was clear. A second rule that
guarded against both kinds of regression retained the original ranking
on both checkpoints.

We reused the FP32 **fitting** pairs from the two audited batch-32
sessions. Per checkpoint, session 1 supplied 4,096 pairs for development
and session 2 supplied 4,096 different pairs for evaluation. We kept
24 refinements per batch of 32. We used the two saved branch outcomes
for each draft. These are different data from the FP16 timing panels.
No new inference was timed. All comparisons below are exploratory,
including the choice of a 90% retention threshold.

The first rule adds a reward for reducing repeat incidence to each
draft's GPT-2 loss reduction. We averaged the change in two binary flags,
one for any identical consecutive words and one requiring only spaces
or tabs between them. A positive reward therefore favors removing the
last repeat under either definition. Ridge regression with the original
latent features and penalty is linear in this target, so the two fitted
coefficient vectors combine into one ranking vector.

We held out each fourth batch in turn within session 1, fit on the
remaining three folds and compared seven reward weights (0, .025,
.05, .1, .2, .4, .8). We maximized the mean reduction in incidence
while retaining at least 90% of the unpenalized GPT-2 gain over uniform
selection. Each draft has probability 24/32 of refinement under uniform
selection, so the expected additive outcomes are exact. We refit on all
session 1 pairs and applied the chosen weight to session 2.

Changes below are **penalized minus original latent**. Lower is better
except for Distinct-3. Intervals use 10,000 paired bootstrap draws of
the 128 evaluation batches, conditional on the fitted rankings.

| Session 2 change (95% interval) | TinyStories | LM1B small |
|---|---:|---:|
| Chosen weight / swaps among 3,072 refinements | .4 / 159 | .05 / 32 |
| GPT-2 loss, nats/token | +.00330 [.00141, .00518] | −.00069 [−.00183, .00042] |
| Affected passages per 100 | −.562 [−.903, −.220] | −.024 [−.220, .171] |
| Affected per 100, spaces/tabs | +.073 [−.391, .513] | .000 [−.098, .098] |
| Repeated pairs per 100 | +2.515 [.635, 4.395] | −.098 [−.317, .098] |
| Pairs per 100, spaces/tabs | +2.637 [.781, 4.468] | −.024 [−.171, .098] |
| Mean batch Distinct-3, percentage points | +.004 [−.014, .021] | −.003 [−.008, .002] |

On TinyStories the gain over uniform selection fell from .03199 to
.02869 nats/token, retaining 89.7% on session 2. On LM1B it went from
.02116 to .02185. The narrower repeat definition did not confirm the
TinyStories incidence benefit.

**Follow-up after seeing those results.** We replaced the binary flags
with repeated-pair counts, divided the weight grid by ten, and required
all four repeat measures to be at least as good as the original rule
on session 1, retaining the same loss floor. Every positive weight
failed at least one repeat check on each checkpoint. This explains the
zero-weight fallback. It does not rule out other objectives or features.
See the [reproduction instructions](reproduction/README.md#repetition-aware-ranking).

### Ranking controls for optimized execution

**December 31, development only.** The [CPU calibration](tests/calibrate_rankings.py)
recovered both original fits from 4,096 pairs per checkpoint and used
only the first 80 budget batches per device for selection. It verified
the draft hashes against training, branch alignment and original fit
coefficients. For each batch choose the top 12 predictions, breaking
ties by row order. Minimize mean GPT-2 passage loss in paired branch
replay. No timing or fresh test evidence enters these numbers.

| Ranking | TinyStories | LM1B small |
|---|---:|---:|
| Raw entropy | 3.321541 | 5.814413 |
| Entropy, 8 training quantile bins | 3.324689 | 5.807138 |
| Entropy, 32 training quantile bins | 3.323188 | 5.803551 |
| Selected latent only | 3.313894 | 5.781920 |
| Original full ridge | 3.315306 | 5.780925 |
| Selected full ridge | 3.314474 | 5.779792 |

Each bin predicts its training mean gain. We tried latent penalties
0.25, 1 and 4 alone and crossed with entropy penalties 0.001, 0.1 and 1.
Freeze latent-only penalties 4 and 1 in checkpoint order for the timed
control. Keep the original selector primary. Include the best full fits
(latent, entropy) of (1, 1) and (4, 0.1) as exploratory alternatives.
Dropping entropy need not reduce latency. Time actual feature collection.
Run `python tests/calibrate_rankings.py` with both private worker folders
under each of `gain-repeat-v1` and `budgets-v1` in `results/tinystories`.

### Optimized allocation protocol

**December 31, 2026. Prepared for a manual run.** The
[two-T4 benchmark](kaggle/optimized.py) tests whether ranking survives
faster inference. One T4 runs TinyStories, the other LM1B small. The unit
is a batch of 16 unedited drafts. The two cards represent different
checkpoints and cannot serve as independent replications of one model.
The primary policy refines 12 rows with the original full predictor.
Eight rows and the retuned full predictors are diagnostics.

The 52 alternatives comprise direct decoding, four whole-batch mean
passes at levels 9 through 12, sampling through 9 or 12, and random,
entropy or latent-only ranking at each width from 1 through 15. The
latent-only path skips entropy collection. Run all paths with FP16
autocast and verify CUDA graph replay against eager autocast. Retain
actual token IDs and rankings, including any rounding differences
between subset widths. Compare first-eight-level hashes on every batch.
Time from the root draw through text decoding, including dispatch,
ranking, gathering and scattering. Exclude warmup, scoring and file I/O.

| Split | TinyStories first seed | LM1B small first seed | Batches per card | Paths per batch |
|---|---:|---:|---:|---:|
| Calibration | 2200000 | 2210000 | 168 | 56 |
| Test | 2220000 | 2230000 | 1044 | 58 |

Use consecutive seeds and rotate the order one position per batch,
reversing it on the second card. For each budget pick the lowest
calibration GPT-2 loss attainable by mixing at most two alternatives
within the selector's mean time. Round the expensive component to the
nearest whole batch. Assign it by a shared random permutation seeded
2240000 plus card index. Save both schedules before testing and execute
them separately. Verify each scheduled output against its source path.

Score actual stripped passages once per split in FP32. Average per-text
loss per scored token, with GPT-2 capped at 128 tokens and Pythia-410M
using its full context. Report coverage, p95 latency, word-triple
diversity and adjacent repeats. With schedules held fixed, resample
paired test batches 10,000 times per card (seed 2260000 plus card
index). Recompute the optimal 52-control mixture for each scorer and
resample, once minimizing loss at the selector's measured mean time and
once minimizing time at its measured loss. This test-set frontier is a
sensitivity analysis distinct from the deployed schedules.

Require complete scoring, a selector/schedule mean time ratio in
[0.98, 1.02] and strictly positive lower 95% percentile bounds for
loss reduction versus the executed schedule, loss reduction at matched
time and time saved at matched loss. Require all checks at 12/16 on
both corpora and scorers. An infeasible frontier cannot pass. A failed
replay, incomplete panel or timeout provides no positive evidence.
Intervals describe one session conditional on the frozen calibration.

Build with `python kaggle/package_optimized.py` from the private
`gain-repeat-v1` training archives. Run `python tests/check_optimized.py`
to rehearse the packaged notebook on CPU. The private notebook embeds
the fitted matrices and downloads the pinned public checkpoints. Return
`optimized-v1.zip` for audit before interpreting the screen.

### Optimized allocation results

**January 1, 2027. The full predictor failed the joint criterion.**
Both Tesla T4 workers completed the December 31 protocol (commit
`73009e5`, PyTorch 2.11.0+cu130, Transformers 4.57.3). Each used 168
calibration and 1,044 test batches. Across the two checkpoints there were
33,408 fresh test drafts, each evaluated on 58 paths. Both scorers covered
every test passage. Positive gains favor the original predictor.

| Checkpoint | Count | Scorer | Gain vs executed schedule | Gain at matched time | Time saved at matched loss (ms) |
|---|---:|---|---:|---:|---:|
| TinyStories | 12 | GPT-2 | −.02056 [−.02347, −.01775] | −.02028 [−.02151, −.01904] | −1.80 [−1.91, −1.70] |
| | 12 | Pythia | −.02100 [−.02403, −.01807] | −.02066 [−.02191, −.01941] | −1.77 [−1.88, −1.66] |
| LM1B small | 12 | GPT-2 | −.00438 [−.00586, −.00290] | −.00543 [−.00648, −.00436] | −.84 [−1.00, −.67] |
| | 12 | Pythia | −.00486 [−.00645, −.00330] | −.00590 [−.00703, −.00476] | −.85 [−1.02, −.69] |
| TinyStories | 8 | GPT-2 | −.03243 [−.04440, −.02016] | −.03130 [−.03274, −.02985] | −2.27 [−2.37, −2.17] |
| | 8 | Pythia | −.03522 [−.04735, −.02276] | −.03200 [−.03354, −.03070] | −2.30 [−2.41, −2.21] |
| LM1B small | 8 | GPT-2 | −.00868 [−.01505, −.00185] | −.01411 [−.01574, −.01246] | −1.61 [−1.79, −1.42] |
| | 8 | Pythia | −.00918 [−.01600, −.00187] | −.01493 [−.01664, −.01320] | −1.58 [−1.76, −1.40] |

Gains are nats per token averaged over passages. Intervals are conditional
95% paired percentiles. The executed schedule used only calibration GPT-2
scores. The last two columns reoptimize the 52-policy mixture on each
test resample separately for each scorer. Full/schedule time ratios
at 12 and 8 were 1.00350 and 0.99538 on TinyStories and 1.00128 and
1.00529 on LM1B small. All passed the timing tolerance.

| Checkpoint | Policy at the 12-row budget | Mean / p95 ms | GPT-2 | Pythia | Distinct-3 | Repeats / adjacent pairs |
|---|---|---:|---:|---:|---:|---:|
| TinyStories | Full | 156.20 / 157.46 | 3.32694 | 3.04907 | 35.579% | 42,784 / 1,712,258 |
| | Latent only | 154.55 / 156.47 | 3.32479 | 3.04731 | 35.570% | 42,670 / 1,712,296 |
| | Executed schedule | 155.65 / 165.43 | 3.30638 | 3.02808 | 35.517% | 40,673 / 1,712,686 |
| LM1B small | Full | 201.69 / 204.30 | 5.77624 | 5.50877 | 66.020% | 3,686 / 1,553,111 |
| | Latent only | 200.72 / 202.55 | 5.77710 | 5.50956 | 66.029% | 3,669 / 1,553,247 |
| | Executed schedule | 201.43 / 211.29 | 5.77186 | 5.50391 | 66.005% | 3,595 / 1,552,909 |

At 12, TinyStories used latent-only ranking on 884 batches and refined
all 16 on 160. LM1B small used latent-only ranking for 12 rows on 969
batches and 15 rows on 75. At eight, the schedules used latent-only
12 on 800 batches or latent-only 10 on 884 respectively, with direct
decoding otherwise. The primary schedules bought more refinements
while increasing p95 latency and slightly reducing pooled diversity.
Repeated words here include matches across punctuation.

**Exploratory comparison.** Restricting the menu to seven whole-batch
policies plus random and entropy at every width leaves 37 alternatives.
At the latent-only 12-row time, the best mixture's loss minus latent-only
loss was +.01341 [.01123, .01559] and +.01484 [.01268, .01703] on
TinyStories and +.02147 [.01909, .02386] and +.02379 [.02126, .02633]
on LM1B small (GPT-2, Pythia). These are test-frontier contrasts chosen
after inspection. At its own time the full predictor lost to this
smaller menu on TinyStories and beat it on LM1B small. The retuned
full predictor lost to the 52-policy frontier on both scorers and
checkpoints. The change from FP32 also changed the menu, drafts and
execution path. It cannot identify the effect of precision alone.

The [private audit](tests/audit_optimized.py) checked the original
payload, manifests, 2,424 distinct draft hashes, every routed mask,
calibrated mixtures, schedule replays, token decoding and all batch
means from archived per-text scores. At 12/16 the full predictor's
selected rows differed from the whole-batch refinement on 96 of 12,528
TinyStories rows and zero LM1B rows. Other widths also changed outputs.
We retained the actual tokens. The [public replay](reproduction/optimized_table.py)
matched all reported interval endpoints within 1e-10 using a separate
frontier algorithm. The audit did not rerun model inference.

### Which controls changed the FP16 result?

On January 1 we replayed the same 1,044 test batches per checkpoint.
Keep the original full predictor's measured mean time at 12/16 fixed.
For each scorer, recompute the best mixture in each of 10,000 paired
batch resamples. The three menus contain the same seven whole-batch
policies. The first adds random and entropy at 4, 8 and 12. The
second extends both to 1–15. The third adds the latent-only rankings
at 1–15. Positive gain means lower loss for the full predictor.

| Checkpoint | Scorer | 13 controls | 37 controls | 52 controls |
|---|---|---:|---:|---:|
| TinyStories | GPT-2 | −0.00935 | −0.00935 | −0.02028 |
| TinyStories | Pythia | −0.00831 | −0.00831 | −0.02066 |
| LM1B small | GPT-2 | +0.01501 | +0.01488 | −0.00543 |
| LM1B small | Pythia | +0.01678 | +0.01662 | −0.00590 |

The latent alternatives improved the best control's GPT-2 loss by
0.01094 [0.00910, 0.01280] on TinyStories and 0.02031 [0.01809, 0.02255]
on LM1B small. They reversed the sign on LM1B. On TinyStories the
full selector already lost to the narrow menu. Expanding only the widths
changed the point estimates by at most 0.00016 nats/token. This isolates
the effect of menu membership on the retrospective comparison. It cannot
attribute the change between experiments to precision or graph replay.

At equal count the latent predictor saved 1.642 [1.565, 1.722] ms per
batch on TinyStories and 0.969 [0.866, 1.068] ms on LM1B. The full
predictor's GPT-2 loss minus latent loss on LM1B was −0.00086
[−0.00176, 0.00004]. At the full predictor's time the best 52-control
mixture improved on latent twelve by 0.00629 [0.00563, 0.00693].
The measured time difference more than offset the small difference
in same-count loss. [Reproduce the analysis](reproduction/optimized_table.py)
from the original text-free measurements. The intervals condition on
the observed fitting and hardware sessions.

### Latent ranking and text quality in the FP16 archive

For an exploratory check, fit the best mixture of the 37 controls
without trained rankings at the latent 12/16 time on the original
168 calibration batches. Apply its probabilities to all 1,044 test
batches per checkpoint. TinyStories uses entropy at twelve on 98.46%
and direct decoding otherwise. LM1B small uses random at fifteen on
80.65% and direct otherwise. Latent time divided by expected mixture
time is 1.00037 and 0.99741, respectively. These are component timings
without dispatch. The comparison has no executed schedule of its own.

| Latent minus calibration mixture | TinyStories | LM1B small |
|---|---:|---:|
| GPT-2 loss, nats/token | −0.01416 [−0.01598, −0.01236] | −0.02129 [−0.02308, −0.01949] |
| Pythia loss, nats/token | −0.01560 [−0.01739, −0.01382] | −0.02377 [−0.02570, −0.02185] |
| Batch Distinct-3, percentage points | −0.005 [−0.016, +0.007] | +0.070 [+0.060, +0.081] |
| Passages with adjacent repetition, points | −0.746 [−1.033, −0.466] | +0.419 [+0.004, +0.835] |
| Words per passage | −0.0002 [−0.0124, +0.0119] | +0.1847 [+0.1652, +0.2041] |

Intervals use 10,000 paired batch resamples with calibration held fixed.
Pool triples within each 16-passage batch, using all decoded words and
excluding cross-passage triples. This length-sensitive measure differs
from the first-80-word FP32 analysis. All six repeat totals matched
the private run summaries. On LM1B small, outputs were slightly longer
and repeated words affected more passages despite improved loss.
These checks neither test human preference nor establish equivalence.
[Reproduce the replay](reproduction/latent_quality.py).

#### Does passage length explain the repeat difference?

For each draft, compare the latent output separately with each component
of the frozen mixture. Truncate both word lists to the shorter length
before counting, then average with the same calibration weights.
No draft drops out. The cap depends on both outputs, so this is a
descriptive check. It does not simulate stopping generation early.

| Change in affected passages, percentage points | TinyStories | LM1B small |
|---|---:|---:|
| Equal word counts, original definition | −0.737 [−1.028, −0.450] | +0.424 [+0.009, +0.840] |
| First repeat by word five | −0.078 [−0.142, −0.018] | +0.479 [+0.127, +0.832] |
| First repeat later within matched words | −0.659 [−0.951, −0.372] | −0.055 [−0.321, +0.204] |
| First repeat in the unmatched suffix | −0.009 [−0.073, +0.052] | −0.005 [−0.017, +0.002] |
| Equal word counts, spaces or tabs only | −1.958 [−2.337, −1.577] | +0.037 [−0.174, +0.246] |

Positive means more affected passages under latent selection. The two
matched position rows sum to matched incidence before rounding. Adding
the suffix recovers the complete-text difference. We chose the five-word
cutoff after inspecting repeat positions. The intervals use the same
paired resamples as above and are exploratory.

The LM1B excess appears early and persists at equal lengths. The original
counter compares consecutive lowercase English word matches even across
punctuation or digits. Requiring the gap to contain only spaces or tabs
leaves no clear LM1B difference. TinyStories shows a reduction under
both definitions. Neither counter distinguishes intended repetition
from a decoding error. Keep the original metric for the pending runs.

### Adaptive width on a single GPU

**January 1, development only.** Can the same latent ranking decide
how many rows to refine after seeing the batch? The [Spark protocol](SPARK.md)
estimates an offset for each width and a shared price per second.
It can choose zero through sixteen refinements. The deployment test
charges the cost of the decision even when it chooses zero.

In a retrospective replay, fit the offsets and price on the archived
168 calibration batches per checkpoint, targeting the mean time of
latent 8/16. Select a measured path for each of the 1,044 old test batches.
Using the chosen path's original time **without charging for the new
decision**, the fastest mixture of 56 static paths at equal loss took
0.391 and 0.421 ms longer on TinyStories and 0.290 and 0.271 ms longer
on LM1B small, for GPT-2 and Pythia respectively. Even small dispatch
costs could erase the difference. A conditional replay of 10,000 paired
batch resamples, reoptimizing the 56-policy frontier in each draw,
gave 95% time margins of [0.232, 0.544] and [0.267, 0.549] ms on
TinyStories, and [0.080, 0.499] and [0.069, 0.471] ms on LM1B small.
The old timings charge no ranking cost on direct or full batches.
The prospective test charges both ranking and dispatch on every batch.

The fitted gate chose zero or twelve rows in 942 of 1,044 TinyStories
batches and 837 of 1,044 LM1B batches. It averaged 8.20 and 8.64 rows.
This suggests a diagnostic if the live rule loses. Compare a two-choice
gate to a random mixture of the same widths on fresh data and time
both end to end. Keep the current all-width test unchanged.

The budget was chosen after exploring
both eight and twelve. These point estimates establish no measured speedup.

The [CPU check](tests/check_spark.py) reproduces these estimates when
given the private optimized-v1 ZIP. It also tests the actual packaged
runtime on small models and simulated timeout handling. The new GPU
study uses separate development, calibration and test drafts. It also
checks latent 12/16 against its own calibrated and executed mixture of
37 controls. Neither result has been measured on Spark yet.

### Adaptive width results

**January 2, 2027.** Both T4 workers passed the [archive audit](tests/audit_spark.py).
**Both joint tests failed.** The fixed latent ranking at 12/16 cleared
every condition on TinyStories alone. Adaptive width cleared neither
checkpoint. The policies faced different controls and time budgets.
These results cannot rank the two treatments directly.

The [protocol](JMLR_PLAN.md#two-t4-execution-order) used 56 development
batches, 57 calibration batches and 531 new test batches per checkpoint.
Each of 59 paths saw the same 8,496 test drafts per checkpoint. FP16
graph execution charged the host decision even at zero refinements.
The adaptive count targeted the development cost of latent 8/16 and
faced 56 static alternatives. Latent 12 faced 37 untrained alternatives.
Calibration chose the executed schedules using GPT-2. The matched-time
and matched-loss columns reoptimize mixtures on test means for each
scorer. Positive gains favor the tested rule. Brackets are marginal
95% intervals from 10,000 paired batch resamples conditional on the
fitted policies, calibration and session.

| Policy and checkpoint | Scorer | Executed gain (nats/token) | Gain at matched time | Saved ms at matched loss |
|---|---|---:|---:|---:|
| Adaptive TinyStories | GPT-2 | −.01286 [−.03260, .00666] | .00944 [.00603, .01249] | .718 [.458, .947] |
| | Pythia | −.01378 [−.03376, .00598] | .00922 [.00581, .01183] | .692 [.436, .888] |
| Adaptive LM1B small | GPT-2 | −.00015 [−.00944, .00894] | −.00054 [−.00273, .00136] | −.058 [−.296, .149] |
| | Pythia | .00058 [−.00950, .01038] | −.00029 [−.00264, .00168] | −.030 [−.267, .170] |
| Latent 12 TinyStories | GPT-2 | .01802 [.01252, .02432] | .01351 [.01039, .01659] | 1.230 [.951, 1.500] |
| | Pythia | .01928 [.01375, .02561] | .01473 [.01166, .01781] | 1.298 [1.032, 1.556] |
| Latent 12 LM1B small | GPT-2 | .01258 [−.00334, .02856] | .01551 [.01293, .01811] | 1.769 [1.472, 2.070] |
| | Pythia | .01465 [−.00265, .03174] | .01722 [.01451, .01994] | 1.833 [1.540, 2.129] |

Each test required all lower bounds above zero on both checkpoints
and mean time ratios in [.98, 1.02]. The ratios in row order below
were .98334, .99880, 1.00385 and .99594. Reported pairs give the
policy first and its own executed schedule second.

| Policy and checkpoint | Mean ms | p95 ms | Pooled Distinct-3 (%) | Affected passages | Repeated pairs |
|---|---:|---:|---:|---:|---:|
| Adaptive TinyStories | 154.18 / 156.80 | 167.28 / 167.91 | 41.60 / 41.59 | 7,852 / 7,817 | 29,552 / 28,748 |
| Adaptive LM1B small | 182.14 / 182.36 | 193.10 / 186.61 | 72.22 / 72.21 | 2,189 / 2,188 | 2,458 / 2,457 |
| Latent 12 TinyStories | 166.21 / 165.57 | 168.26 / 168.99 | 41.25 / 41.35 | 7,518 / 7,590 | 21,719 / 22,107 |
| Latent 12 LM1B small | 192.61 / 193.39 | 194.05 / 206.67 | 71.92 / 71.96 | 1,713 / 1,654 | 1,884 / 1,827 |

**Schedule sensitivity.** The original bootstrap allows the share of
each component to vary. Resampling separately within components holds
the executed counts fixed. The secondary intervals below narrow most
on LM1B latent 12. The original decisions stand. Component means are
paired schedule loss minus policy loss in GPT-2 / Pythia order.

| Policy and checkpoint | First component (batches), gains | Second component (batches), gains | Fixed counts GPT-2 interval | Fixed counts Pythia interval |
|---|---|---|---:|---:|
| Adaptive TinyStories | Latent 5 (275), .11448 / .11553 | Latent 12 (256), −.14965 / −.15267 | [−.02917, .00322] | [−.03032, .00251] |
| Adaptive LM1B small | Direct (31), .22792 / .25138 | Latent 9 (500), −.01429 / −.01497 | [−.00848, .00763] | [−.00823, .00885] |
| Latent 12 TinyStories | Direct (9), .49443 / .49811 | Entropy 12 (522), .00980 / .01102 | [.01540, .02063] | [.01666, .02182] |
| Latent 12 LM1B small | Direct (122), .34646 / .37525 | Mean 12 (409), −.08701 / −.09291 | [.00943, .01572] | [.01130, .01802] |

**What did the gate learn?** TinyStories used widths 0, 5, 9 and 12
on 130, 28, 126 and 247 batches (mean 7.98). LM1B used 0, 9, 12 and
16 on 59, 386, 85 and one batch (mean 8.49). The exact outputs agreed
with the corresponding static paths. Adaptive time minus time for the
same paths was −.211 [−.354, −.069] ms on TinyStories and .130
[−.039, .301] ms on LM1B. Separate runs of each path include timing
variation. These differences cannot isolate the host decision cost.

In an exploratory replay, randomly permute the observed widths among
batches while retaining the latent ranking. The exact expectation is
the sum of each width's mean loss times its observed frequency. On
TinyStories, matching widths to batches lowered loss relative to this
expectation by .00829 [.00599, .01059] under GPT-2 and .00697
[.00480, .00916] under Pythia. On LM1B the corresponding gains were
.00143 [.00001, .00289] and .00178 [.00031, .00332]. There, the
permuted mixture exceeded the best loss at the adaptive time by
.00197 and .00208. This gap absorbed the benefit of the assignment.
Permuted static time minus adaptive time was +.206 ms on TinyStories
and −.192 ms on LM1B. The replay does not enforce equal time.

[Reproduce the numbers](reproduction/README.md#adaptive-width).
The private archive SHA-256 is
`bf12afaa9ebfd8cf76e7390929fb14931de963d52c559c2396cc59890a87ce53`.

### Does the ranking help at exactly twelve?

**Exploratory replay, January 2.** We reused the 531 test batches per
checkpoint above. Every method in the first four rows applied the same
level-12 mean correction to twelve of sixteen level-8 drafts. This
comparison fixes the amount of refinement. Ranking and routing still
take different amounts of time. The last two rows use the original
executed schedules, whose counts vary. Positive gains favor latent
ranking. The time column is latent minus control in ms per batch.

| Checkpoint and control | Time | GPT-2 gain | Pythia gain | GPT-2 with repeat check | Pythia with repeat check |
|---|---:|---:|---:|---:|---:|
| TinyStories random 12 | +.170 | .03046 | .02749 | .02883 [.02537, .03220] | .02572 [.02241, .02910] |
| TinyStories entropy 12 | −.299 | .00966 | .01086 | .00862 [.00596, .01129] | .00976 [.00712, .01239] |
| LM1B random 12 | +.040 | .02147 | .02396 | .01274 [.00936, .01603] | .01419 [.01061, .01766] |
| LM1B entropy 12 | −.851 | .02388 | .02639 | .01411 [.01091, .01729] | .01560 [.01234, .01887] |
| TinyStories executed | +.638 | .01802 | .01928 | .01692 [.01146, .02318] | .01811 [.01261, .02441] |
| LM1B executed | −.786 | .01258 | .01465 | .00445 [−.01050, .01937] | .00573 [−.01041, .02161] |

For each draft we withheld positive loss improvements if latent
selection increased adjacent repeated word pairs under either word
separator definition used at batch 32. We retained all losses and
all drafts. This sensitivity check gives no estimate of human preference.
Against entropy, latent selection increased total repeated pairs by
71 on TinyStories and 97 on LM1B. Intervals are marginal paired
95% percentiles from the same 10,000 batch draws as above.

**What changes at equal mean time?** We excluded latent 12 itself
and let the control mix the other 55 static policies, including the
18 other trained choices. We refit the best mixture for each scorer
in each test resample using the original losses. Both point estimates
per checkpoint mixed retuned full 12 with latent 9. The shares on
retuned full 12 were 99.74% on TinyStories and 90.21% on LM1B.

| Latent 12 gain over 55 alternatives at matched time | GPT-2 | Pythia |
|---|---:|---:|
| TinyStories | .00104 [−.00082, .00312] | .00093 [−.00092, .00304] |
| LM1B small | .00658 [.00484, .00805] | .00590 [.00403, .00773] |

LM1B illustrates the cost of a better ranking. At twelve, retuned full
reduced Pythia loss by .00286 [.00121, .00449] relative to latent
but took .961 [.851, 1.072] ms longer. Matching mean time required
spending some batches on a cheaper path. On TinyStories the time
difference was only .021 [−.114, .157] ms. These are interpolations
from measured paths. We did not run a new schedule or change either
joint decision. [CPU replay](reproduction/README.md#adaptive-width).

**How much extra time would erase that advantage?** We reversed the
optimization on the same 55 paths, minimizing time at the loss of
latent 12. The table gives that time minus the measured time of latent
12 in milliseconds per batch, with paired 95% intervals. Positive
values favor latent 12. Each resample can use a different mixture.

| Checkpoint | GPT-2 margin (ms) | Pythia margin (ms) |
|---|---:|---:|
| TinyStories | 0.102 [−0.080, 0.288] | 0.088 [−0.087, 0.268] |
| LM1B small | 0.789 [0.576, 0.975] | 0.647 [0.437, 0.856] |

These retrospective margins are at most 0.41% of mean batch time
at the point estimates. The original 2% timing screen alone permits
larger differences. The intervals condition on one timing session
per checkpoint and cannot establish stability across devices.

### Character retention diagnostic

**December 30, 2026.** Submitted a private two-T4 run of the
[paired diagnostic](JMLR_PLAN.md#where-do-character-names-change).
The CPU check reproduced both reference decoders on the first test
batch and checked output dimensions for 32 free drafts and three
rename pairs. GPU results are pending audit. This experiment measures
changes to names, including losses and restorations during editing.
It cannot tell whether a line of dialogue belongs to the right speaker.

Build with `python kaggle/package_tinystories.py --characters`. The
[runner](kaggle/characters.py) stores token IDs for each stage in
`controlled.npz` and `free.npz` with one manifest per worker.

### Model evaluation pilot

**December 30, 2026.** All three judges flagged every altered control
and left every clean control unflagged. They agreed on all seven severity
scores for only **9 of 58** generated excerpts with exact evidence from
all judges. Use this [pilot](JMLR_PLAN.md#model-judge-pilot) to design
the next measurement. It does not rank generators.

| Judge and reported setting | Intended field increased | Clean flagged | Exact seven-score repeats |
|---|---:|---:|---:|
| A · ChatGPT 6.2 Sol Medium | 13/14 | 0/14 | 5/8 |
| B · Claude 5.6 Sonnet Medium | 13/14 | 0/14 | 6/8 |
| C · Gemini Helium High | 14/14 | 0/14 | 5/8 |

Each judge received the same 14 clean/altered pairs, 60 generated
excerpts and eight hidden repeats under independently shuffled IDs.
The two missed targets were different character errors classified as
causal errors by A and B. All three detected both changes in each of
the other six fields. Two examples per field leave considerable uncertainty.

Mean absolute differences in severity on the 0–3 scale, over the same
58 generated excerpts, exclude the hidden repeats.

| Judges | Actor | Object | Cause | Time | Grammar | Repeat | Plot |
|---|---:|---:|---:|---:|---:|---:|---:|
| A–B | .310 | .276 | .345 | .069 | .345 | .138 | .121 |
| A–C | .379 | .310 | .345 | .103 | .259 | .190 | .086 |
| B–C | .310 | .241 | .310 | .103 | .259 | .190 | .138 |

**Exploratory threshold.** Calling any field at severity 2 or 3 a
substantial error gave stable decisions on all eight repeats for each
judge. On generated excerpts, all three flagged 41, all three cleared
six and they split on 11. On **8 of 10** complete allocation pairs,
all three flagged both versions. A shared defect can mask a successful
repair elsewhere in the story. This threshold was examined after seeing
the ratings and would make a poor primary measure of repair.

**Audit.** The operator confirmed fresh chats and first replies on
December 30. Model labels and settings were supplied retrospectively.
Exact backend versions are unverified. All 36 prompt files matched the
original packets. Of 288 responses, 89 in A required removal of paste
escapes in memory (84 trailing backslashes and 42 doubled escapes
before quotation marks). Raw files and numerical scores were preserved.
Of 925 quoted spans, 923 matched verbatim. B supplied one inexact
repetition and C one inexact speaker quotation on different allocation
drafts. We excluded those two excerpts across judges for agreement and
both affected pairs for the paired diagnostic. Including them gave 9/60
exact agreement and 10/12 pairs flagged on both sides by all three.
No control or hidden repeat was affected.

Review of the evidence also found plausible alternative readings.
For example, two judges inferred a causal contradiction when a calm
child searched for a toy. Searching without anxiety is possible.
Verbatim support alone cannot establish the correctness of a judgment.
The excerpts include related variants and one naturally identical pair.
These are descriptive counts on shared material.

Reproduce with the private inputs and
`python tests/score_judges.py results/tinystories/judges-v1 --audit-return results/tinystories/judges-v1/NCM-judge-pilot`.
The ordinary `--responses` mode stays strict. The six-system test and TPU
generations remain separate.
Further reader studies are deferred. The [earlier binary comparison](#reader-study-results)
is archived separately and supplies no labels for this pilot.

### Same-session systems test

**December 29, before the run.** Compare the nine-level editor with
long-run cleanup to the unchanged nine- and twelve-level editors, the
original full-depth NCM at temperature one, default K=6 SNCM and cached
TinyStories-33M GPT-Neo. Retain the fixed early 1.00 schedule, conditioning,
two edits and graph replay for the three edited arms. In the new arm
collapse any contiguous run of identical eligible space-prefixed word
tokens to one. Require a visible boundary after the last token and keep
the existing protected words and EOS rules. This tests a surface change.

Use 8,192 excerpts per arm and 512 single requests, split equally across
T4s. On each card select GPT-Neo precision by throughput alone over 16
calibration batches (FP32, autocast, native FP16). Rotate order by block
and reverse between cards. First seeds on card zero are 8960000 for
calibration, 8970000 for throughput and 8980000 for latency. Add 1000
on card one. Time generation through decoded text, excluding setup,
warmup and scoring. Use 128 native tokens per system. The tokenizers,
parameter counts and runtime optimizations differ.

Require the lower 95% bound on words/s relative to cached GPT-Neo
to exceed 3.5. Separately require the revised nine-level arm to pass
the [depth margins](#eight-versus-twelve-levels) versus the edited
twelve-level reference, including the 0.05 percentage point repetition
limit. Test whether it reduces repetition versus unchanged nine levels.
Use the same paired bootstrap over 16 blocks per card, 10,000 draws.
Report all six arms, pooled Distinct-3, passages affected and long-run
counts. Reserve matched reader quality for a direct blinded comparison.
Package with `python kaggle/package_tinystories.py --systems`.

**December 30 retry.** Both workers in version 1 lost the connection
while fetching SNCM stage 2. No worker archives were produced. Version 2
was queued privately on two T4s with a 2,160-second runtime cap. It
retries interrupted Hub transfers up to three times with the same pinned
revision and cache. SNCM digest checks, seeds, arms, budgets and decision
rules are unchanged. Audit both workers before drawing the [blinded
comparison sample](JMLR_PLAN.md#six-system-judge-comparison).

Kaggle accepted private [Systems v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-systems)
on two T4s with a 45-minute cap. Normalized script SHA-256
`9d18db563389305f88e8281fcfbf698231e56c83af98bfadcb511e2f51c8cc6c`.

### Six-system results

**December 30, version 2.** Both T4 archives passed the checks for
settings, seeds, calibration, timing and saved block totals. We audited
49,152 generation attempts and 3,072 separate single requests. The revised
nine-level system cleared the 3.5× speed target against cached GPT-Neo
and every automatic margin against edited twelve levels.

| System | Words/s per T4 | Mean latency (ms) | GPT-2 PPL | Repeated pairs | In long runs | Affected excerpts | Pooled Distinct-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nine, revised | 11,104 | 39.09 | 15.010 | 154 | 41 | 126 | 33.44% |
| Nine, previous | 11,115 | 37.94 | 15.043 | 683 | 570 | 352 | 33.47% |
| Twelve, edited | 6,228 | 51.35 | 14.996 | 37 | 14 | 30 | 34.30% |
| Original NCM | 6,730 | 46.73 | 19.780 | 2,560 | 18 | 2,174 | 39.33% |
| SNCM K=6 | 12,231 | 36.94 | 248.856 | 30,642 | 1,712 | 8,016 | 50.67% |
| Cached GPT-Neo | 2,432 | 603.99 | 14.183 | 78 | 4 | 72 | 46.69% |

**Against cached GPT-Neo**, the throughput ratio was **4.565×**
[4.538, 4.594] at batch 16. FP32 won the GPT-Neo calibration on card
zero and FP16 on card one. Four empty GPT-Neo outputs counted toward
generation time and had no tokens to score. Coverage was 99.95% for
GPT-Neo and 100% elsewhere. These within-session intervals compare whole
systems with different training, tokenizers and optimizations. GPT-Neo
had lower PPL and higher diversity. Revised nine missed both stretch
goals of PPL ≤14.5 and pooled Distinct-3 ≥55%. SNCM was fastest.

**Against previous nine**, the repeat rate fell from 0.0824% to 0.0186%,
a change of −0.0638 percentage points [−0.0719, −0.0558]. All 529 fewer
pairs came from the long-run count. Both versions had 113 isolated pairs.
The new rule cost 0.10% in observed throughput. It changed the surface
text without changing training or adding another model pass.

**Against edited twelve**, the revised nine-level system passed with
the following paired block estimates. A pass permits small differences.
There were still 126 affected excerpts versus 30.

| Measure | Revised nine relative to edited twelve | 95% interval |
|---|---:|---:|
| Words/s | 1.783× | 1.780–1.786 |
| Mean single-request latency | 0.761× | 0.752–0.771 |
| GPT-2 PPL | 1.0009× | 0.9987–1.0032 |
| Repeat rate, percentage points | +0.0142 | +0.0109 to +0.0175 |
| Mean block Distinct-3, percentage points | −0.743 | −0.776 to −0.708 |
| Mean words | 0.9913× | 0.9911–0.9916 |

Reproduce the block measures, intervals and decisions with
`python tests/check_depth.py --systems results/tinystories/systems-v2/blocks.npz`.
The [audit](results/tinystories/systems-v2/audit.json) also includes
pooled diversity, long runs and affected excerpts. Recomputing those
requires the private worker texts and the same command with the directory
instead of the NPZ file. The [blinded comparison](#six-system-judge-results)
below uses a fixed subsample of these outputs.

| Version 2 artifact | SHA-256 |
|---|---|
| Normalized script | `012eb425235f887c76120303b16cdbb9387a32141eefb65921dcbe5ff249c9ab` |
| Worker 0 ZIP | `9a7b70f7d4ba53c165e830cc2492367a0e3128825ee06e5e6b0d5e48122c65c4` |
| Worker 1 ZIP | `27e4d0548c2553bb7ec75071b5220f6a5cc63ac86eff096224a2180a76ca8922` |

### Six-system judge results

**December 30, 2026.** In this exploratory AI evaluation, revised nine
averaged **0.938 substantial error categories per excerpt**, compared
with **0.604 for cached GPT-Neo**. All three judges favored GPT-Neo on
average. Revised nine had fewer flagged categories than original NCM
and SNCM. These scores measure the judgments of three models. The
[human study](#reader-study-results) tested a different intervention.

We verified the [frozen draw](JMLR_PLAN.md#six-system-judge-comparison)
against both original worker archives. All 192 excerpts matched, with
162 distinct texts and no empty outputs. Each judge scored seven fields
from 0 to 3. We counted fields at severity 2 or 3, then averaged the
three counts within each excerpt. The same row offset aligns generation
blocks across systems. Different generators can tell unrelated stories
at that offset.

**Audit and sensitivity.** All 87 returned prompts matched the original
archive byte for byte. Each concatenated file contained 232 IDs in the
expected order. The packet log was blank. The operator confirmed the
assigned settings, fresh chats and unedited first replies retrospectively.
Backend versions and chat isolation cannot be verified from the files.

Strict parsing and quotation checks retained **481/696** ratings and
left **zero** complete three-judge blocks for any contrast. The estimates
below use the [pilot](#model-evaluation-pilot) paste rule on A alone.
It removed 203 trailing backslashes and 59 doubled quote escapes in
memory across 208 malformed lines. Each score prefix was byte-identical.
Ten of 2,421 quoted spans failed exact matching, excluding eight ratings
(one A, five B, two C), including two hidden repeats. This left **688/696**
ratings, including 570/576 on generated originals. No ratings were retried
or imputed in the point estimates. With only B and C, the primary
difference was +0.453 [0.109, 0.781] across all 32 blocks.

The table shows revised nine minus each comparator. Negative values
favor revised nine. Intervals use 10,000 paired block resamples within
the two T4s, conditional on these judges. The final column bounds the
full 32-block mean by assigning each missing rating zero or seven.
These bounds describe missingness alone, separate from sampling uncertainty.

| Comparator | Complete blocks | A | B | C | Pooled | 95% interval | Full-sample bounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cached GPT-Neo | 32 | +0.094 | +0.344 | +0.563 | +0.333 | +0.042 to +0.615 | +0.333 |
| Previous nine | 31 | −0.097 | −0.031 | −0.188 | −0.108 | −0.204 to −0.011 | −0.177 to −0.104 |
| Edited twelve | 30 | 0.000 | −0.129 | +0.032 | 0.000 | −0.222 to +0.222 | −0.156 to −0.010 |
| Original NCM | 32 | −0.594 | −0.563 | −0.406 | −0.521 | −0.875 to −0.156 | −0.521 |
| SNCM K=6 | 29 | −2.156 | −1.931 | −2.281 | −2.126 | −2.402 to −1.862 | −2.240 to −2.021 |

Individual estimates use each judge's own complete pairs. Pooled
estimates require all three. The secondary intervals are unadjusted.
The zero estimate against twelve leaves appreciable uncertainty.
Revised and previous nine produced identical text in 30/32 blocks.
In the 29 complete identical pairs, judges assigned seven fewer flags
to the revised label out of a net ten fewer across all complete pairs.
The labels were hidden. Rating variation on unchanged text therefore
accounts for most of that apparent advantage. Use the full generation
sample to assess repeat removal.

**Where GPT-Neo led.** In a post hoc breakdown, judges flagged character
or speaker errors in 40/96 revised ratings and 14/96 GPT-Neo ratings.
At least two judges flagged this field on 14/32 versus 5/32 excerpts.
They flagged cause and effect in 21/96 versus 7/96 ratings, though
judge A assigned just one such flag to each system. No judge assigned
a substantial repetition flag to either system in this sample.
Exact quotations can support different readings. In one revised excerpt
all three flagged a shift from a male speaker to the dog listening to
the woman. Only two also treated the dog's wishes to destroy things
and help a child as conflicting.

**Controls and consistency.** A and B each detected 14/14 alterations
in the intended field. C detected 13/14, missing one timing change.
No judge flagged a clean control. Exact agreement on all seven scores
for valid hidden repeats was 9/12, 4/11 and 6/11 for A, B and C.
All three agreed exactly on 19/186 fully rated generated originals.

Each field below gives the numerator of the substantial-error rate
with denominator **n**. The mean counts flagged categories per excerpt.
A used ChatGPT 6.2 Sol Medium, B Claude 5.6 Sonnet Medium and C Gemini
Helium High, as reported by the operator.

| Judge | System | n | Mean | Actor | Object | Cause | Time | Grammar | Repeat | Plot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Nine, revised | 32 | 0.625 | 11 | 5 | 1 | 0 | 3 | 0 | 0 |
| A | GPT-Neo | 32 | 0.531 | 5 | 5 | 1 | 1 | 3 | 0 | 2 |
| A | Nine, previous | 31 | 0.742 | 13 | 6 | 1 | 0 | 3 | 0 | 0 |
| A | Twelve, edited | 32 | 0.625 | 8 | 4 | 2 | 0 | 6 | 0 | 0 |
| A | Original NCM | 32 | 1.219 | 11 | 8 | 1 | 1 | 16 | 0 | 2 |
| A | SNCM | 32 | 2.781 | 26 | 0 | 0 | 0 | 32 | 16 | 15 |
| B | Nine, revised | 32 | 1.000 | 14 | 3 | 11 | 0 | 3 | 0 | 1 |
| B | GPT-Neo | 32 | 0.656 | 4 | 7 | 4 | 1 | 3 | 0 | 2 |
| B | Nine, previous | 32 | 1.031 | 13 | 5 | 8 | 0 | 4 | 0 | 3 |
| B | Twelve, edited | 31 | 1.161 | 11 | 6 | 11 | 1 | 6 | 0 | 1 |
| B | Original NCM | 32 | 1.562 | 13 | 12 | 8 | 2 | 12 | 0 | 3 |
| B | SNCM | 29 | 2.897 | 19 | 0 | 0 | 0 | 29 | 7 | 29 |
| C | Nine, revised | 32 | 1.188 | 15 | 7 | 9 | 1 | 4 | 0 | 2 |
| C | GPT-Neo | 32 | 0.625 | 5 | 9 | 2 | 1 | 1 | 0 | 2 |
| C | Nine, previous | 32 | 1.375 | 16 | 8 | 9 | 1 | 6 | 2 | 2 |
| C | Twelve, edited | 31 | 1.129 | 10 | 5 | 13 | 0 | 6 | 0 | 1 |
| C | Original NCM | 32 | 1.594 | 12 | 14 | 6 | 3 | 12 | 1 | 3 |
| C | SNCM | 32 | 3.469 | 25 | 2 | 0 | 0 | 32 | 22 | 30 |

Reproduce both parsing modes, response hashes and diagnostics with the
private inputs and `python tests/score_systems_judges.py results/tinystories/judges-v2 --combined results/tinystories/judges-v2/NCM-judge-systems`.
The per-packet `--responses` mode remains strict.

### Depth studies

**December 29 [three-depth results](#three-depth-results).** Nine levels
gave 1.789× the throughput of twelve. Only repetition missed its limit.
Runs of three or more identical words accounted for 558 of 678 repeated
pairs at nine levels.

The separate [reader rating pilot](READER_RATINGS.md) tests whether
independent readers can rate continuity on a five-point scale. The
packets are ready, but recruitment is deferred. There are no new reader results.

**Three-depth follow-up protocol.** Compare direct decoding
at 8, 9 and 12 levels in one session. Use the fixed early 1.00 schedule,
neighbor conditioning, two edits, cleanup and graph replay throughout.
No temperature search. The primary contrast is 9 versus 12. Repeat 8
versus 12 on the same panel and describe 8 versus 9 separately.
Keep the [previous tolerances and paired block bootstrap](#eight-versus-twelve-levels).
For each depth measure 8,192 excerpts at batch 16 and 512 separate
single requests, divided evenly across T4s. Use test seeds 8940000
through 8940255, add 1000 on the second card and 10000 for latency.
The packaging command is `python kaggle/package_tinystories.py --frontier`.
Audit both extracted workers with
`python tests/check_depth.py --frontier results/tinystories/frontier-v1`.
This study measures throughput and automatic diagnostics only.

**December 29 [matched depth results](#eight-versus-twelve-levels).**
Stopping at eight levels raised throughput 2.226× relative to twelve
under the same editing and sampling settings. GPT-2 perplexity rose
3.57% and adjacent repeated pairs increased from 31 to 875.

**December 29 [throughput audit](#what-can-we-claim-about-faster-decoding)
and [repeat analysis](#counting-repeats-and-affected-passages).**
Graph replay alone raised throughput by 19.2% on unchanged outputs.
In the separate allocation study, learned selection reduced repeated
pairs but spread them across more passages.

**December 29 [level weighting results](#level-weighting-results).**
Both 1B continuations passed the checkpoint audit at 2,560 updates.
Equal level weights helped only the first eight codes. The original
per-code objective gave lower loss on the first 80 codes and on
generated text under GPT-2.

**December 29 [two-T4 training results](#two-t4-training-results).**
Both dense generators completed 512 updates on identical windows.
The 2B generator used 76% more update time and finished 0.046 nats
per concept target below 1B. The smaller model led at a similar
elapsed time. Neither run measured generated story quality.

**December 28 [selector and decoder results](#selector-and-decoder-results).**
On 30,720 fresh drafts, penalizing unlikely neighbors recovered 38% of
the phrase diversity lost under full context and cut the repeat rate
by 62.3% versus ordinary decoding. The decoder passed. The advantage of
retraining the selector remained inconclusive under Pythia.

**December 28 [decoder test](#contextual-decoder-gpu-results).**
On 26,880 TinyStories drafts, contextual decoding cut the rate of
immediate word repeats by 71.7% at 0.49% extra generation time.
Both scorers favored it. Word-triple diversity fell. Reader preferences
remain unmeasured for this decoder.

**December 28 [scheduled refinement](#scheduled-refinement-results).**
On 53,760 drafts, concentrating refinement in fewer batches beat always
refining eight under both scorers on both checkpoints. The strongest
TinyStories control left both comparisons inconclusive. Ten of twelve
loss comparisons passed and all timing checks passed. The joint test failed.

**December 27 [refinement budgets](#refinement-budget-results).**
On 20,480 fresh drafts, refining 12 of 16 gave the largest loss
advantage over a fixed schedule on both checkpoints, as predicted.
Allowing the controls to mix different budgets across batches made
five comparisons at 4 or 8 inconclusive. The joint test failed.

**December 27 [decoder experiment](#contextual-decoding).** On 256 new
CPU drafts, using adjacent token statistics during decoding reduced
immediate word repeats from 745 to 211. GPT-2 loss fell in all 16
batches. Word-triple diversity fell too, and token selection cost
more. We prepared a separate 12-reader pilot to test whether the
changes help wording and story continuity.

**December 27 [reader study](#reader-study-results).** The learned
selector scored 49.33% against random refinement on story continuity
(95% interval 47.16–51.50%). The 35 panels supplied all 1,680 ratings.
The comparison missed the target gain. The unusually high agreement
and the preference for whichever story received refinement warrant
separate attention.

**December 26 results.** On 6,048 held-out [XSum articles](#xsum-results),
the selector gained 0.235 ROUGE-L points over the calibrated schedule.
On 15,360 [LM1B medium drafts](#lm1b-medium-training-size-results),
quadrupling the selector training set reduced loss under both scorers.
The generators stayed frozen.
In an earlier [replay](#is-the-direction-of-improvement-enough), predicting
the size of the gain beat training on a binary label in all eight comparisons.

**December 25 [break-even analysis](#when-does-selection-pay-for-itself).**
Across two checkpoints and two scorers, a fixed schedule would need
to refine 55.18–55.84% of batches to match the locally trained selector
that refines half the drafts. At the selector's generation time it
could afford about 53%. The advantage was sensitive to a few milliseconds
per batch.

**December 25 [XSum development](#xsum-development).** On 128 articles,
continuing from seven levels to nine improved ROUGE-L for 61 summaries,
lowered it for 38 and tied for 29. The [CPU rehearsal](#xsum-cpu-rehearsal)
matched all 288 intended outputs across three routing policies. On 64
development articles the temporary gain fit trailed entropy by 0.57
ROUGE-L points. Development used none of the reserved test articles.

**December 25 [LM1B size results](#lm1b-medium-results).** The frozen
small-model selector transferred to medium. On 7,040 new drafts it beat
its own time-matched fixed schedule under both scorers. Refitting on
medium improved the ranking under Pythia, but the GPT-2 interval included
zero. Five of six bounds cleared zero. The joint prediction failed.

**December 24 [transfer analysis](#why-does-transfer-fail).** On 33,280
archived drafts, a selector learned on LM1B picked the less useful half
to refine on TinyStories. In the other direction it picked the better
half, but gained too little to beat a fixed schedule at the original
time budget. Both scorers showed the same pattern in both sessions.

**December 24 reader preparation.** On [20,480 held-out drafts](#reader-preparation-results)
the frozen selector improved GPT-2 loss over random allocation at
matched time on both T4s. Both devices supplied enough eligible pairs
for the planned reader comparison. No confirmatory votes were collected.

**December 24 follow-ups.** Neither change passed its full test. On
19,200 drafts, [repeat-aware selection](#allocation-results) removed
960 repeated pairs but left 143 more passages affected. On 11,520
other drafts, [token distillation](#distillation-results) improved both
losses at matched time but added 5,331 repeated pairs. Keep the original
selector and fixed strength as the automatic baseline.
On 8,960 fresh drafts, [weighting repeat errors](#repeat-weighted-distillation-results)
removed 2,065 of the equally trained student's 3,843 excess repeated
pairs. It still added 1,778 pairs relative to the original selector.

**December 24 strength results.** [Fixed scaling](#refinement-strength-results)
reduced GPT-2 and Pythia loss on both T4s and removed 1,511 repeated
word pairs across 19,200 drafts. Throughput was essentially unchanged.
Trigram diversity fell slightly. Adapting the strength to each draft
showed no clear further benefit. The reader comparison keeps its original
settings.

**December 23 local audit.** The [compact selector](#compact-selector-replay)
uses 769 features instead of 1,153. Both automatic scorers favored it on
average in two archives from each corpus. Four of eight intervals included
zero. A [scaled final pass](#where-do-repeated-words-enter) reduced
adjacent word repeats from 61 to 48 on 64 fresh TinyStories drafts.
The reader comparison keeps the original fit and refinement strength.

**December 23 preference replay.** [Training on Qwen scores](#preference-prediction-results)
improved Qwen's own score on TinyStories only. Both loss measures
worsened on both corpora. The judge gave a stable decision on 15 of
48 pilot pairs and agreed with readers on eight of those 15. The
[fresh comparison](#fresh-reader-comparison) keeps the GPT-2 fit.

**December 23 replication.** [Training on 4,096 pairs](#smaller-fit-results)
per corpus passed all 12 loss comparisons on fresh drafts at matched
time. Both automatic scorers favored the learned selector. Diversity
declined slightly and the blinded Qwen test found no clear preference
over entropy. [Rebuild the main table](reproduction/README.md)
from the per-batch measurements on CPU.

**December 22 reader pilot.** Three blinded readers gave entropy a
[47.9% continuity score](#blinded-reader-pilot) against random selection
on 48 differing pairs from the earlier edited model. The estimated
score across all 1,536 drafts was 49.0% (approximate 95% interval
44.2–53.8%). The pilot found no clear advantage for either policy.
Readers often preferred the refined excerpt regardless of which policy
selected it. The [main study](#reader-study-results) tested the learned rule separately.

**December 22 follow-up.** The [new protocol](#smaller-fit-and-blinded-model-comparison)
tested a smaller local fit on fresh drafts. A blinded 4B language model
also compared the learned and entropy policies in both orders.

**December 22 independent scoring.** [Pythia-410M](#pythia-results)
favored the locally fitted selector over all three controls on both
models. Relative to the original fixed mixture, mean loss fell by
0.01924 nats/token on TinyStories and 0.01959 on LM1B. We rescored
the same drafts. Human preference remains open.

**December 22 transfer check.** [Moving a fitted selector between models](#cross-corpus-results)
lost to the fixed mixture in both directions under GPT-2. Fitting on
4,096 local pairs retained 84% of the full gain on TinyStories and 79%
on LM1B in an exploratory replay under GPT-2.

**December 22 gain study.** [Predicting the benefit of a pass](#gain-prediction-results)
beat random allocation, entropy and the calibrated fixed mixture on
both released models. The largest change was on LM1B, where entropy
alone again lost to the mixture. We fit a separate predictor per
corpus using GPT-2 labels. The result concerns predictability under
that same scorer. Human preference remains open.

**December 22 repeat.** On the released TinyStories checkpoint,
[selective level twelve](#transfer-repeat-results) beat both random
selection and a calibrated fixed mixture on fresh drafts. On LM1B it
missed both tests. At level nine the [earlier result](#transfer-timing-results)
replicated on both models. Entropy beat random selection but lost to the
fixed mixture.

On 8,192 held-out drafts from our edited model, [selective level nine](#level-nine-results)
reduced mean GPT-2 loss by 0.00495 nats per token versus random selection
and 0.00672 versus a fixed mix. Both gains passed the planned test.
It generated 7.45% more words per second than selective level twelve
but had 754 repeated word pairs versus 353. The earlier [repeat](#repeat-results)
at level twelve missed its statistical criterion.
[Carrying four slots](#memory-results) raised two-name recall from
71.6% to 96.2% without a clear generation gain. Keep uncalibrated direct
NCM as the speed default. Reader preference remains unknown.

[JMLR research plan](JMLR_PLAN.md) · [Publication assessment](#what-can-we-claim-about-faster-decoding) · [Role memory](#does-memory-across-levels-preserve-character-roles) · [Calibration results](#calibration-results) · [Sweep results](#temperature-sweep-results) · [Length audit](#what-explains-the-original-gap) · [Direct results](#direct-decoding-results)
· [CUDA graph controls](#cuda-graph-replay-and-concept-sampling)
· [Earlier head-to-head](#head-to-head-with-tinystories-sncm)
· [Short report](TINYSTORIES_REPORT.md)

The Git repository includes selected summaries, audits and shuffled review samples. Full run folders, generated Kaggle scripts, trained checkpoints and older trial logs remain in the local archive. Kaggle links require access to the private notebooks.

## Eight versus twelve levels

The earlier 2.11× ratio compares two complete systems. How much of that
difference survives when both use the same decoder? We fixed the
following comparisons before running the experiment.

1. **Primary depth comparison.** Both depths use the released generator,
   half-strength conditioning at widths 8 and 16, temperature 1 at those
   widths and the same rising schedule thereafter. Both decode directly,
   apply two passes of the frozen editor at threshold 0.60 and collapse
   isolated duplicates. Both use FP16 autocast and CUDA graphs. The job
   checks the first eight latent states on a common probe and verifies
   every captured graph against eager execution before timing it.
2. **Secondary tuned comparison.** On 2,048 independent calibration
   excerpts per configuration, search the same eight schedules per depth.
   Relative to the fixed twelve-level calibration run, require at least
   99% score coverage, mean length within 2%, at most a 1 percentage point
   drop in Distinct-3 and at most a 0.05 percentage point rise in repeats.
   Among eligible settings choose the lowest GPT-2 perplexity, breaking
   ties by grid order. Freeze both choices before testing. If a depth
   has no eligible setting, report failure and retain its fixed setting.
   Report identical choices once if the two comparisons coincide.
3. **System reference.** Also run the original twelve-level sampler at
   temperature 1 without conditioning, edits or cleanup. Its ratio to the
   fixed eight-level system still combines multiple changes.

Each test configuration generates 8,192 excerpts in batches of 16 and
512 separate single requests for latency. Each card runs every system on
paired seeds. Reverse the order between cards and adjacent blocks and
rotate the starting system. Time generation through text decoding after
warmup, excluding capture and scoring. Report words and samples per
second, mean single-request latency and results by card.

Average Distinct-3 within blocks of 256 excerpts so that resampling never
duplicates a block's vocabulary inside a diversity calculation. This
differs from earlier pooled Distinct-3. Count identical consecutive words
separated only by spaces or tabs per adjacent word pair. Pool GPT-2 loss
by scored token before exponentiating. Resample 16 paired blocks per card
10,000 times within card and report marginal percentile 95% intervals.

For eight versus twelve, require the lower words/s ratio bound above 1,
the upper perplexity ratio bound at most 1.03, both length ratio bounds
inside [0.98, 1.02], the lower diversity difference bound at least −0.01,
the upper repeat difference bound at most 0.0005 and observed scoring
coverage of at least 99% on both. These are engineering tolerances for
automatic measures. They cannot establish equal reader preference.

### Matched depth results

**December 29, version 1.** Both T4 archives passed the settings, seed,
scoring coverage and block checks. The audit rebuilt all 16 calibration
summaries from individual rows and recovered the choices saved by both
workers. Six of eight twelve-level schedules qualified. The fixed one
had the lowest eligible perplexity. **No eight-level schedule qualified.**
Even its lowest calibration repeat rate (0.1012%) exceeded the limit
of 0.0567% (0.0067% plus 0.05 percentage points). The fallback reused
the fixed settings. There is no second tuned result.

| Held-out measure | Eight edited | Twelve edited | Original twelve |
|---|---:|---:|---:|
| Words/s per T4, batch 16 | 12,775 | 5,738 | 6,186 |
| Words/s on each T4 | 12,732 / 12,818 | 5,624 / 5,857 | 6,081 / 6,295 |
| Excerpts/s per T4 | 125.30 | 55.62 | 59.58 |
| Single request (ms) | 35.35 | 54.02 | 49.14 |
| Mean words | 101.96 | 103.17 | 103.83 |
| GPT-2 perplexity | 15.487 | 14.953 | 19.779 |
| Scored excerpts | 8,192 | 8,192 | 8,192 |
| Repeats / adjacent pairs | 875 / 827,026 | 31 / 836,991 | 2,637 / 842,361 |
| Mean block Distinct-3 | 66.38% | 67.29% | 71.06% |

| Eight relative to twelve, both edited | Estimate (95% interval) | Prespecified check |
|---|---:|---|
| Words/s ratio | 2.226 (2.220–2.233) | Pass |
| Excerpts/s ratio | 2.253 (2.246–2.260) | Descriptive |
| Single-request time ratio | 0.6544 (0.6539–0.6548) | Descriptive |
| Mean length ratio | 0.9882 (0.9879–0.9885) | Pass |
| Perplexity ratio | 1.0357 (1.0326–1.0388) | Fail |
| Repeat difference, percentage points | +0.1021 (+0.0908 to +0.1134) | Fail |
| Distinct-3 difference, percentage points | −0.910 (−0.970 to −0.851) | Pass |

The last four levels account for a substantial time cost in this
configuration. Removing them failed the joint quality criterion.
The choice of reference even reverses the direction of the perplexity
and repetition differences. Against the original unedited sampler in
this session, the eight-level system improved both and generated 2.065×
as many words/s (2.059–2.071) with 4.67 percentage points less block
diversity. This separate system comparison changes several settings.

The [audit](results/tinystories/depth-v1/audit.json) and
[block totals](results/tinystories/depth-v1/blocks.npz) contain no text.
Run `python tests/check_depth.py results/tinystories/depth-v1/blocks.npz`
to reproduce the schedule selection, estimates, intervals and decisions
on CPU. Each calibration and test array stores card by block totals in
the order returned by `kaggle/depth.py::block_totals`. Latency arrays
store mean seconds per request by card and block.

### Three-depth results

**December 29, version 1.** The fresh panel used the same editor and
fixed sampling settings across depths. All 8,192 texts per depth
contributed to GPT-2 scoring. Latency is the mean of 512 separate
single requests per depth. Throughput is per T4 at batch size 16.

| Levels | Words/s | Latency (ms) | GPT-2 PPL | Repeated pairs | Block Distinct-3 | Mean words |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 13,274 | 33.82 | 15.497 | 896 / 826,894 | 66.67% | 101.94 |
| 9 | 10,787 | 37.88 | 15.062 | 678 / 829,398 | 66.87% | 102.24 |
| 12 | 6,030 | 51.29 | 15.039 | 46 / 836,237 | 67.58% | 103.08 |

For **nine versus twelve**, the throughput ratio was 1.789 (paired
95% interval 1.786–1.792). The perplexity ratio of 1.0015
(0.99995–1.00302), length ratio of 0.9919 (0.9916–0.9922) and
Distinct-3 difference of −0.717 percentage points (−0.763 to −0.674)
passed. Repetition increased by 0.0762 percentage points
(0.0670–0.0851), above the 0.05 allowance. **Neither exit passed all
checks.** Eight versus twelve gave 2.201× throughput (2.197–2.205)
and again missed the perplexity and repetition limits. Descriptively,
eight generated 1.231× as many words/s as nine (1.229–1.233).

After the test we counted repeated pairs inside runs of three or more
identical words. They accounted for 751/896, 558/678 and 8/46 pairs
at eight, nine and twelve levels respectively. The existing cleanup
only collapses isolated token pairs. A future test could target longer
runs while preserving intentional repetition. Any new rule needs fresh
seeds and the same tolerances.

Reproduce the [audit](results/tinystories/frontier-v1/audit.json) with
`python tests/check_depth.py --frontier results/tinystories/frontier-v1/blocks.npz`.
The [block totals](results/tinystories/frontier-v1/blocks.npz) add a
ninth column for pairs in longer runs. The preset decisions use only
the original eight columns and latency measurements.

Build with `python kaggle/package_tinystories.py --depth`. After extracting
the two private archives into separate worker folders, run
`python tests/check_depth.py results/tinystories/depth-v1` to reconstruct
the selection, check settings and pairing, and compute the contrasts.

## What can we claim about faster decoding?

**December 21, exploratory analysis of the completed calibration run.**
With CUDA graphs on both sides, the eight-level direct system with cleanup
generated 13,083 words/s per T4 at batch 16 versus 6,207 for the original
12-level NCM. The [throughput ratio](results/tinystories/calibration-v1/pooled.json)
was 2.11× (95% batch bootstrap interval 2.10–2.12). Depth, sampling,
neighbor prediction, editing and cleanup changed together. The 5.49×
ratio against GPT-Neo also includes differences in runtime, model size,
tokenization and training. Neither comparison establishes equal story quality.

**December 29 timing audit.** I checked the settings, passage counts,
batch timings and paired intervals against the archived worker files.
These comparisons use 128 warmed batches of 16 per setting, split equally
between two T4s. The first comparison reproduced the text, native token
counts and end flags for all 2,048 excerpts. The others changed the text.

| Within-session change | Mean ms per batch, before → after | Throughput ratio (95% interval) | Repeated pairs, before → after |
|---|---:|---:|---:|
| [Replay 1](results/tinystories/replay-v1/pooled.json), eager to graph at eight levels | 212.20 → 178.00 | 1.192 (1.187–1.198) | 109 → 109 |
| Replay 1, nine to eight levels with the mean pass | 205.90 → 178.00 | 1.156 (1.151–1.160) | 41 → 109 |
| Replay 1, two edits to one with the mean pass | 178.00 → 162.84 | 1.090 (1.087–1.093) | 109 → 207 |
| Replay 1, omit the mean pass at eight levels | 178.00 → 121.89 | 1.451 (1.446–1.455) | 109 → 827 |
| [Replay 2](results/tinystories/replay-v2/pooled.json), omit the same pass | 170.20 → 123.17 | 1.373 (1.368–1.377) | 108 → 880 |
| [Calibration](results/tinystories/calibration-v1/pooled.json), twelve levels to eight with edits and cleanup | 267.87 → 124.75 | 2.108 (2.100–2.116) | 631 → 244 |

The last row compares complete systems. Both already used graph replay.
The direct sampler processed 2.147 times as many batches per second
and produced 0.982 times as many words per passage. Multiplying these
factors before rounding gives the 2.108 throughput ratio. Distinct-3
fell from 52.01% to 45.93%.

Two other settings in the same calibration session help locate the
time savings. Eight levels with early neighbor conditioning, rising
temperatures, the mean pass and two edits took 175.59 ms. Omitting
the mean and adding cleanup took 124.81 ms. Changing only the first
two predicted temperatures to one yielded the final 124.75 ms.
The other five stayed at 0.60, 0.65, 0.70, 0.75 and 0.80. The
twelve-level baseline used temperature one throughout. These steps
change multiple operations. Adding the individual savings measured
in earlier sessions would double-count some changes.

**Does the diversity gap persist past the opening?** I recounted the raw
texts for these three systems and verified the [length audit](results/tinystories/calibration-v1/length-audit.json)
for full excerpts, words 1–80 and words 21–80. The table uses words 21–80
of 2,016 excerpts per system that reached 80 words. Each row accounts for
116,928 word triples. Count the first occurrence of a triple in the corpus
once, its first use in each additional passage once, and any further uses
in the same passage as local repeats.

| System | Unique triples | Reuse across passages | Local repeats | Distinct-3 |
|---|---:|---:|---:|---:|
| Direct NCM, early 1.00 | 63,586 | 51,421 | 1,921 | 54.38% |
| Original NCM | 70,769 | 45,051 | 1,108 | 60.52% |
| Cached GPT-Neo | 80,786 | 34,915 | 1,227 | 69.09% |

Of the 17,200 fewer unique triples for direct NCM versus GPT-Neo, 16,506
(96.0%) correspond to additional reuse across passages. The share is
95.7% on full excerpts. These counts describe wording. They cannot
identify a cause or quantify plot diversity.

**Does every draft benefit from refinement?** In the earlier
[replay v2 study](#direct-decoding-results), I matched 2,048 unfiltered
direct and refined excerpts by worker, seed and batch index. The two
eight-level configurations differed only in the final mean pass. Both
used two edits and the earlier temperature schedule. Comparing each
excerpt's GPT-2 negative log likelihood divided by its scored token count,
refinement lowered this score for 1,222 excerpts, raised it for 790 and
tied for 36. The two workers had 610 and 612 improvements respectively.
This exploratory comparison measures predictability. The later pilot
tested whether those gains were predictable in advance.

**Motivation.** [NCM Appendix H](https://arxiv.org/html/2610.14162)
already illustrates how changing early codes can change characters.
Test whether a measure of uncertainty at an intermediate level predicts
which drafts benefit from further decoding. Freeze the decision rule on
development data. Compare it with fixed depths and random continuation
at the same average generation time on fresh stories and a second corpus.
Measure blinded reader judgments of continuity alongside phrase reuse.
The [memory results](#memory-results) are a separate test under the
original protocol.

## Adaptive refinement pilot

**Protocol fixed before submission, December 21.** Use the frozen direct
model without slots or calibration. Draw one eight-level latent per
passage. Save all eight levels of codes. Decode the latent both directly
and after one level-12 mean pass. Both paths use temperatures 1.00 at
widths 8 and 16, the same later schedule, two edits at 0.60 and duplicate
cleanup. Before drawing width 64, record mean categorical entropy and
the negative mean gap between the two highest temperature-scaled logits.
Neither score uses the sampled width-64 codes, decoded text or GPT-2.

* Use 128 batches of 16 per T4. Seeds 25000–25127 are development and
  25128–25255 are confirmation. Audit seven-level prefixes across splits.
  A collision invalidates the independent confirmation claim.
* **Primary rule.** Refine the eight highest-entropy drafts per batch,
  breaking ties by earlier index. Compare against the expected score
  of eight uniformly selected drafts. Check the margin rule separately.
  Include always direct, always refined, a seeded random draw and the
  best eight choices in hindsight. Hindsight is an upper bound only.
* **Primary pilot measure.** Compute direct minus refined GPT-2 negative
  log likelihood per scored token for each draft. Multiply that difference
  by the selection indicator minus 0.5, then average over drafts. Positive
  means the selector beats expected random allocation. Report unscored
  pairs separately and omit both members from the paired mean. Resample
  whole batches within each split 10,000 times for a 95% percentile
  interval. Also report token-weighted perplexity, repeats, matched-length
  Distinct-3 and gains by uncertainty quartile.
* Advance to conditional timing only if the primary effect is positive
  on development and its confirmation interval excludes zero in the
  same direction. A margin-only signal requires a new confirmation.
  Offline selection measures equal pass counts. It cannot establish
  latency, throughput or human preference.

Build with `python kaggle/package_tinystories.py --adaptive`. Check the
sampler with `python tests/check_adaptive.py` and pass the extracted
run folder to the same command for analysis.

[Private Kaggle version 1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-adaptive)
uses two T4s with a one-hour limit. Paid scaling was off. The downloaded
source matched the local bundle, with SHA-256 after normalizing line endings
`feb75920503534d8fbd3f17bc924d466be081dce146c60c9fd1dd828c1f9ee28`.

### Pilot results

Both archives passed the audit. All 4,096 seven-level prefixes were
unique, with no unscored pairs. The primary advantage over expected
random selection was **0.00696** nats per token on development (95%
batch interval 0.00447–0.00952) and **0.01034** on confirmation
(0.00763–0.01314). Refining every draft reduced the mean score by
0.03522 relative to refining none on confirmation. Entropy captured
79.4% of that reduction with half as many final passes. The remaining
seven sampled levels, codec and editor still cost the same.

| Confirmation policy | Refined per 16 | Gain over expected random, nats/token | GPT-2 PPL | Distinct-3 at 80 | Space repeats |
|---|---:|---:|---:|---:|---:|
| Direct | 0 | −0.01761 | 15.427 | 45.66% | 240 |
| Seeded random draw | 8 | +0.00194 | 15.135 | 46.02% | 139 |
| Logit gap | 8 | +0.00776 | 15.052 | 46.01% | 105 |
| Entropy | 8 | +0.01034 | 15.014 | 46.06% | 100 |
| Hindsight only | 8 | +0.04505 | 14.500 | 45.69% | 95 |
| Always refined | 16 | +0.01761 | 14.905 | 46.26% | 35 |

The random row is one draw. The gain column compares with the exact
average over all random allocations, weighting each passage equally.
PPL weights tokens. Both paths reached 80 words on 2,047 confirmation
drafts. Within batches, the mean improvement from refinement fell from
0.0596 to 0.0522, 0.0164 and 0.0126 across entropy quartiles from high
to low. The same ordering held on development. Even the lowest group
benefited on average. The selector captured 23% of the advantage available
with hindsight at eight passes. This clears the timing criterion only.

### Conditional execution protocol

**Frozen before submission.** Use [actual routing](kaggle/routing.py)
on seeds 29000–29127, reversing policy order across two T4s. At batch
16, gather only selected latent rows, refine them together and restore
their order before decoding. Verify CUDA graph outputs and decisions
against eager execution. Include grouping, synchronization, text decoding
and the decision in timings. Measure capture separately. Report any
text differences from full-batch reference branches.

Compare entropy with random selection of eight and with a top-two
probability gap inspired by CALM. Also time direct, always refined and
random selection of 9, 10, 12 and 14. For a time comparison, use the
first 16 batches per GPU to choose the random setting closest in mean
batch time to entropy. Report actual time differences and paired score
differences on the remaining 48 batches per GPU. Treat a time gap above
2% as a failed match. This tolerance is an internal study choice.
Measure single-request latency separately in eager mode on seeds
30000–30127. At batch one use the development median entropy
(0.32595855) or a fair coin. Report the observed fraction refined.

### Conditional execution results

[Kaggle routing v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-routing)
completed on two T4s. The downloaded script matched the private submission
after normalizing line endings (SHA-256
`2a3bc09e2ade5a56d8b59fa659e537353452ebfeabbd4961910bb86ed7f7e47d`).
Archive integrity checks passed. The [audit](tests/check_routing.py)
checked settings, checkpoint hashes, decision counts, seed order, timings and agreement of texts before
and after scoring. All 2,048 passages per policy had GPT-2 scores.

**Time match.** Over the first 16 batches per GPU, mean batch times were
133.50 ms for entropy and 132.84, 135.60, 138.11, 143.17 and 149.52 ms
for random selection of 8, 9, 10, 12 and 14 respectively. This selected
random eight for both comparisons. On the remaining 96 batches, entropy
took 133.98 ms versus 133.23 ms, **0.56% longer** (95% interval
0.40–0.73%). The difference was +1.46% on one GPU and −0.30% on the other.

**Held-out results.** Each row covers the same 1,536 draft indices.
Entropy reduced mean per-passage GPT-2 negative log likelihood by
**0.00876 nats/token** relative to random eight (95% interval
0.00396–0.01331). The reductions were 0.00689 and 0.01063 on the two
GPUs. The estimate against the probability gap was −0.00007
(−0.00241 to 0.00228). Neither uncertainty score has a clear advantage
over the other. Intervals use 10,000 paired bootstrap draws of whole
batches within each GPU. They describe variability within this session.

| Policy | Words/s per T4 | Median / p95 ms | GPT-2 PPL | Distinct-3 at 80 | Space repeats | Text differences |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 14,634 | 112.30 / 114.94 | 15.604 | 48.60% | 163 | — |
| Random 8 | 12,289 | 132.90 / 136.78 | 15.318 | 48.95% | 89 | 0 |
| Entropy 8 | 12,236 | 134.22 / 136.01 | 15.193 | 49.02% | 65 | 4 |
| Probability gap 8 | 12,200 | 134.24 / 136.03 | 15.191 | 49.01% | 74 | 4 |
| Random 9 | 12,036 | 135.42 / 139.36 | 15.279 | 49.00% | 73 | 0 |
| Random 10 | 11,843 | 139.53 / 142.38 | 15.237 | 49.04% | 70 | 1 |
| Random 12 | 11,412 | 142.83 / 149.84 | 15.168 | 49.09% | 54 | 1 |
| Random 14 | 10,936 | 150.78 / 158.17 | 15.111 | 49.20% | 41 | 0 |
| Always refined | 10,616 | 154.69 / 156.62 | 15.033 | 49.33% | 21 | — |

Entropy captured 72.6% of the per-passage predictability improvement
from always refining. It generated 15.3% more words/s than always
refining (15.0–15.5%) and 16.4% fewer than direct. Adjacent repeated
words declined relative to random eight, while the count of passages
repeating a six-word phrase rose from 45 to 49. All 1,536 indices reached
80 words under every policy. Distinct-3 depends on corpus size. Over
the full 2,048 drafts, 2,047 qualified and entropy scored 46.15% versus
46.11% for random eight.

Text differences compare each actual output with the direct or fully
refined output for its seed, index and decision. A partial batch can
change decoded words. All differences stayed in the primary analysis.
Excluding four mismatches in a sensitivity check left a gain of 0.00809
nats/token over random eight (0.00332–0.01269). Entropy made different
decisions from random on 748 drafts and from the probability gap on 224.
The resulting texts matched on 795 and 1,312 drafts respectively.

The separate CUDA graph check matched eager execution for each policy
on the verification seeds. Graph capture for entropy took 0.69 s per
GPU, with a peak of 835 MiB allocated by PyTorch during measurement.
Capture ranged from 0.62 to 6.78 s across policies. Timings include
conversion to text and exclude setup and external GPT-2 evaluation.

| Single request, eager | Refined / 128 | Median ms | p95 ms |
|---|---:|---:|---:|
| Direct | 0 | 134.70 | 150.58 |
| Fair coin | 60 | 145.38 | 161.42 |
| Entropy threshold | 75 | 147.44 | 154.57 |
| Always refined | 128 | 153.51 | 162.41 |

Single requests reproduced the chosen reference texts exactly. The
development threshold selected 58.6% of requests. These are latency
measurements only. Batch-one passages received no GPT-2 scores.

### Blinded reader pilot

**December 22, first timing session only.** We compared entropy with
time-matched random selection on the edited TinyStories model. Each
policy refined eight drafts per batch of 16. Of 1,536 held-out drafts,
795 gave identical texts and received half credit automatically. We
sampled 48 of the other 741 uniformly without replacement (seed
20261222). Three readers assessed the same pairs in independently
shuffled packets with randomized A/B placement. They judged continuity
of characters, objects, actions and consequences and could tie or skip.

The coordinator confirmed three independent human readers, no AI
assistance and permission to use the ratings. We received typed answers
for all 144 items, with zero skips or blanks. We verified packet order,
both excerpts and the private mappings against the generation records.
Matching by excerpt text independently reproduced the counts. We used
the explicit choices as returned. Optional explanations sometimes
misdescribed an excerpt, so we did not use them as factual error labels.
Individual responses, notes and assignment keys stay private.

**Planned comparison.** Readers chose entropy 48 times, random 54 times
and tied 42 times (29.2%). We averaged the three scores on each pair,
giving entropy 1 for a win, 0.5 for a tie and 0 for a loss.

| Population | Entropy score | Approximate 95% interval |
|---|---:|---:|
| Differing texts, 48 sampled from 741 | 47.92% | 37.89–57.94% |
| All 1,536 drafts, including automatic ties | 48.99% | 44.16–53.83% |

The 48 pair means, in order from 0 to 1 in steps of 1/6, had counts
`12, 3, 7, 5, 6, 8, 7`. Their sample variance was 0.13431. The first
interval uses the sample mean ± 1.96 times `sqrt(variance × (1/48 − 1/741))`.
For the second row apply `(795 × 0.5 + 741 × score) / 1536` to the
estimate and both limits. These intervals describe sampling pairs
within this run with these three readers. They exclude uncertainty
across readers and sessions. Both include 50%. The earlier GPT-2 gain
of 0.00876 nats/token did not establish a human continuity advantage.

**Agreement.** All three readers agreed on 22 of 48 pairs, including
three unanimous ties. Five pairs drew votes for both policies. On the
other 21 pairs, readers split between a tie and a single policy.
Exact agreement was 90 of 144 reader-to-reader comparisons (62.5%).
Individual tie counts ranged from 4 to 22 out of 48. Use common
practice examples to clarify the tie option before confirmation.

**Exploratory finding after unblinding.** On each sampled pair, only
one policy refined the draft. Reorienting the same ratings toward that
version shows why the allocation question matters.

| Policy that refined | Pairs | Refined wins | Ties | Direct wins | Refined score |
|---|---:|---:|---:|---:|---:|
| Entropy | 23 | 33 | 23 | 13 | 64.49% |
| Random | 25 | 41 | 19 | 15 | 67.33% |
| Both groups combined | 48 | 74 | 42 | 28 | 65.97% |

Readers often preferred refinement even on drafts entropy skipped.
The two groups contain different drafts. This analysis cannot establish
an advantage for always refining at matched time or generalize to drafts
where the policies produced identical text. Test the learned selector
on fresh outputs using the [study size estimates](JMLR_PLAN.md#sizing-the-confirmatory-study).

### Independent timing repeat

**Fixed before submission.** Repeat all routing policies with seeds
33000–33127, adding 1,000 for batch one. Swap the order on each worker.
Use the same calibration split, 2% time tolerance and paired analysis.
Report entropy against random eight even if another budget wins the
timing match. Seek a positive lower 95% bound on the held-out gain
against the selected random policy and positive estimates on both T4s.
Treat the probability gap as a competing selector.

Add three fixed policies at batch 16. Decode after nine or ten sampled
levels without refinement, or after seven levels with one mean pass
on every draft. Keep the temperature schedule, early conditioning,
editor and cleanup unchanged. Compare speed, GPT-2 loss and diversity.
Flag a fixed policy that takes less time and has lower loss. Depth changes
the sampled latent, so only the eight-level paths have exact branch
references. This repeat tests a frozen model in a separate session.
Human preference and transfer are still open.

[Kaggle repeat v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-routing-repeat)
was submitted privately with a one-hour cap and two T4s. The downloaded
source matched the bundle (normalized SHA-256
`a13b93e95a0a9342723d5fa7b2b3e0ef71c153b825de923662c0ad471cf669e6`).

Package with `python kaggle/package_tinystories.py --routing` or
`--routing-repeat`. Run `python tests/check_routing.py` for the CPU
tests. Pass the folder containing the two extracted worker directories
to the same command to audit and write `analysis.json`.

### Repeat results

**The repeat missed its confirmation criterion.** Both worker archives
passed integrity and configuration checks. All 2,048 outputs per policy
received GPT-2 scores. The calibration batches again selected random
eight (140.48 ms against 140.98 for entropy). The held-out 96 batches
covered 1,536 draft indices. Entropy took 1.35% longer (95% interval
1.04–1.67%), within the pooled 2% limit. Individual GPU differences
were +0.64% and +2.14%.

The mean per-passage gain was **0.00425 nats/token** (95% interval
**−0.00055 to 0.00892**), with worker estimates 0.00479 and 0.00371.
Entropy and random eight produced identical texts at 764 indices.
Eleven entropy outputs and eight random outputs differed from their
chosen full-batch branches. Excluding the 12 affected indices left
0.00441 (−0.00039 to 0.00905). The gain over the probability gap was
0.00033 (−0.00204 to 0.00266). Intervals use the same paired batch
bootstrap as the first run. The calibration rows stay out of the test.

| Policy | Mean ms | Median / p95 ms | Words/s per T4 | GPT-2 PPL | Distinct-3 at 80 | Space repeats |
|---|---:|---:|---:|---:|---:|---:|
| Direct 8 | 115.87 | 116.38 / 122.37 | 14,074 | 15.378 | 48.37% | 115 |
| Random 8 | 140.62 | 139.54 / 149.86 | 11,646 | 15.101 | 48.71% | 67 |
| Entropy 8 | 142.52 | 141.76 / 151.66 | 11,503 | 15.045 | 48.68% | 39 |
| Probability gap 8 | 142.96 | 141.44 / 148.90 | 11,466 | 15.049 | 48.72% | 39 |
| Random 9 | 146.85 | 145.99 / 155.64 | 11,156 | 15.065 | 48.75% | 55 |
| Random 10 | 149.04 | 148.77 / 157.49 | 10,998 | 15.028 | 48.77% | 47 |
| Random 12 | 153.61 | 155.06 / 160.34 | 10,684 | 14.949 | 48.86% | 36 |
| Random 14 | 159.92 | 159.97 / 163.26 | 10,271 | 14.890 | 48.91% | 23 |
| Refine all at 8 | 163.68 | 163.67 / 168.97 | 10,046 | 14.823 | 49.01% | 15 |
| Direct 9 | 146.59 | 146.37 / 149.88 | 11,159 | 14.939 | 48.55% | 105 |
| Direct 10 | 177.46 | 177.49 / 181.78 | 9,234 | 14.753 | 48.67% | 82 |
| Refine all at 7 | 138.50 | 139.66 / 142.44 | 11,832 | 15.377 | 49.01% | 95 |

Distinct-3 uses 1,535 shared indices reaching 80 words. Entropy
retained 60.5% of the full pass's mean loss reduction and produced
14.5% more words/s than full refinement, 18.3% fewer than direct eight.
No fixed policy was both faster and lower in mean passage loss than
entropy across the two devices. Direct nine reduced loss by 0.00645
at a 2.85% time premium. On worker 0 alone it took less time than entropy.
Entropy graph capture took 0.68–0.69 s and peak allocated memory reached
862.5 MiB. For 128 single requests the threshold selected 65. Median / p95
latencies in ms were 131.57 / 141.00 direct, 140.62 / 166.57 random,
143.97 / 157.51 entropy and 150.01 / 160.08 fully refined. All single
outputs matched their branches.

**Why was the effect smaller?** As a diagnostic, apply each observed
mask offline to the full-batch reference scores. Refinement reduced
loss by 0.05524 on selected and 0.02100 on skipped drafts in session
one. In the repeat those reductions were 0.04532 and 0.02960. The two
groups benefited more similarly. The random masks scored within 0.00035
of their expectation in both runs. Against the exact expectation of
random allocation, the entropy mask gained 0.00856 (0.00565–0.01141)
and 0.00393 (0.00084–0.00696) respectively. This secondary calculation
diagnoses selection on fixed branches. The executed comparison above
remains the decision test.

### Level nine study

**Fixed before submission.** The ninth level has 76 positions. A mean
pass there may be cheaper than a mean pass at level twelve with 128.
Use the same eight-level draft, entropy score, two edits and cleanup.
Compute the level-nine posterior mean at temperature 1.00 for the eight
most uncertain rows. Compare with eight random rows, all rows, direct
eight, sampled direct nine and the three corresponding level-twelve
mean policies. Use batch 16. Recheck the selected outputs against the
appropriate full-batch branches. Compare the two levels' masks too.

Use seeds 37000–37575 split evenly across two T4s. Per GPU, use the
first 32 batches for calibration only. For the remaining 256, rotate
policy order every 32 batches, reversing order on the second device.
Each of the eight policies occupies every timing position once per
device. Recapture and verify each graph before each block. Include
row selection and text conversion in generation time. Exclude capture
and external scoring. There are 8,192 held-out indices per policy.

**Primary test.** Compare selective level nine against both random
level nine and a fixed strategy. From calibration only, choose the
lowest mean passage loss at or below the selector's mean time among
direct eight, direct nine, full mean nine and full mean twelve, allowing
mixtures of two settings across whole batches. Freeze those probabilities.
Report expected time and loss from the measured held-out components.
This baseline estimates average cost and says nothing about tail latency.
Require both time gaps within 2%, positive loss reductions on both GPUs
and positive lower 95% bounds for both comparisons. Resample 10,000
paired sets of whole batches within GPUs. Use only indices scored by
all compared policies. Report any faster fixed policy with lower loss.
The larger level-twelve comparison, repetition and diversity are secondary.
Keep both earlier sessions in the record regardless of the outcome.

[Private Kaggle level nine v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-level9)
uses two T4s with a one-hour limit. The downloaded code matched the
submitted bundle after normalizing line endings (SHA-256
`87e28a0d1f9cf63c055650341e9896a028ba98bdb1c8bfd01010f869e8c33990`).
Build with `python kaggle/package_tinystories.py --level9`. Run
`python tests/check_routing.py` to verify the ninth-level mean against
the normal cached decoder's logits, then pass the extracted run folder
to that command for the audit.

### Level nine results

**Passed both planned tests.** The calibration set chose 52.01% direct
eight and 47.99% full mean nine. On the 8,192 held-out indices, the
mixture's expected batch time was 139.08 ms and mean loss was 2.72164.
Selective nine took 140.00 ms with a mean loss of 2.71492. All policies
had scores on every test index. No faster fixed policy had lower loss.

| Comparator for selective nine | Reduction in nats/token | Paired 95% interval | T4 0 / T4 1 | Extra batch time |
|---|---:|---:|---:|---:|
| Random half at nine | 0.00495 | 0.00328 to 0.00666 | 0.00476 / 0.00515 | 0.56% |
| Calibrated fixed mix | 0.00672 | 0.00557 to 0.00788 | 0.00684 / 0.00661 | 0.66% |

| Policy | Words/s per T4 | Mean ms | p95 ms | GPT-2 PPL | Distinct-3 at 80 words | Repeated pairs |
|---|---:|---:|---:|---:|---:|---:|
| Direct eight | 13,064 | 124.85 | 132.44 | 15.440 | 33.28% | 911 |
| Random half at nine | 11,739 | 139.23 | 147.43 | 15.164 | 33.32% | 813 |
| Entropy half at nine | 11,677 | 140.00 | 148.06 | 15.093 | 33.28% | 754 |
| Mean nine for all | 10,598 | 154.51 | 162.51 | 14.926 | 33.34% | 743 |
| Sampled direct nine | 10,579 | 154.70 | 162.73 | 15.015 | 33.42% | 721 |
| Random half at twelve | 10,901 | 150.32 | 161.35 | 15.155 | 33.65% | 487 |
| Entropy half at twelve | 10,867 | 150.96 | 161.88 | 15.082 | 33.68% | 353 |
| Mean twelve for all | 9,351 | 176.04 | 189.26 | 14.924 | 33.95% | 123 |

The table reports token-weighted perplexity. The tests weight each
passage equally. Distinct-3 uses the same 8,190 excerpts per policy
that reached 80 words. Compare it within this table because the number
of excerpts affects this metric. Repeated pairs count adjacent equal
words separated by spaces or tabs in all test passages.

**Checks.** Both entropy masks matched across levels on both workers,
as did both random masks. At nine, 44 entropy and 33 random outputs
differed from their full-batch references. Removing the union of 55
indices gave 0.00494 (0.00327 to 0.00664) versus random. On the full
branches the selected half benefited by 0.04652 and the skipped half by
0.02197 nats/token. The selector recovered 67.6% of the mean loss
reduction from applying mean nine to every row.

**Tradeoff.** The secondary level-twelve gain over its random control
was 0.00526 (0.00348 to 0.00711) at 0.42% more time. Selective nine
generated 7.45% more words/s than selective twelve, with a small,
uncertain difference in mean loss (nine minus twelve 0.00105,
−0.00056 to 0.00267) and more than twice as many repeated pairs.
Keep direct eight for speed. Neither test establishes reader preference.

### Frozen transfer pilot

**Fixed before launch, December 21.** Run the released TinyStories
and LM1B small models in FP32 with their original sampling settings
and token pickers. Remove the learned neighbor predictor, edits and
duplicate cleanup. Use one T4 per model, 128 batches of 16 per corpus,
seeds 41000–41127 and 41128–41255 respectively. Exclude all warmups.
First verify levels nine and twelve against the normal cached logits
on their own predecessor states. Profile one full batch before scaling.

Record entropy before the draw at width 64. Decode the eight-level
draft directly, with one mean pass at nine and with one mean pass at
twelve. Also decode the ordinary sampled ninth and twelfth states.
For LM1B retain all packed sentences, removing special tokens. Score
the first 128 GPT-2 base tokens per passage. This differs from the
upstream FLM benchmark and provides no sentence-level quality rating.

**Primary transfer test.** On each corpus compare the top eight by
entropy with the expectation over uniformly random sets of eight for
mean nine. Use the [pilot estimator](#adaptive-refinement-pilot),
including 10,000 paired whole-batch resamples. Require a positive
lower 95% bound on both corpora and a positive mean gain over direct
eight on both before timing transfer. Report unscored pairs. Treat
mean twelve, the logit margin, sampled controls, repeats and diversity
as secondary. Computing all paths cannot demonstrate conditional speed.

### Transfer pilot results

[Private Kaggle transfer v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-transfer)
completed on December 21. The log spans 374 seconds. The downloaded
script matched the submission after line-ending normalization (SHA-256
`eb9fb7aba4e13d0b8e2824c7ad92eaa5b0dc3aeae8ec55862fb934c90dc3d81c`).
Both T4 archives passed integrity and [protocol checks](tests/check_transfer.py).
Re-decoding all 20,480 saved ID sequences with the pinned tokenizers
reproduced every text. All 2,048 pairs on each corpus were scoreable.

**Both models passed the level-nine test.** Gains are reductions in the
mean of per-passage GPT-2 losses, in nats per token. Random is the exact
expectation over eight of sixteen. Intervals use whole batches.

| Model | Mean pass | Gain over random | 95% interval | Gain over direct |
|---|---|---:|---:|---:|
| TinyStories | 9 | 0.00979 | 0.00524 to 0.01418 | 0.16621 |
| LM1B small | 9 | 0.00784 | 0.00426 to 0.01143 | 0.08196 |
| TinyStories | 12 | 0.02618 | 0.02025 to 0.03203 | 0.32689 |
| LM1B small | 12 | 0.00012 | −0.00479 to 0.00515 | 0.21763 |

The gain from **choosing** drafts was much smaller than the gain from
**adding** a pass. Full mean nine reduced loss for 1,931 TinyStories
drafts and 1,660 LM1B drafts. Selective nine beat the random expectation
in 77 of 128 TinyStories batches and 79 of 128 LM1B batches.
The level-twelve jump helped LM1B on
average, but entropy did not reliably identify which drafts it helped
most. A smaller logit gap gave level-nine gains over expected random of
0.01347 and 0.00278 respectively.

| Model | Direct PPL | Selective 9 | Full mean 9 | Full mean 12 | Sampled 9 | Sampled 12 |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories | 45.18 | 38.29 | 33.05 | 24.79 | 35.74 | 19.97 |
| LM1B small | 460.84 | 424.58 | 397.42 | 298.09 | 403.95 | 218.96 |

PPL pools scored tokens within a corpus. Selective nine changed adjacent
space-separated repeats from 10,390 to 8,719 on TinyStories and from
63 to 80 on LM1B. Distinct-3 at 80 words fell from 54.00% to 53.66%
on 2,048 TinyStories pairs and from 81.67% to 81.53% on 2,009 eligible
LM1B pairs. LM1B passages include fragmented sentences and numbers.
The automatic result cannot establish reader preference or equivalence
to full generation.

### Transfer timing study

**Fixed before launch, December 21.** Retain the pilot's released weights,
FP32 eager execution, sampling, text conversion and scoring. GPU 0 uses
TinyStories seeds 43000–43575 and GPU 1 uses LM1B seeds 44000–44575.
Use 64 calibration batches then 512 held-out batches per model, all
of size 16. Rotate the eight policies every batch in opposite orders
on the two GPUs. Every policy occupies each timing position equally
often in both splits. Exclude warmups, seeding, diagnostics and GPT-2
scoring. Include sampling, routing, processing the selected rows,
decoding, host transfer and text conversion. Check identical draft
codes across policies. Report output mismatches against the full
branches and repeat the random comparison on matching rows.

**Primary comparison.** Refine eight rows by entropy at level nine
versus eight random rows and a fixed mixture. The mixture minimizes
calibration loss at the entropy policy's mean batch time using direct
eight, sampled nine, sampled twelve, full mean nine and full mean
twelve. Freeze weights separately per corpus. Compute its expected
held-out time and loss from whole-batch components. A logit-gap
selector is secondary. Use common scoreable indices across policies,
10,000 paired whole-batch bootstrap draws per model and no pooling
across models. Require positive lower 95% bounds on mean passage loss
reduction against both controls, both time ratios within 0.98–1.02
and no faster fixed policy with lower loss, on each model. Report
selection and fixed-budget results separately if the joint test fails.

[Private Kaggle transfer timing v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-transfer-timing)
started on December 21 with a 90-minute cap on two T4s and no
private inputs. The downloaded source matched the submission after
line-ending normalization (SHA-256
`6045ddb234b7cf3dac0f49edc66d6ee26d184581c7707716b3d31f55e2407993`).
The [runner](kaggle/transfer_timing.py) records each batch's draft hash,
ranking and selected rows. The [audit](tests/check_transfer_timing.py)
checks those against all eight policies. On one CPU batch of 16 with
released TinyStories weights, all eight policies reproduced the
expected draft codes and output IDs from their full branches. Both
architectures passed the same test at reduced size.

### Transfer timing results

**The selection test passed on both corpora. The fixed-budget test
failed on both.** The two T4s finished in about 57 minutes. The source
hash, both archive checks and the [audit](tests/check_transfer_timing.py)
passed. Each model had 1,024 calibration and 8,192 held-out passages.
All were scoreable across all eight policies. All draft hashes matched
within each batch. The three selective policies had zero held-out text
mismatches against the corresponding full branches. Restricting the
random comparison to matches therefore leaves the estimates unchanged.

Positive gain means lower mean passage loss under GPT-2 for entropy.
The intervals resample 512 paired batches separately per corpus. The
time ratio divides entropy's mean batch time by the control's.

| Released model | Control | Gain, nats/token | 95% interval | Time ratio |
|---|---|---:|---:|---:|
| TinyStories | Random half | +0.00653 | +0.00334 to +0.00976 | 1.00243 |
| TinyStories | Fixed mixture | −0.01636 | −0.01929 to −0.01345 | 0.99985 |
| LM1B small | Random half | +0.00432 | +0.00159 to +0.00699 | 1.00181 |
| LM1B small | Fixed mixture | −0.05628 | −0.05903 to −0.05368 | 1.00064 |

Calibration assigned **30.20%** of TinyStories batches and **31.05%**
of LM1B batches to a single mean pass at level twelve from level eight.
The remaining batches used direct eight. These are expected whole-batch
mixture scores and times, computed from measured components. No single
fixed setting was both faster and better. The logit gap beat entropy
by 0.00249 on TinyStories. Its LM1B comparison included zero.

| Policy | TinyStories ms/batch | Loss | Words/s | LM1B ms/batch | Loss | Words/s |
|---|---:|---:|---:|---:|---:|---:|
| Direct eight | 291.10 | 3.80618 | 5,654 | 378.78 | 6.12766 | 3,987 |
| Random half at nine | 335.75 | 3.64716 | 4,915 | 434.94 | 6.05372 | 3,475 |
| Entropy half at nine | 336.56 | 3.64063 | 4,906 | 435.73 | 6.04939 | 3,470 |
| Logit gap half at nine | 336.30 | 3.63814 | 4,909 | 437.80 | 6.05011 | 3,452 |
| Mean nine | 374.91 | 3.48644 | 4,413 | 484.19 | 5.97914 | 3,124 |
| Mean twelve | 441.83 | 3.20377 | 3,756 | 561.29 | 5.69429 | 2,670 |
| Sample through nine | 381.03 | 3.57131 | 4,342 | 480.70 | 5.99646 | 3,160 |
| Sample through twelve | 756.89 | 2.98671 | 2,196 | 909.74 | 5.38468 | 1,696 |

For entropy, median/p95 batch times were 336.61/340.41 ms and
435.02/444.41 ms. Peak allocated memory was 0.75 and 1.26 GB.
Relative to random, entropy changed space-separated adjacent repeats
from 35,399 to 35,175 on TinyStories and 296 to 267 on LM1B.
Distinct-3 over the first 80 words moved from 41.23% to 41.26% on
8,191 common TinyStories passages and 70.38% to 70.23% on 7,984
LM1B passages. None of these measures tests human preference.

**Exploratory explanation.** Divide the loss reduction from direct
by the extra milliseconds per batch. For full mean nine versus full
mean twelve the values were 0.00381 versus 0.00400 on TinyStories
and 0.00141 versus 0.00237 on LM1B. Replaying the entropy masks on
the saved full-resolution branches gave gains over expected random
of +0.02722 and −0.00331 respectively for eight of sixteen drafts.
This offline calculation predicts a difference between corpora.
Only timed partial batches can test whether the gain pays for routing.

### Transfer timing repeat

**Protocol fixed before submission, December 22.** Use a fresh dual-T4
session with TinyStories seeds 45000–45575 and LM1B seeds 46000–46575.
Keep the [timing protocol](#transfer-timing-study), including the 64
calibration and 512 held-out batches of 16 per corpus, released weights,
FP32, reference scores, timing boundaries, tie breaking and checks.
Rotate all 16 policies so each occupies each position four times during
calibration and 32 times during testing. Reverse order on the second GPU.
Verify standalone logits against cached generation at levels 9–12 on
the correct predecessor states. Each experimental mean pass starts
from the same eight-level draft.

* **Primary replication.** Evaluate the original eight policies on
  their common scoreable passages, using only the five original fixed
  settings for calibration. Apply the exact earlier decision rules.
  Report each session separately even when the result is negative.
* **New test.** Send the eight most uncertain rows directly to a
  level-twelve mean pass. Compare with eight random rows at twelve
  and a newly calibrated mixture of seven fixed settings including
  mean ten and eleven. Use the common scoreable set across all sixteen
  policies for the new analyses. Require a positive lower 95% bound
  against each control, both mean time ratios in 0.98–1.02 and no
  faster fixed policy with lower loss. Require both corpora to pass
  for a transfer claim. The earlier replay predicts more benefit on
  TinyStories than on LM1B. Report the two outcomes separately.
* **Budget sensitivity.** Repeat the level-twelve analysis at four
  and twelve rows with matching random counts. Also compare selective
  nine to all seven fixed settings. These are secondary analyses.
  Calibrate each mixture only on that corpus's first 64 batches at
  the corresponding entropy time. Use identical within-corpus draws
  of 10,000 paired whole-batch bootstrap replicates for all comparisons.
  Report timing, branch mismatches, repetition, and Distinct-3 on
  the first 80 words of eligible paired passages. Do not select a
  winning budget after looking at the results.

[Private Kaggle transfer repeat v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-transfer-repeat)
started on December 22 with a 9,000-second limit and paid scaling off.
It uses only public checkpoints. The downloaded script matched the
submission after line-ending normalization (SHA-256
`429dc3d71999a2ea12897110577c0a527b33bd0684ea018e898322dd7081a7df`).
Both reduced-size architectures and one batch of 16 with the released
TinyStories weights reproduced the expected draft codes and output
IDs for all sixteen policies on CPU.

### Transfer repeat results

**Selective twelve passed on TinyStories only.** Both dual-corpus
tests failed their joint criteria. The [repeat audit](results/tinystories/transfer-repeat-v1/analysis.json)
covered 1,024 calibration and 8,192 held-out passages per model, all
scoreable under all sixteen policies. Both archives passed integrity
checks. The log spans 6,389 seconds. Draft hashes matched across
policies. The [first session](results/tinystories/transfer-timing-v1/analysis.json)
and repeat are reported separately.

Each gain is the control's mean passage loss minus entropy's in GPT-2
nats/token, with 95% paired batch intervals. The last column divides
entropy's mean batch time by each control's, in table order. The first
two rows use the original five fixed settings. Adding mean ten and
eleven left that mixture unchanged. Neither test found a single faster
fixed setting with lower loss.

| Model and pass | Gain over random | Gain over fixed mixture | Time ratios |
|---|---:|---:|---:|
| TinyStories, nine | +0.01184 (0.00868 to 0.01501) | −0.00668 (−0.00953 to −0.00388) | 0.99572 / 0.99836 |
| LM1B, nine | +0.00753 (0.00493 to 0.01014) | −0.05880 (−0.06144 to −0.05611) | 1.00228 / 1.00090 |
| TinyStories, twelve | +0.03118 (0.02700 to 0.03525) | +0.01401 (0.01129 to 0.01664) | 1.00280 / 1.00113 |
| LM1B, twelve | +0.00073 (−0.00307 to 0.00459) | −0.01304 (−0.01578 to −0.01025) | 1.00091 / 0.99899 |

For the eight-row comparison at level nine, calibration sent 29.55%
of TinyStories and 31.45% of LM1B batches to full mean twelve. At
level twelve those fractions were 52.45% and 52.76%. Other batches
used direct eight. These are expected scores and times of whole-batch
mixtures. They explain why beating a random half can still fall short.

**Secondary budgets at level twelve.** Refining twelve LM1B rows beat
the mixture, but the interval against random included zero. The primary
budget remains eight rows.

| Model and rows | Gain over random | Gain over fixed mixture | Time ratios |
|---|---:|---:|---:|
| TinyStories, 4 | +0.02197 (0.01826 to 0.02568) | +0.01571 (0.01304 to 0.01837) | 0.99910 / 1.00305 |
| TinyStories, 12 | +0.02238 (0.01900 to 0.02572) | +0.04523 (0.04290 to 0.04748) | 1.00311 / 1.00410 |
| LM1B, 4 | −0.00260 (−0.00580 to 0.00072) | −0.00843 (−0.01066 to −0.00616) | 1.00252 / 0.99924 |
| LM1B, 12 | +0.00134 (−0.00185 to 0.00452) | +0.00906 (0.00666 to 0.01144) | 1.00403 / 0.99516 |

**Timing and wording.** The table uses the common first 80 words of
8,189 TinyStories and 7,971 LM1B passages for Distinct-3. Repeats
count adjacent identical words separated by spaces or tabs across all
8,192 full passages. Median/p95 latency for entropy at twelve was
406.13/410.53 ms on TinyStories and 455.79/462.04 ms on LM1B, with
0.75 and 1.26 GB peak allocated memory respectively.

| Model and policy, 8 rows | Mean ms | Words/s | Repeats | Distinct-3 |
|---|---:|---:|---:|---:|
| TinyStories, random nine | 369.09 | 4,466 | 35,328 | 41.09% |
| TinyStories, entropy nine | 367.51 | 4,489 | 34,811 | 41.11% |
| TinyStories, random twelve | 405.18 | 4,076 | 25,580 | 41.28% |
| TinyStories, entropy twelve | 406.32 | 4,068 | 23,133 | 41.31% |
| LM1B, random nine | 418.82 | 3,606 | 283 | 70.31% |
| LM1B, entropy nine | 419.77 | 3,598 | 269 | 70.23% |
| LM1B, random twelve | 455.60 | 3,299 | 342 | 71.75% |
| LM1B, entropy twelve | 456.01 | 3,303 | 339 | 71.81% |

TinyStories had no selective text mismatches. LM1B had seven across
all nine routed policies, counted per policy and row. Restricting
the half-batch comparisons to rows matching both full branches left
8,190 at nine and 8,189 at twelve. Gains over random were +0.00755
and +0.00077 respectively. Neither conclusion changed. A GPT-2 gain
does not establish better continuity for readers.

### Predicting the benefit of refinement

**Protocol fixed before submission, December 22.** On the repeat's
8,192 held-out rows per model, the correlation of level-eight entropy
with direct minus mean-twelve GPT-2 loss was 0.2425 on TinyStories and
0.0019 on LM1B. In hindsight, giving each batch's eight largest actual
gains another pass would have beaten expected random selection by
0.1007 and 0.0930 nats/token respectively. This exploratory upper bound
uses both outputs. Can the sampled latent identify those gains before
decoding, especially on LM1B?

* **Fit once per model.** Use fresh seeds 47000–48023 for TinyStories
  and 49000–50023 for LM1B, 16,384 drafts each. Decode the same draft
  directly and after one level-twelve mean pass. The target is the
  reduction in mean passage loss per scored token under GPT-2. Omit
  unscoreable pairs from the fit and record the training cost separately.
* **Predict before decoding.** Use level-eight entropy and three
  summaries of each of the sampled latent's 384 channels over the 128
  positions. These are the mean, mean square and mean squared difference
  between neighbors. Standardize all 1,153 features on scoreable fit
  pairs only, flooring the standard deviation at 0.000001. Fit
  [ridge regression](kaggle/gain.py) to centered targets with mean
  squared error and squared coefficient penalties of 0.001 for entropy
  and 1 for each other feature. Rank by the centered prediction. Keep
  the NCM and codec frozen. Neither decoded text nor GPT-2 is available
  to the selector at inference.
* **Time ten policies.** Use the [same timing boundaries](#transfer-timing-study)
  and released models on separate T4s. Use TinyStories seeds 51000–51599
  and LM1B seeds 52000–52599. Rotate the order in opposite directions.
  Use the first 80 batches for calibration and the final 520 for testing
  (8,320 held-out drafts per model). Include feature computation and
  ranking in elapsed time. Only eight of sixteen rows receive one
  level-twelve mean pass. Break ties by earlier batch index.
* **Primary decision.** Require positive lower 95% bounds on paired
  loss reduction over all three controls, with each mean batch time
  ratio in 0.98–1.02 and no faster single fixed setting with lower loss.
  Compare against eight random rows, eight by entropy and the best
  calibrated mixture of the same seven fixed settings as the repeat.
  Use common scoreable rows and 10,000 paired whole-batch bootstrap
  draws per corpus. Both models must pass for a joint result. Evaluate
  the entropy rule separately at its own calibrated budget.
* **Audit.** Refit from the saved training features and paired scores.
  Check disjoint seeds and draft batch hashes, replay held-out rankings
  from saved features, and report branch mismatches, repeats and
  matched-length Distinct-3. These intervals condition on a single fit.
  GPT-2 supplies both training labels and the outcome on fresh drafts.
  A gain here requires separate validation with independent readers.

Build with `python kaggle/package_tinystories.py --transfer-gain`.
Run `python tests/check_transfer_timing.py <run-folder> --gain` after
extracting both workers. Keep the training arrays and paired texts
outside Git.

[Private Kaggle gain study v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-transfer-gain)
was submitted December 22 from commit `6de868e` with a 9,000-second
limit, dual T4s, public checkpoints and paid scaling disabled. The
downloaded script matched the submitted bundle after normalizing
line endings (SHA-256
`cb76341928035e8da9515828683da166b40cd4a27dd431c4932ff81d3ede7871`).
Before submission, both reduced architectures passed the routing tests.
A CPU check fit the predictor on 32 released TinyStories drafts using
GPT-2 and verified both output branches on a fresh batch of sixteen.
The revised auditor reproduced both earlier JSON reports exactly.

### Gain prediction results

**Both models passed all three comparisons.** The [audit](results/tinystories/transfer-gain-v1/analysis.json)
covered 16,384 training pairs, 1,280 calibration drafts and 8,320
held-out drafts per corpus. All were scoreable. Each entry below is
the control's mean passage loss minus the learned selector's in GPT-2
nats/token. Intervals use 10,000 paired resamples of the 520 held-out
batches. Time ratios divide the selector's mean batch time by the
control's. The prespecified range was 0.98 to 1.02.

| Released model | Control | Gain | 95% interval | Time ratio |
|---|---|---:|---:|---:|
| TinyStories | Random half | +0.04113 | 0.03718 to 0.04512 | 1.00610 |
| TinyStories | Entropy half | +0.01239 | 0.00944 to 0.01539 | 1.00071 |
| TinyStories | Fixed mixture | +0.02443 | 0.02175 to 0.02715 | 0.99943 |
| LM1B small | Random half | +0.02972 | 0.02591 to 0.03364 | 1.00315 |
| LM1B small | Entropy half | +0.02980 | 0.02560 to 0.03411 | 0.99836 |
| LM1B small | Fixed mixture | +0.01660 | 0.01393 to 0.01929 | 0.99949 |

Calibration chose a level-twelve mean pass for 52.72% of TinyStories
batches and 52.82% of LM1B batches, with direct decoding for the rest.
The mixture's loss and time are expectations over measured whole
batches. No single fixed setting was both faster and lower in loss.
At its own calibrated budget, entropy beat the mixture by 0.01456 on
TinyStories and lost by 0.01162 on LM1B. Its LM1B gain against random
was −0.00007 (95% interval −0.00381 to 0.00373).

**Which decisions changed?** In an exploratory check, we subtracted
mean-twelve loss from direct loss on each held-out draft. The Pearson
correlation of this benefit with entropy was 0.235 on TinyStories and
0.014 on LM1B. With the learned score it was 0.384 and 0.373.
The selector changed 2,282 decisions on TinyStories and 4,970 on LM1B
relative to entropy. On LM1B, the 2,485 drafts selected only by the
learned rule benefited by 0.49806 nats/token on average. The 2,485
selected only by entropy benefited by 0.39830. Both groups benefited
on average, but the learned rule spent the same eight passes per batch
on drafts that gained more.

**Generation and diversity.** Repeats count adjacent identical words
separated by spaces or tabs across all held-out passages. Distinct-3
uses each passage's first 80 words on the common set of 8,320 TinyStories
and 8,104 LM1B excerpts. The learned selector slightly reduced diversity
relative to entropy on both models.

| Model and rule | Mean ms per batch | Words/s | Repeats | Distinct-3 |
|---|---:|---:|---:|---:|
| TinyStories, random | 357.41 | 4,620 | 25,577 | 41.36% |
| TinyStories, entropy | 359.34 | 4,600 | 23,540 | 41.37% |
| TinyStories, learned | 359.59 | 4,596 | 23,526 | 41.32% |
| LM1B, random | 411.53 | 3,653 | 374 | 71.76% |
| LM1B, entropy | 413.51 | 3,644 | 380 | 71.92% |
| LM1B, learned | 412.83 | 3,650 | 375 | 71.60% |

**Cost and checks.** The dual-T4 log ended at 4,966 seconds. Generating
training pairs, scoring and fitting took 879.12 seconds on TinyStories
and 945.49 on LM1B in parallel, outside the generation timings. Learned
selection had median/p95 latency of 359.89/363.60 ms and 412.64/415.81 ms,
with peak allocations of 0.75 and 1.26 GB respectively.

Both archives passed integrity checks. Training and evaluation batch
hashes were disjoint, and all ten policies shared the same draft hashes.
The local refits and replayed rankings agreed with both workers. All
three selective policies matched their reference branch texts on every
held-out row. A CPU spot check used the pinned GPT-2 and unpadded
next-token cross-entropy on 48 records per model, eight training and
four held-out per policy. Token counts matched and the largest absolute
loss difference was below 0.00003 nats/token.

**Limits.** Each corpus had one fit and one timing session. The
intervals condition on those fits. The experiment used the same GPT-2
for training labels and evaluation. It shows that a draft can predict
the benefit of a pass under that metric. Reader preference is open.
We test reuse of the fitted selector below.

### Independent scoring and cross-corpus selection

**Protocol fixed December 22 before scoring or transferring the fits.**
Reuse the gain study's final 520 batches per corpus. This changes the
evaluator and the selector's source separately. It does not replicate
training or timing. Keep the original eight-of-sixteen decisions for
random, entropy and the in-domain fit. Keep the original direct/mean
mixture at the in-domain fit's calibration budget. Do not optimize it
again on the new evaluator.

* **Independent score.** Use [Pythia-410M](https://huggingface.co/EleutherAI/pythia-410m/tree/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f)
  in FP32 on the two saved branches of each draft. Strip outer whitespace
  and score every token after the first with the model's own tokenizer.
  Require all texts to fit the context and have a score. Verify input
  hashes, row order and exact agreement with the timed branch texts.
  Reconstruct each policy from these scores so identical outputs from
  the same branch have identical loss.
* **Transfer.** Apply each corpus's saved ridge coefficients, feature
  means and scales unchanged to the other corpus's pre-decoding features.
  Rank in each batch, breaking ties by lower index. Give the first eight
  the mean pass. Check local replay of the original selections first.
  Report transferred minus local performance separately. The two codecs
  have the same latent width but no guaranteed alignment of channels.
* **Decisions.** Report control minus selector mean passage loss per
  scored token. Use 10,000 paired resamples of whole batches per target,
  seeds 20261222 and 20261223. For independent scoring require positive
  lower 95% bounds against random, entropy and the frozen mixture for
  the local fit on both targets under Pythia. For unchanged transfer
  require the same comparisons in both directions under both Pythia
  and GPT-2. Report each comparison even if the joint criterion fails.
  These tests use previously inspected drafts and measure predictability.
  Neither new generation speed nor human preference is measured here.

Build the [private scoring job](https://www.kaggle.com/code/nipung2010/tinystories-ncm-rescore)
with `python kaggle/package_tinystories.py --rescore`. Version 1 uses the
gain worker archives, code from `92c87ac`, a 3,600-second limit and
two T4s. Kaggle reported 9.55 free GPU hours and paid scaling disabled
before submission. The uploaded source matched the local script after
normalizing line endings and trimming outer whitespace (SHA-256
`5414acd8c41c0b6ae8d7c423aef037d1e62e8903664837a0d97ca5744f74442e`).
Keep the two score archives in a fresh directory. Run
`python tests/check_rescore.py <gain-folder> <score-folder>` to verify
them against the extracted gain workers and write the combined report.
Omit the second folder to reproduce the GPT-2 replay alone.

### Cross-corpus results

**Unchanged transfer failed the GPT-2 test in both directions.**
The [replay](results/tinystories/transfer-gain-v1/replay.json) reproduced
all 16,640 original local decisions. Switching to the other model's fit
changed 5,006 decisions on TinyStories and 3,940 on LM1B. Each entry is
the control's loss minus the transferred selector's loss. The original
fit on the target is the local control. All comparisons use the same
8,320 held-out drafts per target.

| Source → target | Control | GPT-2 gain in nats/token | 95% batch interval |
|---|---|---:|---:|
| LM1B → TinyStories | Random | −0.01159 | −0.01561 to −0.00754 |
| LM1B → TinyStories | Entropy | −0.04033 | −0.04502 to −0.03562 |
| LM1B → TinyStories | Fixed mixture | −0.02829 | −0.03109 to −0.02541 |
| LM1B → TinyStories | Local fit | −0.05272 | −0.05703 to −0.04839 |
| TinyStories → LM1B | Random | +0.00447 | 0.00072 to 0.00818 |
| TinyStories → LM1B | Entropy | +0.00455 | 0.00111 to 0.00806 |
| TinyStories → LM1B | Fixed mixture | −0.00865 | −0.01140 to −0.00591 |
| TinyStories → LM1B | Local fit | −0.02525 | −0.02886 to −0.02168 |

**Exploratory follow-ups after observing the failure.** Replacing only
the source means and scales with the target training statistics changed
1,062 decisions on TinyStories and 3,950 on LM1B. Both still lost to the
mixture, by 0.02553 and 0.00996 nats/token. A separate FP64 calculation
that omitted the constant centering term reproduced all six mean losses
for local, transferred and rescaled selection. These tests change both
the checkpoint and corpus, so they cannot isolate the cause.

**How much local fitting helps.** Partition the 16,384 local training
pairs into consecutive disjoint blocks at each size. Fit the same ridge
rule on every block and average its gain over the original fixed mixture.
The counts show fits with lower mean loss than all three controls.
They use point estimates on shared test drafts. Block sizes reuse the
same training pool. These counts are descriptive, with no independent
replication of the test set or measurement of training speed.

| Pairs per fit | TinyStories gain | Fits ahead | LM1B gain | Fits ahead |
|---:|---:|---:|---:|---:|
| 256 | +0.00663 | 5/64 | +0.00355 | 59/64 |
| 1,024 | +0.01278 | 11/16 | +0.00760 | 16/16 |
| 4,096 | +0.02057 | 4/4 | +0.01314 | 4/4 |
| 16,384 | +0.02443 | 1/1 | +0.01660 | 1/1 |

At 4,096 pairs the gains ranged from 0.01977 to 0.02118 on TinyStories
and 0.01162 to 0.01395 on LM1B. That size is a candidate for testing on
new seeds. These fits have no human ratings.

### Pythia results

**The local fits passed all six comparisons with an independent scorer.**
The [combined audit](results/tinystories/rescore-v1/analysis.json)
replayed the original decisions on the same 8,320 held-out drafts per
target. GPT-2 supplied the training labels. Pythia-410M supplied only
the new scores. The table gives control minus local mean passage loss
in Pythia nats/token, with 95% intervals from 10,000 paired resamples
of the 520 batches per model.

| Target | Control | Local gain | 95% batch interval |
|---|---|---:|---:|
| TinyStories | Random | +0.03585 | 0.03193 to 0.03982 |
| TinyStories | Entropy | +0.01270 | 0.00971 to 0.01573 |
| TinyStories | Fixed mixture | +0.01924 | 0.01661 to 0.02192 |
| LM1B | Random | +0.03396 | 0.03009 to 0.03791 |
| LM1B | Entropy | +0.03536 | 0.03116 to 0.03954 |
| LM1B | Fixed mixture | +0.01959 | 0.01697 to 0.02226 |

**The average gain came with a nearly even split of passage wins.**
In an exploratory check against entropy, count a win if the selected
text has lower Pythia loss on a draft where the choices differ. The
local fit won 1,143 of 2,282 such comparisons on TinyStories (50.09%)
and 2,573 of 4,970 on LM1B (51.77%). The remaining 6,038 and 3,350
drafts respectively produced identical text. On TinyStories, a win
reduced loss by 0.662 nats/token on average while a loss cost 0.571.
The corresponding LM1B figures were 0.529 and 0.445. These scores
cannot establish which stories readers would prefer.

**Moving the weights still failed.** Positive values below favor the
fit from the other corpus. Both directions lost to the fixed mixture
and to fitting locally. Replacing the feature normalization alone left
deficits of 0.02209 and 0.01146 against the mixture.

| Source → target | Control | Transferred gain | 95% batch interval |
|---|---|---:|---:|
| LM1B → TinyStories | Random | −0.00824 | −0.01208 to −0.00439 |
| LM1B → TinyStories | Entropy | −0.03139 | −0.03605 to −0.02682 |
| LM1B → TinyStories | Fixed mixture | −0.02486 | −0.02760 to −0.02211 |
| LM1B → TinyStories | Local fit | −0.04410 | −0.04822 to −0.03993 |
| TinyStories → LM1B | Random | +0.00636 | 0.00259 to 0.01014 |
| TinyStories → LM1B | Entropy | +0.00776 | 0.00431 to 0.01127 |
| TinyStories → LM1B | Fixed mixture | −0.00801 | −0.01074 to −0.00525 |
| TinyStories → LM1B | Local fit | −0.02761 | −0.03118 to −0.02397 |

**Smaller local fits.** Under Pythia, all four 4,096-pair fits per
target beat all three controls by point estimate. The average gains
over the mixture were 0.01605 on TinyStories and 0.01603 on LM1B,
83% and 82% of the full gains. As in the [GPT-2 replay](#cross-corpus-results),
the fits share test drafts. A fresh-seed evaluation is needed.

**Verification and limits.** Both T4 archives passed integrity, revision
and input-hash checks. CPU token counts matched all 33,280 passages,
totaling 4,124,786 scored tokens. Unpadded CPU cross-entropy on eight
passages per branch per corpus agreed within 0.000036 nats/token.
Recomputing the 14 gains from selection differences and branch losses
reproduced every point estimate. A second bootstrap with independent
draws preserved every interval's sign. Worker scoring took 577.08 and
502.76 seconds in parallel, excluding setup. The Windows client failed
to save the full session log, so total runtime is unavailable. Pythia
scored complete passages with its own tokenizer. GPT-2 used a 128-token
cap. Compare policies within each scorer. These results use the original
calibrated mixture and generation times. They do not measure a new speedup.

### Why does transfer fail?

**Exploratory replay, December 24.** The [first study](#gain-prediction-results)
and its [replication](#smaller-fit-results) used different training and
test seeds. We used each session's own fit, 8,320 held-out drafts per
checkpoint and the original mixture calibrated to the local selector's
time. We reused full direct and mean-twelve branches. We did not time
the imported selectors or collect new preferences.

**Separate ranking from the budget.** For each draft, measure the loss
reduction from refining it. With eight passes per batch of 16, a uniform
random policy gets half the average reduction in expectation. The
ranking gain is the additional reduction achieved by choosing which eight.
The fixed mixture can refine approximately 53% of whole batches at the
local selector's time. Its extra passes have value even when the order
of drafts is random. Subtract this value from the ranking gain to get
the [net gain over the mixture](JMLR_PLAN.md#explain-when-selection-helps).
The earlier tables used one realized random draw per batch. Here we
average over every possible random choice analytically.

| Training pairs | Target | Scorer | Local ranking | Transferred ranking (95% interval) | Value of extra passes | Transferred net |
|---:|---|---|---:|---:|---:|---:|
| 16,384 | TinyStories | GPT-2 | +0.04078 | −0.01194 [−0.01478, −0.00908] | 0.01635 | −0.02829 |
| 16,384 | TinyStories | Pythia | +0.03584 | −0.00826 [−0.01099, −0.00548] | 0.01660 | −0.02486 |
| 16,384 | LM1B small | GPT-2 | +0.02884 | +0.00359 [+0.00087, +0.00626] | 0.01223 | −0.00865 |
| 16,384 | LM1B small | Pythia | +0.03273 | +0.00512 [+0.00239, +0.00785] | 0.01313 | −0.00801 |
| 4,096 | TinyStories | GPT-2 | +0.03508 | −0.01199 [−0.01490, −0.00911] | 0.01765 | −0.02964 |
| 4,096 | TinyStories | Pythia | +0.03165 | −0.01026 [−0.01313, −0.00738] | 0.01794 | −0.02820 |
| 4,096 | LM1B small | GPT-2 | +0.02421 | +0.00303 [+0.00039, +0.00569] | 0.01289 | −0.00986 |
| 4,096 | LM1B small | Pythia | +0.02724 | +0.00432 [+0.00165, +0.00705] | 0.01390 | −0.00958 |

All gains are nats per scored token, averaged over passages. The
intervals use 10,000 paired resamples of 520 whole batches per session
and target, conditional on the fitted weights and calibration. They
are marginal and exploratory. All eight transferred net intervals
were below zero. All eight local net intervals were above zero. Picking
the best eight after seeing both losses would give a ranking gain of
0.09241–0.10152. That upper bound uses information unavailable at
generation time.

![Pythia gain by predicted rank. Local scores put larger gains first. The imported ranking trends in the opposite direction on TinyStories and is nearly flat on LM1B.](reproduction/selection.png)

**Can a simple correction fix it?** Taking the opposite eight flips the
ranking gain's sign. Even on TinyStories, the resulting 4,096-pair rule
still trailed the mixture by 0.00567 GPT-2 and 0.00767 Pythia nats/token.
Replacing only the training means and scales also fell short. Finally
we removed channel identity by averaging each of the three statistics
across 384 latent channels and refitting the same ridge rule with those
three features plus entropy. This four-feature rule lost to the mixture
in all eight transfer comparisons. Pooling also removed useful local
information on LM1B. These tests cannot isolate a cause because both the
generator and corpus changed. The [next comparison](JMLR_PLAN.md#test-a-larger-generator)
keeps the LM1B tokenizer and corpus fixed.

The [CPU reproduction](reproduction/README.md#replay-the-transfer-analysis)
includes rank orders and paired gains for every draft. Local and entropy
selections matched the recorded texts throughout. GPT-2 scored identical
texts in separate batches. The largest difference between the replayed
and timed local mean gains in the replication was 1.35 × 10⁻⁹ nats/token
or less. Pythia reused scores by text. This evidence concerns average
predictability only.

### Is the direction of improvement enough?

**December 26, exploratory replay of 33,280 existing drafts.** When
eight of sixteen drafts can receive another pass, a rule that knows
which ones improve might still have too many candidates. Every
evaluated batch had at least 12 positive gains under each scorer.
On TinyStories with 4,096 training pairs, for example, refinement
increased Pythia loss on only 31 of 8,320 test drafts.

Inspired by the distinction between [improvements and regressions in
model cascades](https://arxiv.org/abs/2612.21516), we compared the
local gain predictor with two alternatives on the same full branches.

* **True sign** sees whether each realized loss change is positive,
  zero or negative for the scorer being evaluated. It fills slots in
  that order and breaks ties uniformly. With at least eight gains in
  each batch, its expected gain per draft is half the mean among
  positive gains. It uses future information and ignores magnitudes.
* **Binary fit** trains the same ridge model on one for a strict
  GPT-2 loss reduction and zero otherwise. It retains the continuous
  score for ranking, with no threshold. This lets it distinguish
  drafts even when nearly all labels are positive. We make no claim
  that these linear scores are calibrated probabilities. The
  4,096-pair training sets contained 4,065 positives on TinyStories
  and 3,944 on LM1B small.

Each column reports the additional reduction in mean passage loss
from using the local magnitude predictor, in nats per token. Brackets
give paired 95% intervals from 10,000 resamples of 520 batches. Both
scorers evaluate the same drafts. The intervals condition on each fit.

| Pairs | Corpus | Scorer | Over true sign | Over binary fit |
|---:|---|---|---:|---:|
| 4,096 | TinyStories | GPT-2 | 0.03326 [0.03044, 0.03606] | 0.02525 [0.02161, 0.02884] |
| 4,096 | TinyStories | Pythia | 0.03042 [0.02760, 0.03323] | 0.02281 [0.01924, 0.02644] |
| 4,096 | LM1B small | GPT-2 | 0.01398 [0.01149, 0.01645] | 0.00791 [0.00515, 0.01068] |
| 4,096 | LM1B small | Pythia | 0.01651 [0.01379, 0.01922] | 0.00843 [0.00550, 0.01131] |
| 16,384 | TinyStories | GPT-2 | 0.03879 [0.03613, 0.04144] | 0.02612 [0.02288, 0.02943] |
| 16,384 | TinyStories | Pythia | 0.03445 [0.03185, 0.03709] | 0.02318 [0.01998, 0.02640] |
| 16,384 | LM1B small | GPT-2 | 0.01626 [0.01357, 0.01897] | 0.00610 [0.00358, 0.00864] |
| 16,384 | LM1B small | Pythia | 0.02070 [0.01820, 0.02327] | 0.00649 [0.00394, 0.00909] |

**Where did the gain come from?** Split the advantage over uniform
random allocation into the contribution of positive gains
`mean((s − 0.5) × max(g, 0))` and the contribution from avoiding
loss increases `mean((s − 0.5) × min(g, 0))`. Positive gains accounted
for 99.81–99.97% of the advantage on TinyStories and 93.89–95.52%
on LM1B small. These are descriptive shares across sessions and
scorers. The binary fit did beat uniform allocation in all eight
point estimates. Its class imbalance and the choice of estimator
limit generalization to other binary predictors.

This [CPU comparison](reproduction/README.md#replay-the-transfer-analysis)
holds the number of refinements fixed. It adds no measured latency
or human judgments. XSum may behave differently. Refinement lowered
ROUGE-L on 38 of its 128 development articles.

### When does selection pay for itself?

**December 25, exploratory analysis.** A selector can rank drafts well
and still cost too much to run. We estimate how much additional time
would erase its advantage using the [4,096-pair replication](#smaller-fit-results).
Both the draft and the final pass are held fixed in the first calculation.
The second calculation allows all seven measured fixed settings.

**What to predict.** Let $g_i$ be the reduction in passage loss from
refining draft $i$. For a higher-is-better metric such as ROUGE-L,
use refined score minus draft score. Let $X$ contain all information
available at the decision, $s_i$ indicate selection and $p=k/n$ be
the fraction selected in every batch. Write $m_i=E[g_i\mid X]$.
For equal costs and additive scores, exchanging a selected row $i$
for an unselected row $j$ changes expected batch improvement by
$(m_j-m_i)/n$. Thus selecting the largest $k$ conditional means is
optimal at that count. Independence across drafts is unnecessary.
This assumes that grouping does not change the potential outcomes.
We check that assumption against [actual routed outputs](#smaller-fit-results).

Predicting difficulty suffices if the highest predicted direct losses
also have the largest expected gains across the selection boundary.
For example, if conditional direct and refined losses satisfy
$r_i=a+b d_i$ within a batch, ranking by $d_i$ works for $b<1$,
ties for $b=1$ and reverses for $b>1$. The [difficulty replay](#should-the-hardest-drafts-get-another-pass)
tests the orderings without assuming that linear relation.

**How much ranking is enough?** Take expectations over batches and a
uniform row within each batch. Let $\mu=E[g]$ and $A=E[(s-p)g]$.
With a fixed count, $A$ is the average within-batch covariance of
selection and gain, equivalently $p(1-p)$ times the mean gain gap
between selected and skipped rows for $0<p<1$. A schedule that
refines whole batches with probability $q$ independently of content
earns $q\mu$. The selector earns $p\mu+A$. Subtraction gives

$$
\Delta(q) = A - (q-p)\mu.
$$

For positive $\mu$, selection wins exactly when
$q < q^* = p + A/\mu$. For negative $\mu$ the inequality reverses,
and for zero mean gain only the sign of $A$ matters. A crossing
outside $[0,1]$ is unattainable. If the budget is an upper bound,
the fixed policy can always decline a harmful extra pass.
Estimate the crossing as a ratio of pooled means. When mean gains
are near zero, use $\Delta(q)$ directly instead of interpreting a ratio.

**From probabilities to milliseconds.** Let $t_D<t_R$ be mean times
for full batches of direct and refined outputs. The two-branch
schedule takes $t_D+q(t_R-t_D)$. Within this range, when $\mu>0$,
the selector can spend less than $(t_R-t_D)A/\mu$ above the
linear time at fraction $p$ and still win. The measured selector time
includes selection, grouping, partial-batch execution and decoding.
The linear interpolation applies only to randomizing whole batches.
Partial batches need their own measurements.

With arbitrary fixed settings, let $L_S,t_S$ denote the selector's
mean loss and time. Find the fastest fixed mixture attaining that
loss or better. Its time margin over selection is

$$
M = \min_{w\ge 0}\left\{\sum_j w_j t_j :
\sum_j w_j=1,\ \sum_j w_j L_j\le L_S\right\} - t_S.
$$

For a feasible finite menu the optimum is a single setting or a mix
of two settings straddling the loss target. At a vertex at most two
weights are positive because there are at most two active constraints
besides nonnegativity. If $M>0$, no mixture can match the selector's
loss within its time. Added overhead less than $M$ preserves that
advantage if outputs and other timings stay unchanged. This general
form also covers fixed depths six and eight in XSum.

**Observed thresholds.** Each row uses 520 batches of 16 drafts.
Percentages are shares of fully refined batches. The calibrated share
comes from 80 separate batches per checkpoint at the local selector's
budget. The last column uses the actual timed local outputs and all
seven fixed settings. Brackets give paired 95% bootstrap intervals.

| Target | Scorer | Calibrated | Local break-even (%) | Transferred break-even (%) | Local margin (ms/batch) |
|---|---|---:|---:|---:|---:|
| TinyStories | GPT-2 | 52.94% | 55.84 [55.36, 56.31] | 48.01 [47.50, 48.49] | 5.41 [4.51, 6.33] |
| TinyStories | Pythia | 52.94% | 55.18 [54.73, 55.63] | 48.32 [47.83, 48.79] | 4.27 [3.38, 5.17] |
| LM1B small | GPT-2 | 52.98% | 55.60 [55.01, 56.19] | 50.70 [50.09, 51.31] | 4.79 [3.71, 5.90] |
| LM1B small | Pythia | 52.98% | 55.84 [55.27, 56.43] | 50.93 [50.36, 51.51] | 5.22 [4.16, 6.32] |

On LM1B small, the transferred GPT-2 ranking beats uniform refinement
at 50% but loses once the fixed policy can refine 50.70% of batches.
On TinyStories the crossing is below 50%. Eliminating the time penalty
alone would still leave a ranking problem there. The transferred fits
were replayed at the local budget and have no timing measurements.

The local margins are roughly 1% of batch time. They describe sensitivity
to extra cost on these T4 runs, with no change to generation quality.
They exclude fitting. We optimized the fixed mixtures again on the
observed test means for this diagnostic only. The original calibrated
comparison remains primary. [Reproduce the estimates and plot](reproduction/README.md#break-even-analysis).

### Should the hardest drafts get another pass?

**Exploratory CPU replay, December 25.** We compared two ways of choosing
eight drafts from each batch of 16. Both use the same 1,153 features
available before decoding, training rows, standardization and ridge
penalty. The difficulty rule predicts GPT-2 loss after direct decoding.
The gain rule predicts how much that loss will fall with mean level-twelve
refinement. Training for gain requires generating and scoring both branches.
The difficulty rule needs only the direct branch.

We replayed the [first study](#gain-prediction-results), [repeat](#smaller-fit-results)
and [medium study](#lm1b-medium-results) using both saved branches of
40,320 drafts. Each fit used its own checkpoint's training data. The
medium study had two independent 4,096-pair fits. We excluded calibration
batches. All original gain decisions reproduced the recorded branches.
The table gives the reduction in mean passage loss from choosing by
predicted gain instead of predicted difficulty, in nats per scored token.
Positive values favor predicting gain.

| Checkpoint | Training rows per fit | Decisions changed | GPT-2 reduction (95% interval) | Pythia reduction (95% interval) |
|---|---:|---:|---:|---:|
| TinyStories | 16,384 | 1,536 / 8,320 | 0.00571 (0.00331–0.00812) | 0.00584 (0.00342–0.00828) |
| TinyStories | 4,096 | 1,778 / 8,320 | 0.00272 (0.00025–0.00517) | 0.00344 (0.00102–0.00585) |
| LM1B small | 16,384 | 5,382 / 8,320 | 0.04526 (0.04089–0.04977) | 0.05039 (0.04601–0.05488) |
| LM1B small | 4,096 | 4,844 / 8,320 | 0.03812 (0.03421–0.04204) | 0.04329 (0.03904–0.04757) |
| LM1B medium | 4,096 | 4,176 / 7,040 | 0.03769 (0.03309–0.04232) | 0.04175 (0.03704–0.04637) |

**Why the direction changes.** Let D and R be the direct and refined
losses. For the half ranked hardest, measure how far its mean D exceeds
the whole batch's mean D. Call this difference the direct gap. Compute
the refined gap on the same rows. The advantage of refining the hardest
half over uniform random allocation is half the direct gap minus half
the refined gap. This follows by subtracting the average reduction from
refining eight random rows from the reduction on the selected eight.

| 4,096 training rows, GPT-2 | Direct gap | Refined gap | Hardest half vs expected random | Predicted gain vs expected random |
|---|---:|---:|---:|---:|
| TinyStories | 0.26016 | 0.19545 | +0.03236 | +0.03508 |
| LM1B small | 0.09748 | 0.12531 | −0.01391 | +0.02421 |
| LM1B medium | 0.11332 | 0.13811 | −0.01239 | +0.02530 |

The difficulty rule identified higher-loss drafts in every comparison.
Refinement narrowed their disadvantage on TinyStories and widened it on
LM1B. On LM1B the hard drafts still improved on average, but other drafts
improved more. Pythia and the larger training sets gave the same pattern.
Taking the complementary eight reverses the advantage over expected
random. The gain selector also beat that alternative in every comparison.
On medium the reductions against the easier half were 0.01290 GPT-2
(0.00917–0.01664) and 0.01574 Pythia (0.01185–0.01971).

**Limits.** The [analysis](reproduction/README.md#difficulty-and-improvement)
uses 10,000 paired whole-batch resamples within workers and holds fits
fixed. Intervals are marginal. Both scorers evaluated the same drafts.
The medium comparison followed inspection of the small-model results.
All drafts had been studied previously. This isolates the training target
at equal numbers of refinements. The difficulty policies have no new
latency measurements or human judgments. Corpus and generator differences
remain confounded.

### Smaller fit and blinded model comparison

**Protocol fixed before submission, December 22.** Fit the same
[ridge rule](#predicting-the-benefit-of-refinement) on 4,096 fresh
pairs per corpus. Use TinyStories seeds 53000–53255 and LM1B seeds
54000–54255. Time the original ten policies on seeds 55000–55599 and
56000–56599 respectively. Keep 80 batches of 16 for calibration and
520 for testing per corpus. Keep the primary timing, diversity and
branch checks. Freeze the fixed-policy mixture using GPT-2 calibration
data before scoring held-out texts with Pythia-410M. Score each distinct
held-out text once per corpus under Pythia, including the actual
partial-batch outputs. Retain the original GPT-2 scores.

For a joint replication, require positive lower 95% bounds on the
learned rule's gain over random, entropy and the fixed mixture on
both corpora under both scorers. Keep the 0.98–1.02 mean time ratio
criterion and the check for a faster and better fixed policy. Use
10,000 paired whole-batch resamples. This tests whether the smaller
fit clears the same controls. It cannot establish equivalence to the
larger fit on earlier drafts.

**Exploratory model preference.** After timing and rescoring, run
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
in FP16 on each T4. Select 80 of the 520 held-out batches uniformly
without replacement per corpus (NumPy seeds 20261224 and 20261225).
Compare each learned output with entropy at the same eight-row budget.
Count identical stripped texts as ties. For differing texts, show
only the two excerpts in both orders with the [fixed rubric](kaggle/judge.py).
Assess character and event continuity on TinyStories and within-sentence
quality on packed LM1B. Ignore unfinished endings.

Take the highest next-token logit among A, B and T (tie), treating
equal maxima as ties. Count a win or loss only if the same policy wins
in both orders. Give stable ties and order disagreements half credit
and report them separately, including choices of the same position
twice. Report the mean over all 1,280 drafts per corpus with a 95%
interval from 10,000 whole-batch resamples, plus the mean on differing
texts. Verify the prompt hash, sampled indices and raw scores. This
single judge does not supply independent reader votes or decide the
primary replication.

Build with `python kaggle/package_tinystories.py --gain-repeat`.
Keep `qwen0.json` and `qwen1.json` beside the extracted `worker0` and
`worker1` directories. Run
`python tests/check_transfer_timing.py <run-folder> --gain --repeat`.

[Private Kaggle gain repeat v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-gain-repeat)
was queued December 22 on T4×2 with a 9,000-second cap. Kaggle reported
9.374 free GPU hours and paid scaling disabled before submission. The
remote script matched the local package after normalizing line endings
and trimming outer whitespace (SHA-256
`d139545c96d0160a08031250156f86fb613c53354239280057008880af1025bf`).
CPU checks covered both small NCM architectures, the pinned Qwen
tokenizer with a reduced Qwen3 network, score deduplication, option
reversal and ties.

### Smaller fit results

**The 4,096-pair replication passed the planned joint test.** The
[audit](results/tinystories/gain-repeat-v1/analysis.json) verified the
remote script, both archives, checkpoint metadata, disjoint seeds and
draft hashes, training coefficients, held-out rankings, calibration
and both orders of every judged pair. We independently recomputed
the 12 gains, their intervals, time ratios and judge estimates. Each
model had 1,280 calibration and 8,320 held-out drafts. Every test
draft was scoreable under both scorers.

Entries show control loss minus selector loss in nats/token, with
95% intervals from 10,000 paired resamples of 520 whole batches.
The time ratio divides mean selector time by mean control time.

| Released checkpoint | Control | GPT-2 gain (95% interval) | Pythia gain (95% interval) | Time ratio |
|---|---|---:|---:|---:|
| TinyStories | Random | 0.03590 (0.03199–0.03989) | 0.03217 (0.02833–0.03601) | 1.00532 |
| TinyStories | Entropy | 0.00933 (0.00634–0.01238) | 0.01036 (0.00745–0.01330) | 1.00114 |
| TinyStories | Fixed mixture | 0.01743 (0.01457–0.02028) | 0.01371 (0.01092–0.01649) | 0.99924 |
| LM1B small | Random | 0.02559 (0.02203–0.02921) | 0.02734 (0.02377–0.03106) | 1.00138 |
| LM1B small | Entropy | 0.02545 (0.02163–0.02930) | 0.03002 (0.02596–0.03407) | 1.00023 |
| LM1B small | Fixed mixture | 0.01132 (0.00881–0.01385) | 0.01334 (0.01067–0.01605) | 0.99979 |

The frozen calibration mixed full mean-twelve refinement on 52.94%
and 52.98% of batches respectively with direct decoding on the rest.
No single fixed setting was cheaper and better. One LM1B random
output differed from its saved branch. We scored the actual output.
Every learned and entropy text matched its branch. The earlier
16,384-pair fits had larger point gains over the mixture on other
drafts. This replication establishes neither equivalence to those
fits nor a speed improvement.

**Diversity and time.** Each entry covers a single T4. Matched-length
Distinct-3 used 8,318 TinyStories and 8,101 LM1B passages. Repeat counts
use all 8,320 per corpus. The learned policy had lower diversity and
more adjacent repeats than entropy on both corpora.

| Model | Policy | Mean ms per 16 | Words/s | Adjacent repeats | Distinct-3 at 80 |
|---|---|---:|---:|---:|---:|
| TinyStories | Random | 429.15 | 3,847 | 26,116 | 41.33% |
| TinyStories | Entropy | 430.95 | 3,835 | 23,863 | 41.38% |
| TinyStories | Learned | 431.44 | 3,831 | 24,084 | 41.27% |
| LM1B small | Random | 472.83 | 3,183 | 409 | 71.68% |
| LM1B small | Entropy | 473.38 | 3,184 | 363 | 71.85% |
| LM1B small | Learned | 473.49 | 3,184 | 377 | 71.46% |

**Qwen preference was inconclusive.** Intervals use 10,000 paired
resamples of 80 whole batches per task. Both include 50%. The score
gives half credit to identical texts, stable ties and order changes.

| Task | Identical | Learned wins | Entropy wins | Stable ties | Order changes | Score on differing texts | Overall (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyStories | 888 | 60 | 57 | 14 | 261 | 50.38% | 50.12% (49.38–50.86%) |
| LM1B small | 520 | 218 | 191 | 0 | 351 | 51.78% | 51.05% (49.96–52.15%) |

Of 392 differing TinyStories pairs, Qwen chose the first position
twice on 82 and the second twice on 9. On 760 differing LM1B pairs
the corresponding counts were 303 and 15. The rest of the order
changes involved a tie in one presentation. This position sensitivity
limits what the automated preferences can tell us about reader quality.

### LM1B small to medium

**Protocol, December 25.** Hold the LM1B dataset, 384-channel tokenizer,
decoding settings and eight-of-sixteen decision fixed. Use the released
[24-layer generator](runtime/config/eval/lm1b-medium.yaml) in FP32 on
both T4s. Verify levels 9–12 against cached decoding, then measure the
peak allocation of a full 16-row batch separately on each device before
fitting. Stop above 85% of that device's memory.

Freeze the [small fit](kaggle/selector_lm1b_small.json) from the
[4,096-pair replication](#smaller-fit-results), including its feature
normalization. Fit one new ridge predictor per T4 on 4,096 paired
medium drafts with GPT-2 labels. Use the original unscaled mean pass.
Keep calibration, test and fit seeds disjoint. Each seed gives 16 drafts.

| Device | Medium fit | Calibration | Test |
|---|---|---|---|
| 0 | 75000–75255 | 77000–77043 | 77044–77263 |
| 1 | 76000–76255 | 78000–78043 | 78044–78263 |

Time the same ten policies as in the replication plus the frozen small
selector. Rotate all eleven policies through every timing position and
reverse order on the second T4. Hash the draft codes and check actual
partial-batch texts against the full branches. Calibrate each selector's
fixed mixture separately by device on GPT-2. Freeze it for both scorers.
Report actual gains against random, entropy and the mixture, time ratios,
faster fixed policies with lower loss, mismatches, repeats and Distinct-3
on common 80-word excerpts.

**Primary prediction.** Pool 440 test batches (7,040 drafts). For each
selector compute the ranking advantage on the full branches as the mean
of `(selected − 0.5) × (direct loss − mean12 loss)`. Test the small
selector's advantage, the medium minus small advantage, and the medium
selector's actual gain over its calibrated mixture. Use GPT-2 and
Pythia-410M, common scoreable rows per scorer and 10,000 paired whole-batch
bootstrap draws stratified by device (NumPy seed 20261225). Require all
six lower 95% bounds above zero and mean medium-to-mixture time ratios
within 0.98–1.02 on each device. Report device estimates separately.
Intervals condition on the fitted models and calibration. This tests
transfer between two checkpoints, leaving a scaling law untested.

**Separate learning curve.** After writing each primary archive, use
remaining time to collect additional GPT-2 training pairs in blocks of
512. Seeds start at 80000 and 90000. Use only complete blocks in order.
Refit on nested training prefixes and report the ranking advantage on
the original test branches as exploratory, keeping the primary fits and
test size fixed. Stop early enough to compress the outputs.

Build with `python kaggle/package_tinystories.py --medium`. The
[runner](kaggle/medium.py) writes `worker0.zip` and `worker1.zip` plus
separate `extra0.zip` and `extra1.zip` if time permits.
Extract each into a same-named directory under the run folder and use
`python tests/check_medium.py <run-folder>`. Report the exploratory
curve at powers of two starting at 4,096 pairs and at the last complete
block on each T4.

[Private medium v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-medium)
was submitted December 25 with an 8,760-second cap. Kaggle reported
8,765 free seconds, zero reservations and paid scaling disabled.
The remote script matched the tested package after normalizing line
endings and trimming outer whitespace (SHA-256
`4e42372b20da8bf8d8d23e14504b6d779c448f3192b4318258a6e364e8d5b473`).

### LM1B medium results

**Audited December 25.** Both the frozen small selector and the local
medium fits beat their own time-matched fixed mixtures. Reusing the
small selector required no medium training pairs. A further benefit
from refitting on 4,096 pairs was uncertain under GPT-2. **The joint
prediction failed** because that interval crossed zero. All other
primary lower bounds were positive and both time ratios passed.

Positive values favor the named selector in nats per scored token.
The first two rows use full-branch ranking gains. The third uses actual
timed outputs. The last row is a secondary comparison. Intervals
condition on both fits and the calibration batches.

| Comparison | GPT-2 gain (95% interval) | Pythia-410M gain (95% interval) |
|---|---:|---:|
| Frozen small over expected random | 0.02312 (0.02015 to 0.02610) | 0.02386 (0.02082 to 0.02687) |
| Medium ranking minus frozen small | 0.00218 (−0.00080 to 0.00512) | 0.00488 (0.00187 to 0.00788) |
| Medium over its fixed mixture | 0.01510 (0.01219 to 0.01802) | 0.01800 (0.01504 to 0.02102) |
| Frozen small over its fixed mixture | 0.01259 (0.00961 to 0.01559) | 0.01277 (0.00973 to 0.01580) |

The ranking gains for frozen small on T4s 0 and 1 were 0.02556 and
0.02067 under GPT-2, and 0.02514 and 0.02258 under Pythia. The changes
from refitting were −0.00021 and +0.00457 under GPT-2, and +0.00386
and +0.00590 under Pythia. The devices used different fits and drafts.
These measurements cannot isolate effects of the hardware.

**Timed controls.** Each cell with two gains lists GPT-2 then Pythia.
Random here means the actual eight-row random draw. Calibration always
chose a mixture of direct and mean level twelve. The share of whole
batches refined was 51.34% and 52.52% for the frozen small selector,
and 51.43% and 52.31% for the local fits.

| Selector | T4 | Over random | Over entropy | Over mixture | Mean batch ms | Time / mixture |
|---|---:|---:|---:|---:|---:|---:|
| Frozen small | 0 | 0.02685 / 0.02525 | 0.03890 / 0.04203 | 0.01827 / 0.01738 | 1,209.10 | 1.00121 |
| Frozen small | 1 | 0.02316 / 0.02477 | 0.03479 / 0.03781 | 0.00691 / 0.00817 | 1,280.41 | 0.99927 |
| Medium | 0 | 0.02664 / 0.02912 | 0.03869 / 0.04589 | 0.01758 / 0.02073 | 1,209.49 | 1.00116 |
| Medium | 1 | 0.02773 / 0.03067 | 0.03936 / 0.04372 | 0.01262 / 0.01527 | 1,280.38 | 1.00011 |

All 7,040 test drafts were scoreable. The four routed policies matched
their corresponding full branches on all 28,160 held-out outputs.
No faster fixed depth had lower mean loss than either selector on
either scorer. Full twelve-level sampling had substantially lower
loss and took about twice as long. This is a comparison within the
medium generator at a specific budget.

**Diversity cost.** Across both devices entropy produced 1,804
adjacent equal word pairs, random 1,913, frozen small 1,944 and
medium 1,997. On the 3,432 and 3,442 common 80-word excerpts, Distinct-3
was 82.69% and 82.79% for entropy, 82.38% and 82.40% for frozen small,
and 82.30% and 82.34% for medium. More predictable text can be more
repetitive. These losses do not measure reader preference.

**Exploratory training curve.** The two primary archives closed before
the workers generated another 24,576 and 20,992 training pairs.
Values below are offline ranking gains over expected random on the
same test drafts, in GPT-2 / Pythia order.

| Pairs per fit | T4 0 | T4 1 |
|---|---:|---:|
| 4,096 | 0.02535 / 0.02901 | 0.02524 / 0.02848 |
| 8,192 | 0.02754 / 0.03043 | 0.02692 / 0.03087 |
| 16,384 | 0.02915 / 0.03338 | 0.02832 / 0.03280 |
| Last block (28,672 / 25,088 pairs) | 0.03040 / 0.03350 | 0.02856 / 0.03280 |

At 16,384 versus 4,096 pairs, the pooled change was +0.00344
(0.00108 to 0.00581) for GPT-2 and +0.00434 (0.00205 to 0.00667)
for Pythia. These paired intervals are exploratory. We did not time
the larger fits or optimize their budgets on fresh drafts.

**Cost and checks.** The last Kaggle log entry was at 8,548 seconds.
The batch profile peaked at 2,202,389,504 bytes on each 15,636,037,632-byte
T4. This excludes scoring. Training took 502 and 507 seconds and
Pythia scoring took 778 and 824 seconds. The [audit](tests/check_medium.py)
reproduced the ridge fits, decisions, splits and text-to-score mappings.
The [aggregate report](results/tinystories/medium-v1/analysis.json)
includes all fixed depths, timings and intervals. The independent
[CPU reproduction](reproduction/README.md#lm1b-medium-transfer)
uses only batch means. Shared-tokenizer size transfer succeeded here.
We still cannot identify why [cross-corpus transfer](#why-does-transfer-fail)
failed or infer a scaling law from two sizes.

### Can the small selector guide a medium refit?

**December 26, exploratory CPU replay.** On the [7,040 archived
drafts](#lm1b-medium-results), we tried keeping the small selector's
prediction and learning a correction from 4,096 local pairs. This uses
the idea of [regularizing toward a source predictor](https://proceedings.mlr.press/v28/kuzborskij13.html).
We tested a fixed source weight of one and an unpenalized source weight
estimated jointly with the correction on the same training rows.
The two fitted weights were 0.474 and 0.437. Each correction used the
original penalties and target normalization. The combined rule is still
linear and ranks drafts before decoding.

Positive values favor the correction over an ordinary 4,096-pair local
fit, in nats per token. Each entry gives the mean and a paired 95%
interval over 10,000 resamples of whole test batches within each T4.

| Source weight | GPT-2 | Pythia-410M |
|---|---:|---:|
| Fixed at one | +0.00067 [−0.00102, +0.00237] | −0.00036 [−0.00212, +0.00138] |
| Estimated | +0.00076 [−0.00042, +0.00194] | −0.00015 [−0.00143, +0.00112] |

Neither version showed a clear gain. Both improved on the first
worker and worsened on the second under both scorers. We retain the
ordinary fit for the timed study. The [aggregate replay](results/tinystories/medium-v1/correction.json)
can be regenerated with `python tests/check_medium_scale.py RUN --pilot`
on the original private medium worker folders. The replay uses the
two saved full branches and adds no timing evidence.

### Refinement budget protocol

**December 26, before the new timing run.** Does the selector still
help when the budget changes? Freeze the two 4,096-pair predictors
from [gain-repeat v1](#smaller-fit-results). Spend one level-twelve
mean pass on 4, 8 or 12 of 16 drafts, without retraining or selecting
a budget on the test data. The [runner](kaggle/budgets.py) uses
TinyStories on T4 0 and LM1B small on T4 1. Keep the same FP32
checkpoints, shared level-eight drafts, decoding and timing boundaries
as in the replication.

**Prediction from previous sessions.** The largest advantage over a
calibrated fixed schedule should occur at 12, even though the ranking
has fewer decisions to change. GPU cost grows unevenly with batch
size. For a time T, express the implied fraction as
`r(T) = (T − T_direct) / (T_mean12 − T_direct)` within each session.
Take r for each entropy budget in [transfer-repeat](results/tinystories/transfer-repeat-v1/analysis.json)
and add the difference in r between learned and entropy at 8 in
[gain-repeat](results/tinystories/gain-repeat-v1/analysis.json).
This extrapolation assumes constant relative ranking overhead.
Compare it with [break-even](#when-does-selection-pay-for-itself)
fractions computed from the replication's [saved ranks and gains](reproduction/selection.npz).

| Checkpoint | Rows | Estimated affordable | Break-even GPT-2 | Break-even Pythia |
|---|---:|---:|---:|---:|
| TinyStories | 4 | 26.73% | 29.61% | 29.07% |
| TinyStories | 8 | 53.01% | 55.84% | 55.18% |
| TinyStories | 12 | 72.50% | 79.86% | 79.36% |
| LM1B small | 4 | 26.10% | 28.81% | 28.82% |
| LM1B small | 8 | 52.55% | 55.60% | 55.84% |
| LM1B small | 12 | 71.85% | 80.29% | 80.74% |

**Design.** Use seeds 120000–120079 and 122000–122079 for calibration,
then 120080–120719 and 122080–122719 for 640 test batches per device
(20,480 fresh test drafts total). Reserve 124000–124003 for verification
and warmup. Rotate all 16 policies, reversing order on device one.
Each position occurs five times per policy in calibration and 40 in
testing. Check that each rule ranks rows identically at all three
budgets. Retain actual timed outputs for any branch discrepancies.

**Comparisons.** At each learned budget, compare to same-count random
and entropy, a mixture of seven fixed settings, and a stronger mixture
over those settings plus all six random and entropy budgets. Calibrate
each mixture independently to minimize GPT-2 loss within the selector's
mean time. Use only calibration batches. Freeze weights for both scorers.
Allow a single setting or two settings mixed independently of content.
Report any unscoreable passages before interpretation.

**Decision.** Use control minus selector mean passage loss in nats per
token. Resample 640 whole paired test batches 10,000 times with NumPy
seed 20261227 plus device index. Use the same draws for every budget
and both scorers within a device. Require positive lower marginal 95%
percentile bounds for all 48 comparisons, feasible calibrations, time
ratios in [0.98, 1.02] and no individual nonlearned policy matching
or improving both time and loss under either scorer. Report failures
by budget. Separately test the ordering prediction by subtracting
each smaller budget's advantage over its own fixed schedule from the
12-row advantage. Require all eight paired lower bounds positive and
all fixed comparisons time-matched. Each budget has its own time limit.
Report throughput, peak allocation, repeats, common-prefix Distinct-3
and branch differences alongside the loss results.

Check the design with `python tests/check_budgets.py`. Build with
`python kaggle/package_tinystories.py --budgets`. After private generation,
extract each archive into RUN/worker0 or RUN/worker1 and run
`python tests/check_budgets.py RUN` for the [audit](tests/check_budgets.py).

**Submission.** Pushed the protocol in `3a658ed` before submitting
[private budgets v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-budgets)
on December 26. Kaggle reported queued with a 14,400-second cap.
Verified the T4 configuration and normalized source SHA-256
`5eb70fe8a467734853162b5d68fcc2bafadd80731b6fbf4d90d4934e525d4f5c`.
Both reduced CPU models passed the routing and audit rehearsal with
simulated scorers.

### Refinement budget results

**December 27 audit of budgets v1.** The [joint test](#refinement-budget-protocol)
failed. Of 48 paired 95% intervals, 43 lay above zero and five included
zero. The separate prediction about the largest advantage passed.
Only **12 of 16** beat all four controls under both scorers on both
checkpoints. Each budget had its own time limit. Moving from 8 to 12
increased mean batch time by 7.9% on TinyStories and 7.5% on LM1B small.

The table gives control minus selector mean passage loss in nats/token.
Positive values favor the selector. The fixed control could mix seven
whole-batch settings. The expanded control could also use random or
entropy selection at any of the three budgets. Intervals are marginal
95% paired batch intervals. See the [full audit](results/tinystories/budgets-v1/analysis.json)
for all controls and the [CPU reproduction](reproduction/README.md#refinement-budgets).

| Checkpoint | Rows | Fixed GPT-2 | Fixed Pythia | Expanded GPT-2 (95% CI) | Expanded Pythia (95% CI) |
|---|---:|---:|---:|---:|---:|
| TinyStories | 4 | 0.01524 | 0.01191 | 0.00150 (−0.00056 to 0.00354) | −0.00067 (−0.00275 to 0.00133) |
| TinyStories | 8 | 0.02574 | 0.02244 | −0.00044 (−0.00274 to 0.00188) | −0.00155 (−0.00388 to 0.00078) |
| TinyStories | 12 | 0.04100 | 0.03876 | 0.00481 (0.00264 to 0.00703) | 0.00560 (0.00341 to 0.00787) |
| LM1B small | 4 | 0.01070 | 0.01187 | 0.00345 (0.00131 to 0.00554) | 0.00420 (0.00195 to 0.00643) |
| LM1B small | 8 | 0.01641 | 0.01884 | 0.00221 (−0.00058 to 0.00488) | 0.00383 (0.00086 to 0.00672) |
| LM1B small | 12 | 0.04240 | 0.04760 | 0.02311 (0.02019 to 0.02592) | 0.02719 (0.02414 to 0.03023) |

All 36 comparisons with same-count random, same-count entropy and
fixed schedules cleared zero. All 24 selector/control time ratios
fell between 0.99706 and 1.00514. No single nonlearned policy matched
or improved both time and loss. The 12-row advantage over its fixed
schedule exceeded both smaller budgets' corresponding advantages
in all eight paired tests. The smallest lower bound was 0.01324
nats/token for TinyStories GPT-2 at 12 versus 8.

**Why the expanded control matters.** On TinyStories the 8-row
selector took 74.34 ms more than direct decoding. Twelve rows cost
102.52 ms extra, only 28.18 ms more than eight. Calibration let the
expanded control use entropy on 12 rows in 71.50% of batches and
decode the rest directly. That buys 8.58 refinements per batch on
average. On LM1B small the corresponding schedule used random
selection on 12 rows in 73.33% of batches. Variable batch costs can
offset the value of better rankings.

| Learned policy | Rows | ms/batch | Drafts/s | Words/s | Peak GiB | Adjacent repeats | Distinct-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyStories | 4 | 319.37 | 50.10 | 5,158 | 0.695 | 4.352% | 39.902% |
| TinyStories | 8 | 355.87 | 44.96 | 4,641 | 0.696 | 3.377% | 39.626% |
| TinyStories | 12 | 384.04 | 41.66 | 4,309 | 0.700 | 2.512% | 39.238% |
| LM1B small | 4 | 403.07 | 39.70 | 3,744 | 1.177 | 0.399% | 69.450% |
| LM1B small | 8 | 447.12 | 35.78 | 3,371 | 1.180 | 0.318% | 69.768% |
| LM1B small | 12 | 480.56 | 33.29 | 3,129 | 1.180 | 0.239% | 69.799% |

Peak is PyTorch allocation during generation on one T4. Distinct-3
uses the first 80 words of the 10,240 TinyStories and 9,964 LM1B
drafts long enough under every policy. At every budget the learned
rule repeated slightly more adjacent words and had lower Distinct-3
than entropy. This run used the original decoder and measured no
reader preferences.

**Integrity checks.** All passages scored. The two workers used
FP32 on Tesla T4s. The 720 draft hashes per worker were disjoint
from the corresponding selector training and replication batches.
Ranks agreed across budgets. Independent extraction from the two
archives matched all 32 arrays of times and losses exactly. All
TinyStories outputs matched the intended branches. For LM1B, 18 of
92,160 routed test outputs differed across four underlying drafts,
including one learned output at 8 and four at 12. Three calibration
outputs differed on one other draft. We kept timed outputs throughout.
Substituting the reference branches and recalibrating changed each
primary gain by less than 0.00001 nats/token and changed no decision.

**Exploratory replay after the audit.** Could the learned selector
itself benefit from alternating between direct decoding and 12 rows?
At the time budget for eight, calibration allocated 12 to 71.18% of
TinyStories batches and 73.60% of LM1B batches. Compared with always
refining eight, the expected GPT-2/Pythia gains were 0.00345/0.00515
and 0.01480/0.01619 respectively. All four intervals cleared zero.
At the four-row budget the TinyStories GPT-2 interval included zero.
These are weighted averages of existing measurements. A fresh run
should execute the schedule and check both mean and tail latency.

### Scheduled refinement protocol

**December 27, before generation.** Does concentrating extra computation
in some batches reduce loss at the time cost of refining eight drafts
in every batch? The previous replay combined existing measurements.
This [run](kaggle/schedules.py) executes each schedule, including its
dispatch, on the released checkpoints in FP32. Each worker keeps its
own [4,096-pair fit](kaggle/budgets.py) and generates batches of 16.

| Phase | TinyStories seeds | LM1B small seeds | Batches per device |
|---|---|---|---:|
| Calibration | 130000–130119 | 131000–131119 | 120 |
| Test | 132000–133679 | 135000–136679 | 1,680 |
| Verification and warmups | 138000, 138002, 138004 | 138001, 138003, 138005 | Separate |

**Calibration.** Rotate all 15 settings through all positions eight
times. Measure the seven whole-batch policies from the [budget study](#refinement-budget-protocol),
random and entropy routing at 4, 8 and 12, and learned routing at 8
and 12. Let t0, t8 and t12 denote mean generation seconds for direct,
learned eight and learned twelve. Require t0 < t8 < t12. Set the
fraction of batches receiving twelve refinements to (t8 − t0)/(t12 − t0).
Decode every other batch directly. Fit two controls by minimizing
calibration GPT-2 mean passage loss subject to mean time at most t8.
The fixed pool contains the seven whole-batch policies. The expanded
pool adds all six random and entropy policies. Each optimum uses at most
two policies. Save the weights before test generation.

**Execution.** Round the expensive branch count to the nearest batch
and share one NumPy permutation across all three schedules per device
(seeds 139000 and 139001). This couples similar costs across comparisons
without inspecting drafts. Each policy generates its own outputs.
Also time direct, full mean at level 12, learned eight and learned twelve.
TinyStories adds the decoder arm below. Rotate all policies through
every position equally, reversing the order on LM1B. Measure from
initial code sampling through conversion to text, including schedule
lookup. Exclude setup, auditing and scoring. Verify common draft hashes,
actual branches, stable ranks, selected rows and disjoint splits. Keep
actual timed texts and report deviations from direct and full branches
where those references apply. Report median, p95, p99, throughput, peak
allocation, adjacent repeats and Distinct-3 on common 80-word excerpts.

**Decision.** Compare the variable schedule with learned eight and
both calibrated controls on both checkpoints. Use mean per-passage
loss in nats/token under GPT-2 (128-token limit) and Pythia-410M
(full passages). Resample paired batches 10,000 times within the
joint scheduled branch combinations, preserving their counts. Use
seeds 139002 and 139003 and marginal percentile 95% intervals,
conditional on calibration. Require all 12 lower bounds for control
minus variable loss above zero, all six observed mean time ratios
within 0.98–1.02 and both variable/eight p95 ratios at most 1.12.
This last operational tolerance allows some latency variation beyond
the previous 7–8% mean overhead of twelve. Direct and learned twelve
are descriptive endpoints. Report failures, including timing misses.
Calibration uncertainty and device-to-device variation remain outside
the intervals.

**Separate decoder decision.** On the same 26,880 TinyStories drafts
compare [contextual decoding](#contextual-decoding) with ordinary
decoding under learned eight. Keep weight 1, eight candidates, one
even/odd sweep and the verified 16 MiB training prefix. Charge the
actual top-k search and sweep to generation. Check ordinary text from
the contextual arm's logits against the original arm, route identity,
special tokens and the suffix after EOS. Require both loss intervals
above zero, fewer space-separated adjacent repeats per word pair and
at most 5% more mean generation time. Report diversity and changed
text counts regardless of outcome. The decoder does not enter schedule
selection or its decision. No reader preference follows from this test.

Run `python tests/check_schedules.py` and package with
`python kaggle/package_tinystories.py --schedules`. After generation
extract each private archive to RUN/worker0 or RUN/worker1, retaining
the calibration subfolders. Run `python tests/check_schedules.py RUN`
for the [audit](tests/check_schedules.py) and paired measurement arrays.

**Submission.** Pushed the protocol in `a8e537d` before submitting
[private schedules v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-schedules)
on December 27. Kaggle reported 23.274 free GPU hours, paid scaling
disabled and the job queued with an 18,000-second limit. Verified the
T4 configuration and normalized source SHA-256
`6693f611d77ec75f96de08fdd9e1808a18aa4f5fcbe41c987fc9955d17335fc4`.
Both reduced CPU models passed generation and audit rehearsals with
simulated timings and scorers.

### Scheduled refinement results

**December 28, schedules v1.** The [joint criterion](#scheduled-refinement-protocol)
failed. The variable schedule beat learned eight and the fixed mixture
under both scorers on both checkpoints. It also beat the expanded
mixture on LM1B small. On TinyStories the expanded mixture used entropy
to select twelve rows in almost the same fraction of batches as the
learned schedule. Neither scorer distinguished those two schedules.

Each worker calibrated on 120 batches, then ran each policy on the
same 1,680 fresh batches of 16. The counts below give the batches
receiving extra computation. All remaining batches decoded directly.

| Checkpoint | Variable, learned 12 | Fixed, full mean 12 | Expanded, 12 rows |
|---|---:|---:|---:|
| TinyStories | 1,197 | 872 | 1,212 by entropy |
| LM1B small | 1,243 | 894 | 1,269 at random |

Positive values favor the variable schedule. Entries are control minus
variable mean passage loss in nats/token with paired 95% intervals.
Times are variable divided by control. All six mean ratios fell within
0.98–1.02. The p95 ratios against learned eight were below 1.12.

| Checkpoint | Control | GPT-2 gain (95% CI) | Pythia-410M gain (95% CI) | Mean time | p95 |
|---|---|---:|---:|---:|---:|
| TinyStories | Learned eight | 0.00515 (0.00350, 0.00682) | 0.00673 (0.00512, 0.00837) | 0.99366 | 1.07318 |
| TinyStories | Fixed | 0.02813 (0.02661, 0.02967) | 0.02630 (0.02479, 0.02782) | 0.99694 | 0.90452 |
| TinyStories | Expanded | −0.00012 (−0.00134, 0.00112) | 0.00035 (−0.00087, 0.00158) | 0.99628 | 0.99718 |
| LM1B small | Learned eight | 0.01584 (0.01431, 0.01738) | 0.01694 (0.01537, 0.01855) | 1.00033 | 1.07217 |
| LM1B small | Fixed | 0.02917 (0.02757, 0.03080) | 0.03151 (0.02983, 0.03318) | 0.99884 | 0.91286 |
| LM1B small | Expanded | 0.01248 (0.01091, 0.01405) | 0.01366 (0.01204, 0.01530) | 0.99713 | 1.00376 |

**Cost and diversity.** Refining twelve rows in some batches let the
selector refine 8.55 drafts on average on TinyStories and 8.88 on LM1B
small for roughly the time of eight. The median and p95 both rose
against always refining eight. The result concerns average cost across
batches. It provides no per-request speedup guarantee.

Timings are milliseconds per batch. Peak is the maximum PyTorch
allocation during generation on one T4. Repeats count adjacent identical
words separated by spaces or tabs per adjacent word pair. Distinct-3
uses the first 80 words on the 26,879 TinyStories and 26,254 LM1B
drafts long enough under every policy for that checkpoint.

| Checkpoint | Policy | Mean | Median | p95 | p99 | Drafts/s | Peak GiB | Repeats | Distinct-3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TinyStories | Direct | 283.89 | 283.62 | 288.09 | 290.34 | 56.36 | 0.758 | 4.9595% | 32.0773% |
| TinyStories | Full mean 12 | 428.85 | 428.60 | 433.53 | 437.64 | 37.31 | 0.783 | 1.1415% | 31.0906% |
| TinyStories | Learned eight | 361.08 | 360.55 | 366.20 | 369.29 | 44.31 | 0.758 | 2.8026% | 31.8418% |
| TinyStories | Learned twelve | 390.10 | 390.02 | 394.43 | 398.48 | 41.02 | 0.762 | 1.9197% | 31.5307% |
| TinyStories | Variable | 358.80 | 387.21 | 393.00 | 397.37 | 44.59 | 0.762 | 2.7897% | 31.8273% |
| TinyStories | Fixed | 359.90 | 425.66 | 434.49 | 436.31 | 44.46 | 0.783 | 2.9756% | 31.8129% |
| TinyStories | Expanded | 360.13 | 388.10 | 394.11 | 396.69 | 44.43 | 0.762 | 2.7478% | 31.8381% |
| TinyStories | Eight with context | 362.84 | 362.50 | 367.67 | 370.91 | 44.10 | 0.759 | 0.7927% | 30.0527% |
| LM1B small | Direct | 334.78 | 334.20 | 339.52 | 342.56 | 47.79 | 1.176 | 0.0319% | 60.3771% |
| LM1B small | Full mean 12 | 492.98 | 493.32 | 497.81 | 499.75 | 32.46 | 1.176 | 0.0686% | 60.8805% |
| LM1B small | Learned eight | 418.41 | 418.30 | 422.26 | 424.24 | 38.24 | 1.180 | 0.0487% | 61.0475% |
| LM1B small | Learned twelve | 446.99 | 446.80 | 452.03 | 453.69 | 35.80 | 1.180 | 0.0596% | 61.1101% |
| LM1B small | Variable | 418.54 | 445.51 | 452.73 | 456.62 | 38.23 | 1.180 | 0.0519% | 61.1499% |
| LM1B small | Fixed | 419.03 | 487.36 | 495.95 | 498.88 | 38.18 | 1.176 | 0.0498% | 61.2931% |
| LM1B small | Expanded | 419.75 | 445.89 | 451.04 | 452.39 | 38.12 | 1.180 | 0.0529% | 61.2291% |

**Integrity.** The private version and source hash matched the submission.
The two archive SHA-256 values in worker order were
`c85e55bcb51f5621a9682e85baa065e9307dbd47a2f24917b5d3753a74a05380` and
`7359d15562231822846b36aecd1a18b1f74b94a4eaa6924580d36834833c845d`.
The 3,600 calibration and test batch hashes were distinct and disjoint
from the budget study, the smaller-fit replication and the corresponding
selector training batches. The [audit](tests/check_schedules.py)
verified the frozen fits, rankings, masks, shared drafts, order and
actual dispatch. Independent extraction matched every recorded batch
time and both losses for all 15 test arms to within 1e−13.

Relative to direct and full mean-12 reference outputs, three TinyStories
texts differed on one draft across learned twelve, variable and expanded.
LM1B had two differences under learned eight and two under expanded on
four drafts, plus six calibration differences on two other drafts.
We retained the actual timed texts. Replacing the differences with
reference outputs in a sensitivity check preserved calibration choices,
branch counts and decisions. Every primary gain moved by less than
0.000003 nats/token.

### Contextual decoder GPU results

**December 28, separate decision.** The [contextual decoder](#contextual-decoding)
passed all three automatic requirements. This comparison holds learned
eight fixed. It uses the same 26,880 TinyStories drafts as the scheduling
test. Both arms agreed on all routing decisions and on the ordinary text
decoded from the logits. The GPU worker checked special tokens and the
suffix after the end token. The decoder made 176,371 token edits and
changed 26,148 passages. No calibration or test batch hash overlapped
the 1,000 batches used to prepare the [reader packets](#full-decoder-study).

| Measure | Ordinary | Contextual | Change |
|---|---:|---:|---:|
| GPT-2 loss | 3.46799 | 3.22385 | 0.24414 lower (95% CI 0.24210–0.24615) |
| Pythia-410M loss | 3.19508 | 2.95233 | 0.24275 lower (95% CI 0.24081–0.24465) |
| Immediate repeats / adjacent pairs | 77,101 / 2,751,007 | 21,881 / 2,760,205 | 71.7% lower rate |
| Passages with an immediate repeat | 22,854 | 14,595 | 8,259 fewer |
| Mean generation time per batch | 361.08 ms | 362.84 ms | 0.49% longer |
| Distinct-3 at 80 words | 31.84% | 30.05% | 1.79 percentage points lower |

Generation includes the top-eight search and both halves of the
neighbor sweep. Fitting and loading the 64 MiB table took 0.277 seconds
once, outside the timing window. The table stayed resident for the
TinyStories test arms. These figures describe one T4 session. The
losses measure predictability. More common phrases can score well even
if a name or event changes. The [pilot](READER_PILOT_V2.md) will check
whether readers can judge wording and continuity separately.

The [aggregate audit](results/tinystories/schedules-v1/analysis.json)
includes the descriptive endpoints and word throughput. Run
`python reproduction/schedule_table.py --check` to reproduce both
decisions from [batch measurements](reproduction/README.md#scheduled-refinement-and-contextual-decoding).

### Two T4 training protocol

**December 28, before training.** [Scale v1](kaggle/scale.py) tests
memory feasibility, throughput and early validation loss. Train both
generators from random initialization, one at a time, across two T4s.
Keep the same frozen 36.43M-parameter TinyStories codec, raw EOS prefix,
12 levels and tied codebook heads. Predict levels 2 through 12 from
the coarser ground-truth codes. Each 128-token window supplies 640
targets. Average cross-entropy in nats per target, without text scorers
or adaptive routing.

| Generator | Layers | Width | Heads | Trainable parameters | FP32 weights and gradients on T4 0 / 1 |
|---|---:|---:|---:|---:|---:|
| 1B | 35 | 1,536 | 24 | 998,707,083 | 3.91 / 4.08 GB |
| 2B | 40 | 2,048 | 32 | 2,023,801,867 | 8.13 / 8.06 GB |

The last column excludes the codec, moments, live activations, caches
and workspace. The first 18 or 20 blocks run on T4 1 and the remaining
blocks on T4 0, which also holds the input and output layers. Recompute
block activations on backward. These stages execute in sequence. Use
FP16 autocast, dynamic loss scaling and FP32 parameter updates.

Use [deduplicated training starts](kaggle/residual.py) in the existing
39551 permutation after reserving 512 development windows and excluding
validation matches. Use the first 4,096 training windows and sample 128
full first windows from validation without replacement (seed 151000).
Use the same order and record both window hashes for each size. Reset
the model seed to 151002 after the kernel benchmark (151001).

Train for up to 512 updates of eight windows, two microbatches of four.
Use row and column second moments for matrices, dense moments for
vectors and scalars, mixing weight `t^(-0.8)`, unit RMS clipping per
tensor and a linear 32-step warmup to an absolute 0.0001 learning rate.
Check a reduced FP32 split model against the unsplit model on both
devices, including all gradients. Compare a fused CUDA C++ normalization
kernel against the eager tensor expression on each device. Require
agreement within 0.00002 relative and 0.000001 absolute tolerance.
Time six alternating groups of 20 calls on one representative matrix.
Use the fused version only if its median is lower. This comparison
measures one operation, not end-to-end acceleration.

Record validation loss at initialization, steps 1, 8, 32, every 64 steps
and the last completed step. Time synchronized updates including encoding
and retries. Exclude the first eight, evaluation and file writes from
throughput. Report text tokens and concept targets separately, peak
allocated and reserved bytes per GPU and skipped updates. The first
stage stops by 5,400 seconds and the second by 12,300 seconds from
script start, checked between updates. Cap the private Kaggle session
at four hours. Save each final model and optimizer state if disk permits.

Count feasibility at each size only after all 512 updates, finite losses,
matching data and an audited checkpoint. Compare early loss at identical
update counts. A loss decrease is an early learning signal. These short
runs cannot establish converged quality, reader preference, a scaling law
or superiority to an autoregressive Transformer.

Run `python tests/check_scale.py` with the public codec and validation
split available, then `python kaggle/package_tinystories.py --scale`.
Use one process with both GPUs visible.

### Two T4 training results

**December 29, Scale v1.** Kaggle completed the private run. Its
uploaded source matched the [training script](kaggle/scale.py) and
runtime packaged from `4c4ed4e`. Both generators trained from random
initialization using the same frozen codec. Each consumed 4,096 first
windows of 128 text tokens, or 524,288 tokens and 2,621,440 concept
targets. The 128 validation windows were the same at every evaluation.
Cross-entropy here measures prediction of concept indices given the
ground-truth coarser codes. It cannot be compared with external text
losses, reader preferences or generation speed.

| Training measurement | 1B | 2B |
|---|---:|---:|
| Trainable parameters | 998,707,083 | 2,023,801,867 |
| Completed updates / skipped attempts | 512 / 0 | 512 / 0 |
| Validation loss at initialization | 8.08389 | 8.08289 |
| Validation loss after 128 updates | 6.36852 | 6.50385 |
| Validation loss after 256 updates | 4.93159 | 4.86738 |
| Validation loss after 512 updates | 3.48991 | 3.44408 |
| Cumulative update seconds | 1,978.16 | 3,482.07 |
| Text tokens/s after warmup | 264.88 | 150.56 |
| Concept targets/s after warmup | 1,324.41 | 752.79 |
| Peak allocated GiB on T4 0 / 1 | 4.52 / 4.29 | 8.65 / 8.17 |
| Peak reserved GiB on T4 0 / 1 | 4.79 / 4.60 | 9.01 / 8.53 |
| Optimizer state across devices, MB | 6.37 | 9.67 |

At step 192 and every recorded step thereafter, 2B had lower validation
loss at the same update count. The final difference was 0.04582 nats
per target. For a descriptive comparison at similar elapsed times, 1B
reached 3.73253 after 1,729.79 seconds (448 updates) and 2B reached
4.86738 after 1,735.31 seconds (256 updates). We chose these nearby
measurements after seeing the logs. Rates exclude the first eight
updates. Cumulative times include them. Both omit evaluation, setup and
file writes. Memory peaks reflect the PyTorch allocator on each card.

The fused normalization passed the numerical check on each card at
each width. The median kernel timings were 0.369–0.575 ms versus
1.308–2.258 ms in eager mode. There was no whole-run eager control.
Sequential execution across cards, activation recomputation and the
factored optimizer all affect the cost. The one run per size gives
no estimate of variation across initializations or a scaling law.

**Verification.** The [audit script](tests/audit_scale.py) checks the
reports, recomputes throughput from all timed steps after warmup,
and verifies the two window hashes agree across runs. The validation
hash also matched a fresh reconstruction from the pinned public data.
The CPU test of the reduced model passed teacher forcing, gradient
agreement and optimizer state reload.

A separate offline CPU job read both full checkpoints from Kaggle.
It verified the configuration, tensor names, shapes, dtypes, parameter
counts per device, finite values, nonnegative optimizer moments, loss
scaler, presence of RNG states and update index 512. All 517 parameter
tensors for 1B and 587 for 2B passed. A second local check of the 1B
file matched the checksum and loaded the parameter and optimizer state
dicts. We did not resume GPU training or independently rescore the full
validation set from the checkpoints.

The [1B log](results/tinystories/scale-v1/1b/metrics.json),
[2B log](results/tinystories/scale-v1/2b/metrics.json) and
[checkpoint audit](results/tinystories/scale-v1/audit.json) are
included. To check the reported rates, step sequences and matching
window hashes from the repository root, run
`python -I tests/audit_scale.py results/tinystories/scale-v1 --reports-only`.
The full audit requires PyTorch and the two private checkpoint files
beside their corresponding logs. Omit `--reports-only` to rerun it.

### Level specialists on eight TPU chips

**Withdrawn before training.** Kaggle acknowledged cancellation of the
queued specialist notebook. The repeat was never admitted and its
automatic submission was disabled. Both designs remain below for
reference. Neither contributes evidence. The replacement is
[dense growth](#dense-growth-on-eight-tpu-chips).

**December 29, before training.** Can level-specific weights improve the
released generator when each prediction uses the same amount of model
capacity as a shared alternative? The earlier billion-parameter pilots
trained from scratch. Here both arms preserve the released predictor at
initialization. Each frozen block gains a parallel two-matrix residual
MLP with 14,336 hidden units and zero initial output weights. Its input
is the same normalized activation as the original MLP. The EOS prefix
always uses the original block.

The first chip handles levels of widths 8, 16, 24 and 32. The other seven
handle 40, 52, 64, 76, 92, 108 and 128 respectively. Each sees the same
eight stories per update. The released block-diagonal attention mask
keeps levels independent given the prefix and their coarser latent inputs.
Padding contributes no gradients. In the shared arm, sum the gradients
of the 640-code mean across devices before clipping. In the specialist
arm, each chip optimizes the mean over its own codes independently.
Use Adam with a peak learning rate of 0.00002, 128 warmup updates and
unit gradient norm clipping. There is one training seed.

| Generator | Unique parameters excluding codec | Active per level including frozen generator |
| --- | ---: | ---: |
| Frozen | 88,605,707 | 88,605,707 |
| Shared | 352,846,859 | 352,846,859 |
| Eight specialists | 2,202,534,923 | 352,846,859 |

Counts include the full bank of frozen output heads. The shared branch
has eight synchronized copies. With both arms resident the FP32 branches
and two Adam moments alone take 47.25 GiB across the host's eight chips.
Record available device memory counters. Neither wall time nor total
unique weights are matched.

Use the Scale training order for up to 32,768 updates (262,144 windows).
The [first submitted script](https://github.com/NipunG2010/tinystories-ncm/tree/0ea9e53)
allows 11 hours including setup. Kaggle's [notebook guide](https://www.kaggle.com/docs/notebooks)
lists nine TPU hours per editing session. The API accepted the longer
timeout, but the first run could be interrupted. Rebuilds now stop
training after eight hours. Log the original 128-window
panel during training. At the last paired update, evaluate the three
predictors on the same 1,024 validation windows as the weighting study.
The primary comparison is specialist minus shared nats per code, averaged
within each story with weights proportional to level width. Report a
paired 95% bootstrap interval over stories and both changes from frozen.
Require lower loss against both controls before pursuing a quality claim.
Level means are diagnostic. The reused panel and one seed limit inference.
Teacher forcing cannot establish generated quality, human preference or
decoding speed. Save BF16 inference weights for a separate sampling study.

Run `python tests/check_specialists.py` with CPU JAX and
`XLA_FLAGS=--xla_force_host_platform_device_count=8`. This checks packed
logits against the released checkpoint, both update rules and the
[PyTorch inference export](kaggle/specialist_inference.py) at reduced
branch width. Build the [TPU experiment](kaggle/specialists.py) with
`python kaggle/package_tinystories.py --specialists`.

#### Six paired initializations

**December 29, before results.** Test whether specialization helps at
smaller active width across six initialization seeds (153101–153106).
The same eight TPU chips each handle one band. Within each arm, JAX
vectorizes the six seeds with separate parameters and Adam states.
Only the shared arm sums gradients over chips. No gradients cross seeds.
Both arms consume each encoded story before advancing the input stream.
These are 12 training trajectories with a common order and validation
panel. They test initialization sensitivity on one dataset.

| Quantity | First run | Six pairs |
| --- | ---: | ---: |
| New MLP width | 14,336 | 2,304 |
| New parameters per branch, 12 × 2 × 768 × width | 264,241,152 | 42,467,328 |
| One specialist model, including frozen generator | 2,202,534,923 | 428,344,331 |
| One shared model, including frozen generator | 352,846,859 | 131,073,035 |
| Resident FP32 weights and Adam moments, both arms | 47.25 GiB | 45.56 GiB |
| FP32 gradients for one arm at a time | 7.88 GiB | 7.59 GiB |
| BF16 inference export, excluding headers | 4.43 GiB | 4.27 GiB |

Multiply branch size by eight chips, two arms, seed count and 12 bytes
for resident state. Add four bytes per parameter for the updating arm's
gradients. Frozen arrays, activations, compilation buffers, collectives
and the runtime are extra. Each [v5e chip](https://docs.cloud.google.com/tpu/docs/v5e)
has 16 GiB. Aggregate memory cannot rescue a chip that overflows.
The repeat allows seven hours through training and 55 minutes for final
evaluation and output. Reaching 32,768 updates requires an average of
10.4 windows/s including setup. Report the terminal paired step even
if it falls short.

Use the same terminal panel and code-weighted endpoint as above. Report
all six paired differences, their mean and the exact two-sided sign
test over initializations, dropping exact ties. Six concordant nonzero
signs give a two-sided probability of 0.03125 under independent fair
signs. Five give 0.0625. Resample whole stories jointly across seeds
for the conditional bootstrap. Do not pool seeds with the wide run or
claim a width effect from unequal training durations.

Build with `python kaggle/package_tinystories.py --specialists-repeat`.
Per-level panel arrays have axes story, seed and level. Load one saved
seed with `residuals(model, path, arm, width=2304, replica=0)`, changing
the zero-based replica index to select another initialization.

### Dense growth on eight TPU chips

**December 29, before results.** The earlier 1B continuation still
trailed the released generator. Can a larger dense model improve from
the same starting predictions? We widen the released Transformer and
insert two initially identity blocks after each of its 12 blocks.
We duplicate channels and split each input weight across its copies in
unequal proportions summing to one. New blocks have zero attention and
MLP output projections and zero output biases. The final normalized
channel copies are averaged before the released heads. This preserves
the starting function in exact arithmetic. We check each BF16 model
against PyTorch before training.

| Quantity | Small | Large |
|---|---:|---:|
| Blocks | 36 | 36 |
| Width | 1,536 | 3,072 |
| Attention heads | 24 | 48 |
| Trainable dense weights | 1,019,215,872 | 4,076,863,488 |
| Weights and Adam moments across eight chips | 9.49 GiB | 37.97 GiB |
| Peak learning rate | 0.000001 | 0.0000005 |

Every level uses every block. We train all four attention and MLP
matrices in each block, or 12 times width squared per block. We freeze
the codec, input and level embeddings, normalization parameters, biases
and output heads. Each chip holds an eighth of each matrix. Attention
heads and MLP neurons are split across chips, with sums before each
residual addition. The models alternate updates on the same eight
stories. Adam has FP32 weights and second moments, BF16 first moments,
128 warmup updates and unit global norm clipping. Width-dependent
learning rates are part of the recipes. This compares matched data
exposure at unequal compute with one initialization per model.

Both training states plus FP32 gradients for the larger update require
62.65 GiB. The larger model's 36 saved FP32 layer inputs add roughly
2.11 GiB **per chip** at batch eight. Temporary buffers, padding,
replicated arrays and the runtime add to this estimate. Each
[v5e chip](https://docs.cloud.google.com/tpu/docs/v5e) has 16 GiB.
The two BF16 inference exports occupy 9.49 GiB before headers.

Stop at 32,768 paired updates or seven hours including setup. Reserve
105 minutes for evaluation and exports within an 8h45m cap. Completing
the maximum requires 10.4 training windows per second including setup.
At 641 input positions per window, the usual six FLOPs per weight per
position estimate gives 5.14 exaFLOPs across both arms at the ceiling.
Recomputing the blocks during backpropagation raises this estimate to
6.85 exaFLOPs before attention, output heads and communication. That
would require about 17% of aggregate peak BF16 throughput over seven
hours. Report actual paired steps, runtime and memory counters.

Use the last paired step without choosing the best development score.
The primary endpoint is large minus small held-out nats per code on
the 1,024-window weighting panel. Weight the 11 levels by code count
and bootstrap paired stories. Also compare both with the original
FP32 release. Report any numerical drift at initialization.

Generate 1,024 passages per path with identical root draws and sampling
seeds. Use the initial small model, both trained models and both
crossovers after level eight including the root. The crossover paths
reuse the corresponding trained model's draft. They ask whether the
coarse or fine predictions account for a change. Score saved texts
separately under GPT-2 and Pythia, with repeat rate, distinct triples,
length and coverage. Bootstrap by paired seed batches. Lower concept
loss alone cannot establish improved stories or reader preference.

Kaggle acknowledged cancellation of Dense Growth v1 before any results.
The six-step study below replaces that comparison. The normalized
script SHA-256 is `3764551026c637460c23ae313fd9e5f5d25e311a81b00bd106afa5384715f76c`.
Build with `python kaggle/package_tinystories.py --dense-growth`.
Run `python tests/check_dense_growth.py` with eight simulated CPU devices
as above. The reduced test checks both expansions, gradient scaling,
Adam updates, exported shards and crossover generation. It does not
test full-size TPU compilation or memory use.

### Can six predictions replace eleven?

**December 29, before training results.** Skipping a residual changes
the error left for the next level. Training against the original
next code would teach the model to correct a different error. We test
whether recomputing the targets along a shorter path makes generation
more reliable at the same number of calls as naive skipping.

After the supplied root, keep levels 1, 3, 5, 7, 9 and 11 (widths
8, 24, 40, 64, 92 and 128). Starting from the encoded story, subtract
each retained quantized contribution in sequence. Recompute each
next nearest code from that residual. Each prediction sees only the
accumulated coarser reconstruction. Omitted levels still receive
auxiliary labels during training but never update that reconstruction.
At generation they require no calls. This removes five of eleven
sequential predictions. The actual time saving must be measured.

In an exploratory CPU check of six schedules on the first 32 development
windows from `scale.get_windows`, the alternating path reconstructed
4,091 of 4,096 input tokens, versus 4,096 for the full codec. This used
the source text to choose codes. Unconditional generation has no such
access. The 1,024-window evaluation panel is separate from development
and was also used in earlier work.

Both arms start from the same 36-layer, width-3,072 expansion above
with 4,076,863,488 trainable weights each. Both use the same optimizer,
peak learning rate of 5e-7, story order, batch size and number of
updates. Only the input and target construction differs. Keep the
last paired step, up to 262,144 windows per arm or 9.5 hours including
setup. Allow another 105 minutes for scoring, generation and exports.

| Training | Eleven predictions | Six predictions |
|---|---|---|
| Original targets | Standard control | Naive skipping |
| Recomputed targets | Check for regression | Proposed short path |

The primary contrast is recomputed minus standard training on the
**same six-step held-out targets**, measured in nats per retained code.
Weight by the 356 retained positions and bootstrap paired windows.
Report the corresponding full-path contrast separately. Losses on
different target sequences are not directly comparable. Also save the
released generator's scores on both paths and codec reconstruction
errors by window.

Generate 1,024 texts per cell using shared roots and per-level seeds.
Rotate cell order across batches, exclude warmup and time from supplied
roots through token IDs, including the CPU codec. Compare the proposed
short path with both naive skipping and the full standard control.
Report paired batch intervals for time, GPT-2 and Pythia losses,
repetition, diversity, coverage and length. External scoring follows
retrieval of the texts. One initialization and automatic scores cannot
establish reader preference.

Run `python tests/analyze_six_step.py results/tinystories/six-step-v1 --score cpu`
on the downloaded outputs. The audit checks the update log, development
scores, window hashes for validation and the panel, matching roots,
and rotated timing order. Add `--verify-data` to reconstruct the training
order from the full pinned dataset. Weight digests are checked only for
exports present locally. Missing hardware counters give no peak estimate.
The two scorers each use their own first 128 tokens and pool loss by
scored token. Count adjacent identical words separated by spaces or tabs,
average Distinct-3 within batches of eight, and pair 10,000 bootstrap
draws across cells. Resample 1,024 windows for code losses and 128
batches for generation. Speed ratios divide baseline time by proposed
time. Other differences subtract the baseline from the proposed result.

Both training states take 75.94 GiB across eight chips. One FP32
gradient adds 15.19 GiB and the saved layer inputs at batch eight add
16.90 GiB. The 108.03 GiB sum is a planning estimate. Allocation
lifetimes, padding, compiler workspaces and communication affect the
peak. The runner probes batches 8, 4 and 2 with both optimizers resident,
accepting a projected peak up to 94% per chip when counters are available.
It defaults to four when estimates are unavailable. Report actual device
counters and paired updates. The full exposure ceiling corresponds to
about 10.96 exaFLOPs for the dense matrices including recomputation.

Kaggle queued private [Six Step v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-six-step)
on one v5e-8. Normalized script SHA-256
`6ab1a8a724fa5310fe38044124ee5ac818634cd1ea42d9b8a4d39dd8eaf0cbe6`.
Use `python kaggle/package_tinystories.py --six-step` to build the
package. With eight simulated CPU devices, `python tests/check_six_step.py`
checks the released full path, short-path inputs and reconstruction,
loss weighting, paired updates and generation. Full TPU fit is unverified.

### Two exits from a shared prefix

**Protocol frozen before results.** Does teaching the last prediction
to accept two different amounts of context make a shorter route viable?
Both routes take the same root and first seven predictions through width
64. The short route goes directly to width 128. The long route first
predicts widths 76, 92 and 108. This is a different intervention from
alternating levels in Six Step v1.

Train two 4.077B generators at equal updates. Keep the full inputs and
targets at the first 512 prediction positions in both arms. For half
of each batch in the mixed arm, replace only the final 128 inputs and
labels with the reconstruction and residual codes from the shorter
context. Alternate the affected rows each step. Block-diagonal attention
keeps omitted levels out of the last prediction. Keep the original
optimizer, story order, 1,024-window evaluation panel and memory checks.
Cap training including setup at 6.5 hours and the full job at 8.25 hours.
The paired 4B trials share data and are separate experiments.

Use the last paired update. On identical eight-prediction targets,
require the upper 95% paired window interval for mixed minus control
loss to be below zero. On the full path require the corresponding
upper bound to be at most +0.01 nats per code. Report both estimates.
Generate 1,024 stories per arm and path, starting at seed 165012 in
increments of 12. Check identical batch prefix hashes across exits
within each arm. Use the same scoring and bootstrap as Six Step v1.

For an offline routing test, rank the eight stories in each mixed-arm
batch by the mean squared change to the latent at prediction seven.
Give the largest four changes the long suffix. Compare mean passage
loss with the exact expectation of uniformly choosing four, under
GPT-2 and Pythia separately. Bootstrap batches and report how many have
scorable text on both branches for every row. Require positive lower
bounds on both gains and ≥99% complete batches for evidence to pursue
this signal. Both suffixes are executed here. Realized adaptive speed
requires a later timed run with actual dispatch.

Build with `python kaggle/package_tinystories.py --dual-exit`. The
prepared v5e-8 script has normalized SHA-256
`4e2068eadeae605c66ca04b7894d7db4fa16f5a226c38f4bf4dced86852386e0`.
Kaggle declined concurrent TPU submission while Six Step occupied the
single batch slot. Audit after completion with
`python tests/analyze_six_step.py results/tinystories/dual-exit-v1 --score cpu`.

The [Colab probe](colab/dual_exit.ipynb) isolates the final prediction
on the released 88.6M generator with one accelerator. Train both arms
for up to 2,048 four-story updates or 90 minutes before final assessment.
Compare final-level loss on the same 128 validation windows for each
path separately. A T4 and a v5e-1 replay the same data. These are
hardware checks and a small-model diagnostic. They cannot count as
independent data replications or establish a speedup in generation.

### Colab dual-exit results

**December 30, 2026.** A single Tesla T4 completed all 2,048 paired
updates in JAX 0.11.1. Each copy of the released 88.6M generator saw
the same 8,192 training windows in batches of four. The control always
trained on the full hierarchy. For two rows per batch, the mixed arm
recomputed the final input and target after skipping predictions 8–10.
Both arms trained on all intermediate predictions. The short path uses
eight predictions plus the supplied root, distinct from simply stopping
at level eight in the earlier timing tests.

The table reports mean loss in nats per code over the final 128 positions
on 128 validation windows. Lower is better. Compare arms within a row
because the target residual changes between paths.

| Predictions | Control | Mixed | Mixed minus control (95% interval) | Relative change | Windows improved |
|---|---:|---:|---:|---:|---:|
| Eight | 0.22404 | 0.13550 | −0.08853 [−0.09698, −0.08039] | −39.52% | 128/128 |
| Eleven | 0.11963 | 0.12227 | +0.00264 [+0.00142, +0.00383] | +2.21% | 48/128 |

The shorter context became easier to use at a small, measurable cost
on the full path. Earlier codes came from the reference story. The
archive contains no sampled stories, generation timings or trained
weights. The intervals use 10,000 paired window bootstrap draws at the
last update and describe variation across windows for this one run.
The 4B experiment evaluates a broader loss over all retained stages.

The [audit](tests/analyze_exit_probe.py) checked all 2,048 paired updates,
the 28 loss arrays at seven checkpoints, exact equality at initialization
and agreement with the reported means. Rebuilding the validation windows
from the pinned split reproduced the hash and confirmed 128 distinct
windows. The training hash was recorded from this run and was not
independently regenerated. Run `python tests/analyze_exit_probe.py exit-probe-Tesla-T4.zip`
on the [notebook](colab/dual_exit.ipynb) download. This archive's SHA-256
was `5b20fd9ad6b34d44dce4634933283ad171f26af1a4980f6e2c84466e71abcb70`.

### Weighting the hierarchy

**December 29, before the paired run.** A TinyStories window has one
supplied root code followed by 11 predicted levels. Treating every code
equally assigns the first four predicted levels only 80/640 of the loss
and the last four 404/640. Earlier decisions also affect the inputs to
every later level at generation time. Does shifting training weight toward
them help when the model must generate its own inputs?

A local inspection of the 1B pilot motivated this test. On six of the
original validation windows the first predicted level scored 7.418 nats
per code against the correct targets and 7.419 after rotating the targets
by one story. Three sampled texts contained repeated words or broken
sentences. These observations motivated the design and are excluded
from the comparison below.

**One controlled change.** Fork the audited 1B weights, optimizer moments,
update index and loss scaler at step 512. Use one T4 per branch. For level
widths $m_j$ and mean cross-entropies $L_j$, minimize either
$\sum_j m_j L_j / 640$ (control) or $\sum_j L_j / 11$ (equal levels).
Both branches see the same 16,384 additional distinct windows in the same
order, eight per update, ending at 2,560 updates and 2,621,440 total text
tokens per branch. Recheck the training prefix, codec revision, checkpoint
hashes and validation losses before continuing. Moving from two devices
to one changes the dropout streams. Reseed both branches by absolute
update and report any numerical retries. Do not claim exact continuation
of the two-device random sequence.

**Prediction test.** Draw 1,024 distinct complete first windows from the
validation file with seed 152100, excluding all training windows and the
original validation panel. The primary mechanism check is mean cross-entropy
over the first 80 predicted codes, weighted by width. Report the other
levels, the original per-code loss and the loss when rotating target
stories within groups of four. The latter checks sensitivity to which
story provided the coarser codes. It cannot measure free generation.

**Generation test.** Sample 64 batches of 16 with seeds 152101 through
152164. Pair root codes across NCM models. Use all levels, unfiltered
sampling at temperature one, a fixed codec and greedy token decoding.
No edits or routing. Measure aggregate GPT-2 negative log likelihood
per scored token, truncated at 128 GPT-2 tokens per story. Track unscored
texts, mean word count, immediate repeats per adjacent word pair and
the fraction of distinct word triples within each batch. Triples never
cross story boundaries. Also sample the two original pilot checkpoints,
released NCM and GPT-Neo and score the held-out stories. Their training
histories differ. Only the two continued 1B models isolate weighting.

**Decision.** Compare equal levels minus control. Use 10,000 paired
bootstrap draws (seed 152099), resampling groups of four validation
windows for prediction and whole batches for generation. Report central
95% intervals. Advance this objective only if both primary loss intervals
lie below zero, the lower bound for distinct triples exceeds −1 percentage
point, the upper bound for repeats is below +0.5 point, at least 99% of
texts are scoreable in each arm and the mean word count ratio is between
0.95 and 1.05. These are screening tolerances, not human quality
thresholds. Check both complete logs, matched inputs and saved states
before interpreting results. One training pair cannot measure variation
across initializations.

Run `python tests/check_level_balance.py` and
`python kaggle/package_tinystories.py --level-balance`. The private
script attaches the Scale v1 output. Stop training after 11,700 seconds
from script start and allow up to 13,500 seconds for the session.
An incomplete branch leaves the comparison open.

With both worker folders under the same output directory, run
`python -I tests/analyze_level_balance.py OUTPUT_DIRECTORY`. The script
checks the input hashes recorded by the workers, sample order, paired
roots and the number of completed updates. It recomputes lexical counts
from the text, including repeats across punctuation for this test,
and uses the recorded GPT-2 scores and per-level losses for the paired
intervals. Distinct-3 is the mean of the 64 within-batch fractions.
The output describes the statistical criteria only. It leaves
verification of the checkpoint tensors to a separate audit.

### Level weighting results

**December 29, Level Balance v1.** Keep the per-code objective. Equal
level weights lowered loss on the first eight codes by 0.0082 nats
per code, then raised it on each of the other ten levels. Even the
first 80 codes, whose share of training weight rose from 12.5% to
36.4%, had higher average loss. The change also raised GPT-2 loss on
freely sampled text.

Both [per-code](results/tinystories/level-balance-v1/code/metrics.json)
and [equal-level](results/tinystories/level-balance-v1/level/metrics.json)
workers reproduced the 1B restart loss of 3.48991. The second worker
also reproduced the 2B restart loss of 3.44408. Each finished 2,048
additional updates with zero skips on the same training windows.
The two runs used 9,260 and 9,403 seconds of update time, respectively,
and each peaked at 8.91 GiB allocated on a single T4. The final
128-window validation losses were 1.84876 and 1.89293 per code.
An independent CPU audit matched both log hashes and verified all
517 parameter tensors, the optimizer state and update count in each
checkpoint. The saved weights have different digests.

| Measure | Per code | Equal levels | Equal minus per code [paired 95% interval] |
|---|---:|---:|---:|
| First 80 codes, nats per code | 4.7011 | 4.7250 | +0.0238 [0.0205, 0.0271] |
| GPT-2, nats per scored token | 5.3079 | 5.3894 | +0.0816 [0.0534, 0.1103] |
| Adjacent repeats (%) | 3.809 | 3.994 | +0.185 [0.055, 0.315] points |
| Distinct triples within batch (%) | 94.699 | 95.044 | +0.345 [0.196, 0.494] points |

The diversity, repetition and length checks passed. Mean word counts
were 104.52 and 104.15. Both arms missed the 99% coverage floor.
GPT-2 scored at least one token in 1,012 and 1,013 of 1,024 outputs,
respectively. All 23 unscored outputs had zero counted words. The
intervals describe sampling variation for this single training pair.

**Reference runs.** On the same 1,024 prediction windows and paired
generation seeds, the original 1B and 2B checkpoints at 512 updates
scored 3.4922 and 3.4482 nats per code. Their generated texts scored
6.2995 and 6.5335 under GPT-2. The order reversed across measures.
At 2,560 updates the per-code 1B model reached 1.8324 and 5.3079,
respectively. Released NCM scored 1.0145 and 2.9801. GPT-Neo and
held-out stories scored 2.6597 and 2.5643 under GPT-2. Training
histories differ, and model loss alone cannot establish reader preference.

**Where is the gap?** Rotating targets within groups of four raised
loss on the first eight codes by 0.00025 nats per code for the control,
0.00005 for equal weighting and 0.09062 for released NCM. At the next
level the increases were 4.107, 4.060 and 4.635. The first prediction
barely distinguished matched from mismatched stories under this test.
That observation alone cannot explain the text gap. In a post hoc
breakdown, multiplying each per-code difference from released NCM by
the level width places just 17.3% of the control's excess code loss
in the first 80 positions. This describes predictions conditioned on
real codes. A direct test of error propagation would switch generators
at successive levels and measure the resulting text under shared roots.

See the [full measurements](results/tinystories/level-balance-v1/analysis.json),
[checkpoint audit](results/tinystories/level-balance-v1/audit.json)
and [CPU replay](reproduction/README.md#weighting-the-hierarchy).

### Selector and decoder protocol

**December 28, before generation.** The [contextual decoder](#contextual-decoder-gpu-results)
improved predictability but reduced the fraction of distinct word
triples. On the earlier CPU test it helped skipped drafts more than
refined drafts. That comparison confounds draft selection and refinement.
In [this experiment](kaggle/retarget.py) we observe both paths for
every training draft and compute both decoders' labels from the same
logits. We keep the released TinyStories generator frozen in FP32.

| Stage | T4 0 seeds | T4 1 seeds | Batches of 16 per T4 |
|---|---|---|---:|
| Fit | 140000–141023 | 142000–143023 | 1,024 |
| Calibration | 144000–144119 | 145000–145119 | 120 |
| Test | 146000–146959 | 148000–148959 | 960 |
| Verification and warmups | 150000, 150002, 150006 | 150001, 150003, 150007 | Separate |

**Selector test.** On each T4 fit two ridge regressions on the same
16,384 feature rows. The target is direct minus refined GPT-2 passage
loss, computed with either ordinary decoding (`plainfit`) or the full
contextual decoder (`gain12_8`). Use the same 1,153 features, scaling
and penalties as in the [original fit](kaggle/gain.py). At test time
both choose eight rows for a level-12 mean pass and both use full
contextual decoding. Also run the previous 4,096-pair selector
(`frozen`), random eight, entropy eight, direct and full refinement.
Use the [15-policy calibration and execution rules](#scheduled-refinement-protocol)
with the new contextual fit and decoder for the fixed, expanded and
variable schedules. The permutations use seeds 150004 and 150005.
All three schedules execute on the new batches. No test loss enters
training, calibration or branch choice.

The primary comparison is against the ordinary-label fit. Require
positive lower 95% bounds on the decrease in mean passage loss under
both GPT-2 and Pythia-410M and a mean generation time ratio in
[0.98, 1.02] on each T4. Separately apply that rule jointly against
the frozen, random, entropy, fixed and expanded controls. Report
the variable schedule and both whole-batch endpoints descriptively.
Report how often the two fitted selectors disagree.

**Decoder test.** The other two arms use the contextual fit's routing
with either ordinary decoding or a table that sets every positive
compatibility score to zero (`penalty`). This penalizes unlikely
neighbors without rewarding common ones. Keep the same training
prefix, weight, eight candidates and even/odd sweep. On the 64 CPU
development drafts, ordinary, full and penalty decoding produced
178, 49 and 60 immediate repeats and 4,074, 4,020 and 4,032 distinct
word triples respectively. This exploratory choice also considered
weights 0.5 and 0.75 and positive score caps of 1 and 2.

Require higher pooled Distinct-3 than full context on the first 80
words of the same eligible passages across the three arms, at least
60% lower pooled space-separated repeat rate than ordinary and at most
5% extra mean time versus ordinary per T4. Require positive lower 95%
bounds under both scorers for ordinary minus full loss and for
`0.2 × ordinary + 0.8 × full − penalty` loss. The latter tests retention
of at least 80% of the predictability gain. Report the full diversity
gap even if these criteria pass.

**Analysis.** Rotate all 12 arms equally in each position, reversing
the order on T4 1. Include sampling through text conversion in timing.
Exclude fitting, verification and scoring. Verify hashes, fitted
coefficients, branch choices, protected positions and the ordinary
outputs of the decoder arms. Use actual timed texts, report branch
mismatches and require complete scores on 30,720 test drafts. Pool
devices equally and resample paired batches within device and joint
schedule branches, retaining counts. Use 10,000 draws with NumPy seed
150008 and marginal percentile intervals conditional on both fits
and calibrations. GPT-2 uses the 128-token limit and Pythia scores
full passages. These are automatic comparisons. The separate reader
study keeps its original decoder, selector and assignments.

Run `python tests/check_retarget.py` before packaging with
`python kaggle/package_tinystories.py --retarget`. Extract each private
archive into `RUN/worker0` or `RUN/worker1` and run
`python tests/check_retarget.py RUN` to audit and summarize the results.

### Selector and decoder results

**December 28.** [Retarget v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-retarget)
ran on two T4s in FP32. The [protocol](#selector-and-decoder-protocol)
was fixed in `e135612`. Each device supplied 16,384 paired training
drafts, 1,920 calibration drafts and 15,360 test drafts. The two fits
disagreed on 3,574 of 30,720 decisions (11.63%). The table gives
control minus contextual-fit loss in nats per token with 95% intervals.
All 12 device-level timing ratios were within 2% of parity.

| Control, all with full context | GPT-2 | Pythia-410M |
|---|---:|---:|
| Ordinary-label fit | 0.00084 [0.00010, 0.00156] | 0.00070 [−0.00003, 0.00143] |
| Frozen selector | 0.00208 [0.00112, 0.00302] | 0.00218 [0.00125, 0.00315] |
| Random eight | 0.02548 [0.02389, 0.02710] | 0.02392 [0.02232, 0.02556] |
| Entropy eight | 0.00559 [0.00451, 0.00674] | 0.00667 [0.00556, 0.00783] |
| Fixed schedule | 0.01343 [0.01158, 0.01529] | 0.01909 [0.01724, 0.02095] |
| Expanded schedule | 0.00180 [0.00047, 0.00314] | 0.00080 [−0.00051, 0.00217] |

**Both selector tests failed.** Pythia intervals crossed zero against
the ordinary-label fit and expanded schedule. The latter mixed direct
decoding with entropy at twelve refinements. The variable schedule
produced GPT-2/Pythia losses of 3.22257/2.94889 in 377.37 ms per batch.
The endpoints were 3.41455/3.15069 for direct (299.69 ms) and
3.08366/2.79987 for refining all sixteen (453.17 ms).

**The decoder passed.** These three arms used the same contextual-fit
allocation. Distinct-3 counts unique word triples in matched 80-word
excerpts from 30,717 eligible drafts. Repeat rates use all passages.

| Decoder | GPT-2 | Pythia | Immediate repeats | Repeat rate | Distinct-3 | ms per 16 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 3.46629 | 3.19301 | 88,008 | 2.7986% | 30.805% | 377.48 |
| Full context | 3.22323 | 2.95094 | 25,291 | 0.8016% | 29.009% | 379.55 |
| Penalties only | 3.25180 | 2.98003 | 33,234 | 1.0551% | 29.699% | 379.83 |

Penalties alone recovered 0.690 of the 1.796 percentage points of
lost diversity, leaving a 1.106-point gap. They reduced repetition
by 62.3% versus ordinary at 1.10% and 0.15% extra time on each T4.
The full-context loss gains were 0.24306 [0.24116, 0.24498] and
0.24207 [0.24020, 0.24396]. Penalties retained 88.25% and 87.98%
of those gains. The excess above the 80% threshold was 0.02004
[0.01912, 0.02095] and 0.01932 [0.01842, 0.02022]. Full context
still gave the lowest repeat rate and losses of the three. Reader
preferences remain open. The issued reader packets use full context.

**Audit.** The remote script matched the packaged source. The
[audit](tests/check_retarget.py) checked the four fitted regressions,
4,208 distinct fit/calibration/test batch hashes, schedule assignments,
routes, ordinary outputs and score alignment. Eight of 197,696 checked
route outputs differed from their corresponding whole-batch texts.
We kept the timed outputs. A separate calculation from the two worker
archives reproduced all 16 loss contrasts and bootstrap intervals,
repeat counts and diversity. The [aggregate report](results/tinystories/retarget-v1/analysis.json)
omits individual passages. Both scorers measure predictability. GPT-2
also supplied the training labels.

### LM1B medium training size protocol

**December 26, before generating fresh drafts.** Does the exploratory
benefit of fitting on 16,384 paired examples survive actual generation
at matched time? The [previous replay](#lm1b-medium-results) used test
drafts already examined. This study fixes the pair counts and tests
both fits on new seeds. Use the same released LM1B medium generator,
FP32, tokenizer and 1,153 features as before. Keep the generator frozen.

| Per T4 | T4 0 seeds | T4 1 seeds | Batches of 16 |
|---|---|---|---:|
| Fit | 110000–111023 | 112000–113023 | 1,024 |
| Calibration | 114000–114047 | 115000–115047 | 48 |
| Test | 114048–114527 | 115048–115527 | 480 |
| Verification, profiling, warmup | 116000, 116002, 116004 | 116001, 116003, 116005 | Separate |

Each device fits two [ridge predictors](kaggle/medium.py) independently.
Use the first 256 fitting batches for the smaller fit and all 1,024
for the larger fit. Estimate normalization on the corresponding subset
only. Keep the entropy and latent penalties at 0.001 and 1. Record
the shared pairing cost and each regression time outside generation.
GPT-2 supplies the labels. Pythia-410M scores only held-out outputs.

The twelve policies are the [previous eleven](#lm1b-small-to-medium)
plus the second local fit. In archive filenames, `gain12_8` now
denotes 16,384 pairs, `local4k12_8` the nested 4,096 and `small12_8`
the frozen small-model fit. Each selects eight drafts for a single
mean pass at level twelve from level eight. Rotate policy order within
devices and reverse on T4 1. Each policy appears in each position
four times in calibration and forty times in testing. Check the shared
draft codes, scores, branch mismatches, peak memory, words per second,
adjacent repeats and Distinct-3 on common 80-word prefixes.

**Primary decision.** Use the actual timed outputs on 15,360 test
drafts. Compare the 16,384-pair fit with the nested fit, frozen small
fit, random, entropy and its own fixed mixture. Choose the mixture
separately on each T4 from the seven fixed policies using only GPT-2
calibration loss and the larger fit's mean calibration time. Freeze it
for both scorers. Require all ten lower 95% bounds on control minus
selector passage loss to exceed zero. Each mean time ratio must lie
in [0.98, 1.02] on each device. Both calibrations must be feasible.
Reject a joint win if any fixed policy matches or beats both mean
loss and mean time on either device under either scorer. Report any
unscoreable test row before drawing a conclusion.

Use 10,000 paired whole-batch bootstrap draws, NumPy seed 20261226,
resampling 480 batches independently within each device and pooling
equally. Report marginal percentile intervals conditional on these
fits and timing sessions. A joint win would support a larger selector
training set at this budget. It would leave reader preference open.
The [audit](tests/check_medium_scale.py) separately replays two ways of
using the small selector as a prior on the 4,096-pair fits. Neither
replay enters the primary decision.

Run `python tests/check_medium_scale.py` to check the design, then
`python kaggle/package_tinystories.py --medium-scale` to build the
private package. After a run, extract each worker ZIP into its own
`worker0` or `worker1` folder under a fresh directory and run
`python tests/check_medium_scale.py RUN` with that directory. Keep
raw text, feature matrices and worker archives private.

Kaggle accepted [private medium-scale v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-medium-scale)
on December 26 after the protocol was committed in `461756e`. The cap
is 18,000 seconds. Paid scaling was disabled. We verified the T4
setting and normalized remote script SHA-256
`c186e0fd46fe6a4b70ab1499777b72bd8c962de5f99650fb1e08d4a7877656c1`.

### LM1B medium training size results

**December 26.** The larger fit passed all ten loss comparisons and
all timing checks in the [protocol](#lm1b-medium-training-size-protocol).
Every test passage was scoreable. On 15,360 fresh drafts, the smaller
fit already captured most of the gain over random selection. Quadrupling
the training pairs added about 0.003 nats per token.

| Control | GPT-2 gain (95% CI) | Pythia-410M gain (95% CI) | Time ratio T4 0 / T4 1 |
|---|---:|---:|---:|
| Nested 4,096 pairs | 0.00294 (0.00126–0.00467) | 0.00347 (0.00167–0.00530) | 1.00044 / 0.99916 |
| Frozen LM1B small | 0.00476 (0.00269–0.00673) | 0.00423 (0.00221–0.00623) | 1.00022 / 0.99956 |
| Random | 0.02802 (0.02521–0.03086) | 0.02815 (0.02527–0.03104) | 1.00096 / 1.00026 |
| Entropy | 0.04333 (0.04004–0.04667) | 0.04524 (0.04180–0.04874) | 1.00023 / 0.99985 |
| Calibrated fixed schedule | 0.01653 (0.01457–0.01849) | 0.01674 (0.01466–0.01880) | 1.00358 / 0.99878 |

Gains are control loss minus 16,384-pair selector loss in nats per
token, averaged over passages. Ratios divide selector time by control
time separately on each device. Both schedules mixed direct decoding
with mean level twelve, refining 51.71% and 52.53% of batches. No fixed
policy matched or improved both means on either T4 under either scorer.
Intervals condition on the two fits and timing sessions.

**Execution and cost.** The [audit](tests/check_medium_scale.py) verified
drafts, ranks, scorer coverage, disjoint seeds and both nested fits.
On T4 1 the same test draft differed from its full-batch branch by
one word under all three learned rules and entropy. One calibration
draft differed under the frozen small rule and entropy. Random had
no mismatches. All comparisons retain the actual outputs.
Producing 16,384 training pairs per device took 2,035 and 2,032 s.
Regression took 0.25 s for the smaller fit and 0.79 or 0.72 s for
the larger fit. Generation with the larger fit took 1,269 and
1,262 ms per batch, with 1,191 and 1,195 words/s and peak allocated
memory of 1.99 GiB per T4. Timing excludes fitting and scoring.

**Trade-offs.** On the common 7,504 and 7,487 prefixes of 80 words,
Distinct-3 was 0.7689 and 0.7685 with the larger fit versus 0.7730
and 0.7735 with entropy. Adjacent repeat rates on complete passages
were 0.298% and 0.300% versus 0.279% and 0.275%. Both exploratory
corrections around the small selector again had intervals spanning
zero under both scorers. These measurements leave human preference open.
See the [report](results/tinystories/medium-scale-v1/analysis.json)
and [CPU reproduction](reproduction/README.md#lm1b-medium-training-size).

### XSum development

**December 25, CPU pilot.** The [released XSum model](runtime/config/eval/xsum.yaml)
uses a 512-token source and nine levels of soft codebook decisions.
We retained its frequency and adjacency penalties, KV cache, EOS
handling and maximum 48 output positions. The [runner](kaggle/xsum.py)
uses the model and dataset revisions pinned in [tinystories.py](kaggle/tinystories.py)
and checks all four artifact digests before loading. The runtime now
accepts an explicit CPU device. CUDA remains the default.

**Source boundary.** The pinned dataset release contains only the test
passages and references. All 11,334 passage records have 560 positions.
The last 48 positions contain target-side tokens. The data loader
keeps only positions 0–511 for the model, including right padding.
References are used for duplicate screening and scoring. This is an
internal split of released test data. Do not compare these scores with
published full-test benchmarks.

Keep rows in release order, skipping any empty source or repeated
512-token input or repeated reference after case folding and whitespace
normalization. This left 11,321 rows. Permute the original zero-based row
indices with NumPy's default generator and seed 20261225. The split
manifest hashes each ordered array as little-endian signed 64-bit
integers. These checks do not exclude near-duplicate news coverage.

| Partition | Rows | Purpose |
|---|---:|---|
| Development | 128 | Verify the decoder and choose the split depth |
| Fit | 4,096 | Learn paired ROUGE-L improvement |
| Calibration | 896 | Choose a time-matched mixture of fixed depths |
| Held out | 6,048 | Compare generation policies once frozen |
| Unused | 153 | Excluded from the experiment |

**Observed scores on development only.** For each source we decoded
the soft latent at four points in the same trajectory. The first
batch of four also ran independently at depths six, seven and eight.
All three exits reproduced both the matching codes and latent exactly.
The nine-level tokens matched ordinary full generation. Use the
upstream stemmed ROUGE F1 metrics, averaged over summaries and
multiplied by 100. The last column counts changes in ROUGE-L when
continuing from that depth to level nine.

| Depth | ROUGE-1 | ROUGE-2 | ROUGE-L | Mean words | Improved / worse / tied |
|---|---:|---:|---:|---:|---:|
| 6 | 35.62 | 10.12 | 28.51 | 16.99 | 73 / 41 / 14 |
| 7 | 35.70 | 12.03 | 29.39 | 17.05 | 61 / 38 / 29 |
| 8 | 35.95 | 12.95 | 29.41 | 17.09 | 52 / 34 / 42 |
| 9 | 36.94 | 15.09 | 31.28 | 17.13 | Reference depth |

**Next decision.** Use level seven for the draft and continue selected
rows to nine. Level eight gained only 0.02 ROUGE-L points over seven
on this sample. Stopping at seven leaves two passes to allocate.
These outcomes show variation in the value of refinement. They do
not yet show that this variation is predictable, that partial batches
save time or that the summaries are more factual.

Reproduce the [development report](results/tinystories/xsum-dev/analysis.json)
with the project requirements and the public artifacts. The audit checks
the source boundary, partition hashes, disjointness and score counts.

```sh
python kaggle/xsum.py --out results/tinystories/xsum-dev/replication.json
python tests/check_xsum.py results/tinystories/xsum-dev/replication.json
```

### XSum conditional generation

**December 25, implementation check on CPU.** The [generation loop](runtime/models/next_concept.py)
encodes the 512 source positions once, including the query for the
first level. The [XSum policies](kaggle/xsum.py) rank the 16 rows just
after the seventh soft codebook contribution. A stable descending sort
chooses eight rows. Only these eight enter the last two transformer
passes, at widths 40 and 48. Block-diagonal attention caches source
keys and values only. The routing step gathers those tensors and the
padding mask in selected order, then puts updated latents back in
their original rows. The token decoder runs once on the assembled batch.
The shared codes returned by a routed call end at level seven.

The entropy score averages the entropy of the 32 unfiltered level-seven
distributions before hard sampling. The gain selector adds 384 channel
means, second moments and mean squared differences between neighboring
positions, giving 1,153 features in total. The [ridge fit](kaggle/gain.py)
uses the change in stemmed ROUGE-L F1 from level seven to nine. A second
fit uses one minus draft F1 for the planned difficulty comparison.
References enter scoring only after generation. A random ranking uses
a separate generator. The four fixed policies stop at levels 6–9.

**Verification.** Use the first 32 development IDs for disposable fits
and the next 32 for the branch check. Seed the random rankings with
20261226 and 20261227, one per batch. The two batches include 13 padded
and 19 unpadded sources. For each policy, the [audit](tests/check_xsum.py)
checks the shared codes, scores, selected indices, cache and mask shapes,
batch size at every level, prefix and decoder call counts, skipped latents,
all 48 output positions and the text after EOS handling. Independent
seven- and nine-level runs supply the reference branches.

| Policy | Outputs checked | Continued | Skipped | Token mismatches | Largest absolute latent difference |
|---|---:|---:|---:|---:|---:|
| Random | 32 | 16 | 16 | 0 | 0.00000858 |
| Entropy | 32 | 16 | 16 | 0 | 0.00000703 |
| Predicted gain | 32 | 16 | 16 | 0 | 0.00000870 |

All 4,608 output positions matched, including positions after EOS.
Skipped latents were bitwise identical. Continued latents differed
slightly in FP32 at the smaller batch size. The [aggregate report](results/tinystories/xsum-dev/routing.json)
contains no source text, references, summaries or fitted weights.
This check measures implementation fidelity only. The three policies
reuse the same 32 articles. The 4,096 fit, 896 calibration and 6,048
held-out articles remain reserved. Repeat the branch audit on each
T4 before using its timing results.

The first command uses a small random model offline. The second uses
the pinned public artifacts and verifies the original split manifest
before running the released model. Both commands require the project
dependencies. Run Python with assertions enabled.

```sh
python tests/check_xsum.py
python tests/check_xsum.py results/tinystories/xsum-dev/analysis.json --routing results/tinystories/xsum-dev/recheck.json
```

### XSum CPU rehearsal

**December 25, development only.** We ran the seven policies on the
released model in FP32. We reused the same 128 articles as the
[depth pilot](#xsum-development), in the published order. The first
32 supplied temporary training pairs, the next 32 exercised calibration
and the final 64 supplied the comparison below. Two sequential CPU
workers each handled half of every partition. The 32 calibration
articles overlap the earlier [routing check](#xsum-conditional-generation).
These checks are not independent replications.

The [audit](tests/check_xsum_timing.py) decoded and scored 672 outputs
from 96 articles across seven policies. All 288 routed summaries matched
the selected fixed branches across all 13,824 token positions and after
text decoding. Combining the training pairs with the fixed outputs
reproduced the original 128-article ROUGE-L means at seven and nine
levels to within 3 × 10⁻¹⁶ on the 0–1 scale.

| Policy | ROUGE-L × 100 | Mean words | Unmatched name candidate | Unmatched number |
|---|---:|---:|---:|---:|
| Fixed 6 | 31.22 | 16.63 | 41/64 | 11/64 |
| Fixed 7 | 31.76 | 16.67 | 38/64 | 12/64 |
| Fixed 8 | 31.84 | 16.69 | 38/64 | 11/64 |
| Fixed 9 | 33.59 | 16.89 | 38/64 | 12/64 |
| Random | 33.17 | 16.73 | 37/64 | 12/64 |
| Entropy | 32.76 | 16.84 | 38/64 | 11/64 |
| Predicted gain | 32.19 | 16.73 | 36/64 | 12/64 |

**The temporary fit missed an opportunity to improve selection.**
Replaying the two fixed branches gives 32.68 for uniform random
selection in expectation. Selecting the eight largest actual gains
in each batch would score 34.72, but requires the references. The
learned ranking fell 0.49 points below expected random. Selecting the
eight highest predicted draft errors scored 33.18 and selecting the
complement scored 32.17. These comparisons use only four batches and
32 examples to fit 1,153 features. We draw no conclusion about a fit
on 4,096 pairs or performance at matched GPU time.

The lexical screen also flagged **40 of 64 reference summaries** for
name candidates and **11 of 64** for numbers. Treat these as measures
of exact source overlap. They cannot identify factual errors.
The [aggregate report](results/tinystories/xsum-dev/rehearsal.json)
includes ROUGE-1 and ROUGE-2. Each mismatch array counts token positions,
affected rows and differing decoded summaries, in that order. We omit
CPU timings, intervals and a pass decision. All reserved fit, calibration
and test articles remain available for the comparison below.

### XSum comparison protocol

**December 26 submission.** Kaggle accepted [private XSum v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-xsum)
with a 10,800-second cap. The free quota was 30 hours with paid
scaling disabled. Verified the T4 setting and normalized remote
script SHA-256 `a9bdefc732078b5a4d070bb84b400f87d5eeb7cfacd4d5f5855e2f3df1f484ce`.
The script requires two T4s and successful development checks on both
before fitting. Submission alone supplies no results.

**December 25, before evaluating the reserved articles.** Can a model
predict which summaries will gain the most ROUGE-L from two more passes?
The primary comparison uses the summaries produced during timed generation.
The [secondary analysis](JMLR_PLAN.md#manuscript-and-submission) asks whether
the same features work as well when trained to predict draft error.

**Allocation.** The [runner](kaggle/xsum_timing.py) checks the ordered
[split hashes](results/tinystories/xsum-dev/analysis.json) before use.
Divide each partition in half, preserving order and whole batches of 16.
Use the released decoder in FP32, with the sampling and penalty settings
described [above](#xsum-development). Keep the generator frozen.

| Stage | Per T4 | Use |
|---|---:|---|
| Development | Same 64 articles on both devices | Check all three routes against independent exits before proceeding |
| Fit | 2,048 pairs | Save level-seven features and both branch scores |
| Calibration | 28 batches | Choose a fixed schedule for each device |
| Test | 189 batches | Measure the frozen policies on 6,048 articles in total |

Each device fits the same two ridge regressions to the combined 4,096
pairs in the same order. Standardize the features on those pairs, center
the target and penalize squared coefficients by 0.001 for entropy and 1
for each remaining feature, using mean squared error. Check that both
devices produce identical parameter hashes. No reference text, target
tokens or score enters the generator.

**Timing.** Warm each policy once on development positions 32–47
(zero-based). Rotate the order 6, 7, 8, 9, random, entropy, gain by one
position per batch and reverse each rotation on the second T4. Each
policy occupies each position four times in calibration and 27 times
in testing on each device. Random ranks use separate device generators
seeded with 81000 or 82000 plus the zero-based batch index, counting
calibration first. Generate all seven outputs independently on each
batch. Require equal level-seven draft codes where that level is reached.

Synchronize the device before starting the clock. Include transfer of
the pretokenized article, encoding, routing, continuation, token choice,
return to the host, text decoding and final synchronization. Exclude
loading, fitting, generator seeding, scoring and logging. Record peak
allocated GPU memory and fitting times separately. Report measured mean,
median and p95 batch latency and aggregate words per second per device.

**Time budget.** For each device maximize mean calibration ROUGE-L under
the gain policy's mean time. Consider all four fixed depths and every
two-depth interpolation across that budget. Freeze the weights and
apply them to paired test results. This estimates a schedule that draws
one depth for the whole batch independently of content. Only its expected
time and throughput are available. If even the fastest fixed depth exceeds
the calibration budget, report that depth and mark the comparison infeasible.

**Source check.** The [audit](tests/check_xsum_timing.py) compares each
summary with the decoded source prefix. Count summaries with at least
one unmatched name candidate and, separately, at least one unmatched
number. Also report the rates of mentioning either type, mean word
count, ROUGE-1 and ROUGE-2. Use the same checks on the references.

- Normalize Unicode with NFKC and convert right single quotes to
  apostrophes. Keep internal hyphens and apostrophes in words. Ignore
  case and trailing possessive `'s` when matching whole words anywhere
  in the source. A summary candidate starts with an uppercase letter,
  has more than one normalized character and falls outside the frozen
  `EXCLUDE` list in the audit.
- Match digit strings after removing thousands separators. Preserve
  decimal parts. This rule ignores signs, units and context. An article
  can mention a number in a different role. A correct paraphrase or
  information beyond the first 512 tokens can also trigger a flag.
  Neither flag measures factual accuracy.

**Decision rule.** The [analysis](reproduction/xsum_table.py) resamples
189 whole paired batches per device with replacement, independently
within each T4, for 10,000 draws with NumPy seed 20261226. Average the
devices equally. Use marginal 2.5th and 97.5th percentiles, conditional
on the fitted rules, calibration weights and these two timing sessions.
Require all of the following for a positive primary result.

1. Against each of random, entropy and the calibrated fixed schedule,
   the lower bound for gain minus control in mean ROUGE-L F1 exceeds zero.
2. The ratio of mean generation times lies in [0.98, 1.02] on **each**
   device against each control. Both calibrations are feasible. No
   individual fixed depth matches or exceeds the gain policy's mean
   ROUGE-L in the same or less mean time across devices.
3. For both source flags against each control, the upper bound on
   the increase is at most one percentage point. We chose this as a
   screening tolerance of one additional flagged summary per 100.
   It has no established relationship to a reader's judgment of harm.

**Branch checks and secondary analysis.** Reconstruct the intended
output from fixed levels seven and nine. Count differing token positions,
affected rows and changed decoded summaries separately, including token
changes after EOS. Keep actual outputs in the primary analysis. On
the saved branches compare the gain ranking to the eight highest
predicted draft errors and to the exact complementary eight. Both
paired lower bounds must exceed zero for the secondary prediction.
Report the expected score for uniform random selection and the best
eight choices in hindsight. The latter uses reference scores and is
only an upper bound for selection between these two branches.

**Reproduction.** Install the project requirements and run from the
repository root. The first command uses synthetic data. The next two
use public artifacts and only the 128 development IDs. Choose a fresh
output directory. The final command recomputes policy means from the
numeric batch archive with NumPy alone.

```sh
python tests/check_xsum_timing.py
python kaggle/xsum_timing.py .cache/xsum-rehearsal --dev
python tests/check_xsum_timing.py .cache/xsum-rehearsal --dev
python reproduction/xsum_table.py .cache/xsum-rehearsal/batches.npz --dev
```

Build the private two-T4 package locally with
`python kaggle/package_tinystories.py --xsum`. Building it submits
no job. After a separate GPU run, extract each worker archive under
`.cache/xsum-study/worker0` or `.cache/xsum-study/worker1`. Run
`python tests/check_xsum_timing.py .cache/xsum-study` to verify and
score the private outputs, then
`python reproduction/xsum_table.py .cache/xsum-study/batches.npz`
to reproduce the decision from numeric measurements. Keep article IDs,
tokens, features and worker archives private.

### XSum results

**December 26.** Both [planned tests](#xsum-comparison-protocol) passed.
Using 4,096 fitting pairs and 896 calibration articles, the selector
reached **29.193 ROUGE-L** on 6,048 disjoint articles. Each T4 continued
eight of sixteen summaries from level seven to nine. Scores below are
100 times mean F1. Intervals are paired across batches within each T4.
All splits come from the released test set, so these results support
an internal comparison only.

| Control | ROUGE-L | Selector gain (95% CI) | Time ratio T4 0 / T4 1 | Upper 95% limit on added name / number flags (percentage points) |
|---|---:|---:|---:|---:|
| Random | 28.977 | 0.216 (0.120–0.310) | 1.00017 / 1.00003 | +0.033 / +0.546 |
| Entropy | 28.781 | 0.412 (0.311–0.511) | 1.00011 / 1.00012 | −0.132 / +0.231 |
| Calibrated fixed schedule | 28.958 | 0.235 (0.171–0.300) | 0.99797 / 1.00225 | −0.052 / +0.262 |

Both schedules were feasible, using depth nine on 54.51% and 50.83%
of batches and seven otherwise. No single depth matched or improved
both time and ROUGE-L. Depth nine for every article scored **29.437**
and took **6.91% longer** on average. With eight continuations, the
best choices in hindsight scored 30.712. The learned ranking captured
about 15% of that gap above expected random (28.931).

**Source checks.** The selector scored 35.99 ROUGE-1 and 12.94 ROUGE-2
at 17.06 words per summary. An unmatched name candidate occurred in
60.66% of summaries and an unmatched number in 16.55%. References
themselves triggered these flags in 66.75% and 20.24% of cases.
All upper bounds were below the one percentage point tolerance.
The lexical checks are noisy and cannot establish factual accuracy.

**Secondary comparison.** On saved branches, predicting improvement
beat prioritizing the hardest drafts by 0.430 ROUGE-L points
(0.336–0.528) and the easiest by 0.094 (0.009–0.177). The latter
comparison narrowly cleared zero. These are untimed replays. The
gain over expected random was 0.262 (0.197–0.327).

**Execution and cost.** Both workers and the local refit agreed
bit for bit. All three routes reproduced the intended token sequences
and decoded summaries for all 896 calibration and 6,048 test articles
(20,832 routed outputs). Collecting the two fitting shards took 127 and
144 s in parallel, then fitting took 0.59 and 0.54 s. The selector's
mean / median / p95 batch times were 908 / 909 / 914 ms and
1,031 / 1,031 / 1,044 ms. Throughput was 300 and 265 words/s.
Peak allocated memory was 2.18 GiB per device. See the [full audit](results/tinystories/xsum-v1/analysis.json)
for all seven timing distributions, mention rates and lexical checks,
and the [CPU reproduction](reproduction/README.md#xsum-summarization).

### XSum near-duplicate audit

**December 31, post hoc.** We checked the 11,168 articles assigned to
development, fitting, calibration or test against one another. The
[audit](tests/check_xsum_overlap.py) verified the published split hashes.
It compares the decoded 512-position source visible to the generator
and, separately, the reference summary. Normalize with Unicode NFKC
and case folding, then extract runs of letters and numbers. Use sets
of consecutive five-word sequences for sources and three-word sequences
for references, taking the entire sequence for shorter texts. Compute
the exact Jaccard similarity (intersection size divided by union size).
Flag a pair when either similarity reaches the threshold.

| Threshold | Source pairs | Reference pairs | Test articles linked to earlier splits | All flagged test articles | Test batches retained |
|---|---:|---:|---:|---:|---:|
| 0.50 | 2 | 4 | 2 | 6 | 372/378 |
| 0.30 | 6 | 46 | 22 | 44 | 336/378 |

Pair counts include within-split matches and can overlap across fields.
Remove every test batch containing a flagged article, including both
ends of within-test matches. Preserve the original selector, calibrated
mixtures and equal weight per device. Resample retained batches in
pairs across policies 10,000 times independently within each device.

| Threshold | ROUGE-L gain over random (95%) | Over entropy | Over fixed mixture |
|---|---:|---:|---:|
| 0.50 | 0.2154 [0.1224, 0.3090] | 0.4133 [0.3163, 0.5126] | 0.2309 [0.1684, 0.2931] |
| 0.30 | 0.1990 [0.0984, 0.2982] | 0.4023 [0.2980, 0.5055] | 0.2196 [0.1517, 0.2861] |

The original 0.235-point gain over the fixed mixture stayed positive
under both screens. This sensitivity analysis cannot rule out reporting
on the same event in different words, overlap with generator training
data or factual errors. It reuses the original timings and fitted models.
The stronger timed comparison is pending.

### XSum ranking direction

**January 1, exploratory replay.** We reconstructed the depth-seven
and depth-nine ROUGE-L scores for all 6,048 internal test articles.
The saved eight-row selections reproduced every routed token. The
replay uses the original draft rankings to choose between the two
saved outputs. At other widths this assumes the same selected output
regardless of subset shape. We have yet to verify that assumption on
the T4s. The comparison holds mean refinement count fixed.

| Refined | Learned ROUGE-L | Gain vs expected random | Gain vs high entropy | Gain vs low entropy | Gain vs best mixture |
|---|---:|---:|---:|---:|---:|
| 8/16 | 29.193 | +.262 [.197, .327] | +.412 [.311, .511] | +.112 [.021, .204] | +.081 [−.016, .141] |
| 12/16 | 29.351 | +.166 [.114, .220] | +.225 [.144, .306] | −.002 [−.073, .069] | −.014 [−.093, .047] |

The stronger comparator can mix up to two widths from zero to sixteen
using high or low entropy, highest or lowest predicted difficulty, or
uniform random selection in expectation. We reverse the stable ranking
for the complementary rules. We maximize mean ROUGE-L at the specified
mean count separately for each device on the test data and again on
each of 10,000 paired resamples within device. We weight devices equally.
Intervals are marginal 95% percentiles in ROUGE-L points. The
test-optimized mixtures are descriptive benchmarks with hindsight.
Both intervals against them include zero. These results motivate
timing the complementary rules. They leave factual accuracy open.
See the [text-free replay](reproduction/xsum_widths.py).

### XSum subset schedules

The [extended driver](kaggle/xsum_subsets.py) keeps the original split,
fitting shards, decoder and timing boundary. Four fixed depths and
random and entropy at every width 1–15 give 34 controls. At each of 8
and 12 selected rows, maximize mean calibration ROUGE-L over mixtures
of at most two controls within the corresponding learned mean time.
Lock assignments independently of test articles. Time the actual lookup,
source transfer, encoding, cache and mask gathering, continuation,
scatter, decoding and synchronization. Require identical routed tokens
to the two underlying exits and exact replay of scheduled policies.
Report per-device timing ratios and paired ROUGE-L intervals over the
same 189 test batches per T4, resampling independently within device.
These are new controls on a previously examined split.

**January 1 extension before timing.** Preserve the two 34-control
schedules. Also calibrate and execute two separate schedules over
79 controls by adding low entropy and both directions of predicted
difficulty at all 15 widths. Use the same article order and assignment
permutation for all schedules. This gives 81 calibration paths and 85
test paths per batch. The expanded menu is exploratory because the
[ranking replay](#xsum-ranking-direction) used the historical test data.
The reduced-model CPU test passed for both menus. GPU results are pending.
On January 1 the released model also completed a CPU rehearsal of
one development batch of 16 per phase, covering all 81 calibration
and 85 test paths. This checks execution on a small sample only.

Use `python -I tests/check_xsum.py` for reduced-model checks, including
all widths and both schedule branches. For a development rehearsal,
first create shards with `python kaggle/xsum_timing.py DEV --dev`.
Use `python kaggle/xsum_subsets.py DEV OUT0 0 --dev` and a separate
OUT1 for worker 1. Keep CPU timings out of GPU comparisons.

### Compact selector replay

**Exploratory CPU analysis, December 23.** The timed study uses the
released models in FP32. The fast edited TinyStories decoder runs a
different temperature schedule, neighbor predictor, editor and cleanup.
The speed comparison with GPT-Neo does not apply to this selector.

With 4,096 examples, the original regression learns a coefficient for
entropy and three per latent channel. I compared feature subsets and
ridge penalties on the earlier 16,384 training pairs, fitting blocks of
4,096 and checking the other blocks. The [compact fit](kaggle/gain.py)
keeps entropy, mean and mean square. It omits mean squared neighbor
differences and raises the latent penalty from 1 to 4. The entropy
penalty stays at 0.001. Omitting the last block avoids computing a
16 × 127 × 384 difference tensor. The NCM weights stay frozen.

Fit each version on exactly the same 4,096 pairs per corpus from
gain-repeat. Apply each fit unchanged to both archives. The comparator
on the earlier archive is also the 4,096-pair fit, even though that job
originally timed a larger fit. Each row uses 8,320 test drafts in 520
batches of 16. Pick eight per batch and replay the saved direct and
mean-twelve branches. Positive numbers are original minus compact mean
loss in nats/token. The 95% intervals use 10,000 paired resamples of
whole batches, conditional on the fit. Both archives had been examined
in earlier studies. No correction for multiple comparisons was applied.

| Corpus | Test archive | Changed decisions | GPT-2 gain (95% interval) | Pythia gain (95% interval) |
|---|---|---:|---:|---:|
| TinyStories | gain-repeat | 1,012 | 0.00223 (0.00036 to 0.00406) | 0.00190 (0.00012 to 0.00370) |
| TinyStories | transfer-gain | 1,008 | 0.00193 (0.00002 to 0.00381) | 0.00154 (−0.00040 to 0.00341) |
| LM1B | gain-repeat | 1,398 | 0.00033 (−0.00177 to 0.00247) | 0.00145 (−0.00067 to 0.00358) |
| LM1B | transfer-gain | 1,386 | 0.00148 (−0.00050 to 0.00348) | 0.00242 (0.00045 to 0.00436) |

On TinyStories gain-repeat, changing only the penalty saved 0.00198
GPT-2 nats/token and removing only the last block saved 0.00142.
On the other TinyStories archive the penalty alone saved 0.00223,
slightly more than both changes together. The data give little reason
to credit the entire gain to feature removal. First-80-word Distinct-3
changed from 41.266% to 41.276% on 8,318 matched TinyStories drafts
and from 71.409% to 71.378% on 8,166 matched LM1B drafts in gain-repeat.
Each comparison uses the same eligible indices within that pair of policies.

**Limits of selection.** On TinyStories gain-repeat, uniform random
allocation in expectation lost 0.03731 GPT-2 nats/token to the compact
fit. With both scores visible, selecting the best eight could save
0.10014 over expected random. The compact fit captures 37.3% of that
upper bound. Optimizing a different objective, even the best eight
choices for space-separated repeats would leave 18,747 pairs, compared
with 23,936 under the compact fit and 24,084 under the original.
The number of passages with at least one such repeat rose from 7,091
to 7,141. On LM1B, always refining increased this count of word pairs
from 243 to 519. Its released token picker uses different penalties.
These are separate hindsight bounds. Neither uses a deployable rule.

Run `python tests/check_compact.py results/tinystories` with the extracted
gain-repeat-v1 and transfer-gain-v1 workers and the rescore-v1 archives.
The [aggregate report](results/tinystories/gain-repeat-v1/compact.json)
includes both single-change controls. An independent double-precision
least-squares calculation reproduced the counts of changed decisions
and GPT-2 gains. A live CPU batch of 16 TinyStories drafts at seed 611027
matched the compact ranking and all 2,048 output IDs from the two
reference branches. Only eight rows entered the extra pass.
This replay cannot establish end-to-end speed or reader preference.
Keep the [frozen reader fit](#fresh-reader-comparison) unchanged.

### Where do repeated words enter?

**CPU diagnostic, December 23.** Feed the released encoder real TinyStories
openings. This removes uncertainty from sampling early concepts. Decode
the first eight levels, then compare a single mean pass at level twelve
and the full reconstruction using all twelve encoded levels. No editor
or duplicate filter runs. In each case compare every token at its original
position. Count word pairs separated only by spaces or tabs in decoded
text. No output contained an end token.

The mean pass normally sees a level-eleven predecessor. Jumping from
eight skips three residuals. To test whether the update was too small,
fit one scalar on 64 real validation openings. Write the update as
`u = mean12(z8) − z8` and the missing residual as `r = z12 − z8`.
Minimizing total squared latent error gives `sum(u · r) / sum(u · u)`,
here 1.129846. Evaluate `z8 + 1.129846 u` on 64 other validation
openings. The 128 windows were distinct. This is an exploratory use of
validation data previously available for diagnostics.

| Reconstruction | Wrong tokens out of 8,192 | Direct errors fixed | New errors | Repeated word pairs |
|---|---:|---:|---:|---:|
| Eight encoded levels | 248 | 0 | 0 | 134 |
| Eight plus mean twelve | 37 | 224 | 13 | 2 |
| Eight plus scaled mean twelve | 32 | 226 | 10 | 2 |
| Eight plus adaptive mean twelve | 32 | 226 | 10 | 2 |
| Twelve encoded levels | 1 | 247 | 0 | 0 |

The [source openings](results/tinystories/codec-cpu/reconstruction.json)
had zero such repeats. Early decoding can introduce them even when
the concepts come from real text. The extra pass cut net token errors
by 85.1%. Scaling saved five more tokens here. Reconstructing an
observed story is an easier problem than generating one.

**Fresh generation check.** Keep the scale fixed and generate eight
batches of eight new drafts in FP32 at temperature 1 (seeds
612100–612107). Apply the mean pass to every row and decode the same
update at both strengths. This isolates the step size. There is no
selection, neighbor predictor, editing or cleanup.

| Strength | GPT-2 loss per token | Words | Repeated word pairs |
|---|---:|---:|---:|
| 1.000000 | 3.18779 | 6,571 | 61 |
| 1.129846 | 3.14722 | 6,572 | 48 |

The [mean paired gain](results/tinystories/codec-cpu/generation.json)
was 0.04057 nats/token (exploratory 95% batch interval 0.02496 to
0.05285, 10,000 resamples). Loss fell on 28 drafts and rose on five.
The remaining 31 had equal measured loss. With only eight batches
and one scorer, the magnitude is uncertain. The result says little
about plot continuity or how scaling interacts with selective refinement.
Test the two changes separately and together on fresh seeds before
adopting either. Keep the frozen study independent.

Run `python tests/check_codec.py` for both diagnostics using the pinned
public TinyStories files and GPT-2. The benchmark accepts
`--depth 8 --mean12-scale 1.1298460161182238` for the experimental
setting and `--depth 8 --mean12-scale 1` for its control. Without the
scale option, generation stops after the requested sampled levels.
An end-to-end CPU check with seeds 612120 and 612121, two samples
per seed at batch two, verified the manifest, scores and timings.
Scaled NCM produced 46.7 words/s at GPT-2 perplexity 17.89 versus
55.2 words/s and 15.64 for cached GPT-Neo. Four passages per model
are too few to draw a performance conclusion. This run used FP32
and no CUDA graphs.

**Runtime checks.** Generation now constructs positional embeddings
only through the exit depth. The eight-level TinyStories path uses
236 target positions instead of 640. After adding the final residual,
it skips the resize for a level that will never run. Encoding also
skips unrequested reconstruction histories. The [CPU tests](tests/check_transfer.py)
verify the four encoder return modes, full and early trajectories,
cached level logits and actual selected branches on both reduced
architectures. On the released TinyStories weights, before/after
fingerprints matched at depths 1, 8 and 12, for mean passes at 9 and
12, and for edited output with and without matrix resizing. This
checks output preservation on CPU. No new GPU speed was measured.

### Selective refinement strength

**Protocol fixed December 23 before submission.** Test the released
TinyStories model in FP32 with unrestricted sampling at temperature 1,
eight sampled levels and no editor or cleanup. Score the same batches
under the [original](kaggle/selector.json) and [compact](kaggle/selector_compact.json)
selectors. Both were fitted on the same 4,096 gain-repeat training pairs.
Each ranks 16 drafts and sends the top eight through mean level twelve.
All six arms pay for sampling, selection, the actual eight-row pass,
one decode and text conversion. Reference scoring runs separately.

| Strength | Update on the selected rows |
|---|---|
| Unit | Keep the original mean result. |
| Fixed | Multiply the update by 1.1298460161182238. |
| Adaptive | Adjust the fixed multiplier by −0.31342875 times the difference between each clipped update energy and the mean of the eight clipped energies. |

Energy is the mean squared component of the update before decoding.
On the same 64 real calibration windows as the fixed rule, regress
each row's least-squares step on energy, weighting by energy. Clip
energy to the calibration range [0.17065993, 0.21683437] before
centering. This keeps the mean multiplier equal to the fixed arm
in every batch. The adaptive step depends on the other seven selected
drafts. It cannot use decoded text or a reference score. On the 64
separate reconstruction windows, it tied fixed scaling at 32 token
errors and two repeats. These windows had already been inspected.

**Test set.** Seeds 59000–59599 and 60000–60599 provide 600 batches
per T4, or 19,200 drafts. Rotate all six arms through each timing
position 100 times per device, reversing order on the second device.
Exclude verification and warmup. Check draft hashes, ranks reconstructed
from saved features, unchanged skipped outputs, exactly eight selected
rows and identical routing across strengths within a selector.

**Decision.** With the original selector, first test fixed against
unit. Only if it passes, test adaptive against fixed. Report all nine
within-factor comparisons, treating the rest as exploratory. Require
lower mean passage loss under both GPT-2 (first 128 tokens) and
Pythia-410M (full excerpt), a positive gain on each T4 and a positive
lower 95% bound for each pooled gain. Use 10,000 paired bootstrap
resamples of whole batches within device, seed 20261234. Require mean
time ratios in [0.98, 1.02] on both devices, no increase in the observed
space-separated adjacent repeat rate and at most a 0.2 percentage point
drop in Distinct-3 on the first 80 words of passages reaching that length
in all arms. These are study thresholds. Report the repeat-rate interval,
actual throughput and latency, even if a criterion fails. This experiment
measures predictability and wording. Reader preference remains open.

Run `python tests/check_codec.py` to reproduce calibration and
`python tests/check_strength.py --smoke` to compare partial passes
against all 2,048 token IDs per arm from an independent CPU decode.
Seed 612310 passed all six arms and both scorers on 24 unique texts.
Build with `python kaggle/package_tinystories.py --strength`. Extract the
two worker ZIPs under a fresh folder as `worker0` and `worker1`, then run
`python tests/check_strength.py <run-folder>` to audit and write
`analysis.json`. This study has no dependency on reader outputs.

[Private strength v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-strength)
was queued December 23 with a 5,400-second cap on two T4s. Kaggle
reported 5.405 free GPU hours before submission and paid scaling off.
The local and remote scripts matched after normalizing line endings and
outer whitespace. Their SHA-256 was
`2727992347309c1b34039397867b2a7978918a468347f406337b9acafa1e565f`.

### Refinement strength results

**Audited December 24.** With the original selector, multiplying the
final update by 1.129846 passed every [prespecified check](#selective-refinement-strength).
Use this fixed multiplier for further TinyStories generation tests.
Keep the reader study on its frozen unit setting. The two language
models scored these texts for predictability. Neither measured human
preference or compared NCM with a next-token generator here.

| Original selector | Unit | Fixed | Fixed improvement and 95% interval |
|---|---:|---:|---:|
| GPT-2 loss, nats/token | 3.46979 | 3.45367 | 0.01613 [0.01542, 0.01682] |
| Pythia-410M loss, nats/token | 3.19499 | 3.17856 | 0.01643 [0.01574, 0.01711] |
| Adjacent repeats separated by spaces or tabs | 2.8081% | 2.7310% | 0.0770 percentage points [0.0721, 0.0821] |
| First-80-word Distinct-3 | 34.3962% | 34.3296% | −0.0665 percentage points, observed |

Both GPUs improved under GPT-2 (0.01649 and 0.01577 nats/token)
and Pythia (0.01691 and 0.01595). Fixed scaling changed 5,423 of
the 9,600 refined passages. All 9,600 skipped passages stayed identical.
The diversity calculation used the same 19,199 passages in all six arms.
The decrease was within the 0.2 percentage point limit.

| Selector | Strength | Words/s per T4 | Median batch ms | 95th percentile ms | Repeated pairs |
|---|---|---:|---:|---:|---:|
| Original | Unit | 4,456 | 356.0 | 400.6 | 55,162 |
| Original | Fixed | 4,457 | 355.8 | 401.3 | 53,651 |
| Original | Adaptive | 4,455 | 357.3 | 400.7 | 53,641 |
| Compact | Unit | 4,459 | 355.4 | 400.9 | 54,831 |
| Compact | Fixed | 4,459 | 356.9 | 401.0 | 53,289 |
| Compact | Adaptive | 4,458 | 357.4 | 400.6 | 53,280 |

Fixed/unit mean batch time ratios were 1.00016 and 0.99958 on
the two T4s with the original selector. The pooled ratio was
0.99985 [0.99887, 1.00062]. Each batch contained 16 passages.
Throughput divides total words by summed device time for generation.
It excludes setup and scoring.

**Adaptive scaling failed the second test.** With the original selector,
the multiplier ranged from 1.11908 to 1.13558 (SD 0.00247). Only
97 outputs changed relative to fixed. The GPT-2 gain was −0.000006
[−0.000067, 0.000059] and the Pythia gain was 0.000005
[−0.000060, 0.000074]. Both estimates were negative on the second
T4. The adaptive arm removed ten more repeated pairs.

**Exploratory comparisons.** Fixed scaling also improved both losses
with the compact selector. At fixed strength the compact selector
changed 2,202 routing decisions and removed 362 more repeated pairs,
but both loss intervals against the original selector included zero.
It also left more passages with at least one repeat (16,078 vs 15,972).
The [aggregate audit](results/tinystories/strength-v1/analysis.json)
reports all nine comparisons, including timing and repeat intervals.

**Where repeats remain.** A post hoc count on the original selector
found 13,234 repeated pairs in refined rows at unit strength and
11,723 at fixed strength. Skipped rows accounted for 41,928 pairs
in both arms, or 78.1% of the fixed arm's repeats. We did not observe
how these skipped drafts would read after refinement. The next test
should decode each draft with and without the fixed correction, then
estimate how many repeats a different choice of eight drafts could
prevent at the same cost.

**Verification.** Both archives passed the manifest, draft, rank,
selection, score and scale checks across 1,200 batches. A separate
calculation from the ZIPs reproduced both loss gains, device time
ratios and repeat counts. Adding the route breakdown left every
prespecified result unchanged. The SHA-256 digests of the private
worker archives are

* `worker0.zip` — `844bf7734ce6e295eb8c609fb849d1f6c667fa3fdae0a35047e6b0036d8d3f33`
* `worker1.zip` — `cbe265fc5f6a378f2ebb86eab811a6e8f04afb83036a088d9e5ce2028eb2807d`

### Repeat-aware allocation

**Development, December 24.** Can we reduce the repeat rate by changing
which eight rows get the final pass? The [strength audit](#refinement-strength-results)
found 78.1% of the remaining repeated pairs on skipped drafts. The
selector must predict the benefit before decoding. It never sees
the words or either scorer at generation time.

Keep the original 1,153 features and ridge penalties. Combine the
4,096 TinyStories training pairs from gain-repeat v1 with the 16,384
from transfer-gain v1. The original fit used only the first set.
The expanded fit uses all 20,480 pairs to predict the decrease in GPT-2
passage loss per token. For the balanced fit add 0.05 times the decrease
in the count of repeated word pairs separated by spaces or tabs. Both
differences are direct minus refined. One saved pair therefore has
the same weight in this training target as 0.05 nats/token of loss
reduction. Both targets use archived unit-strength outputs.

The [development replay](results/tinystories/gain-repeat-v1/allocation.json)
uses the 8,320 evaluation drafts in each archive, excluding calibration.
These drafts informed the choice of weight. We explored weights from
0 to 1, repeat-only targets, a term for the presence of any repeat,
both feature sets and both training sizes. Repeat-only selection
worsened both loss estimates on both archives. We chose 0.05 to retain
positive loss gains while removing more pairs than the expanded fit.

| Archive | Selector | Repeated pairs | Affected passages | GPT-2 gain | Pythia gain |
|---|---|---:|---:|---:|---:|
| gain-repeat | Original | 24,084 | 7,091 | — | — |
| gain-repeat | Expanded | 23,807 | 7,120 | 0.00469 | 0.00489 |
| gain-repeat | Balanced | 23,517 | 7,147 | 0.00375 | 0.00342 |
| transfer-gain | Original | 23,771 | 7,119 | — | — |
| transfer-gain | Expanded | 23,494 | 7,097 | 0.00500 | 0.00406 |
| transfer-gain | Balanced | 23,190 | 7,138 | 0.00462 | 0.00387 |

Gains are mean nats/token saved against the original fit. Balanced
removed 1,148 pairs across the archives but left 75 more affected
passages. Expanded had the best loss estimates. With both branches
visible after decoding, choosing eight rows to minimize repeated
pairs would leave 18,747 and 18,444 pairs respectively. This bound
ignores losses and uses information unavailable at decision time.

#### Fresh allocation protocol

**Fixed before submission on December 24.** Use the released TinyStories
checkpoint, FP32, unrestricted temperature 1, eight sampled levels,
no editor or cleanup. Use seeds 62000–62599 and 63000–63599 on two
T4s, 600 batches of 16 per device, for 19,200 drafts. Exclude warmup.
Rotate the five policies through every timing position 120 times per
device, reversing order on worker 1. All three selectors use the
same fixed multiplier 1.1298460161182238 on the level-twelve mean
update of exactly eight rows. Each also pays for sampling, ranking,
decoding and text conversion. The other two policies skip all rows
or refine all 16 at fixed strength. They supply the two possible
outputs and the hindsight bound at eight passes per batch.

**Primary decision.** Compare balanced against original. Require all
of the following.

* The adjacent repeat rate (pairs separated by spaces or tabs divided
  by all adjacent word pairs), mean GPT-2 loss on the first 128 tokens
  and mean Pythia-410M loss on the full excerpt must all fall on each
  GPU. The pooled lower 95% bound on each reduction must exceed zero.
* The observed share of affected passages may rise by at most one
  percentage point. This tolerance was chosen after the development
  replay. Report its change and interval even when the test passes.
  First-80-word Distinct-3 may fall by at most 0.2 percentage points
  on drafts reaching 80 words in all five arms.
* Mean batch time ratios must be in [0.98, 1.02] on both devices.
  Require matching draft hashes, verified rankings and exact text
  and end-token agreement with the corresponding full branches for
  both policies in a comparison.

Use 10,000 paired whole-batch bootstrap draws within device, seed
20261235. Report expanded versus original and balanced versus expanded
as exploratory controls to separate the effects of more training data
and the repeat target. A win against original alone cannot establish
that the repeat target improved the loss. This test leaves the frozen
reader comparison unchanged.

Run `python tests/fit_allocation.py results/tinystories` to check both
fits against the archived inputs and reproduce the replay. Run
`python tests/check_strength.py --allocation --smoke` on CPU and
`python kaggle/package_tinystories.py --allocation` to build the private
script. After extracting the two worker archives into separate
`worker0` and `worker1` directories, audit with
`python tests/check_strength.py --allocation <run-folder>`.

**Submission.** On CPU, seed 612311 reproduced all 2,048 output IDs per
policy against independently decoded branches. The three selectors each
refined eight rows. Both scorers and the branch audit passed on 32
distinct texts. [Private allocation v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-allocation)
was queued December 24 on two T4s with a 5,400-second cap. Paid scaling
was disabled and 4.04 free hours were available before submission. The
normalized local and remote source SHA-256 matched at
`e9430d6f74f773764b9caac14d13e192f26a4659a11300b53b42d8beb2099bfa`.

#### Allocation results

**Audited December 24.** The [balanced selector](results/tinystories/allocation-v1/analysis.json)
failed the primary test. Redistributing the same eight passes changed
2,922 of 19,200 decisions. The rate of space-separated repeated pairs
fell by 0.04916 percentage points (paired 95% interval 0.03696 to
0.06163). The share of passages with any repeat rose by 0.745 points
(0.479 to 1.005), within the limit on the point estimate.

| Policy | GPT-2 loss | Pythia loss | Repeated pairs | Affected passages | Distinct-3 | Words/s per T4 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 3.45054 | 3.17799 | 53,504 | 15,874 | 34.409% | 4,267 |
| Expanded | 3.44817 | 3.17525 | 53,294 | 15,891 | 34.413% | 4,267 |
| Balanced | 3.44984 | 3.17716 | 52,544 | 16,017 | 34.436% | 4,270 |
| Direct | 3.80053 | 3.52941 | 97,045 | 19,007 | 34.701% | 5,392 |
| Mean12 | 3.17594 | 2.89347 | 19,672 | 11,766 | 33.486% | 3,587 |

Balanced saved 0.00069 GPT-2 nats/token (−0.00063 to 0.00205)
and 0.00082 Pythia nats/token (−0.00051 to 0.00222). GPT-2 loss
increased on worker 0. The mean time ratios were 1.00215 and 0.99653.
All three selectors matched their full branches on every draft.
Distinct-3 uses the first 80 words on 19,196 common drafts.

**More data and the repeat target had different effects.** Expanded
alone saved 0.00237 GPT-2 nats/token (0.00105 to 0.00371) and
0.00274 Pythia nats/token (0.00143 to 0.00408) relative to original.
Its repeat-rate reduction was uncertain (−0.00095 to 0.02295 points).
Adding the repeat target to expanded removed another 750 pairs but
worsened both losses by 0.00167 and 0.00191 respectively. These are
secondary comparisons.

On the original selector's skipped drafts, applying the full pass
would reduce repeats from 41,950 to 8,118 at extra cost. At exactly
eight passes per batch the hindsight minimum was 41,180 pairs overall.
Balanced captured 960 of the available 12,324 fewer pairs (7.8%).
The bound optimizes only repeat counts and needs both outputs.

Private worker ZIP SHA-256 digests in device order

* `ea84b63bfc8a2a827482c43dbeee5a14e28c01df31cc583be9612675b7119bbe`
* `dfc7d73fea9409ef29f2d3735d4e9f2f7bf651efa2bd2c7402fe394e059b80cf`

### Local distillation for skipped drafts

**Protocol fixed December 24 before submission.** The [allocation
study](#fresh-allocation-protocol) changes which eight drafts get
refined. Here the original 4,096-pair selector and its eight choices
stay fixed. Can a small model approximate enough of the final update
to improve the other eight drafts within the same time budget?

**Development failure.** On CPU we first fitted a three-position
linear map by ridge regression to the scaled teacher residual on
128 sampled drafts (batch eight, seeds 612400–612415, penalty 0.001
per position including the bias). On 64 separate drafts (612420–612427)
the mean squared error to the teacher fell from 0.2308 to 0.2202.
Yet GPT-2 passage loss rose from 3.81033 to 4.07666 nats/token and
space-separated repeats rose from 304 to 574. The teacher gave 3.19469
and 49 repeats. All rows used the same path in this diagnostic.
This motivated a direct token target. Use identical training conditions
for the two targets in the GPU comparison. The latent control therefore
uses AdamW instead of the pilot's closed-form fit.

Each T4 independently samples 4,096 training drafts in batches of 16
(seeds 65000–65255 and 66000–66255). The teacher supplies the fixed
level-twelve update on every draft. For position `i`, concatenate
`z8[i−1], z8[i], z8[i+1], 1`, using zeros outside the passage.
For each objective, start a separate 1,153 × 384 matrix at zero.
The local student adds its prediction to the draft and minimizes
cross-entropy through the frozen decoder against the teacher's
argmax tokens. The latent student minimizes mean squared error to the
teacher update `1.1298460161182238 × (mean12(z8) − z8)`. Train on
all 128 positions, including positions after any end token. Each
matrix has 442,752 coefficients. Use 256 AdamW updates at learning
rate 0.0003 and weight decay 0.01, with no checkpoint selection.
Save batch hashes, loss traces and both matrices. Neither external
scorer trains the students. The original selector still uses GPT-2
supervision.

| Policy | Top eight under the frozen selector | Other eight |
|---|---|---|
| Original | Fixed teacher | Direct |
| Hybrid | Fixed teacher | Token-trained correction |
| Direct | Direct | Direct |
| Local | Token-trained correction | Token-trained correction |
| Latent | Latent-trained correction | Latent-trained correction |
| Mean12 | Fixed teacher | Fixed teacher |

Only the first two policies run selection. Each policy generates its
own shared-seed draft and decodes once. Include sampling, any selection
and grouping, the actual updates and text conversion in the timing.
Report training separately. Keep the released TinyStories checkpoint,
FP32, eight sampled levels, unrestricted sampling at temperature 1,
no editing and no cleanup. Test seeds 67000–67359 and 68000–68359
give 11,520 fresh drafts. Each policy occupies each timing position
60 times per T4. Reverse the order on the second T4. Exclude warmup.

**Primary test.** Compare hybrid against original using the
[allocation thresholds](#fresh-allocation-protocol). Require lower
GPT-2 and Pythia-410M passage losses and a lower adjacent repeat rate
on each device, with positive lower 95% bounds on all three pooled
reductions. Resample paired whole batches within devices 10,000 times
with seed 20261236. The observed share of passages containing repeats
may rise by at most one percentage point and matched first-80-word
Distinct-3 may fall by at most 0.2 points. Require mean time ratios
in [0.98, 1.02] on each T4, identical draft hashes and rankings, and
exact text and end-token agreement with all applicable full branches.
The intervals condition on two fitted models. They do not estimate
uncertainty across arbitrary training runs.

Compare each full correction against direct decoding, and the two
students against each other. These comparisons are descriptive.
On the skipped subset, report repeat counts and both losses across
the four paths. Lower latent error alone cannot establish better generation.
This automatic test is independent of the frozen reader study.

Run `python tests/check_strength.py --distill --smoke` for the CPU
check and `python kaggle/package_tinystories.py --distill` to package.
After extracting the two worker archives separately as `worker0` and
`worker1`, run `python tests/check_strength.py --distill <run-folder>`.

**Submission and checks, December 24.** Two CPU training batches
(612313–612314) produced distinct finite matrices. On seed 612312
all six policies matched the independent decode at every one of the
2,048 token positions per policy. Hybrid used eight teacher and
eight local updates. Both scorers and the audit passed on 64 distinct
texts. This checks execution only.

Kaggle accepted [private distillation v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-distill)
on two T4s with a 4,500-second cap and 3.493 free hours available.
Paid scaling was off. The normalized local and remote source SHA-256
matched at `5315ab55a4b983c48c4136da2cda2245e41b11a406ef750c620326ec5005348a`.
The job queued while allocation v1 was running.

#### Distillation results

**Audited December 24.** The [hybrid](results/tinystories/distill-v1/analysis.json)
failed on repetition and exact branch agreement. Training both
students took 111 and 107 seconds on the respective T4s. All 11,520
selection decisions matched the original. Both losses fell on both
devices and the mean generation time ratios were 0.99883 and 0.99729.

| Policy | GPT-2 loss | Pythia loss | Repeated pairs | Affected passages | Distinct-3 | Words/s per T4 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 3.45466 | 3.18301 | 32,194 | 9,584 | 38.543% | 4,793 |
| Hybrid | 3.42102 | 3.14695 | 37,525 | 9,640 | 38.525% | 4,817 |
| Direct | 3.80716 | 3.53614 | 58,548 | 11,399 | 38.841% | 6,040 |
| Local | 3.73800 | 3.46225 | 72,805 | 11,474 | 38.710% | 6,072 |
| Latent | 3.96956 | 3.69126 | 88,229 | 11,505 | 40.040% | 6,072 |
| Mean12 | 3.17555 | 2.89329 | 11,975 | 7,135 | 37.586% | 4,064 |

Hybrid saved 0.03364 GPT-2 nats/token (paired 95% interval 0.03124
to 0.03604) and 0.03606 Pythia nats/token (0.03373 to 0.03846).
The space-separated repeat rate rose from 2.7329% to 3.1752%, up
0.4423 percentage points (0.4180 to 0.4668). Affected passages rose
by 0.486 points (0.304 to 0.677). All drafts reached 80 words in all
six arms. Compare diversity and speed within each job because sample
counts and device timings differ across jobs.

**The skipped half explains the extra repeats.** Among the 5,760
skipped drafts, direct decoding produced 25,142 repeated pairs, the
token student 30,473, the latent student 38,866 and the teacher 4,924.
The token student recovered about 12% of the teacher's GPT-2 loss
reduction on these drafts. Predictability can improve while text
repeats more often. Neither student merits replacing direct decoding.

**Where did the loss gain come from?** On skipped drafts, group the
token student by the change in its repeat count relative to direct
decoding. Positive loss reductions favor the student. These groups
use generated outcomes, so they cannot serve as selection rules or
show that removing a repeat causes a loss reduction.

| Repeat count | Drafts | Net pairs | Newly affected minus cleared | GPT-2 reduction | Pythia reduction |
|---|---:|---:|---:|---:|---:|
| Lower | 1,347 | −2,329 | −30 | 0.18835 | 0.18927 |
| Same | 1,070 | 0 | 0 | 0.10561 | 0.11008 |
| Higher | 3,343 | +7,660 | +86 | 0.00622 | 0.01277 |

**One shared discrepancy.** At seed 67268, zero-based row 4, both
selective policies produced “Sam” where the all-row teacher produced
“he”. The end flags agreed. This was a teacher-selected row, so the
student had no effect on the difference. The precise cause is unknown.
All other 11,519 rows agreed with their full branches. Excluding that
row gives a GPT-2 gain of 0.03364. Keep it in the primary analysis
and retain the failed exact-match check.

Private worker ZIP SHA-256 digests in device order

* `352aff60428160cf1669d7fead19302ca8822525a7d2c4980dbec65977e5991b`
* `9d42ed37aaf34f17061cc76f4b45378602296806e37aacb241fbcf22d58628bb`

### Can training prevent neighboring tokens from collapsing into one word?

**CPU exploration, December 24.** A cheap way to separate neighboring
positions would be to amplify the difference between each latent and
the average of its two neighbors. Use the endpoint itself in place
of a missing neighbor. On the eight skipped rows of each fresh batch
of 16 (seeds 612500–612507), test this change both on the draft and
after the token student, alternating the two saved fits by seed parity.
The full teacher produced 46 repeated pairs and GPT-2 loss 3.10466
on these 64 rows.

| Multiplier on difference | Draft pairs | Draft GPT-2 | Student pairs | Student GPT-2 |
|---|---:|---:|---:|---:|
| 0 | 299 | 3.69443 | 361 | 3.62296 |
| 0.25 | 323 | 3.73967 | 362 | 3.64324 |
| 0.50 | 369 | 3.81324 | 380 | 3.67507 |
| 1 | 527 | 4.00855 | 470 | 3.82379 |

Every positive multiplier worsened both metrics in this pilot.
Drop sharpening. Instead, test whether the student can learn from
the specific positions where the teacher would separate two tokens.

**CPU training pilot.** Starting with the token student from distillation
worker 0, reset AdamW and take 16 weighted steps on batches of eight
new drafts (612600–612615) using the rule below. Evaluate only the
eight skipped rows in each of eight new batches of 16 (612620–612627).
For the teacher comparison count all 8,192 token positions, including
any after EOS. For repeats and GPT-2 use the visible text.

| Path | Repeated pairs | Affected passages | Tokens differing from teacher | GPT-2 loss |
|---|---:|---:|---:|---:|
| Direct | 303 | 62 | 989 | 3.59160 |
| Saved token student | 357 | 63 | 840 | 3.51243 |
| After weighted updates | 306 | 63 | 856 | 3.47819 |

The extra updates removed 51 pairs relative to the saved student and
left three more than direct decoding. Resampling the eight whole
batches gives a rough 95% interval of −0.53 to +0.50 for pairs saved
per passage versus direct. GPT-2 loss fell by 0.11341 nats/token
(0.09140 to 0.13878) versus direct. For each interval use 10,000
resamples of the [eight batches](results/tinystories/codec-cpu/weighted.json)
with Python `random.Random(612628).choices`, drawing eight with replacement
each time. Continue the same random stream through repeat counts,
teacher disagreements and then loss. The saved student received fewer updates.
The GPU comparison gives both copies equal extra training.

#### Repeat-weighted distillation protocol

**What does the extra weight change?** Each T4 trains a linear
student on 4,096 fresh drafts exactly as in [token distillation](#local-distillation-for-skipped-drafts).
Clone the weights, reset AdamW for both copies and give both the same
32 further batches of 16 at learning rate 0.00015 and weight decay
0.01. Use seeds 70000–70287 and 71000–71287, respectively. Keep
the decoder frozen. Save loss histories, counts of positions receiving
extra weight, draft hashes and final matrices. No checkpoint selection.

The control minimizes ordinary cross-entropy. For the second copy,
inspect each adjacent pair of student argmax tokens. If the tokens
are equal and the fixed teacher's two tokens differ, multiply the
loss at each **incorrect** position in that pair by seven. A position
in two pairs gets this weight only once. Average over all positions
as before. This includes tokens after EOS in training. Equality of
token IDs is a training signal. The evaluation still counts words
separated by spaces or tabs in the decoded text. No filtering or
word replacement runs during generation.

**Test on 8,960 fresh TinyStories drafts.** Use the original selector
and fixed 1.129846 multiplier on the same eight rows per batch. On the
other eight, compare direct decoding (original), ordinary fine-tuning
(hybrid) and weighted fine-tuning (targeted). Also time direct, both
students and the teacher separately over all 16 rows. Keep the released
checkpoint, FP32, eight sampled levels and unrestricted temperature 1.
Test seeds 72000–72279 and 73000–73279. Rotate all seven policies
through each timing position 40 times on each device, reversing order
on the second T4. Time sampling through text conversion. Exclude
training, warmup (74000–74003) and scoring.

**Primary comparison.** Targeted must beat original under the
[allocation criteria](#fresh-allocation-protocol). Both passage losses
and the repeat rate must decrease on each device with positive pooled
lower 95% bounds. Resample paired whole batches 10,000 times within
devices using seed 20261237. Mean time ratios must be in [0.98, 1.02]
on both T4s. Allow at most a one percentage point increase in affected
passages and a 0.2 point decrease in Distinct-3 on the common first
80 words. Check draft hashes, rankings and exact branch outputs.
Additionally require identical text and end flags on the teacher rows
across all three selective policies. Keep all rows in the main estimate.

**Attribution.** Compare targeted to hybrid under the same criteria
to isolate the weighting effect. Hybrid versus original measures
ordinary distillation with the extra updates. Report the four full
branches separately, including their scores on the skipped half.
The intervals condition on these two training runs. This automatic
test cannot establish human preference.

Run `python tests/check_strength.py --weighted --smoke` for a local
execution check and `python kaggle/package_tinystories.py --weighted`
to build the private job. After extracting each archive into its
own worker folder, use `python tests/check_strength.py --weighted <run-folder>`.

**Checks and submission, December 24.** On CPU the two-step smoke
fit used seeds 612631–612632. On 612630 all seven policies matched
the independent token reconstruction at all 2,048 positions each.
Both scorers and the branch audit passed on 53 distinct texts.
[Private weighted v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-weighted)
queued on T4×2 with a 4,500-second cap. Kaggle reported 2.894 free
hours and paid scaling disabled. The normalized local and remote
source SHA-256 matched at
`097e7a072628036ab0366fbc1dc79be55b37ba1f69eb13d3eef4fd4ee64ca0f8`.

#### Repeat-weighted distillation results

**December 24. The weighted student failed the primary test.** On
[8,960 new drafts](results/tinystories/weighted-v1/analysis.json) the
targeted policy reduced both losses at matched time but increased the
repeat rate on each T4. Relative to the equally trained ordinary student,
weighting removed 2,065 repeated pairs, or 53.7% of its excess over the
original selector. Neither loss difference between the two students
was conclusive. Keep direct decoding on the skipped half.

| Policy | GPT-2 loss | Pythia loss | Repeated pairs | Repeat rate | Passages affected | Distinct-3 | Words/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original selector | 3.45327 | 3.18005 | 25,144 | 2.742% | 7,416 | 40.767% | 4,698 |
| Ordinary student on skipped rows | 3.41202 | 3.13656 | 28,987 | 3.152% | 7,451 | 40.701% | 4,709 |
| Weighted student on skipped rows | 3.41190 | 3.13701 | 26,922 | 2.931% | 7,428 | 40.626% | 4,712 |
| Direct on all rows | 3.80694 | 3.53450 | 45,711 | 5.011% | 8,885 | 41.091% | 5,893 |
| Ordinary student on all rows | 3.72482 | 3.44869 | 56,162 | 6.113% | 8,930 | 40.969% | 5,937 |
| Weighted student on all rows | 3.72202 | 3.44656 | 51,260 | 5.595% | 8,903 | 40.784% | 5,901 |
| Teacher on all rows | 3.17353 | 2.89097 | 9,173 | 0.997% | 5,549 | 39.800% | 3,983 |

Distinct-3 uses the first 80 words of the 8,959 common eligible
passages. Losses are mean passage nats/token. Throughput divides total
words by summed device time. The last four rows are descriptive controls.

**Joint tests.** Positive numbers below favor the weighted policy.
Brackets give paired 95% intervals from 10,000 whole-batch resamples
within device, conditional on these two fits.

| Reduction relative to | GPT-2 loss | Pythia loss | Repeat rate in percentage points |
|---|---:|---:|---:|
| Original selector | +0.04137 [0.03866, 0.04404] | +0.04304 [0.04036, 0.04572] | −0.18866 [−0.21821, −0.15826] |
| Ordinary student | +0.00012 [−0.00142, 0.00169] | −0.00045 [−0.00195, 0.00107] | +0.22136 [0.20328, 0.24041] |

Relative to the original selector, weighted mean time ratios were
0.99898 and 0.99862. Repeat rates rose by 0.17395 and 0.20338 points.
The affected share rose by 0.134 points and Distinct-3 fell by 0.141
points, both within tolerance. On the 4,480 skipped drafts, weighting
produced fewer repeats than direct decoding on 1,441 drafts, the same
count on 964 and more on 2,075. It introduced repeats on 50 previously
unaffected passages and cleared 38. All 4,480 teacher rows were identical
across selective policies, including end flags.

| Branch on skipped drafts | GPT-2 loss | Pythia loss | Repeated pairs |
|---|---:|---:|---:|
| Direct | 3.59601 | 3.31801 | 19,819 |
| Ordinary student | 3.51350 | 3.23104 | 23,662 |
| Weighted student | 3.51326 | 3.23193 | 21,597 |
| Teacher | 3.03651 | 2.73987 | 3,848 |

**Verification.** The private version, source and both T4 workers
matched the submission. Fit time was 122.2 and 116.9 seconds. The
weighted updates emphasized 3,358 and 3,216 positions respectively.
The audit verified both training histories, final matrices, disjoint
drafts, timing order, scoring and exact branch outputs. An independent
FP64 calculation reproduced the two worker masks. Separate calculations
confirmed all seven loss and repeat totals and device time ratios.
These scores give no evidence about reader preference.

Private worker ZIP SHA-256 digests in device order

* `e834b5fec13881309bc9092dc67ca7b62f24ef4fb210f747e6b701023817d6a2`
* `76169182a2851f42804550929b3832d8b2014a98570839e4b3f086a65ed01976`

### Preference prediction protocol

**Fixed December 23 before launch.** Can a selector trained on
order-balanced preferences pick more useful passes than the same
selector trained on GPT-2 loss reductions? Use the archived
gain-repeat v1 branches on both corpora. Keep the original 4,096
training pairs, skip calibration and exclude all 80 test batches per
corpus in the first Qwen comparison. This leaves 440 batches of 16
(7,040 drafts per corpus). The earlier loss analysis included these
drafts. This is an exploratory replay with no new latency claim.

Use the same pinned Qwen3-4B, rubric, constrained A/B/T logits and
two orders. For each direct and refined pair, compute a softmax over
the three choices in each order. Average the refined probability plus
half the tie probability across orders. Give identical texts 0.5.
Fit the original ridge rule separately on each corpus with only these
training targets. Keep the same 1,153 features, penalties and selection
of eight of 16 before decoding.

* **Primary diagnostic.** Compare the new rule with the frozen GPT-2
  rule. Award a win or loss on differing selections only if Qwen picks
  the same branch in both orders. Give half credit to every other
  draft. Report the mean across all drafts and the 95% interval from
  10,000 whole-batch resamples (seeds 20261227 and 20261228). A lower
  bound above 50% on both corpora would support follow-up under this
  judge. The judge provided the labels, so a win cannot validate human
  preference.
* **Checks.** Report agreement across presentation orders, ties, first
  and second position choices, and the continuous score. Compare both
  rules against random and entropy. Replay the saved full branches for
  all policies. Check GPT-2 and Pythia loss changes separately and report
  regressions. These measures describe the saved texts.
* **Human pilot calibration.** Score only the 48 pairs of generated
  excerpts from the earlier edited model after removing IDs, order
  and labels. Keep human ratings and keys local. Compare stable Qwen
  preferences with the direction of the three-reader mean and report
  coverage, abstentions and disagreements. These 48 pairs serve only
  as a diagnostic of the judge on a different model.

Build with `python kaggle/package_tinystories.py --preference` after
generating the blank routing pilot. The job reads only frozen worker
archives verified by SHA-256 and the generated pilot texts. The
local tokenizer check covered all 44,638 prompts in both orders.
Maximum lengths were 405 and 561 tokens, below the 1,024-token limit.

[Private Kaggle preference v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-preference)
was queued December 23 on T4×2 with a 9,000-second cap. Kaggle
reported 7.334 free GPU hours before submission and paid scaling off.
The remote script matched the local package after normalizing line
endings and trimming outer whitespace (SHA-256
`20bcd10971b47fda865826dadb5788681be4587899a6d6ca52a9ae21ebb4fddc`).

Keep the two output ZIPs together in a new folder. Run
`python tests/check_preference.py <gain-repeat-folder> <preference-folder>`
to reconstruct the prompts, verify both fits and replay the selectors.
Add `--returns <private-votes.csv>` locally for the comparison with
the pilot. The test uses the original blank pilot and the archived
gain-repeat inputs. It writes aggregate results to `analysis.json`.

### Preference prediction results

**December 23. The new target failed the two-corpus test.** Kaggle
reported version 1 complete with the expected source. The [audit](results/tinystories/preference-v1/analysis.json)
verified both input archives, prompt order and hashes, fitted parameters,
original decisions and 44,638 sets of logits. An independent calculation
reproduced the win counts, loss differences and pilot agreement. Both
workers returned only `preference.json`. Output ZIP SHA-256 digests in
worker order were `bcc528f25482261e11f43585252a595493a819ee43af369f3041d7250a609f9f`
and `9aa8eeab0296ad615db5ea68d52d77033de5d7bd1df512f88912eedf8c399f8d`.

Each row compares the Qwen-trained selector to the frozen GPT-2 selector
on 7,040 drafts. Positive loss gains favor the new selector. Intervals
use 10,000 paired resamples of 440 batches. The soft score uses both
orders' probabilities. It is a secondary measure.

| Corpus | Stable preference (95% interval) | Soft score | GPT-2 gain, nats/token | Pythia gain, nats/token |
|---|---:|---:|---:|---:|
| TinyStories | 51.14% (50.75–51.52%) | 51.83% | −0.04720 | −0.04253 |
| LM1B small | 50.18% (49.82–50.55%) | 50.13% | −0.00762 | −0.00763 |

On the 4,012 changed TinyStories decisions the new selector won 597
and lost 437. The other 2,978 received half credit. On LM1B the
corresponding counts were 622, 596 and 1,034. Unchanged decisions
also received half credit. Both losses worsened on both corpora,
with all four intervals below zero. On TinyStories the new selector
even trailed random by 0.01232 GPT-2 and 0.01142 Pythia nats/token.

| Corpus | Training target | Stable score vs random | Stable score vs entropy |
|---|---|---:|---:|
| TinyStories | Qwen | 50.85% | 51.41% |
| TinyStories | GPT-2 | 49.71% | 50.28% |
| LM1B small | Qwen | 51.45% | 51.61% |
| LM1B small | GPT-2 | 51.26% | 51.42% |

Across **all direct/refined comparisons** the judge consistently
favored refinement, direct decoding or a tie on 1,786, 60 and 312
TinyStories pairs respectively. The remaining 4,882 changed verdict
with order, including 1,530 always picking A and 212 always picking B.
For LM1B the counts were 3,686, 54 and 12 with 3,288 unstable (2,871
always A and 118 always B). There were no identical branch texts.

On the earlier edited-model pilot, Qwen gave a stable directional
choice for **15 of 48** pairs. Eight agreed with the direction of the
reader mean and seven disagreed. The 33 abstentions included all five
neutral reader means. These data give little basis for using the judge
as a substitute for readers. Only the aggregate comparison is shared.
Qwen supplied its own training and evaluation signal. This replay
establishes neither human preference nor new speed measurements.

### Fresh reader comparison

**Generation and sampling plan fixed December 23 before launch.**
Use the released TinyStories checkpoint on both T4s. Freeze the
[4,096-pair GPT-2 fit](kaggle/selector.json) from gain-repeat worker 0.
This retains the rule with replicated loss gains and avoids selecting
a rule on the preferences of its own judge. Compare it to random
refinement of eight of 16 drafts at level twelve. Reuse the seven fixed
controls, entropy and the same timing code. Rotate the order, reversing
on worker 1. No reader data, judge or private checkpoint is required.

Use seeds 57000–57719 and 58000–58719. Reserve the first 80 batches
per device for calibration and the remaining 640 each for testing.
Check draft identities, ranking and branch mismatches. Measure the
actual outputs. Require a mean learned/random time ratio in [0.98, 1.02]
on each device to describe the comparison as time matched. Report the
calibrated mixture, any faster fixed policy with lower loss and
matched-length Distinct-3. Resample whole batches within device.

To avoid sharing batches between panels, draw one index uniformly
from 0–15 per test batch with NumPy default_rng seeds 20261229 and
20261230 in ascending batch order. From differing stripped texts
sample 280 per device without replacement with the same streams.
If either pool falls short, report it and revisit power before rating.
Keep eight from each device per panel. Never screen pairs on loss,
judge verdict or perceived quality. Identical outputs count as ties
in the overall estimate. Keep allocation keys and responses local.

Build with `python kaggle/package_tinystories.py --readers`. This run
prepares stimuli. Before opening a reader packet, finalize the reader
protocol, including effect size, diversity tolerance, missing ratings,
panel uncertainty and consent. A completed GPU run alone cannot answer
the human question.

[Private readers v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-readers)
was queued December 23 with a 9,000-second cap. Kaggle reported
5.918 free hours with paid scaling off. The normalized script SHA-256
was `29d61c5b977244477b798377d2e7957b48194663ce874af2c6b01715bb0115c5`
on both the local package and the private T4 job. The frozen coefficients
reproduced the original 9,600 calibration and test decisions on CPU.

Run `python tests/check_readers.py` for the offline schedule and
sampling checks. After completion, extract each worker ZIP into a
separate `worker0` or `worker1` directory under a new run folder.
Run `python tests/check_readers.py <run-folder>` to verify the frozen
rankings, replay the timing analysis and count eligible pairs. The
aggregate report keeps time matching and sample sufficiency separate
from loss comparisons. It contains no reader keys or judgments.

#### Reader preparation results

**Audited December 24.** [Both devices](results/tinystories/readers-v1/analysis.json)
met the time and sampling requirements. Use the original unscaled
teacher for this comparison. The later scaling and student experiments
are separate. The selectors produced different text on 10,232 of
20,480 held-out drafts (49.96%). Sampling one row per batch before
filtering supplied enough pairs to draw 280 per device. No packet
contents or key are included in the report.

| Held-out measurement | Worker 0 | Worker 1 |
|---|---:|---:|
| Differing texts / 10,240 | 5,062 | 5,170 |
| Eligible pairs / 640 sampled rows | 303 | 325 |
| Learned / random mean batch time | 1.00113 | 0.99820 |
| GPT-2 reduction vs random | 0.03679 [0.03320, 0.04036] | 0.03529 [0.03177, 0.03883] |
| GPT-2 reduction vs entropy | 0.01003 [0.00749, 0.01248] | 0.00988 [0.00727, 0.01242] |
| GPT-2 reduction vs calibrated mixture | 0.01763 [0.01531, 0.01988] | 0.02523 [0.02278, 0.02770] |
| Distinct-3, learned / random at 80 words | 39.360% / 39.356% | 39.462% / 39.515% |

Loss reductions are nats/token with 95% paired batch intervals.
Neither device had a faster fixed policy with lower loss. The
calibrated mixtures used 53.12% and 51.72% mean12, respectively,
and direct decoding otherwise. Each device had 10,238 common
80-word excerpts. One worker 0 mean10 output had no scoreable token
pair, leaving 10,239 common loss observations on that card. It did
not change the selection pool. At seed 58386, row 6 (zero-based),
all three selective policies agreed with each other but differed
from the full-batch mean12 text. End flags agreed. This row counted
as an identical pair. No other held-out branch discrepancies occurred.

The prepared pairs support 35 panels of 16 comparisons. Faster or more
predictable generation alone cannot establish better continuity.

Private worker ZIP SHA-256 digests in device order

* `0905078ffd916ed1667a30b002244b3dd88f242c2e38ca93d6c9aa0bfccc0b04`
* `b1aaca93f1c078443708cb83f01ee6dfdf867c0b219909bf51585e4c1e39e3f1`

#### Paper packets

**December 26 preparation check.** The [paper study](READER_STUDY.md)
uses three readers per panel. Each of the 105 packets contains the 16
comparisons in its own order, eight from each worker. A/B placement is
balanced within each packet. Each sampled pair appears in three packets.
The preparation audit used a blank response table.

The [generator](tests/reader_print.py) uses the audited ZIPs and the
original sampling function. It requires XlsxWriter (tested with 3.3.7)
and Windows account protection for the allocation. Run it once per new
study, never to replace an issued set. The local `paper/` directory under
`results/tinystories/readers-v1/` contains the coordinator workbook,
an A4 export of its Packets tab and the encrypted assignment file.
Keep the original set and Windows profile available for later scoring.
The workbook has no model labels or key. The operator controlling the
account and original archives could deliberately recover assignments.
Keep the key and archives closed during collection and transcription.

Excel rendered eight pages per packet. All 3,360 printed excerpts on
840 A4 pages matched the workbook and the sampled texts after whitespace
normalization. The packet codes, item order, source coverage, three
appearances per pair and set identifier were checked. Excel tests covered
eligible and void packets, ties, skips, invalid entries and incomplete
rows. The saved response table was verified blank. These checks do not
establish reader preference.

#### Reader study results

**Audited December 27, 2026.** The [paper protocol](READER_STUDY.md)
compared the original, unscaled TinyStories selector fitted on 4,096 pairs
with random allocation. Both refined eight drafts per batch of 16. The
[timing and sampling checks](#reader-preparation-results) passed on both
devices. No faster fixed policy had lower GPT-2 loss. The matched-length
Distinct-3 differences versus random were +0.004 and −0.053 percentage
points, within the 0.10-point tolerance chosen after the automatic results.

**Primary finding.** The learned selector did not demonstrate a useful
continuity gain. Its overall score was 0.67 percentage points below
parity (95% interval for the difference −2.84 to +1.50 points). The
interval includes zero and excludes the planned gain of 2.50 points.
This leaves the direction of a smaller effect uncertain.

| Estimand | Learned score | 95% panel interval | Planned useful score |
|---|---:|---:|---:|
| All 20,480 held-out drafts, primary | 49.33% | 47.16–51.50% | 52.50% |
| Differing texts, 560 sampled from 10,232 | 48.66% | 44.31–53.01% | 55.00% |

Each of 35 panels rated eight pairs per device, with three complete
ratings per pair. The learned policy received 388 of 840 votes on worker
0 and 429 of 840 on worker 1. Within each panel weight these device
means by 5,062 and 5,170 differing drafts respectively. The primary
estimate also credits the 10,248 identical outputs with half a point
each. We used equal panel weights and two-sided Student t intervals
with 34 degrees of freedom. The sample standard deviations of the
panel scores were 0.063282 overall and 0.126662 on differing texts.
The intervals condition on these two generation runs and assume
independent panels. With no missing votes, both missingness bounds
equal their respective point estimates.

**Responses and agreement.** Of 1,680 marks, 817 favored learned selection
and 863 favored random. There were 847 A and 833 B choices, zero ties,
zero skips and zero blanks. The learned text received 412 of 840 votes
when shown as A and 405 of 840 when shown as B. Readers chose the same
text on 559 of 560 pairs. One pair had opposing votes. Pairwise agreement
was 1,678/1,680 (99.88%). We matched story text across shuffled packets
before decoding the policies. On 429 unanimous pairs, the preferred
text appeared on both sides across readers.

**Exploratory explanation.** On every sampled pair, one policy refined
the draft and the other decoded it directly. Readers selected the
refined version 1,667 times (99.23%). The sample contained slightly
more drafts refined by random selection. This accounts for most of the
raw vote difference. Across the full 10,232 differing drafts the two
policies each supplied exactly 5,116 refined versions.

| Policy that supplied the refined version | Sampled pairs | Refined votes | Direct votes |
|---|---:|---:|---:|
| Learned | 272 | 810 | 6 |
| Random | 288 | 857 | 7 |

If readers always pick the refined version, two policies refining the
same number of drafts will tie on the full comparison even if one
usually fixes more severe problems. A binary choice can miss differences
in the size of the improvement. In a post hoc check, the majority choice
had fewer immediate word repetitions on 530 pairs, the same count on
24 and more on six. We counted non-overlapping, case-insensitive
repetitions separated by whitespace. This association cannot establish
why readers chose a version or whether refining everything would be
worth the extra time.

**Collection and limitations.** The coordinator reports that 105 different
adults at a public event independently marked one packet each and that
each packet was transcribed individually. The coordinator confirmed
eligibility, research consent, completion of the entry checks and closure
of withdrawals. The CSV cannot establish these facts independently.
The audit did not inspect the original paper forms or ethics records.
Document the applicable review process, consent, incentives and data
handling before submission. The convenience sample, shared event,
near-unanimity and absence of ties limit interpretation. A separate
check against the original forms would strengthen confidence in the
transcription. The earlier [pilot](#blinded-reader-pilot) had 29.2%
ties on a different model and comparison. We kept it separate.

**Audit trail.** The [intake check](tests/reader_return.py) froze the
original CSV by SHA-256 and matched the 105 distinct packet codes and
16 numbered columns to the workbook. The CSV omitted the set ID. The
coordinator confirmed the issued set and a page-label transcription
error. We restored 65 incorrect page ranges in a private review copy.
Page labels never entered scoring. All marks stayed unchanged.

The [scorer](tests/reader_score.py) verified the encrypted allocation
against the printed set ID and the hashes of the protocol and source
archives. The protocol was fixed locally with the packet set. It had
no public registration timestamp. The scorer checked all 3,360 printed excerpts, the sampling plan,
side assignments and packet permutations. A second calculation matched
the printed texts directly to unique archive pairs and reproduced the
vote counts, agreement, estimates and intervals. Synthetic cases covered
ties, missing data and the six-triple coverage threshold. Individual
responses, printed stories and keys stay private.

For a local audit with the issued materials, install openpyxl, XlsxWriter
and SciPy alongside the project dependencies. Run
`python tests/reader_return.py x.csv` for intake. After withdrawals and
transcription close, use the issuing Windows account to run
`python tests/reader_score.py --frozen-sha256 <CSV digest>`. The script
uses the original response snapshot and writes aggregate statistics only.
Never regenerate an issued allocation.

#### Counting repeats and affected passages

**December 29, exploratory analysis.** We revisited the generated
texts from the reader comparison. This uses every held-out draft
before sampling and no ballots. Each run of three equal words
separated by spaces or tabs contributes two adjacent pairs.

| Allocation | Repeated pairs | Pairs per passage | Passages with at least one repeat |
|---|---:|---:|---:|
| Learned | 58,723 | 2.867 | 17,548 / 20,480 (85.68%) |
| Random | 63,919 | 3.121 | 17,015 / 20,480 (83.08%) |

Learned allocation reduced the mean by 0.254 pairs per passage
(95% paired interval 0.231–0.276) while increasing the affected
share by 2.60 percentage points (2.15–3.06). The directions agreed
on both devices.

If a passage's first repeat costs one unit and each additional pair
costs λ, the total cost difference (learned minus random) is
`533 − 5,729λ`. The ranking reverses at λ = 0.093 (95% interval
0.076–0.111). This is a sensitivity analysis. The continuity ratings
do not measure this cost. The [CPU analysis](reproduction/repeat_table.py)
checks the archive against the original generation totals and resamples
10,000 sets of paired batches within device. See the
[reproduction instructions](reproduction/README.md#repeat-counts-and-affected-passages).

#### Contextual decoding

**December 27, exploratory CPU study.** The previous comparison asked
which drafts should receive refinement. Here we change the decoder
for both refined and skipped drafts while keeping exactly the same
allocation. The base decoder uses a contextual network, then takes
the highest logit at each position separately. This final step can
choose individually plausible words that fit poorly together.

The [new decoder](kaggle/context_decode.py) estimates how often two
tokens occur together relative to their individual frequencies.
The estimates come from the first 16 MiB of the pinned TinyStories
**training** stream. An 8,192 by 8,192 table of signed bytes adds
64 MiB. Each position may switch among its eight most likely tokens
based on the choices immediately to its left and right. Updating even
positions first and odd positions second avoids simultaneous changes
on the same edge. The [pilot plan](READER_PILOT_V2.md) gives the formula.
No story ratings enter the model.

**Development.** On 64 drafts we considered neighbor weights 0, 0.5,
1, 1.5 and 2. We chose 1 as a compromise between repeat reduction and
the number of changes before scoring the test set. We kept the released
weights, frozen selector, unscaled final pass, sampled drafts and
logits fixed. The comparison uses eight refinements per batch of 16.

**[Results](results/tinystories/reader-decoder/analysis.json).** On
256 fresh CPU drafts the mean paired reduction was 0.23271 GPT-2
nats/token (95% batch bootstrap interval 0.21510–0.25101). All 16
batch means favored contextual decoding. The reduction was 0.34182 on
skipped drafts and 0.12360 on refined drafts. These two subsets differ
by design. Passage loss fell on 229 drafts and rose on 13. Fourteen
texts were unchanged. The decoder changed 1,669 of 32,768 token positions.

| Measurement | Original | Contextual |
|---|---:|---:|
| GPT-2 passage loss, nats/token | 3.47486 | 3.24215 |
| Space-separated adjacent word repeats | 745 | 211 |
| Passages with at least one such repeat | 213 | 139 |
| Distinct-3 over the first 80 words | 71.81% | 70.75% |
| Total words | 26,415 | 26,508 |
| Passages ending within the 128-token window | 0 | 0 |
| CPU token selection alone, median ms per four rows | 18.66 | 23.10 |

The timing check used synthetic logits and three CPU threads. It includes
candidate selection and excludes model execution, loading and table
construction. It cannot establish GPU throughput or matched generation
time. The loss measure uses the usual 128-token GPT-2 limit. The lower
diversity and absence of endings limit the claim. Local compatibility
can favor common wording and change a name or action. We have no reader
result for this decoder yet.

**Reproduction.** Save bytes 0–16777215 of the
[training stream](https://huggingface.co/datasets/hazyresearch/ncm-datasets/resolve/6580ba41a4b0a976dde876fbe84d25327617b0e6/tinystories/train_bpe_8192.bin)
as `.cache/story-train-16MiB.bin`. The loader checks its SHA-256.
From a fresh working directory in the repository, run
`python tests/reader_decode.py generate`, then
`python tests/reader_decode.py evaluate` and
`python tests/reader_decode.py check`. The final check replayed one
batch through live routing and matched all 2,048 token positions.
We verified the saved paired scores, bootstrap, repetition counts
and word-triple diversity separately. All 26 batch hashes across
development, automatic evaluation and the pilot were distinct.

**Reader pilot prepared, no responses yet.** There were 91 differing
texts among 96 fresh drafts. We sampled 16 differing pairs per route
without screening by quality. Three readers in each of four groups
will see eight experimental pairs and two instruction checks. They
rate story continuity and wording separately on a five-point scale
with a skip option. The [private packet tool](tests/decoder_pilot.py)
requires PyMuPDF, XlsxWriter, openpyxl, SciPy and the issuing Windows
account. The two PDFs contain 72 A4 pages. All 240 printed excerpts
matched their assigned texts. The workbook requires two independent
transcriptions. Synthetic tests checked assignment balance, control
exclusion, score direction, missing packets and mismatched entries.
After verification and withdrawal closure use
`python tests/decoder_pilot.py --score-frozen <returned.xlsx>` on the
issuing account. Keep the original set intact.

### Full decoder study

**December 27, preparation only.** The [protocol](DECODER_STUDY.md)
specifies a separate 360-person study. The [power calculation](DECODER_STUDY_PLAN.md)
targets a five-point difference from parity among differing texts.
Continuity is primary. Wording and instruction checks are separate.
The [GPU comparison audit](#contextual-decoder-gpu-results) is complete.
Recruitment awaits the usability review and local consent and ethics
arrangements.

The [passage generator](kaggle/passages.py) uses the same TinyStories
checkpoint on both GPUs. Package it with
`python kaggle/package_tinystories.py --passages`. Save each worker's
`passages.npz` privately under `results/tinystories/reader-decoder/passages/`
as `worker0.npz` and `worker1.npz`. The protocol's CPU fallback uses
`python tests/reader_decode.py full` on a separate seed range.
Use one complete source only. Keep the three earlier decoder
input files for disjointness checks. Use the same training prefix and
Windows tools as the pilot, plus Pillow and Times New Roman.

Run `python tests/check_decoder_study.py` for synthetic tests without
opening the key. Build once with `python tests/decoder_study.py --build`.
Keep the original workbook, receipt and encrypted key together and
private. Distribute only printed pages. Work from a copy. Check the
return with `python tests/decoder_study.py --check <returned.xlsx>`.
Only after reconciliation and withdrawal closure, on the issuing
Windows profile, use
`python tests/decoder_study.py --score-frozen <returned.xlsx>`.
The first frozen return is preserved and cannot be silently replaced.

**Preparation audit, December 27.** Both private T4 workers completed.
We used their 1,000 batches exclusively. All batch hashes were distinct
and disjoint from the 26 earlier decoder batches. Recomputing the
selector from the saved features matched every routing mask. Among
8,000 rows per route, 7,998 direct and 7,552 refined pairs had nonempty
differing texts. All 500 assigned batches per route had a candidate.
We drew 480 pairs per route, each from a different batch. The workbook
check matched all 7,200 excerpts to the assigned A/B texts, including
the two checks per reader. Excel verified 36 tabs of 60 A4 pages each
and the tallest story required 214.5 of the 263 points available.
Both response grids were blank. No participant outcomes are available.

## Does memory across levels preserve character roles?

**December 20, recorded before the GPU run.** The generator already passes
a cumulative reconstruction from level to level. The question is whether
carrying a separate, small representation of the characters helps it
preserve who did what. The default remains direct NCM with its first two
predictions at temperature 1.00, two editor passes and duplicate cleanup.

### Does the frozen codec group equivalent events together?

The [CPU test](kaggle/roles.py) encoded 64 synthetic scenes, each with
four wordings in both directions, in the same 128-token context. For
“Tim gave the ball to Lily”, compare “Lily got the ball from Tim” with
“Tim got the ball from Lily”. Both candidates have the same words.
Each pair differs only in the roles. For each anchor and each other
wording, compare cosine similarity of the flattened cumulative latent
at the six event tokens, excluding punctuation. Ties within 0.000001
count half. The 512 same-order and 1,024 opposite-order comparisons
reuse scenes and are dependent.

| Encoded levels | Same name order | Reversed name order |
|---|---:|---:|
| 1 | 50.0% | 50.0% |
| 3 | 70.3% | 36.3% |
| 4 | 97.3% | 14.8% |
| 5 | 94.3% | 14.0% |
| 6 | 99.4% | 1.0% |
| 8 | 99.8% | 0.3% |
| 12 | 100.0% | 0.0% |

The [scores](results/tinystories/roles-cpu/geometry.json) show that a
position-sensitive comparison heavily favors matching names at the same
positions. They do not show that roles are absent from the representation
or that the model reverses events during generation. Run
`python kaggle/roles.py` to repeat this test.

### Matched training and generation

The [experiment](kaggle/memory.py) freezes the released generator, codec,
early coupling predictor and editor. At widths 24, 32, 40 and 52, sample
even positions in parallel. A small Transformer attends to the even
choices, the generator's predictions and four learned slots before it
adjusts the odd positions. **Carry** passes the updated slots to the next
level. **Reset** starts from the learned slots at every level. Both start
each story from scratch. They have identical parameter counts, losses,
initial weights and batches within each worker.

Each T4 trains both variants, sharing frozen model outputs. Workers use
different initializations and disjoint portions of the deduplicated
training windows. Each requests 7,200 steps of 128 windows, with a
4.5-hour training cutoff. Of each batch, 112 intact openings supervise
odd codes and the first two distinct names from a 16-name vocabulary.
In 16 other windows, insert a seven-token transfer in place of seven
tokens at a random position. Those rows supervise only the giver and
recipient slots. Weight each auxiliary cross-entropy by 0.1. Save both
variants together at the lowest joint development odd-code loss.

The auxiliary generator uses “gave” and “got”. It excludes all 64 test
name-pair and object combinations. “Handed” and “received” are unseen
in this augmentation, though the original corpus can contain both words.
During generation the model sees no reference tokens or role labels.

**Primary comparison.** Compare carry and reset at correction strength
0.5 with the unchanged direct baseline. Check both training replicas,
including recall and false positives on 1,024 natural validation
openings. Report exact role identification and a forced choice given
the two names separately. After fixing five encoded levels, measure
recovery of the original event at the same span after sampling levels
6–8 and editing. This is conditional reconstruction. The four accepted
wordings are a narrow measure and a shifted correct phrase can fail.

**Free generation.** Reverse the order on the second T4 and use 2,048
excerpts per setting at batch 16, seeds 21000–21127. Compare against
same-run cached GPT-Neo. Also try full correction strength and a
warmer schedule at widths 24 and 32, with a matched warm baseline.
Report per-worker results before pooling, throughput, Distinct-3 at
full and matched lengths, GPT-2 perplexity, repeats and shuffled
continuity samples. Success requires competitive free-generation
continuity and diversity at least on par with GPT-Neo while retaining
at least 3× its throughput. Neither a synthetic win nor a lower code
loss is sufficient. No equal-compute architecture claim follows.

Build with `python kaggle/package_tinystories.py --memory`. Run
`python tests/check_memory.py` for the CPU checks, or pass the extracted
run folder to audit the T4 results.

**Submission.** [Kaggle version 1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-memory)
uses a private dual-T4 script with a six-hour limit. Paid scaling was
off. The remote source matched the submission after line-ending
normalization. The remote SHA-256 is
`6d64507fe06e0bae6a799b00e97b668c3bc76cbd431618659f01756f99573918`.
Both workers completed 7,200 steps. Both chose step 7,200 for the joint
checkpoint. Each arm adds 1,132,049 parameters. The [audit](tests/check_memory.py)
checked the checkpoints, labels, schedules, saved passages and measurements.

### Memory results

At width 52 the name head recovered both names in order in 169 of 236
eligible validation openings with reset and 227 of 236 with carry.
Of 1,170 absent name slots, reset filled 5 incorrectly and carry filled 7.
The role test used the same 512 synthetic examples for each replica.

| Worker and arm | Both names | Both roles exact | Forced choice | Opposite-order retrieval | GPT-2 PPL | Words/s per T4 |
|---|---:|---:|---:|---:|---:|---:|
| 0 reset | 83/119 | 36/512 | 404/512 | 56.25% | 15.518 | 11,682 |
| 0 carry | 115/119 | 142/512 | 434/512 | 36.62% | 15.467 | 11,636 |
| 1 reset | 86/117 | 47/512 | 399/512 | 61.82% | 15.543 | 10,898 |
| 1 carry | 112/117 | 128/512 | 424/512 | 27.54% | 15.473 | 10,926 |

Better label prediction coexisted with worse matching across reversed
word order and slightly worse development odd-code loss in both replicas.
Every arm recovered **0 of 512** complete transfers at the fixed span
after five real levels, three sampled levels and editing. This endpoint
cannot distinguish the arms.

| System | Words/s per T4 | GPT-2 PPL | Distinct-3 | First 80 words | Space repeats |
|---|---:|---:|---:|---:|---:|
| Cached GPT-Neo | 2,425 | 14.166 | 60.20% | 60.09% | 20 |
| Direct | 11,577 | 15.445 | 46.02% | 45.98% | 202 |
| Reset 0.5 | 11,276 | 15.531 | 46.39% | 46.32% | 187 |
| Carry 0.5 | 11,270 | 15.470 | 46.34% | 46.23% | 224 |

Across 2,048 passages per setting, carry ran 4.65× as fast as cached
GPT-Neo (95% batch interval 4.62–4.67), 2.66% slower than direct. The
95% intervals for its perplexity ratio were 0.9901–1.0021 against reset
and 0.9939–1.0094 against direct. Warmer settings reached about 49%
Distinct-3 with perplexity near 18.

One AI reviewer ranked shuffled passages before seeing the keys. Carry
won 14, lost 8 and tied 2 against direct, and won 12, lost 7 and tied 5
against reset. Against unrelated GPT-Neo passages it won 2, lost 20
and tied 2. Samples can overlap. There are no human ratings. The
generation criterion failed. Keep direct as the default and retain
the slot experiment as evidence about what the readout can recover.

### Why did the transfer test return zero?

An [exploratory CPU check](tests/diagnose_transfers.py) repeated the 512
scenes with the direct decoder in FP32. Fix the first few levels from the
real scene and sample any remaining levels through eight. At twelve levels
use the complete reconstruction. Accept any of the four equivalent wordings
with the correct roles before the first end token. The counts below give
matches at the original position / anywhere. Checks with shifted sentences,
swapped roles and hidden text after the end token passed.

| Real levels | Raw decode | After first edit | After second edit | After cleanup |
|---|---:|---:|---:|---:|
| 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 6 | 11 / 11 | 10 / 13 | 10 / 14 | 8 / 14 |
| 7 | 145 / 145 | 78 / 158 | 78 / 159 | 78 / 159 |
| 8 | 265 / 265 | 279 / 289 | 18 / 273 | 18 / 273 |
| 12 | 512 / 512 | 510 / 510 | 27 / 496 | 27 / 496 |

At five real levels no accepted phrase survived even before editing.
At twelve, the fixed-position check missed 469 of the 496 surviving
phrases. Most shifts happened during the second edit. The original GPU
endpoint stays at zero for all arms. It tells us little about role
knowledge. A future memory test should allow position changes and check
recovery at each stage. Six real levels leave one memory update at width
52. Seven real levels bypass every memory update.

## Early concept calibration

**Protocol recorded before submission, December 20.** Does matching the
frequencies of early generated codes to codes from real stories reduce
phrase reuse? The [earlier audit](#what-explains-the-original-gap) found
excess reuse across passages. It did not establish where that reuse originates.

**Primary comparison.** Compare direct NCM at early temperatures 1.00
with and without a full per-position correction at widths 8 and 16.
Both use the same initial unigram, neighbor correction, late temperatures,
two edits and duplicate filter. Look for a gain in corpus Distinct-3
that persists at 80 words. The practical target remains at least 55%
Distinct-3, GPT-2 generation perplexity at most 16 and throughput at least
5× the cached GPT-Neo implementation. Report adjacent duplicates, repeated
six-word phrases and the phrase reuse decomposition even if these worsen.
Keep the shuffled pairs for a separate continuity check.

**Fitting.** The [calibrator](kaggle/calibration.py) uses the
[deduplicated training split](kaggle/residual.py), excluding complete
validation windows and the development subset. Take the first 128 tokens
of 32,768 training stories long enough to fill the window. Encode in FP32.
Count codes at each position and compare them with 32,768 independent
generated prefixes at each frozen temperature setting. At each selected
position add `clip(log((real_count + 2) / (generated_count + 2)), -1.5, 1.5)`
to the temperature-scaled sampling logits. The neighbor network still
receives its original logits. No model weights change.

Use two additional disjoint groups of 8,192 training windows to estimate
real-to-real variation. Compare the first group with fresh generated
prefixes of the same size. Record mean per-position Jensen–Shannon
divergence in bits, entropy and the largest code probability at widths
1, 8 and 16. Fitting and diagnostic draws use seeds 610001 and 610002.
Both cards fit separately on the same data. Check identical fit counts
before pooling. These probes measure marginal distributions, not plots.

**Other comparisons.** Repeat the full correction for refined NCM at
1.25. For both candidates also test half strength, width 8 only, width
16 only and one correction pooled across positions within each width.
Include both original ramps, the full 12-level NCM evaluation schedule
at temperature 1 with no edits or coupling, and both SNCM sampling
settings. The full-depth control shares our FP16-safe runtime and CUDA
graph execution. GPT-Neo uses KV caching and its fastest measured
precision per card. Its implementation still lacks CUDA graphs.

The [private Kaggle study](https://www.kaggle.com/code/nipung2010/tinystories-ncm-calibration)
uses two T4s and reverses setting order on worker 1. Each of 18 systems
or settings generates 2,048 passages in batches of 16 at seeds
17000–17127. Single-request timings use separate seeds for NCM and SNCM.
Fitting, warmup, graph capture and scoring are outside generation timing.
Build with `python kaggle/package_tinystories.py --calibration` and run
`python tests/check_calibration.py` for the CPU checks. Pass the run
folder containing both extracted worker directories to audit the GPU results.

### Calibration results

The [Kaggle run](https://www.kaggle.com/code/nipung2010/tinystories-ncm-calibration)
completed on two T4s. The downloaded script matched the submission byte for
byte. Both worker archives passed integrity checks. Both workers produced
identical fit and probe counts. The [audit](tests/check_calibration.py)
verified 18 settings with 2,048 distinct excerpts each. One GPT-Neo excerpt
was too short to score. The table uses [same-run measurements](results/tinystories/calibration-v1/pooled.json)
and the [length audit](results/tinystories/calibration-v1/length-audit.json).

| Setting | Words/s per T4 | GPT-2 PPL | Distinct-3 | First 80 words | Repeated pairs | Repeated phrases |
|---|---:|---:|---:|---:|---:|---:|
| GPT-Neo, cached FP16 | 2,385 | 14.25 | 60.02% | 59.97% | 32 | 44 |
| Original 12-level NCM | 6,207 | 19.83 | 52.01% | 51.41% | 631 | 24 |
| SNCM, training sampler | 11,314 | 250.06 | 64.21% | 65.93% | 7,675 | 0 |
| SNCM, no nucleus filter | 11,580 | 291.19 | 71.06% | 71.95% | 7,570 | 0 |
| Direct, early 1.00 | 13,083 | 15.53 | 45.93% | 45.89% | 244 | 77 |
| **Direct, full correction** | **12,819** | **15.74** | **46.99%** | **47.14%** | **246** | **55** |
| Direct, pooled correction | 13,006 | 15.62 | 46.88% | 46.82% | 242 | 67 |
| Refined, early 1.25 | 9,324 | 15.59 | 48.47% | 48.39% | 140 | 64 |
| Refined, full correction | 9,327 | 15.36 | 48.06% | 47.87% | 131 | 69 |

**Primary comparison.** Full correction gained 1.06 percentage points of
Distinct-3. The gain held at 80 words on 2,016 excerpts per setting
(+1.25 points) and on words 21–80 alone (+1.20). Across whole passages,
the share of triples reused across stories fell from 51.80% to 50.75%.
Within-story reuse barely changed, from 2.27% to 2.26%. Fewer excerpts
repeated a six-word sequence (77 to 55). Adjacent equal words separated
by spaces or tabs rose from 244 to 246 pairs.

**Tradeoff.** Calibrated direct NCM ran 5.37× as fast as cached GPT-Neo
(95% batch bootstrap interval 5.34–5.41), 1.13× as fast as default SNCM
and 2.07× as fast as original NCM. All three had higher Distinct-3.
No setting met all three targets. None of the five refined corrections
improved on the refined control's diversity.

**Concepts.** The [probe results](results/tinystories/calibration-v1/worker0/concepts.json)
show that direct calibration reduced divergence from real code frequencies
at widths 8 and 16 from 0.1932/0.1855 to 0.1866/0.1811 bits. Pooling
positions reduced it further to 0.1773/0.1711. Two real samples differed
by 0.1582/0.1595. The initial code distribution stayed fixed. Better
agreement on individual code frequencies did not reliably predict more
varied text.

**Continuity.** One AI reviewer judged 24 shuffled pairs before
opening the assignment key. The review texts and key remain local.
The uncalibrated direct control won 14, full correction won 5 and 5 tied.
Pairs shared a seed and batch index. The stories could differ from the
opening. In a separate random sample,
calibrated excerpt 17122/11 introduces John as the shopper, then a little
girl asks to buy the candy. This small AI review warrants caution about
changing the default. Human preference remains unmeasured.

### Can the editor recover a dialogue participant?

In the five pairs that favored
calibration (0, 1, 11, 12 and 18), recurring objects sometimes helped carry
the story. Tom kept trying to move the rock and Amy worked on the broken toy.
Roles could still drift. In pair 1, the bug thanked both Tim and the insect
even though the insect was the bug. These five comparisons concern one
setting and cannot serve as training targets.

The [CPU diagnostic](tests/check_dialogue.py) used 406 distinct validation
openings of 128 tokens. Each contained two different listed names in the
pattern “A asked B”, “A told B” or “A said to B”, with both names also
present elsewhere. Replace B with A, changing exactly one token. The
frozen editor saw both the untouched and damaged versions separately.

| Measurement | Count out of 406 |
|---|---:|
| Clean dialogue phrase preserved after two passes | 406 |
| Original phrase restored after one pass | 2 |
| Original phrase restored after two passes | 2 |
| Replace probability at the damaged token reached 0.60 on pass one | 2 |
| Correct name ranked first given the position and replace action | 335 |
| Most frequent other listed name correct given the position | 400 |

The last two tests supply the error location. In 383 cases there was only
one other listed name. A copy rule can therefore score well without tracking
who speaks. This diagnostic isolates a missed edit on a constructed error.
It cannot estimate how often that error occurs or whether editing improves a
generated story. Run `python tests/check_dialogue.py` with the archived
targeted editor and pinned TinyStories files available locally.

**Proposed next test.** Freeze the generator and the editor backbone. Train
the existing action classifier on training-only dialogue corruptions, mixed
with intact passages and the original editing tasks. Corrupt either speaker
or listener. Include three-character scenes and valid repeated names. Compare
old and new editors on identical drafts from both direct settings. Hold out
new examples for testing, report unwanted edits, and check continuity on
shuffled free generations before changing the default. A gain on this
constructed test alone would be insufficient.

## Diversity at matched lengths

**Protocol, December 20.** The [previous measurements](results/tinystories/replay-v2/pooled.json)
give direct NCM with cleanup 100.89 words per excerpt and GPT-Neo 99.91.
Distinct-3 counts unique lowercase word triples divided by all triples
across the corpus. No triple crosses a passage boundary. Compare each
system on all 2,048 excerpts and on the first 80 words of the same number
of eligible passages. Check words 21–80 separately to remove the opening.
Split repeated triples into those already seen within the same passage
and those shared across passages. Retain short excerpts in the main scores.

The [temperature sweep](kaggle/replay.py) runs on [Kaggle](https://www.kaggle.com/code/nipung2010/tinystories-ncm-diversity)
using two T4s, seeds 13000–13127,
16 passages per seed, reversed order on worker 1 and new GPT-Neo and
SNCM controls. Hold the empirical first code, depth eight, early coupling,
two learned edits and top-p 1 fixed. Compare refinement and direct decoding
with the updated cleanup. Each uses its original ramp and 12 alternatives.

* Set all seven predicted levels to 0.85, 0.95, 1.00, 1.05, 1.10, 1.20 or 1.35.
* Set just the first two predictions to 1.00, 1.25 or 1.50, or just the
  first four to 1.00 or 1.15. Keep the rest on the original ramp.

Look for at least 55% corpus Distinct-3, ideally within one percentage
point of GPT-Neo, with GPT-2 generation perplexity at most 16. Report
space-separated repeats, repeated six-word phrases, throughput and the
cost of reaching comparable diversity even if no setting meets both goals.
This is an exploratory sweep. Choosing on these scores requires a separate
replication. Save SNCM token IDs to compare the authors' detokenization
with the common scorer. Inspect randomly selected raw excerpts directly.

### Temperature sweep results

[Kaggle v1](https://www.kaggle.com/code/nipung2010/tinystories-ncm-diversity)
completed in about 997 seconds after queuing. The [pooled measurements](results/tinystories/diversity-v1/pooled.json)
cover 57,344 excerpts across 28 settings. Each setting has 2,048 distinct
texts. One GPT-Neo excerpt was too short for GPT-2 scoring. Each T4
ran every setting on disjoint seeds. Rates divide total words by summed
generation time, including text decoding, with batch size 16.

| Setting | Words/s per T4 | GPT-2 PPL | Distinct-3 | First 80 words | Repeated pairs | Repeated phrases |
|---|---:|---:|---:|---:|---:|---:|
| GPT-Neo, cached FP16 | 2,440 | 14.19 | 60.07% | 59.94% | 20 | 69 |
| SNCM, training bundle defaults | 12,495 | 247.93 | 63.95% | 65.61% | 7,657 | 0 |
| Refined, original ramp | 10,109 | 13.63 | 41.21% | 40.31% | 107 | 72 |
| **Refined, first two at 1.25** | **10,010** | **15.47** | **48.59%** | **48.62%** | **126** | **59** |
| Direct with cleanup, original ramp | 13,837 | 13.91 | 40.51% | 39.73% | 221 | 75 |
| **Direct with cleanup, first two at 1.00** | **13,733** | **15.50** | **46.11%** | **46.04%** | **211** | **72** |
| Refined, all seven at 1.20 | 10,189 | 22.23 | 55.37% | 55.13% | 376 | 28 |
| Direct with cleanup, all seven at 1.20 | 13,800 | 29.31 | 55.12% | 54.92% | 654 | 19 |
| Refined, all seven at 1.35 | 10,167 | 28.07 | 58.61% | 58.12% | 613 | 25 |
| Direct with cleanup, all seven at 1.35 | 13,570 | 45.41 | 59.33% | 59.13% | 1,227 | 10 |

The [length audit](results/tinystories/diversity-v1/length-audit.json)
uses 2,018 eligible passages per setting in the first-80 column. Pairs
count adjacent equal words separated only by spaces or tabs. Phrases
count passages containing a repeated six-word sequence, allowing overlaps.
Fewer repeated phrases can also mean more broken sentences. The SNCM
row illustrates why that count alone is insufficient.

**Best observed diversity under PPL 16.** Refined NCM gained 7.38 points
by warming just the predictions at widths 8 and 16. This left it 11.48
points behind GPT-Neo. Direct NCM gained 5.60 points and retained 99.25%
of its original throughput. The direct setting ran 5.63× as fast as
GPT-Neo (95% batch bootstrap interval 5.59–5.66) and 1.099× as fast as
default SNCM (1.095–1.103). Its change in repeated pairs was uncertain
(−0.037 to +0.025 percentage points). The intervals are descriptive after
selection. The faster unrestricted SNCM setting from replay v2 was not
rerun here.

**Cost of reaching 55%.** Only four settings cleared that threshold,
all at uniform temperatures of 1.20 or 1.35. The lowest observed PPL
among those was 22.23. At 1.35, direct NCM came within 0.74 points of
GPT-Neo's diversity while producing over 60 times as many adjacent
repeated pairs. In the [new random sample](results/tinystories/diversity-v1/random-review.json),
13075/12 has Spot introduce himself as both dog and magic stone, and
13102/3 repeats “the” five times. Among the more moderate settings,
direct 13059/14 has Billy address himself and refined 13114/5 gives
the puppy and his owner the same name. No reader preference study
was conducted on the sweep.

**Baseline verification.** The [SNCM audit](results/tinystories/diversity-v1/sncm-audit.json)
recovered all 2,048 fresh texts from their raw IDs with the authors'
decoder after trimming outer whitespace. No passage had padding before
EOS. The ten new random SNCM excerpts scored 211.554 on CPU and 211.556
in the archived GPU calculation. The [CPU pilot](results/tinystories/diversity-cpu/pilot.json)
also found that raising all seven temperatures increased perplexity for
both NCM decoders. Its 64 GPT-Neo excerpts already score 87.39%
Distinct-3, illustrating the effect of sample count.

**Next experiment.** Use the two highlighted settings as candidates
for replication. Test whether matching the distribution of early concept
choices to encoded training stories increases variety without disturbing
later word choices. Hold the editor fixed and check character continuity
on blinded fresh examples. The sweep provides no evidence of overall
quality parity with GPT-Neo.

### What explains the original gap?

The [length audit](results/tinystories/replay-v2/length-audit.json) uses
all 2,048 passages in the first two columns. For the last two, shuffle row
indices once with seed 20261220 and take the first 2,033 passages per
system with at least 80 words. GPT-Neo had the fewest eligible passages.
This controls the count and length of passages, conditional on reaching
80 words. Identical indices across systems do not imply shared plots.

| Replay v2 | Mean words | Full Distinct-3 | Words 1–80 | Words 21–80 |
|---|---:|---:|---:|---:|
| GPT-Neo | 99.91 | 59.96% | 59.76% | 68.77% |
| SNCM, released sampler | 103.18 | 63.92% | 65.41% | 72.81% |
| NCM, refined | 101.88 | 41.25% | 40.28% | 48.88% |
| NCM, direct with cleanup | 100.89 | 40.37% | 39.58% | 48.00% |
| NCM, warmer direct with cleanup | 101.86 | 44.46% | 44.00% | 52.36% |

**Cross-story reuse explains 18.70 of the 19.58 percentage points.**
For each passage, count the second and subsequent uses of a triple as
local repeats. Across passages, count each additional passage containing
that triple once. These two counts plus the number of unique triples
sum to the total number of triple occurrences. For direct NCM, 2.53%
were local repeats and 57.09% were shared across stories. GPT-Neo scored
1.65% and 38.39%. The gap persists well past “Once upon a time.” This
measures phrase reuse. It cannot identify how many distinct plots a model
can generate or establish that training collapsed.

For context, [2,048 validation excerpts](results/tinystories/replay-v2/validation-diversity.json)
averaged 103.28 words, scored 54.81% Distinct-3 and contained 66 passages
with a repeated six-word phrase. They included 1,226 openings with
“Once upon a time”, compared with 1,585 for direct NCM and 1,229 for
GPT-Neo. The two GPU workers use the same 1,024 validation records, so
this comparison sampled 2,048 distinct record IDs from the pinned split
once, using the original length cap and seed 20261215. The 55% target
is close to the dataset's own value. Higher diversity can also reflect noise.

### Raw text and scorer checks

I read the [30 random excerpts](results/tinystories/replay-v2/random-review.json)
selected with seed 23122026. All ten SNCM samples lost sentence structure.
For example, 11006/2 introduces Lucy clearly, then continues “She day
outside outside”. Some examples also contained joined words. The
[independent check](results/tinystories/replay-v2/sncm-audit.json) scored
the ten one at a time with GPT-2's native causal loss on CPU. Their pooled
PPL was 276.255 versus 276.257 in the saved GPU scores. The 247.81 value
in the main table covers all 2,048 passages.

I also scored the [authors' four saved step-7,500 samples](https://huggingface.co/skal65535/ncm-omp-xsum/blob/0b83cc42c129b6b016db8352f2847fcfe471a370/ts_omp_showcase/stage2_ts_omp_k6_s4_results.json)
directly. Their pooled GPT-2 PPL was **272.26**. This check bypasses
our sampler, BPE and GPU graphs. The pinned training bundle supplies its
own PAD prefix and specifies the same TinyStories BPE files. Its decoder
stops at EOS or PAD. Our shared decoder skips PAD and stops at EOS.
Replay v2 only stored text, so I compared the decoders on a separate
CPU batch of 16 at seed 42. All matched after trimming whitespace and
none had padding before EOS. These checks support the result for the
released K=6, sparsity-4 training sampler. The web demo additionally
penalizes repeated tokens and is outside this comparison.

The other 20 examples included five each from direct with cleanup, its
warmer variant, refined NCM and GPT-Neo. Direct 11003/1 loops on “the top
of the top”. Warmer 11122/11 calls the apparent protagonist Liam, Layla
and Laura. Refined 11076/15 repeats “many legs”. GPT-Neo 11058/11 has
the characters share apples after neither could reach them. These are
unblinded observations by one AI reviewer. They illustrate failures
that a count of adjacent duplicate words misses.

### Reproducing the comparisons

* Run `python tests/check_diversity.py results/tinystories/replay-v2` for
  the archived length analysis and SNCM spot check.
* Build the private job with `python kaggle/package_tinystories.py --diversity`.
  The [packager](kaggle/package_tinystories.py) and
  [input references](results/tinystories/diversity-v1/kernel-metadata.json)
  record the experiment. Extract the worker archives into `worker0` and
  `worker1` inside that run directory, then run
  `python tests/check_diversity.py results/tinystories/diversity-v1`.
* A separate CPU pilot uses four batches of 16 at seeds 15000–15003
  and the first two saved GPT-Neo batches from each replay v2 worker.
  To repeat in a fresh folder, run
  `python tests/check_diversity.py --cpu results/tinystories/new-diversity-cpu`.
  Its FP32 NCM results serve as a diagnostic. Distinct-3 depends strongly
  on corpus size and the 64-passage values belong on a separate scale.

## Which repeated words are likely mistakes?

The original metric removes punctuation. In “a little boy named Tim. Tim
loved to pretend,” it flags both mentions of Tim. The
[additional audit](tests/analyze_repeats.py) counts only equal words
separated by spaces or tabs, ignoring case. It keeps the original
denominator of all within-passage word pairs. This narrower measure can
still count intentional repetition and miss errors involving punctuation.

| Setting, seeds 100–123 | All flagged pairs | Space or tab only | Rate | Passages affected by space or tab repeats |
|---|---:|---:|---:|---:|
| GPT-Neo | 109 | 3 | 0.008% | 2 / 384 |
| Full NCM | 411 | 162 | 0.420% | 132 / 384 |
| 10 then mean once | 472 | 225 | 0.583% | 167 / 384 |
| 10 then mean twice | 377 | 123 | 0.319% | 104 / 384 |

On the [same passages](results/tinystories/refinement-v3/repeat_audit.json),
two mean passes reduced the rate by 24% relative to full NCM. The paired
95% interval for the change was −0.149 to −0.057 percentage points,
resampling 12 batches per T4 10,000 times. Throughput fell from 5,795 to
5,638 words/s, still 2.36× GPT-Neo. The independent GPT-2 scores were
close. This is an exploratory reanalysis, so confirm it on fresh seeds.
The [learned correction](results/tinystories/residual-v3/repeat_audit.json)
also fared worse under this measure. At nine levels the rate was 0.728%
for the frozen mean, 0.945% for clean training and 1.917% for mixed training.

Run `python tests/analyze_repeats.py results/tinystories/refinement-v3 results/tinystories/residual-v3`.
The script checks every original count and writes a separate audit file.

## Can neighboring concept choices improve generation?

The [original generator](runtime/models/next_concept.py) uses attention
within a level, then draws its codes independently given earlier levels.
The [new experiment](kaggle/coupling.py) first samples even positions,
then updates odd positions in parallel on levels 2 through 7. The
[checkerboard model](https://arxiv.org/abs/2103.15306) uses a related
two-pass factorization for image compression. Its results do not establish
that this will improve text.

Both cards keep the released generator, tokenizer and decoder fixed.
A small convolution and attention layer see expected code embeddings at
even and odd positions. Only worker 1 also sees how the chosen even
embeddings differ from their expectations. During training these even
codes come from real text. During generation the frozen model samples
them. A zero-initialized projection adds a correction to the odd logits.
Each update averages six odd-code cross-entropies, one per level, at
unit temperature. Selection minimizes the same loss on 512 development
windows. Generation keeps the original 0.5–1.0 temperatures.

The primary comparison is worker 1 against worker 0 at full strength
and 12 levels. The split baseline draws both halves separately without
changing logits, keeping random numbers aligned. Original sampling uses
a different random stream. Other comparisons include half strength,
ten levels followed by one or two mean passes, and the fastest GPT-Neo
precision per card. A separate probe retains five real levels and checks
name edits under matched draws. These tests separate code prediction,
free generation and reconstruction.

Build with `python kaggle/package_tinystories.py --coupling-pilot` for
64 steps and seeds 260–261. Use `--coupling` for seeds 300–323 and the
additional two-pass cases. Extract worker archives separately and run
`python tests/check_coupling.py <results-folder>`. Without an argument
the test checks model behavior on CPU using the pinned checkpoints.

### Dual-T4 results, December 19

The pilot passed and the [monitor](kaggle/follow_coupling.py) submitted version 2.
[Kaggle](https://www.kaggle.com/code/nipung2010/tinystories-ncm-coupling)
reported version 2 complete. Its source matched the local package. A separate
version 3 was cancelled. To retrieve these outputs again, set the Kaggle SDK
request's `version_label` to `v2`. The default status refers to version 3.

The run took 4 h 18 min. Both workers
reached 12,000 steps of 192 windows and selected the final checkpoint.
Each trained 1,119,488 parameters. Development cross-entropy fell from
3.469 to [3.438 without neighboring choices](results/tinystories/coupling-v2/worker0/history.json)
and [3.089 with them](results/tinystories/coupling-v2/worker1/history.json).
Levels 2 and 3 accounted for 87% of that difference under equal level weighting.

Each row covers 384 passages, seeds 300–323, batch 16. Timings below use
worker 1 only, including its fastest GPT-Neo mode (FP16). Both workers
generated identical texts for the uncorrected NCM controls. We counted
those controls once. Repeats are adjacent equal words separated by spaces
or tabs, divided by all within-passage word pairs.

| Model | GPT-2 perplexity ↓ | Repeats ↓ | Words/s | Relative to GPT-Neo |
|---|---:|---:|---:|---:|
| GPT-Neo | 14.02 | 0.008% | 2,540 | 1.00× |
| Original NCM | 15.64 | 0.387% | 5,514 | 2.17× |
| 12 levels, split draws only | 15.68 | 0.491% | 5,519 | 2.17× |
| 12 levels, half strength | 15.19 | 0.427% | 5,361 | 2.11× |
| 12 levels, full strength | 15.19 | 0.555% | 5,396 | 2.12× |
| 10 levels, full strength, one mean pass | 15.34 | 0.704% | 6,306 | 2.48× |
| 10 levels, split draws only, two mean passes | 15.51 | 0.352% | 5,356 | 2.11× |
| 10 levels, full strength, two mean passes | 15.11 | 0.461% | 5,301 | 2.09× |

**Primary result.** At full strength and 12 levels, using the sampled
neighbors lowered generation perplexity 5.0% versus the equally sized
independent predictor (15.19 vs 16.00). The [paired 95% interval](results/tinystories/coupling-v2/paired.json)
for the ratio was 0.925–0.976 over 10,000 resamples of 24 seed batches.
The independent predictor itself scored worse than the unmodified model.
Against original NCM, the full-strength ratio was 0.944–1.001 and
[repetition](results/tinystories/coupling-v2/repeat_audit.json) increased
by 0.168 percentage points (95% interval +0.057 to +0.287).

**Exploratory results.** Half strength reduced perplexity 2.9% versus
original NCM (ratio interval 0.945–0.996). Its repeat change was uncertain
(−0.029 to +0.111 percentage points). The two-pass coupled model scored
lowest on perplexity, but repeated more than the two-pass split control.
Without a correction, two passes reduced repeats from 0.491% to 0.352%
against matched split draws. Compared with original sampling, the interval
included zero. These secondary intervals are unadjusted for multiple comparisons.

The [name probe](results/tinystories/coupling-v2/worker1/edits.json)
preserved both names in 334 of 629 pairs versus 330 with split draws.
Only 58 pairs also preserved all other tokens across the two versions,
down from 64. We have no clear evidence of better story consistency.
GPT-2 perplexity measures predictability. Plot quality needs a separate check.

## Does the early correction transfer to fresh stories?

The [private T4 study](https://www.kaggle.com/code/nipung2010/tinystories-ncm-early)
uses the [conditioned step-12,000 weights](kaggle/coupling.py)
for both workers. Development cross-entropy fell only from 3.08984 to 3.08873
over the last 2,000 updates. Hold capacity and data fixed while testing which
corrections matter during generation. Each configuration gets 2,048 passages,
16 per seed. GPU 0 uses 4000–4063 and GPU 1 uses 4064–4127, in reverse
configuration order. Time GPT-Neo in three precisions and keep the fastest
on each card. The shared validation sample counts once.

The primary comparison is half strength on levels 2–3 with ten sampled
levels and two final mean passes against original twelve-level NCM.
Check GPT-2 perplexity, adjacent words repeated across spaces or tabs,
and whether throughput remains at least twice GPT-Neo's. A better
perplexity alone would be insufficient if repetition increased.

For both endings, include original sampling, split draws without a
correction, half strength at levels 2–7 and half strength at levels 2–3.
Also repeat the previous best perplexity configuration at full strength
with two mean passes. All split samplers take two draws at every level
from 2 through 7. This isolates the correction from changes in random
draw order. Use 10,000 whole-batch bootstrap replicates stratified by GPU.
Treat other comparisons as exploratory. Report distinct word trigrams
as a fraction of all trigrams within passages.

The earlier name-edit test locks the first five levels and cannot measure
the early changes. Instead, inspect 12 shuffled excerpts per system for
the primary pair and GPT-Neo. Before opening the key, flag broken
grammar and contradictions or unexplained character changes separately.
Ignore an unfinished last sentence at the length cap. This small review
is descriptive.

Build with `python kaggle/package_tinystories.py --early`. The private
input `nipung2010/tinystories-ncm-coupling-v2` contains the saved weights as
`coupling-v2-worker1.pt`. Both workers verify SHA-256 before loading.
Run `python tests/check_early.py` for CPU replay, or pass the directory
containing both extracted workers to audit scores and produce
`pooled.json`, `blind.json` and `key.json`.

### Results on 2,048 fresh passages per setting

Both cards selected native FP16 GPT-Neo. The [pooled scores](results/tinystories/early-v1/pooled.json)
use wall time through text decoding, with 16 passages per batch. Repeats count
identical adjacent words separated only by spaces or tabs. PPL is GPT-2
generation perplexity. Distinct-3 is the fraction of unique word trigrams.

| Sampler | PPL ↓ | Repeats ↓ | Distinct-3 | Words/s | vs GPT-Neo |
|---|---:|---:|---:|---:|---:|
| GPT-Neo | 14.183 | 0.0094% | 59.90% | 2,511 | 1.00× |
| Original NCM | 15.644 | 0.4424% | 42.96% | 5,644 | 2.25× |
| 12 levels, split | 15.668 | 0.4160% | 43.33% | 5,530 | 2.20× |
| 12 levels, half | 15.259 | 0.4795% | 43.29% | 5,331 | 2.12× |
| 12 levels, early | 15.315 | 0.4794% | 43.02% | 5,397 | 2.15× |
| 10 levels, two passes, plain | 15.608 | 0.3649% | 42.92% | 5,455 | 2.17× |
| 10 levels, two passes, split | 15.609 | 0.3214% | 43.28% | 5,512 | 2.19× |
| 10 levels, two passes, half | 15.224 | 0.3796% | 43.27% | 5,462 | 2.17× |
| **10 levels, two passes, early** | **15.241** | **0.3939%** | **42.99%** | **5,509** | **2.19×** |
| 10 levels, two passes, full | 15.074 | 0.4286% | 43.65% | 5,408 | 2.15× |

The primary configuration lowered PPL 2.6% and the repeat rate 11.0%
relative to original NCM while giving up 2.4% of throughput. The 95% batch
bootstrap intervals were 0.962–0.988 for the PPL ratio, −0.089 to −0.008
percentage points for the change in repeats and 2.178–2.210× for speed
against GPT-Neo.

The matched split control isolates the contribution of the early correction.
Adding it lowered PPL but **increased** repeats by 0.073 percentage points
(95% interval +0.038 to +0.107). Limiting half-strength correction to
levels 2–3 showed no clear quality advantage over levels 2–7. The best
PPL and repeat rate occurred in different configurations.

In a [blinded assistant review](results/tinystories/early-v1/ratings.json)
of 12 passages per system, grammar issues occurred in 10 original, 10 early
and 2 GPT-Neo excerpts. Continuity flags occurred in 10, 8 and 3. Missing
words, duplicated words and abrupt character changes motivate the next test.
This is a small diagnostic from one reviewer. See the [later SNCM comparison](#head-to-head-with-tinystories-sncm).

## Can one parallel editing pass repair the draft?

The [private experiment](https://www.kaggle.com/code/nipung2010/tinystories-ncm-edits)
freezes NCM and the coupling checkpoint. Each T4 trains a separate
[23.44M-parameter bidirectional editor](kaggle/edits.py) on the same
2,581,548 deduplicated 128-token training windows. Both use the same
initialization, data order and 512 development windows. GPU 0 trains on
omissions and random additions and replacements from other stories.
GPU 1 also learns from adjacent duplicates, within-story substitutions
and single-token name swaps. Both see clean examples.

The editor predicts keep, delete, replace or insert after each token.
The default minimum action probability is 0.60. A conservative variant uses
0.85. An insert or replacement also requires word probability at least 0.30.
We allow at most 12 edits per passage and cap the result at 128 tokens.
Select each checkpoint by lowest joint action and word loss on the same
mixed development set. Report edits on untouched text separately.

The primary test compares the two editors at 0.60 on identical ten-level
early drafts with two mean passes. Compare each with the unedited draft too.
Check for fewer repeats and grammar problems, including missing words, while
tracking diversity, passage length, GPT-2 PPL and the 2× throughput target
against each card's fastest GPT-Neo precision. All speed figures include
the edit pass when enabled. Full coupling and a faster nine-level draft
with one mean pass are exploratory. The shared seeds 5100–5227 yield
2,048 passages per setting. Do not pool duplicate controls. Resample whole
seed batches in pairs for corresponding drafts and independently for GPT-Neo.

Build with `python kaggle/package_tinystories.py --edits-pilot` for the
12-step pipeline check, or `--edits` for up to six epochs (80,670 updates).
Training stops by 8 h 10 min from worker startup to reserve evaluation time
within the nine-hour session. Run `python tests/check_edits.py` locally
for the CPU checks, or pass a directory with extracted `worker0` and
`worker1` folders to produce `editor_audit.json`.

Run `python tests/probe_edits.py <results-folder>` on the saved weights
to measure exact repairs separately from free generation. This CPU test
uses 512 validation excerpts with one word duplicated, the same 512
with one omitted, and 288 with a single occurrence of a recurring name
replaced. It reserves one token for insertion. An exact repair restores
all 127 original tokens and the padding slot. The untouched excerpts
measure collateral changes. This synthetic test cannot measure plot quality.

The [one-shot monitor](kaggle/follow_coupling.py) supports
`--study edits --follow`. It checks the archived pilot source, version,
privacy, accelerator and free quota, then validates both workers before
submitting the long run. The submission marker prevents duplicate attempts.

### Launch checks, December 20

The [12-step pilot](results/tinystories/edits-v1/editor_audit.json) completed
on two T4s. Both checkpoints left all 32 generated excerpts per setting
unchanged at this stage. The pilot verified the data, scoring and timing
paths. It provides no evidence for improvements in story quality.

### Completed editor experiment, December 20

The Kaggle script matched the
submitted package. Both T4s finished 80,670 updates in an eight-hour session.
Development loss reached 0.06763 at step 79,000 for the random editor
and 0.05638 at step 80,670 for the targeted editor. Each editor adds
23.44M trainable parameters to the frozen system. The ten-level recipe
also uses 1.12M parameters for neighboring concepts. The next-token
comparison uses a different tokenizer, architecture and training budget.

The [audited results](results/tinystories/edits-v2/editor_audit.json) use
2,048 passages per setting. Unedited texts matched across the two cards.
Each speed ratio uses the fastest GPT-Neo precision on that card, FP16
on both. The random editor row uses GPU 0. All other rows use GPU 1.
Differences between cards can affect throughput. GPT-Neo had two unscored
excerpts. All edited excerpts were scoreable.

| Configuration | GPT-2 PPL ↓ | Space repeats | Rate ↓ | Distinct-3 | Words/s | vs GPT-Neo |
|---|---:|---:|---:|---:|---:|---:|
| GPT-Neo | 14.241 | 13 | 0.0064% | 59.94% | 2,344 | 1.00× |
| Original NCM, 0.5–1.0 schedule | 15.798 | 941 | 0.4569% | 44.03% | 5,594 | 2.39× |
| 10 early, two passes, draft | 15.276 | 823 | 0.3974% | 43.21% | 5,424 | 2.31× |
| Same draft, random editor | 14.040 | 491 | 0.2379% | 42.27% | 4,842 | 2.00× |
| **Same draft, targeted editor** | **13.808** | **22** | **0.0107%** | **42.04%** | **5,257** | **2.24×** |
| Same draft, targeted at 0.85 | 14.065 | 49 | 0.0237% | 42.25% | 5,242 | 2.24× |
| 10 full coupling, two passes, targeted | 13.645 | 28 | 0.0135% | 42.69% | 5,196 | 2.22× |
| 9 early, one pass, draft | 15.921 | 1,672 | 0.8065% | 43.47% | 7,490 | 3.19× |
| 9 early, one pass, targeted | 13.808 | 135 | 0.0655% | 41.86% | 7,162 | 3.05× |

**Primary outcome.** On the same drafts the targeted editor reduced PPL
by 1.65% and the space-repeat rate by 95.5% versus the random editor.
The paired 95% intervals were 0.981–0.986 for the PPL ratio and −0.250
to −0.205 percentage points for the repeat change. Against the unedited
draft, it changed 1,411 passages, reduced PPL by 9.6% and reduced the repeat
rate by 97.3% at a 3.1% cost in throughput. Against GPT-Neo, speed was
2.224–2.260× and the PPL ratio was 0.956–0.984. The repeat difference
interval included zero. The model used less varied phrases, and only
one of 2,048 excerpts reached an end token versus 90 for GPT-Neo.
These are short excerpts. A lower GPT-2 score alone cannot show that a
story has a better plot.

**Blinded review.** A single assistant scored [44 unique texts](results/tinystories/edits-v2/blind.json)
from 24 matched sets, saving [ratings](results/tinystories/edits-v2/ratings.json)
before checking the [key](results/tinystories/edits-v2/key.json). Excerpts
with identical text shared a rating. Grammar flags fell from 22 of 24 drafts
to 16 with random editing and 15 with targeted editing. Continuity flags
remained 10 of 24 in all three groups. For example, the editor fixed
“jump jump” and “looked and looked looked” in the Max excerpt. The bird
that addresses itself as “little bird” still has the wrong speaker.
The sample is too small to establish a reader preference.

The CPU repair test scored
exact restoration of every token after one synthetic error.

| Editor | Duplicates / 512 | Omissions / 512 | Names / 288 | Clean changed / 512 ↓ |
|---|---:|---:|---:|---:|
| Random 0.60 | 62 | 356 | 198 | 93 |
| Random 0.85 | 2 | 386 | 219 | 15 |
| Targeted 0.60 | 495 | 379 | 257 | 55 |
| Targeted 0.85 | 495 | 388 | 274 | 10 |

This test leaves a padding slot on clean excerpts. During training clean
examples always contain 128 tokens, so padding can signal an omission.
The 0.85 threshold looks safer on short inputs. Both thresholds saw the
same examples. Name swaps use a finite training dictionary, so the
result does not establish general character tracking.

### Fresh-seed verification

The [follow-up](https://www.kaggle.com/code/nipung2010/tinystories-ncm-verify-edits)
uses the same targeted checkpoint on both GPUs. It verifies its SHA-256
before loading. Each GPU runs the same 11 configurations in opposite order
on 64 distinct seeds. The combined range is 6000–6127. Check whether
the nine-level editor retains its speed and PPL on these new passages.
Compare both ten- and nine-level recipes with the original NCM and with
the editor applied directly to the original NCM. Explore a second edit
pass and starting temperatures 0.65 and 0.80 for nine-level full coupling.
Measure clean-input changes at 128 tokens and at 127 plus one padding slot.

Package with `python kaggle/package_tinystories.py --verify-edits`.
Run `python tests/check_verify_edits.py` to replay the cases on CPU or
pass the extracted results directory to audit both cards and pool scores.

### Replication results, December 20

Both workers completed all 11 configurations. Their 2,048 combined
passages per setting were all scoreable. See the [pooled audit](results/tinystories/verify-edits-v1/pooled.json).

| Setting | GPT-2 PPL ↓ | Space repeats | Rate ↓ | Distinct-3 | Words/s | vs GPT-Neo |
|---|---:|---:|---:|---:|---:|---:|
| GPT-Neo | 14.311 | 26 | 0.0128% | 59.87% | 2,408 | 1.00× |
| Original NCM, 0.5–1.0 | 15.524 | 908 | 0.4409% | 43.04% | 5,618 | 2.33× |
| Original NCM plus editor | 14.010 | 38 | 0.0185% | 41.89% | 5,428 | 2.25× |
| 10 early, draft | 15.181 | 788 | 0.3807% | 43.01% | 5,403 | 2.24× |
| 10 early, edited | 13.728 | 17 | 0.0082% | 41.86% | 5,235 | 2.17× |
| 10 full, edited | 13.726 | 32 | 0.0154% | 42.49% | 5,200 | 2.16× |
| 9 early, draft | 15.825 | 1,683 | 0.8123% | 43.22% | 7,485 | 3.11× |
| 9 early, edited once | 13.694 | 82 | 0.0398% | 41.66% | 7,178 | 2.98× |
| **9 early, edited twice** | **13.503** | **39** | **0.0189%** | **41.52%** | **7,021** | **2.92×** |
| 9 full, edited once | 13.709 | 115 | 0.0556% | 42.30% | 7,146 | 2.97× |
| 9 full, edited once, start 0.65 | 14.628 | 112 | 0.0539% | 45.53% | 7,020 | 2.92× |
| 9 full, edited once, start 0.80 | 15.676 | 110 | 0.0527% | 48.16% | 6,974 | 2.90× |

**Replication.** The single-edit nine-level candidate reached 2.98×
GPT-Neo (95% interval 2.953–3.009×), following 3.05× in the training run.
The interval supports a speedup close to threefold at batch size 16.
The repeat rate remained above GPT-Neo's. Applying the editor directly to
original NCM already cut repeats from 908 to 38. Reducing concept levels
provided most of the additional throughput.

**Exploratory choice.** Nine sampled levels with early coupling, one
final mean pass and two applications of the same frozen editor changed
1,659 drafts on pass one and 556 more versions on pass two. The second
pass reduced the repeat rate by 52.5% and PPL by 1.39%, costing 2.2%
of throughput. Against original NCM this setting was 25.0% faster
(95% interval 24.1–25.8%) and lowered PPL by 13.0%. Its speed interval
against GPT-Neo was 2.888–2.943×. The extra 13 repeats versus GPT-Neo
gave a rate difference interval of −0.0022 to +0.0143 percentage points.
These intervals describe sampled batches, with no correction for testing
multiple recipes. This two-edit configuration still needs independent
confirmation and a blinded quality comparison.

**Limitations.** Only 3 of 2,048 two-edit passages ended naturally,
compared with 71 GPT-Neo passages. The two-edit model began 1,529 passages
with “Once upon a time” versus 1,192 for GPT-Neo. Some edits introduced
new errors, such as inserting “and” in “hopped over to the boat named Sally”
at seed 6059, position 5 (one-based). Increasing temperature recovered
some diversity but worsened PPL. The clean checks also exposed a length
effect. With 128 tokens the editor changed 2 of 1,024 excerpts at 0.60
and 1 at 0.85. Replacing the last token with padding increased these
counts to [127 and 21](results/tinystories/verify-edits-v1/clean_totals.json).
The next training comparison should give clean and corrupted examples
matched length distributions and test repairs on variable-length inputs.

## Head-to-head with TinyStories SNCM

The [private T4 comparison](https://www.kaggle.com/code/nipung2010/tinystories-ncm-compare-sncm)
tests the frozen **nine-level, two-edit** candidate against Massimino's
[six-level TinyStories SNCM](https://huggingface.co/skal65535/ncm-omp-xsum/tree/0b83cc42c129b6b016db8352f2847fcfe471a370/ts_omp_showcase).
This uses the released 7,500-step generator and its own hybrid tokenizer.
Table 10 of the [SNCM paper](https://huggingface.co/skal65535/ncm-omp-xsum/resolve/main/sncm.pdf)
uses L40S hardware. Its 99.97% measures how accurately the tokenizer
reconstructs known tokens. This experiment generates text from scratch.

The [runner](kaggle/compare_sncm.py) verifies the authors' source archive
and both weight files by SHA-256. It uses the training bundle's inference
function with temperature 0.85, top-p 0.9, greedy tail slots and the
published coherence threshold of 0.60. Both models use FP16 autocast on
T4, a 128-token window and the same 8,192-token BPE. Only the final
sequence is decoded to text. The web demo's intermediate previews and
CPU repetition penalties are excluded. Our generator retains its original
temperature schedule and sampling settings. The comparison covers two
released systems with different training histories and parameter counts.

Each card times 64 batches of 16 on disjoint seeds, 7000–7127 combined.
The second card reverses model order. A separate test times 32 single
requests per model per card on seeds 8000–8031 and 8064–8095. Timings
include edits, device transfer and text decoding, and exclude model loading,
warmup and external scoring. Confidence intervals resample batches within
each GPU. Common seed numbers do not imply the same story across models.

The extra settings are exploratory. SNCM gets a faster sampling option
without nucleus filtering and another run with our same two editing passes.
We also test eight sampled levels plus one mean refinement, and nine
sampled levels with that refinement omitted. Both keep two editing passes.
The SNCM repeat metric lowercases each story, splits on whitespace, counts
equal neighbors as a fraction of all neighbors and averages across stories.
It differs from the space-only measure used in earlier sections.

For a small blinded check, choose 24 pairs of unrelated excerpts from
the primary two systems, balanced by GPU and randomized by side. Judge
readability and event or character continuity separately, allowing ties.
Ignore a final sentence cut off by the token limit. Do not count minor
punctuation choices or a fantasy premise as continuity errors. This is a
single assistant's diagnostic and cannot establish human preference.

Build with `python kaggle/package_tinystories.py --compare-sncm`.
Run `python tests/check_sncm.py` for a CPU replay. Pass the extracted
results directory to audit the two cards and regenerate scores and pairs.

### Measured gap, December 20

Kaggle version 1 completed
in 503 seconds. The [pooled scores and intervals](results/tinystories/compare-sncm-v1/pooled.json)
cover 2,048 fresh passages per setting. Throughput divides total words by
summed device time, so it describes one card. Latency is the median of 64
individual calls. Repeats use the SNCM definition in this table.

| System | Words/s | Single ms | GPT-2 PPL ↓ | Repeats ↓ | Distinct-3 |
|---|---:|---:|---:|---:|---:|
| GPT-Neo | 2,330 | — | 14.21 | 0.009% | 59.99% |
| Original NCM | 5,331 | 183.3 | 15.86 | 0.341% | 43.79% |
| **SNCM, published sampler** | **10,582** | **98.6** | **249.86** | **3.244%** | **63.80%** |
| SNCM, no nucleus filtering | 10,928 | 99.3 | 292.07 | 3.283% | 71.25% |
| SNCM plus our editor twice | 9,765 | 108.1 | 139.44 | 1.563% | 59.85% |
| **Ours, nine levels and two edits** | **6,730** | **166.5** | **13.57** | **0.052%** | **41.55%** |
| Ours, eight levels and two edits | 7,781 | 152.0 | 13.57 | 0.067% | 41.43% |
| Ours, nine levels without refinement, two edits | 8,345 | 155.1 | 13.66 | 0.234% | 41.01% |

**The published SNCM sampler led in throughput on both cards.** It reached 10,623
and 10,542 words/s, compared with 6,776 and 6,685 for nine levels.
Matching SNCM requires a 57.2% throughput increase for that candidate
(95% batch bootstrap interval 55.9–58.6%). Relative to original NCM,
the two-edit result replicated at 1.26× speed and 14.5% lower PPL.

**Eight levels were the fastest refined candidate in this run.** Throughput improved 15.6% versus
nine. The GPT-2 PPL ratio interval was 0.997–1.003. Space-only repeats
increased from 63 to 99. Dropping refinement at nine levels raised that
count to 562. At eight levels, matching default SNCM requires 36.0% more
throughput (34.7–37.3%), or cutting mean batch time from 209 to 154 ms at
the same output length. Matching its fastest tested sampler requires 40.4%
more throughput. Matching median single-request latency requires a 35.2%
reduction. These estimates concern this setup only. A useful next test
would replace the expensive final refinement with a smaller trained pass
and independently check eight-level readability on fresh data.

**Quality and limits.** In the [shuffled excerpts](results/tinystories/compare-sncm-v1/blind.json),
the [assistant ratings](results/tinystories/compare-sncm-v1/ratings.json)
favored the nine-level model for readability in 24 of 24 pairs and
continuity in 22, with two ties, after [decoding the labels](results/tinystories/compare-sncm-v1/key.json).
Formatting and fluency often made the systems easy to distinguish. Several
nine-level passages still mixed up names, speakers and objects. This review
did not include eight levels. GPT-2 PPL rewards predictable text and
nonsensical sequences can inflate Distinct-3. All 2,048 default SNCM
excerpts emitted EOS in the last slot, consistent with its training
format. One nine-level excerpt did so. Neither result demonstrates
natural endings. All NCM and SNCM passages were scoreable. One GPT-Neo
passage provided no next-token observations.

Our loaded modules contain 149.60M parameters including the codec,
coupler and one shared editor. The SNCM generator and codec total 112.16M.
The models differ in training data, sampling and model size. These
results address released TinyStories checkpoints, without establishing
which architecture would win at equal training compute or on translation
and summarization.

## CUDA graph replay and concept sampling

The previous eight-level pipeline took 152 ms for one passage and 209 ms
for 16. A large fixed cost could come from launching many small GPU
operations. We can test this without changing the learned model. The
[new runner](kaggle/replay.py) captures the GPU operations for one fixed
batch shape and replays them on subsequent requests. It keeps the FP32
first upsampler, the full-resolution mean refinement and both edits.

**Primary comparison.** Run eight-level NCM and the released six-level
SNCM both eagerly and with CUDA graphs. Check whether replay changes the
text and compare the two graph implementations directly. The NCM unigram
draw and transfer remain inside the timer. For SNCM, the graph uses the
default CUDA random generator seeded by the benchmark. The eager control
uses the authors' private generator. Both paths must match token for token
on seeds 1729, 1730 and 1729 again before timing each captured shape. The
two seeds must differ and the repeated seed must reproduce the first output.

**Secondary comparisons.** With replay enabled, vary sampled depth from
six to nine. At eight levels, separately omit refinement, remove the second
edit or raise the temperatures at levels 2 and 3 from 0.50/0.55 to
0.65/0.70 or 0.80/0.85. These levels receive the neighbor correction and
can influence the premise before most words settle. Check the frequency
of “Once upon a time” alongside Distinct-3, GPT-2 generation perplexity
and both repeat definitions. Also time SNCM without nucleus filtering.
These choices are exploratory and require fresh confirmation after selection.

**Protocol.** Two T4s use opposite case orders. Seeds 9000–9127 supply
2,048 passages per setting in batches of 16. Seeds 10000–10031 and
10064–10095 supply 64 individual requests. Throughput includes sampling,
editing, transfer and text decoding. Setup, graph capture, warmup and
external scoring are excluded. Timings describe a warmed service with
one graph per batch size. The standard GPT-Neo baseline retains KV
caching and its fastest measured precision on each card. It has no
CUDA graph implementation in this test.

### Replay results, December 20

The first run reproduced the
text, token counts and EOS flags of **all 2,048 eager passages for each
model**. CUDA graphs reduced median latency by 75.7% for our eight-level
recipe and 65.5% for SNCM. Our throughput rose 19.2% (95% batch bootstrap
interval 18.7–19.8%). This improvement comes from execution alone.
The two graphs for batch 16 took 0.79 and 0.76 seconds to prepare on
the two cards for eight-level NCM. A request with a new batch size needs
its own capture.

| System | Words/s ↑ | Single ms ↓ | GPT-2 PPL ↓ | Repeats ↓ | Distinct-3 |
|---|---:|---:|---:|---:|---:|
| GPT-Neo | 2,357 | — | 14.21 | 0.011% | 60.02% |
| 8 levels, eager | 7,669 | 155.3 | 13.63 | 0.069% | 41.28% |
| SNCM, eager | 10,563 | 102.8 | 250.34 | 3.264% | 64.22% |
| SNCM, graph | 11,320 | 35.4 | 250.34 | 3.264% | 64.22% |
| SNCM, graph without nucleus filtering | 12,098 | 35.0 | 290.64 | 3.329% | 71.00% |
| 9 levels, graph | 7,912 | 41.7 | 13.59 | 0.048% | 41.42% |
| **8 levels, graph** | **9,143** | **37.7** | **13.63** | **0.069%** | **41.28%** |
| 7 levels, graph | 10,782 | 33.9 | 14.03 | 0.235% | 41.23% |
| 6 levels, graph | 12,550 | 30.2 | 16.02 | 0.642% | 42.24% |
| 8 levels, direct decode | 13,262 | 33.4 | 14.08 | 0.354% | 40.68% |
| 8 levels, only one edit | 9,969 | 36.4 | 13.93 | 0.109% | 41.49% |
| 8 levels, 0.65/0.70 | 9,581 | 37.8 | 14.11 | 0.076% | 43.65% |
| 8 levels, 0.80/0.85 | 9,673 | 37.8 | 14.57 | 0.067% | 45.10% |

All variants below the eager rows use graphs. Each NCM variant gets
two edits and one mean refinement unless marked otherwise. Direct decoding
skips the mean refinement. The repeat column uses the SNCM definition.
The [pooled scores](results/tinystories/replay-v1/pooled.json) also report
space-only repeats. Bootstrap intervals in `repeat_change_pp_95` refer
to that separate measure. The intervals capture variation among batches
on these two cards. They exclude run-to-run variation and model selection.

**The largest removable cost was refinement.** At eight levels it added
56 ms per batch. Direct decoding beat even the unrestricted SNCM sampler
on both cards, with a pooled 9.6% lead. It also raised space-only repeats
from 109 to 827. Retaining refinement and dropping to six levels gave
1,426 such repeats. Warmer early sampling raised Distinct-3 by up to 3.82
percentage points, while “Once upon a time” still opened 1,550 of 2,048
hot samples versus 1,530 at the default. Small timing differences across
temperature settings may reflect run order or GPU load.

**Readability.** A single AI reviewer favored refined eight-level NCM
for both readability and continuity in all 24 [shuffled comparisons](results/tinystories/replay-v1/blind.json)
with default SNCM. [Ratings](results/tinystories/replay-v1/ratings.json)
were recorded before opening the [key](results/tinystories/replay-v1/key.json).
The systems were easy to distinguish. Even the preferred excerpts
included changing ownership of a toy car (pair 3) and conflicting claims
about an injured bird (pair 21). This relative comparison cannot establish
human preference or the quality of the faster direct decoder.

### Direct decoding and word repetitions

The second run uses fresh
seeds 11000–11127 and separate single-request seeds 12000–12031 and
12064–12095. The main comparison is direct eight-level decoding with
two edits and a whole-word cleanup against both SNCM samplers and
refined eight-level NCM. The same-seed controls include direct decoding
without cleanup, a third learned edit instead, direct nine-level decoding
with and without cleanup, and warmer early sampling. The single-request
and batch timers both include cleanup.

The optional rule collapses an isolated pair of identical space-prefixed
alphabetic tokens only when a following token confirms the word boundary.
It skips longer runs, tokens after EOS, and an explicit list of common
intentional repetitions. This is a decoding heuristic. Lower repetition
is expected by construction, so check its effect on real text and review
paired passages alongside the unfiltered scores. Applying it after all
edits prevents its added padding from influencing the editor.

**Clean-input check.** The submitted rule changed 7 of 27,630 real
validation openings. Six
deletions damaged intentional vehicle sounds. The [local implementation](kaggle/replay.py)
now protects “vroom” and “zoom”. On the same validation records
one change remains,
“take take a closer look”. This recheck uses examples that informed the
fix. The archived run retains the original exception list.

### Direct decoding results

Both [Kaggle workers](https://www.kaggle.com/code/nipung2010/tinystories-ncm-replay)
finished the second study. The [audit](tests/check_replay.py) checked the
checkpoints, sampling settings, seeds, timings and scores for 2,048
passages per setting. The archived run compares the same concept draws decoded with and without refinement, the
cleanup changes and independent SNCM and GPT-Neo samples. The table
uses the submitted code, including its original sound-effect exceptions.

| System | Words/s ↑ | Single ms ↓ | GPT-2 PPL ↓ | Repeats ↓ | Distinct-3 |
|---|---:|---:|---:|---:|---:|
| GPT-Neo, KV cache | 2,440 | — | 14.23 | 0.012% | 59.96% |
| SNCM, published sampling settings | 11,834 | 35.4 | 247.81 | 3.283% | 63.92% |
| SNCM, no nucleus filtering | 12,318 | 34.8 | 291.54 | 3.285% | 71.39% |
| 8 levels, refined | 9,577 | 37.7 | 13.65 | 0.077% | 41.25% |
| 8 levels, direct | 13,147 | 33.2 | 14.21 | 0.378% | 40.57% |
| 8 levels, direct, third edit | 12,640 | 34.6 | 13.86 | 0.262% | 40.35% |
| **8 levels, direct + cleanup** | **13,583** | **33.3** | **14.00** | **0.125%** | **40.37%** |
| 8 levels, direct + cleanup, 0.80/0.85 | 13,642 | 33.3 | 14.98 | 0.101% | 44.46% |
| 9 levels, direct | 11,180 | 37.2 | 13.86 | 0.276% | 40.78% |
| 9 levels, direct + cleanup | 10,795 | 37.3 | 13.72 | 0.107% | 40.64% |

NCM and SNCM both use CUDA graphs. NCM uses two learned edits unless
marked otherwise. Throughput divides total words by summed generation
time across the two cards. Single-request latency is the median of 64
separate requests. Repeats use SNCM's mean per-story whitespace measure.
One GPT-Neo excerpt was too short to score. All NCM and SNCM excerpts
were scoreable. GPT-2 PPL measures predictability and can reward repetition.

**Where the speed came from.** Skipping the full-resolution mean pass
cut batch time from 170.2 to 123.2 ms before cleanup. Direct decoding
alone beat both SNCM settings in both replay studies. With cleanup, the
two T4s reached 13,514 and 13,653 words/s, ahead of unrestricted SNCM
at 12,487 and 12,153. The [pooled speed ratios](results/tinystories/replay-v2/pooled.json)
were 1.103× unrestricted SNCM (95% interval 1.098–1.108), 1.148×
default SNCM (1.143–1.153), 1.418× refined NCM (1.414–1.423) and
5.57× GPT-Neo (5.53–5.61). The intervals resample batches within
each GPU 10,000 times. Run order and GPU load can affect the smaller
differences between direct variants. The extra cleanup operation has
no established speed benefit. Batch-16 capture took 0.61 and 0.63 s
outside the timer for the main candidate.

**What cleanup fixed.** The [paired check](results/tinystories/replay-v2/cleanup.json)
verified every changed text against its direct output. The rule deleted
660 duplicate words across 529 passages at eight levels and 453 across
370 passages at nine levels. EOS flags stayed fixed. At eight levels,
space-only repeats fell from 880 to 220, compared with 108 for refined
NCM and 21 for GPT-Neo. These counts differ from the table's repeat
metric. The bootstrap intervals for repeat changes use the space-only
rate. The archived rule removed “zoom” in sample 1,479. Re-encoding the
saved direct texts and applying the updated rule on CPU preserved that
sound and changed only that sample at eight levels and two at nine
levels relative to the archived cleanup. The GPU run saved text, so
this recheck cannot verify the original token IDs or updated GPU timings.

**What remains.** The fast setting repeated a [six-word phrase](results/tinystories/replay-v2/phrase_repeats.json)
within 104 passages, versus 96 for refined NCM and 56 for GPT-Neo.
The warmer setting cut this to 51, but 1,575 passages still began
“Once upon a time”, close to 1,585 at the default and above GPT-Neo's
1,229. Only 2 fast passages emitted EOS within the 128-token window,
compared with 70 for GPT-Neo. Default SNCM emitted EOS in all 2,048
passages. Emitting EOS does not guarantee a resolved plot.

**Matched review.** I compared [24 shuffled pairs](results/tinystories/replay-v2/blind.json)
with the same initial concept draws, recording [ratings](results/tinystories/replay-v2/ratings.json)
before reading the [key](results/tinystories/replay-v2/key.json).
Readability split 9 for direct with cleanup, 9 for refinement and
6 ties. For continuity, refinement led 9 to 5 with 10 ties. In archived
sample 1,710, the fast version has Tim looking for a bird already beside
him. Refinement correctly has them looking for the bird's home. In sample
1,152, direct decoding separates Mia's orange ball from the purple one
the children seek. These are exploratory judgments by one AI reviewer.
They cannot establish equal quality or a reliable preference.

**How the fast decoder reads against the baselines.** I also ranked
[24 shuffled trios](results/tinystories/replay-v2/systems/blind.json)
from the same benchmark, drawing unrelated stories from each system.
Each system supplied 12 passages per T4. The fast NCM passages were
different from those in the matched review. I recorded
[readability and continuity separately](results/tinystories/replay-v2/systems/ratings.json)
before opening the [key](results/tinystories/replay-v2/systems/key.json).
I checked all 72 excerpts against their saved source passages.

| Fast NCM compared with | Criterion | Fast NCM preferred | Tie | Other system preferred |
|---|---|---:|---:|---:|
| Default SNCM | Readability | 24 | 0 | 0 |
| Default SNCM | Continuity | 24 | 0 | 0 |
| GPT-Neo | Readability | 2 | 5 | 17 |
| GPT-Neo | Continuity | 3 | 4 | 17 |

The writing and formatting often gave away the likely source. This is
one AI review of the tested checkpoints, with no independent human
ratings. The gap with GPT-Neo is visible even where the fast model has
slightly lower GPT-2 PPL. In trio 16 the boy's mother suggests asking
his mother, and the boy looking for the ball's owner becomes the owner.
The NCM system loads 149.60M parameters, SNCM 112.16M and GPT-Neo
68.51M. Training, tokenization and inference optimizations differ.
These results cannot establish an architecture advantage at equal cost.

**Decision.** Use eight-level direct decoding with cleanup as the
throughput baseline. Keep the refined graph as the control for story
quality. The next test should teach the editor to preserve names and
object ownership across sentences. Compare it on the same concept
draws, include unchanged stories to catch unnecessary edits, and have
independent readers assess the result. The current speed margin over
unrestricted SNCM allows roughly 12 ms of additional work per batch
of 16 at the same output length.

### Reproducing the replay studies

Use `python kaggle/package_tinystories.py --replay` for the first design
or `--direct` for the second with the current exception list. Exact submitted bundles remain in the local archive. [Kaggle](https://www.kaggle.com/code/nipung2010/tinystories-ncm-replay)
uses the private coupling dataset and editor output. Run
`python tests/check_replay.py` to compare the fixed inputs against the
original samplers on CPU. After verifying and extracting both worker
archives, append `results/tinystories/replay-v1` or
`results/tinystories/replay-v2` to audit the run and regenerate the
scores and shuffled samples. The second audit also reruns the current
cleanup on the validation set. The review keys and passages are deterministic. The
ratings are separate observations.

## When does a story survive resampling?

The [two-T4 study](https://www.kaggle.com/code/nipung2010/tinystories-ncm-semantics)
used 1,024 validation windows and 1,024 unconditional generations. We held
the first *d* levels fixed and resampled the rest with the original 0.5–1.0
schedule. For real text, the retained levels encode **the entire 128-token
excerpt**. These are reconstruction tests, not predictions from a text
prompt. For generated text, two draws share the same first *d* levels.
Agreement measures stability, including stability of mistakes.

| Levels kept | Real tokens recovered | Generated token agreement | Real name + verb recall | All mentions correct in both versions | Also unchanged elsewhere |
|---|---:|---:|---:|---:|---:|
| 3 | 28.99% | 32.13% | 49.22% | 0 / 629 | 0 / 629 |
| 4 | 54.56% | 52.75% | 73.80% | 42 / 629 | 2 / 629 |
| 5 | 84.49% | 75.38% | 91.44% | 330 / 629 | 59 / 629 |
| 6 | 95.10% | 87.99% | 98.18% | 530 / 629 | 272 / 629 |
| 7 | 98.46% | 94.07% | 99.29% | 605 / 629 | 463 / 629 |
| 8 | 99.45% | 97.50% | 99.74% | 620 / 629 | 566 / 629 |
| 9 | 99.75% | 98.56% | 100.00% | 629 / 629 | 595 / 629 |
| 12 | 99.99% | 100.00% | 100.00% | 629 / 629 | 626 / 629 |

Of the validation windows, 629 had a recurring name eligible for a
same-length replacement. We changed every occurrence of one name before
encoding and reused the random draws between the two branches. The final
column requires the expected mentions at every original position and
identical tokens **between branches** everywhere else. Both branches may
still share errors. At offset 5189391,
Bob was a bunny. With six levels fixed, renaming him Max also turned him
into a dog. With seven levels fixed, he stayed a bunny.

Level four already preserves 91.41% of listed names somewhere in real
passages, yet only 6.68% of edits preserve every mention in both versions.
The [analysis](tests/analyze_semantics.py) counts exact lexical matches for
names, locations, objects, name–verb pairs and speech verbs. These are
limited proxies for events and speakers. They cannot verify dialogue or
plot consistency. Rotating the real references by one story gives 1.6%
name–verb recall. Token agreement counts all 128 positions. Word metrics
stop at EOS. See the [full results](results/tinystories/semantics-v1/summary.json).

The generator also shows different uncertainty on its own drafts. At the
third level, mean predicted code entropy is 3.23 nats on generated inputs
versus 2.11 on encoded inputs at the sampling temperature. The gap narrows
to 0.86 versus 0.86 at level ten. This comparison does not identify a
cause. By level nine, changing the suffix rarely changes who does what.
A faster last pass can address wording while larger plot changes likely
require intervening earlier.

Run `python kaggle/package_tinystories.py --semantics` for the private
package. Extract both worker archives under their own names, then run
`python tests/analyze_semantics.py results/tinystories/semantics-v1`.
With no argument, this test replays all 11 passes against the official CPU
generator. The two-worker audit checks validation offsets, edit positions,
code-prefix equality, coupled sampling, and the saved token sequences.

## Why keep the original codebooks?

The [Stanford post](https://scalingintelligence.stanford.edu/blogs/ncm/)
compares wall-clock speed with diffusion baselines on an H100. Our
GPT-Neo comparison uses a different baseline, hardware, batch and scorer.
[Appendix F.3](https://arxiv.org/html/2610.14162) proposes training with
errors produced by the generator itself.

Massimino's [original paper](https://huggingface.co/skal65535/ncm-omp-xsum/resolve/main/paper.pdf)
and [v3](https://huggingface.co/skal65535/ncm-omp-xsum/resolve/main/sncm.pdf)
report 99.97% reconstruction accuracy and a 1.50× speedup on TinyStories
with six levels, but favor the official 12-level system for grammar. The
[training code](https://github.com/skal65535/ncm/blob/sncm/scripts/train_tinystories_omp_showcase.py)
uses four single-code levels and two levels with four sparse atoms each.
That requires a different tokenizer and predictor. A frozen-codebook
reconstruction probe in the [demo](https://huggingface.co/spaces/skal65535/sncm-demo#tinystories)
does not measure that model's generation. The demo also decodes intermediate
levels and applies token penalties, which differ from our timed generation.

## A learned final pass on real stories

The [new trainer](kaggle/residual.py) keeps the sampled trajectory and
codec frozen. A separate copy of the final pass shares the first eight
Transformer blocks. Its last four blocks, final normalization and a new
768-to-384 projection train together (28,648,448 parameters). All positions
are updated in parallel. The projection starts at zero. Version 1 used
only this projection to predict the residual. In the 20-step smoke
test, nine levels plus this new pass
scored 21.53 perplexity on 32 passages on both workers. The existing mean
pass scored 15.15 on those passages. Twenty steps cannot tell us how either
training method will perform after convergence.

Starting in version 2, the projection adds a correction to the pretrained
final mean. Both heads use the same hidden states. At initialization this
reproduces the original result exactly in the CPU test. We minimize token
cross-entropy through the frozen decoder plus mean squared error to the
full 12-level latent. The mean head's weights stay fixed, but the trained
blocks can change its inputs.

The second 20-step pilot used the same
32 samples as version 1. With nine levels, the clean and mixed training
arms scored 15.17 and 15.20 respectively. The mean control scored 15.15.
The pilot verified the starting point and memory budget. It did not
demonstrate a quality gain. Both workers peaked at 8.38 GB of allocated
PyTorch tensors using batches of 192. Each has its own T4.

The pinned training stream supplies one 128-token window per eligible
story. Deduplication removes exact repeated windows and exact matches
with eligible validation windows. This cannot exclude near duplicates.
Of the remaining examples, 512 are reserved for development and 2,581,548
for training. Both workers see the same training order and the same draft
depths (8, 9, 10 with probabilities 0.25, 0.50, 0.25). Worker 0 uses
encoded drafts. Worker 1 replaces the last zero, one or two retained
levels with samples from the frozen generator with probabilities 0.50,
0.25 and 0.25. The earliest retained prefix is six real levels.
An alternative continuation can be valid even when it differs from the
source. Success on reconstruction alone cannot establish better writing.

Checkpoint selection minimizes mean development token loss, equally
weighting clean nine-level drafts and drafts with levels eight and nine
resampled. The long run scores each selected checkpoint on 384 generated
excerpts per setting (seeds 200–223, 16 excerpts per seed) on each T4.
Count the shared NCM controls only once. GPT-Neo precision is selected
separately on each card. The primary test compares nine levels plus
the learned pass with nine levels plus the original mean. We also keep
full NCM, ten plus mean and the fastest GPT-Neo precision on each card.
The secondary name test uses the 629 diagnostic pairs with fresh draws
at levels eight and nine. It measures all mentions and unintended changes.

Build with `python kaggle/package_tinystories.py --residual-pilot` or
`--residual` for the long job. Run the private `kaggle/tinystories-residual`
package on two T4s. Training stops after one pass through the shuffled
full batches of 192 or 19,200 seconds including data preparation, whichever
comes first. A six-hour job cap allows extra time for scoring. The workers
can stop at different steps. Extract each worker archive to its own
directory. Version 3 of the [private run](https://www.kaggle.com/code/nipung2010/tinystories-ncm-residual)
requested 13,445 updates on each card. Run `python tests/check_residual.py <results-folder>` to check
both histories, weights, controls and scores. With no argument the test
checks the original prediction, gradient flow, name intervention, frozen
sampler and weight reload locally.

### Completed final-pass experiment

Both cards reached the time limit. On clean drafts the selected checkpoint
was step 1,000 of 13,265. With mixed drafts it was step 12,126 of 12,126.
The mixed model cut token cross-entropy on resampled development drafts
from 0.23934 to 0.07357. On the name test it cut token errors from 1,907
to 1,456 compared with the frozen mean. Both versions preserved all names
in 604 of 629 pairs, compared with 603 for the frozen mean.

| Generation on seeds 200–223 | GPT-2 perplexity | Adjacent repeats | Distinct trigrams |
|---|---:|---:|---:|
| GPT-Neo, worker 0 | 14.19 | 0.29% | — |
| Frozen NCM, 12 levels | 15.66 | 1.14% | 58.64% |
| 9 then frozen mean | 16.28 | 1.44% | 58.86% |
| 9 then learned clean | 16.41 | 1.65% | 58.87% |
| 9 then learned mixed | 18.91 | 2.66% | 59.53% |
| 10 then frozen mean | 15.81 | 1.29% | 58.68% |
| 10 then learned clean | 15.96 | 1.41% | 58.68% |
| 10 then learned mixed | 17.05 | 1.89% | 59.05% |

The [paired bootstrap](results/tinystories/residual-v3/paired.json) resamples
24 whole seed batches 10,000 times. At nine levels the 95% interval for
the mixed model's perplexity ratio to the frozen mean was 1.142–1.180.
Repeated words rose by 1.05–1.40 percentage points. Clean training also
increased repeats by 0.14–0.28 points. We dropped both learned final
passes for generation. Predicting the source text from an encoded draft
can reward undoing a reasonable new choice in a generated story.

## Confirmation on fresh seeds

The [private Kaggle run](https://www.kaggle.com/code/nipung2010/tinystories-ncm-refinement)
finished on two T4s. Version 3
used seeds 100–123, one 16-passage batch per seed, 384 excerpts per setting.
The primary candidate kept ten levels, skipped the 108-position level and
applied the 128-position level once using probability-weighted embeddings.
We also tried applying that same final level twice, recomputing its input
each time. No parameters changed.

| System | GPT-2 perplexity | Adjacent repeats | Distinct trigrams | Words/s | Speed vs GPT-Neo |
|---|---:|---:|---:|---:|---:|
| GPT-Neo, native FP16 | 14.02 | 0.29% | 74.0% | 2,386 | 1.00× |
| NCM, all 12 levels | 15.54 | 1.07% | 58.7% | 5,795 | 2.43× |
| 10 then final mean once | 15.71 | 1.22% | 58.7% | 6,664 | 2.79× |
| 10 then final mean twice | 15.51 | 0.98% | 58.7% | 5,638 | 2.36× |
| 9 then final mean once | 16.15 | 1.38% | 58.8% | 7,509 | 3.15× |
| 9 then final mean twice | 15.73 | 1.03% | 58.8% | 6,351 | 2.66× |

All NCM rows use mixed precision with the first upsampler in FP32. GPT-Neo
used the fastest of three modes on each device. Native FP16 gave 2,369 and
2,402 words/s, FP32 gave 2,271 and 2,276, and autocast gave 1,777 and 1,757.
Each reported rate divides total words by total elapsed generation time on
the two workers. This estimates single-card throughput for this PyTorch
and Transformers implementation. One GPT-Neo passage contained only
newlines. It contributed to timing and sample count and had no tokens to score.

The primary candidate's 95% batch bootstrap interval for perplexity was
15.44–15.99. The speed ratio was 2.78× [2.69, 2.86] on
[worker 0](results/tinystories/refinement-v3/worker0/amp-10-mean/comparison.json)
and 2.81× [2.77, 2.85] on
[worker 1](results/tinystories/refinement-v3/worker1/amp-10-mean/comparison.json).
The faster nine-level draft missed the perplexity target on fresh seeds.
The two-pass ten-level result was close to the full model, with a paired
perplexity ratio interval of 0.994–1.002. Its small advantage is inconclusive.

Keep the 12-level model as the quality reference. It already cleared the
speed target. In the primary candidate, 273 excerpts contained adjacent
repeats and only one ended before the cap. GPT-Neo had 96 with repeats and
15 that ended early. The next priority is to find out how long the model
keeps a character or event fixed when the remaining levels are resampled.
Test that directly on held-out stories before spending hours on training.

Use `python kaggle/package_tinystories.py --confirm` for this run.
The [audit](tests/analyze_refinement.py) checks both workers against all
three baseline timing records, raw passages, summaries and intervals.

## Measuring the last two concept levels

The [refinement study](kaggle/refinement.py) freezes all weights and
disables repetition repair. The final level operates at 128 positions.
The model uses block-diagonal attention and the same one-token prefix at
every level. This lets us feed a draft directly to the last level and
omit intermediate levels. We test the original sampling rule, the
highest-probability code, and the probability-weighted average of the
4,096 code embeddings at each position. The latter two choices apply
only to the final pass. They leave earlier sampling unchanged.

The study also measures three different quantities in FP32.

* Encode real validation stories of at least 128 tokens, decode the
  accumulated representation after each level and compare the first
  128 reconstructed tokens with the original 128.
* Generate a draft and measure which tokens change by the end of that
  same trajectory. Changes can improve or harm the story.
* Hold the first ten levels fixed and sample levels 11 and 12 again.
  Compare both resulting token sequences. This measures uncertainty
  in the old selector's training target. It does not measure accuracy.

All three diagnostics include all 128 token positions. The generation
benchmark still truncates at EOS. Each T4 uses 12 batches of 16 excerpts
per setting, with a fresh seed per batch. Seeds 60–71 and 72–83 are
disjoint. The workers reverse model order, precision order and variant
order. Both systems use PyTorch FP16 autocast in the mixed-precision
comparison. GPT-2 scoring stays FP32. The first learned NCM upsampler
also stays FP32 because its input can exceed 10 billion. Version 1
failed on these values in FP16 and is excluded from the benchmark.

To reproduce, run `python kaggle/package_tinystories.py --refinement`
and submit `kaggle/tinystories-refinement` to Kaggle with two T4s.
Extract each worker archive under its own name in the results folder.
Run `python tests/analyze_refinement.py <results-folder>` to check the
artifacts, pool scores and compute paired bootstrap intervals within
NCM. With no argument, the script runs a CPU replay and an FP16
regression check using the official checkpoint.

### First paired study

Version 2 contains 384 samples
per setting. The table pools token counts and generation seconds across
the two workers. Rates describe a single card at batch 16.

| System | Precision | GPT-2 perplexity | Adjacent repeats | Distinct trigrams | Words/s |
|---|---|---:|---:|---:|---:|
| GPT-Neo | FP32 | 14.35 | 0.27% | 75.0% | 2,309 |
| GPT-Neo | Mixed | 14.32 | 0.26% | 75.1% | 1,753 |
| NCM 12 | FP32 | 15.28 | 1.14% | 58.7% | 2,168 |
| NCM 10 | FP32 | 18.91 | 3.20% | 59.3% | 3,364 |
| NCM 12 | Mixed | 15.26 | 1.12% | 58.7% | 5,638 |
| NCM 10 | Mixed | 18.73 | 3.11% | 59.2% | 7,955 |
| 11 then final argmax | Mixed | 15.21 | 1.15% | 58.7% | 5,632 |
| 11 then final mean | Mixed | 15.25 | 1.17% | 58.7% | 5,522 |
| 10 then final mean | Mixed | 15.50 | 1.31% | 58.7% | 6,442 |
| 9 then final mean | Mixed | 15.86 | 1.43% | 58.9% | 7,592 |

Most of the speed gain came from mixed precision. Skipping level 11 and
using the final mean gave another 14% throughput over sampled 12-level
NCM at the same precision. Its perplexity ratio to full NCM had a paired
95% interval of 1.010–1.021. Its absolute interval was 15.27–15.74.
The nine-level draft with the final mean had an interval of 15.57–16.16.
We selected the ten-level draft for confirmation against the fastest
GPT-Neo precision per worker. Each interval uses 10,000 resamples of
whole batches within GPU. They omit variation across jobs and selection.

The real-story token reconstruction error fell from 1.44% at nine
levels to 0.67% at ten, 0.43% at eleven and 2 out of 49,152 positions
at twelve. Generated drafts changed at 5.95%, 3.91% and 2.81% of
positions respectively by the end of the trajectory. Resampling just
the last two levels changed 0.99% of positions. These different measures
suggest investigating how the generator uses the available codes. They
cannot assign a fraction of language errors to each component.

The ten-level draft with final mean still produced adjacent repeats in
288 of 384 passages. GPT-Neo in mixed precision produced them in 93.
All 384 NCM excerpts reached the cap. In seed 60, excerpt 0,
Lily appears to answer her own question to Ben. GPT-2 perplexity does
not tell us whether the model can track a conversation.

## Long training and delayed generalization

The [training script](kaggle/grok.py) freezes NCM and learns a parallel
selector over the four highest-scoring decoder tokens at each position.
It uses the 10-level latent, candidate embeddings and decoder score gaps.
The target is the 12-level token from the same trajectory. Targets outside
the four candidates are ignored in training and counted as misses in accuracy.
AdamW uses learning rate 0.001 and batches of 16. The validation set has
128 independently generated examples. At each evaluation we test five
decoder gap weights (0, 0.1, 0.25, 0.5, 1) and select by token agreement.
The external GPT-2 scorer remains separate from optimization.

The 8,000-step trial used 512 training
passages. Accuracy on training tokens reached 99.52% while raw validation
agreement ended at 95.60% without weight decay and 94.85% with decay 0.5.
Plain 10-level decoding already agreed on 95.96%. No delayed improvement
was apparent. On seeds 30–35 the validation-selected models scored 18.61
and 18.67 perplexity respectively, versus 18.61 plain, 15.10 full and
14.17 GPT-Neo. The best weight-decay checkpoint was at step 1,500.

The [packager](kaggle/package_tinystories.py) without arguments produces a private
two-T4 run with a 19,800-second worker budget including data preparation.
Use a Kaggle timeout of 21,600 seconds to leave room for scoring. Both
workers start from seed 10003 with weight decay 0.5. One uses 512
training examples, the other uses 4096. Training and validation generation
use seeds 10001 and 10002. The long run evaluates on seeds 50–55.
Each worker saves history and a rolling checkpoint under its output
directory. Kaggle controls availability of files after interruption.
Audit downloaded results with `python tests/check_grok.py <output-directory>`.
Look for a sustained rise in raw held-out accuracy after training accuracy
saturates. A peak after searching many settings can reflect selection noise.
Check final passage perplexity, repetition and throughput independently.

### Overnight result

The [5½-hour job](https://www.kaggle.com/code/nipung2010/tinystories-ncm-long-training)
finished. These are the 4,096-example worker's results on 192 passages
from seeds 50–55. Throughput includes conversion to text at batch 16.
The reference model is GPT-2 base. The next-token competitor is GPT-Neo.

| System | GPT-2 perplexity | Adjacent repeats | Words/s vs GPT-Neo |
|---|---:|---:|---:|
| GPT-Neo | 13.835 | 0.282% | 1.00× |
| Full NCM | 15.318 | 1.142% | 0.78× |
| 10 levels | 18.432 | 3.074% | 1.31× |
| Selector at 8,000 steps | 17.754 | 2.672% | 1.30× |
| [Selected at 2,240,000 steps](results/tinystories/long-v1/train4096/best/summary.json) | 17.487 | 2.595% | 1.32× |
| Final at 5,345,639 steps | 17.759 | 2.616% | 1.30× |

The history shows
99.06% raw training agreement after just 8,000 steps. Raw validation
agreement was 96.14% then and 95.67% at the end. Mixing in the original
decoder scores improved the selected checkpoint to 96.56% on validation,
versus 95.96% for plain decoding and a 99.44% top-four ceiling. Thus most
of the possible improvements within the four candidates went unrealized.
The 512-example worker peaked at step 1,500 and finished at 94.81% raw
validation agreement. Neither curve shows sustained delayed generalization.

Only 11 of 192 selected-model passages avoided adjacent word repeats.
Full NCM had 58 and GPT-Neo had 144. Their pooled distinct trigram
fractions were 65.2%, 64.8% and 79.6% respectively. A single input can
have multiple reasonable completions, so the next experiment measures
how much two sampled endings differ on the same first ten levels.

## Where NCM spends its work

1. The first code comes from a learned unigram. It can vary the story
   but receives no user prompt in this benchmark.
2. Each successive Transformer pass sees the prefix and a resized sum
   of earlier code embeddings. Positions interact through attention,
   then sample independently given the logits. Simultaneously sampled
   choices cannot respond to each other until a subsequent pass.
3. The quantizer adds each residual to a 128 × 384 latent. The training
   configuration drops fine levels on some examples. This suggests testing
   earlier exits. The first 7, 9 and 12 levels use 173, 313 and 641 codes.
   Every exit pays for the full codec decoder.
4. The decoder chooses tokens independently by argmax. The experimental
   repair checks isolated pairs of identical space-prefixed alphabetic
   tokens in parallel. It replaces the less certain one with its runner-up
   only when the logit gap is within a threshold, both choices are eligible, the
   replacement differs from both original neighbors and EOS has not occurred.
   A token can be a word fragment. This heuristic can alter valid repetitions.

Kaggle decoding version 5 used two workers at depths 12, 11 and 10.
Use `--depth` for a shorter run, and `--repair --repair-margin 12` for
the version 5 decoder rule. Full depth and plain argmax remain defaults.
The [generator](runtime/models/next_concept.py) stops before computing
unused levels. Keep the original temperature schedule at retained levels
so the same seed gives the same prefix within the first batch. Later
batches can diverge as the shorter runs consume fewer random draws.

### Depth experiments

Each configuration used 192 passages on a single T4 with a concurrent
experiment on the other GPU. Both studies used seeds 20–25, 32 samples
per seed, batch 16 and the 0.50 to 1.00 schedule. Shorter runs use only
its prefix. GPT-Neo ran first. Speed ratios use that configuration's own
GPT-Neo timing. Run `python tests/analyze_depth.py results/tinystories/t4-v4`
or substitute `t4-v5` to audit saved observations and bootstrap 12 batches.

Version 4 used a maximum logit gap of 4.

| Levels | Repair | GPT-2 perplexity | Adjacent repeats | Words/s | Speed vs GPT-Neo |
|---|---|---:|---:|---:|---:|
| 12 | Off | 15.29 | 1.23% | 2415 | 0.97× |
| 12 | On | 15.30 | 1.17% | 2472 | 1.00× |
| 9 | Off | 21.23 | 3.83% | 4725 | 1.88× |
| 9 | On | 20.06 | 2.62% | 4587 | 1.91× |
| 7 | Off | 45.35 | 10.00% | 7434 | 3.02× |
| 7 | On | 39.37 | 6.96% | 7557 | 3.02× |

Repair changed 10, 130 and 187 passages respectively at depths 12, 9
and 7. The improvement at 9 levels is measurable (paired 95% bootstrap
perplexity ratio 0.937–0.953), but substantial errors remain.

Version 5 tested intermediate exits and a
gap of 12. All 192 full-depth plain texts matched version 4 exactly.

| Levels | Repair | GPT-2 perplexity | Adjacent repeats | Words/s | Speed vs GPT-Neo |
|---|---|---:|---:|---:|---:|
| 12 | Off | 15.29 | 1.23% | 2563 | 1.06× |
| 12 | On | 15.32 | 1.05% | 2524 | 1.05× |
| 11 | Off | 17.71 | 2.77% | 2984 | 1.30× |
| 11 | On | 16.94 | 1.83% | 3044 | 1.32× |
| 10 | Off | 19.18 | 3.06% | 3683 | 1.50× |
| 10 | On | 18.15 | 1.95% | 3609 | 1.51× |

GPT-Neo scored 13.94 with 0.27% adjacent repetition. At full depth the
speed ratio shifted from 0.97 to 1.06 across runs. At 11 levels with
repair the within-run speed ratio interval was 1.26–1.37. These intervals
exclude variability across runs. The wider rule changed “went for a a in
the forest” to “went for a walk in the forest” but also changed “make make
music” to “make and music”. Keep plain full depth for fluency. To reproduce
the faster 11-level setting use the following in a fresh output directory.

```powershell
.\.venv\Scripts\python.exe kaggle/tinystories.py --out results/tinystories/new-depth11 --seeds 20 21 22 23 24 25 --samples 32 --batch 16 --ncm-temperature 0.5 --ncm-final-temperature 1.0 --depth 11 --repair --repair-margin 12 --ar-first
```

A training experiment could target the missing final residual directly.
Freeze the generator and train a small parallel decoder head from the
11-level latent to the full-depth decoder distribution. Evaluate on fresh
seeds and include the new head in timing. This would test whether the
last pass can be compressed while retaining its contextual corrections.

## Level-dependent sampling on two T4s

Kaggle version 3 used seeds 14–19, 32
passages per seed and batch 16. The first code uses the frozen unigram.
The next 11 temperatures interpolate linearly by level. For a single warming run add
`--ncm-temperature 0.5 --ncm-final-temperature 1.0` to the benchmark.

| Schedule | GPT-2 perplexity | Adjacent repeats | Distinct trigrams | NCM / GPT-Neo words per second |
|---|---:|---:|---:|---:|
| Fixed 0.90 | 18.25 | 0.85% | 72.5% | 2384 / 2435 |
| Fixed 0.75 | 16.62 | 1.02% | 68.7% | 2230 / 2206 |
| 0.50 to 1.00 | 15.80 | 1.09% | 66.1% | 2160 / 2061 |
| 1.00 to 0.50 | 17.92 | 0.95% | 72.8% | 2391 / 2307 |

Warming reduced perplexity by 4.9% versus the same mean temperature
held fixed at 0.75. The exploratory 95% interval for the ratio was
0.923–0.981 using 10,000 paired bootstrap draws of 12 corresponding
seed/offset batches (NumPy default_rng seed 1). Warming reduced diversity
and increased repetition, so it remains optional. GPT-Neo scored 13.73
with 0.24% repeats and 79.6% distinct trigrams. Its passages and validation
passages matched exactly across all four runs. The speed lead at fixed
0.90 did not replicate. GPU and run order still vary across settings.

## Earlier NCM decoding experiment

The optional `--ncm-temperature 0.85` changes sampling after the first
unigram draw. The original default is 1.0. Model weights, level schedule,
codec and GPT-Neo sampling stay fixed. Using the six repeat seeds, the
[CPU run](results/tinystories/cool85/summary.json) lowered GPT-2 perplexity
from 19.97 to 17.02, improving four of six seeds. Adjacent repeats rose
from 0.91% to 1.19%. Distinct three-word sequences fell from 84.3% to
82.2% of all within-passage trigrams pooled over 48 passages, using the
benchmark's lowercase word extraction. Lower perplexity can reward generic
text. All 48 NCM passages still hit the cap.

NCM produced 40.0 words/s versus GPT-Neo's 35.7 in this run. The 1.12×
ratio had a 95% batch bootstrap interval of 0.87–1.47. CPU timing varies
across runs, so these data cannot isolate the effect of temperature on speed.

Reproduce with the new-repeat command below, adding `--ncm-temperature 0.85`
and choosing a fresh output folder. For two T4s, run
`python kaggle/package_tinystories.py` to build the private Kaggle script.
Each GPU runs a separate benchmark at batch 16 on seeds 8–13, with 32
passages per seed. Compare speed within each run.

### Kaggle T4 results

Version 2 completed on two Tesla T4s.
Each benchmark used one GPU. Version 1 stopped before NCM generation
because Hydra was missing and is excluded.

| NCM temperature | GPT-2 perplexity | Adjacent repeats | Distinct trigrams | NCM words/s | GPT-Neo words/s |
|---|---:|---:|---:|---:|---:|
| 1.00 | 19.80 | 0.92% | 74.2% | 2452 | 2364 |
| 0.95 | 18.82 | 0.92% | 74.0% | 2310 | 2272 |
| 0.90 | 18.00 | 0.91% | 72.3% | 2467 | 2387 |
| 0.85 | 17.78 | 0.80% | 72.1% | 2235 | 2316 |

Try 0.90 for a balance of throughput and fluency. Its speed ratio was
1.034× (95% batch bootstrap 1.022–1.046). This interval omits variation
across devices and runs. Temperature was confounded with GPU and run order,
so the small speed differences cannot be attributed to temperature alone.
GPT-Neo scored 13.84 with 0.20% repeats and 79.9% distinct trigrams.
Validation scored 13.45. Compare diversity only at matched sample counts.
The GPU and CPU studies also differ in batch size, seeds and software.

## Original results

NCM generated more words per second in both runs. GPT-Neo produced text
closer to real TinyStories excerpts on GPT-2 generation perplexity. The
second run used six new seeds and reversed the order of the models.

| Run | Source | Words/s | GPT-2 perplexity (lower is better) | Adjacent word repeats |
|---|---|---:|---:|---:|
| Pilot, 12 per group | NCM | 59.4 | 19.47 | 0.33% |
| | GPT-Neo | 50.8 | 13.78 | 0.25% |
| | Validation | — | 13.00 | 0.00% |
| Repeat, 48 per group | NCM | 61.7 | 19.97 | 0.91% |
| | GPT-Neo | 36.8 | 14.27 | 0.25% |
| | Validation | — | 13.10 | 0.51% |

On the repeat, NCM's throughput was 1.67 times GPT-Neo's (95% batch
bootstrap interval 1.23–2.19). The pilot estimate was 1.17 (0.98–1.40).
The size of the speed advantage is uncertain, particularly given the
variation in GPT-Neo timing. Both runs used a Core i3-1215U, four PyTorch
threads and batches of four. These timings apply to this CPU setup.

NCM's perplexity was 1.40 times GPT-Neo's in the repeat (1.19–1.64)
and 1.41 in the pilot (1.17–1.79). All 48 NCM passages and 45 of 48
GPT-Neo passages hit the length cap in the repeat. Treat them as excerpts.
The first NCM passage includes
“She looked at it and looked at.” The first
GPT-Neo passage describes a bird
breaking repeatedly without explaining what that means. These examples
illustrate why a fluency score alone cannot establish story coherence.

Both runs passed the [artifact audit](tests/check_tinystories.py).
See the [pilot scores](results/tinystories/pilot/summary.json),
[pilot ratios](results/tinystories/pilot/comparison.json),
[repeat scores](results/tinystories/repeat/summary.json) and
[repeat ratios](results/tinystories/repeat/comparison.json).

## Systems

| | Next-concept | Next-token |
|---|---|---|
| Release | [HazyResearch NCM](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/main/tinystories) | [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M) |
| Generator | 12 layers, width 768 | GPT-Neo, 4 layers, width 768 |
| Loaded parameters | 88.61M generator and 36.43M codec | 68.51M including embeddings |
| Text vocabulary | 8,192 | 50,257 |
| Generation | Sample one initial code, predict 11 parallel levels, decode | Sample one token per step with a KV cache |

The NCM implementation, weights and configuration come from the official
TinyStories release. The multiscale residual vector quantizer uses lengths
1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108 and 128. Level zero comes from
the checkpoint's empirical unigram. The frozen decoder produces text token
IDs by argmax. See [the configuration](runtime/config/eval/tinystories.yaml).
Parameter counts use PyTorch parameters, exclude buffers, and include
loaded codec components even when generation uses only part of the codec.

These are pretrained systems. Their training data preparation, optimization,
compute, tokenizer and capacity may all affect the outcome. An architecture
claim would need a new training experiment with the same corpus, tokenizer,
parameter and compute budgets, including the cost of training NCM's codec.

## Measurement

* Start each passage from the model's own end-of-text token. The released
  NCM only takes one prefix token. Use FP32, sampling at temperature 1,
  no top-k or nucleus filtering, and at most 128 native output tokens.
  Keep text up to the first end token. An excerpt can end mid-sentence.
* Give each model the same batch size and number of samples per seed. A
  shared seed does not create paired stories. Use one unmeasured warmup
  batch. Time sampling, decoding and transfer to text. Model loading,
  disk writes and scoring are excluded. Divide total word count by total
  generation seconds. Different vocabularies make native token rates hard
  to compare. Batch throughput does not measure single-request latency.
* For each metric in `comparison.json`, divide NCM's result by GPT-Neo's.
  For runs with at least two batches per model, calculate descriptive 95%
  percentile intervals from 10,000 bootstrap replicates, independently
  resampling whole batches for each model with seed 20261215. Recompute
  token-weighted perplexity and words per second in each replicate. These
  intervals describe variability in the observed batches. They do not cover
  changes in hardware load across runs, retraining, or model selection.
* Use the upstream [generation perplexity helper](runtime/evaluation/gen_ppl.py)
  with independent [GPT-2 base](https://huggingface.co/openai-community/gpt2)
  for all three groups, including randomly selected real validation stories.
  Strip outer whitespace and use the first 128 GPT-2 tokens of each excerpt.
  The first token has no preceding context. Exponentiate total negative
  log likelihood divided by total scored tokens. Report unscored excerpts.
  Lower values mean the text is more predictable to GPT-2. Repetitive
  text can also score well. This is neither held-out model perplexity nor
  a replication of the upstream GPT-2 Large scores.
* Count adjacent equal words over all within-passage word pairs, ignoring
  case and punctuation. Count English letter runs with internal apostrophes
  as words. Inspect the samples for contradictions and broken sentences.
  Neither metric establishes plot coherence or reader preference.
* Use the [validation token stream](https://huggingface.co/datasets/hazyresearch/ncm-datasets/tree/main/tinystories)
  only for context. Sample complete EOS-delimited records without replacement
  using seed 20261215, then apply the NCM length cap. Do not select outputs
  based on validation scores.

## Running locally

Run from the workspace root with PyTorch, NumPy, OmegaConf, hydra-core,
regex, huggingface_hub and Transformers installed. The pilot used
Transformers 5.27.1. The first run needs about 1.5 GB of cached downloads.
Revision pins are in [the runner](kaggle/tinystories.py). It selects CUDA
when available and otherwise uses up to four CPU threads.

```powershell
.\.venv\Scripts\python.exe kaggle/tinystories.py --out results/tinystories/new-pilot --samples 4 --batch 4 --seeds 42 0 1
.\.venv\Scripts\python.exe kaggle/tinystories.py --out results/tinystories/new-repeat --samples 8 --batch 4 --seeds 2 3 4 5 6 7 --ar-first
.\.venv\Scripts\python.exe tests/check_tinystories.py results/tinystories/new-repeat
```

Use a fresh output folder for each generation run. For cached runs set
`$env:HF_HUB_OFFLINE='1'`. To repeat scoring without regenerating text,
pass `--score-only` and the existing `--out` directory. Each run keeps the
manifest, decoded texts, individual batch timings, per-passage scores and
aggregate summary. A larger GPU evaluation can use
`--samples 256 --batch 16 --seeds 42 0 1 2 3`. Keep hardware and batch size
fixed within a comparison.
