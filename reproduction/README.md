# Reproduce the main matched-time comparison

The [primary table](../TINYSTORIES.md#smaller-fit-results) tests whether
a selector trained on 4,096 local pairs reduces mean passage loss against
three controls. We ran ten policies on each of two released checkpoints.
This replication used new training and test seeds. It measures how
predictable the generated passages are under two external models.
The [reader study](../TINYSTORIES.md#reader-study-results) used a separate
sample of TinyStories drafts. Only aggregate reader results are public.

## CPU reproduction

From the root of a clean checkout, use Python 3.13 (tested with 3.13.0)
in a fresh environment. The only analysis dependency is NumPy.

```sh
python -m pip install numpy==2.5.5
python -I reproduction/main_table.py --check
```

Run without `--check` to compute the six Markdown rows using just the
[batch data](batches.csv). The script first recalibrates each mixture,
then computes control minus selector loss, paired 95% intervals and
the ratio of mean selector time to mean control time. With `--check`,
it also verifies the input SHA-256 and compares the results to the
[original audit](../results/tinystories/gain-repeat-v1/analysis.json)
within an absolute tolerance of 1e-11. No login, private archive,
network access after installation, model or GPU is needed.

The expected gains over the fixed mixture are 0.01743 and 0.01371
nats/token for TinyStories and 0.01132 and 0.01334 for LM1B small
(GPT-2 then Pythia). All twelve lower bounds should be positive.
The timing criterion uses the point ratio in [0.98, 1.02]. We also
check for a fixed policy with both lower mean loss and lower mean time.
Each fit, calibration and measurement session is held fixed in this
analysis. Intervals cover variation across batches within a session.

## Offline analysis suite

For all 17 archived analyses and checks, use a clean checkout with
CPython 3.13.0 and the [two pinned dependencies](requirements.txt).

```sh
python -m pip install -r reproduction/requirements.txt
python -I reproduction/check_tables.py
```

The suite stops on a failed command. It includes unfavorable results.
It checks measurements, replays schedules and recomputes intervals.
It does not regenerate passages, validate timings on new hardware,
reconstruct reader votes or download articles for the XSum overlap
screen. Those require the separate procedures below.

## XSum ranking direction

Run `python reproduction/xsum_widths.py` for the [equal-count replay](../TINYSTORIES.md#xsum-ranking-direction).
The text-free `xsum_widths.npz` holds mean ROUGE-L fractions by ranking,
device, test batch and count (0–16). We check both endpoints and the
available eight-row measurements against `xsum.npz`. The oracle uses
reference scores and serves only as an upper bound. The best mixture
excludes the oracle and the gain ranking. No hardware times are inferred.
To rebuild the archive from the original private two-worker XSum output,
run `python -I tests/build_xsum_widths.py PATH_TO_STUDY` in the project
environment with the pinned dataset and tokenizer cached.

## Matching diversity

Run `python reproduction/diversity.py` to reconstruct the
[TinyStories comparison](../TINYSTORIES.md#matching-tinystories-diversity-and-time).
The companion `diversity.npz` contains 640 unsigned 16-bit counts per
policy in the same test order as `budgets.npz`. Each count is the number
of distinct triples among 1,248 within-passage triples. The bootstrap
uses the original paired draws with seed 20261227. The solver enumerates
single settings, pairs at a binding constraint and triples satisfying
both constraints. `python -I tests/check_matched_diversity.py` compares
its output to SciPy linear programming on the original panel, every
hundredth resample and synthetic boundary cases. To rebuild the counts
with the private raw generation archive and project dependencies, run
`python -I tests/export_diversity.py results/tinystories/budgets-v1 new.npz`.

## Measurements and splits

The CSV contains 12,000 unique (corpus, policy, seed) rows. Each
row records synchronized generation time in seconds and the arithmetic
mean of 16 passage losses in nats per scored token. Every passage in
the table was scoreable. Each policy used the same drafts in a batch.
Statistics come from the actual timed outputs, including one LM1B
random-policy passage that differed from the offline branch. There
are no excerpts, individual ratings or panel assignments in the CSV.

| Corpus | Training seeds | Calibration seeds | Test seeds | Bootstrap seed |
|---|---|---|---|---:|
| TinyStories | 53000–53255 | 55000–55079 | 55080–55599 | 20261221 |
| LM1B small | 54000–54255 | 56000–56079 | 56080–56599 | 20261222 |

For each corpus use 80 calibration batches to choose the lowest GPT-2
loss among seven fixed policies and their feasible two-policy mixtures
at the learned selector's mean time. Keep the weights fixed for both
scorers. Pythia is blank during calibration. Each test has 520 batches
of 16. Resample 520 entire batches with replacement 10,000 times,
pairing draws across policies and scorers. Use the 2.5th and 97.5th
percentiles. The intervals are marginal. The joint criterion requires
every comparison to pass. Reduced diversity and the inconclusive
first judge comparison are reported [alongside the table](../TINYSTORIES.md#smaller-fit-results).

## Regenerating measurements on GPUs

The CPU path starts from recorded measurements. To repeat generation
from public checkpoints, use the [runtime](../runtime/) and
[package builder](../kaggle/package_tinystories.py). The original
workers used one Tesla T4 each, PyTorch 2.11.0+cu130, FP32 and
Transformers 4.57.3. Checkpoint and tokenizer revisions are pinned in
[tinystories.py](../kaggle/tinystories.py), [transfer.py](../kaggle/transfer.py),
[rescore.py](../kaggle/rescore.py) and [judge.py](../kaggle/judge.py).
Access the originals under the providers' terms. The selector is
trained anew from the listed seeds. No private editor weights, pilot
files or previous Kaggle jobs are used.

1. Run `python kaggle/package_tinystories.py --gain-repeat`.
   The script creates a bundle locally. Use your own account and a
   fresh slug in its generated metadata. Run the script privately on
   two T4s with Internet access for dependencies and public weights.
2. Save the two worker ZIPs and the two Qwen JSON files together in a
   new run directory. Extract each ZIP into the corresponding
   `worker0` or `worker1` subdirectory. With the project dependencies
   from `requirements.txt`, run
   `python tests/check_transfer_timing.py RUN --gain --repeat`.
   This checks the draft hashes, fit, actual decisions, timing, losses
   and separate exploratory Qwen test. Substitute your directory for RUN.
3. Use `python reproduction/export_batches.py RUN fresh.csv`, then
   `python -I reproduction/main_table.py --input fresh.csv`. Timings and
   model outputs can vary between sessions. Reserve `--check` for the
   original measurements. The original worker ZIP digests are recorded
   in [preference.py](../kaggle/preference.py).

Human preference, fits on the earlier 16,384 pairs, and the separate
Qwen-training experiment are outside this six-row table.

## Refinement budgets

Run `python reproduction/timing_sensitivity.py` to reproduce the
[post hoc timing checks](../TINYSTORIES.md#timing-sensitivity-after-review).
The script checks both archive hashes. Each expanded mixture can use
test means to match learned loss separately for each scorer. XSum instead
resamples the calibration and test splits independently within each T4
and uses calibration alone to choose the whole-batch schedule.

Run `python reproduction/budget_table.py --check` with NumPy to
reproduce the [three-budget results](../TINYSTORIES.md#refinement-budget-results).
The [numeric inputs](budgets.npz) contain 32 arrays, one per checkpoint
and policy. Each has 720 batches in seed order and three columns for
generation seconds, GPT-2 loss and Pythia loss. The first 80 rows are
calibration batches without Pythia scores. Losses are means over
16 passages from actual timed outputs.

The script calibrates both menus for each selector time limit using
GPT-2 alone. It resamples the 640 test batches 10,000 times with
seeds 20261227 and 20261228. The check verifies the [input digest](budgets.sha256)
and compares all 48 gains, eight ordering contrasts, intervals, time
ratios, mixtures, dominance checks and decisions with the
[worker audit](../results/tinystories/budgets-v1/analysis.json).
Expect `Joint pass False ordering pass True`. The separate exploratory
replay prints the expected gains from alternating direct decoding and
learned 12-row selection. It was proposed after seeing the results and
does not enter the audited decisions.

To repeat generation, use `python kaggle/package_tinystories.py --budgets`
with the [two-T4 setup](#regenerating-measurements-on-gpus). Extract
each archive into `RUN/worker0` or `RUN/worker1`. Run
`python tests/check_budgets.py RUN` to check the frozen selectors,
rankings, branches, diversity and scores and export the batch arrays.
Use `python reproduction/budget_table.py --input RUN/batches.npz`
on new measurements. Reserve `--check` for the original run.

## Scheduled refinement and contextual decoding

Run `python reproduction/schedule_table.py --check` with NumPy for the
[schedule](../TINYSTORIES.md#scheduled-refinement-results) and
[decoder](../TINYSTORIES.md#contextual-decoder-gpu-results) comparisons.
Expect `schedules pass False decoder pass True`. The script verifies the
[digest](schedules.sha256), recalibrates the three schedules, recovers
the realized branches from seeds 139000 and 139001, and compares gains,
intervals, time ratios, repeat counts and decisions with the
[audit](../results/tinystories/schedules-v1/analysis.json).

The [archive](schedules.npz) stores one row per batch of 16 in seed order.
Each checkpoint has 15 calibration arrays with 120 rows of generation
seconds and mean GPT-2 loss. Each timed test policy has 1,680 rows with a
third column for Pythia loss. The three columns of `actions` give the
variable, fixed and expanded branches. Resample batches 10,000 times
within joint branch combinations using seeds 139002 and 139003. Keep
policies and scorers paired. TinyStories also has `decoder_counts` with
five columns giving word pairs and space-separated repeats for ordinary
decoding, the same counts for contextual decoding, and changed passages.
Rechecking original texts, routing and word triples requires the private
worker files or a new run.

To repeat generation use `python kaggle/package_tinystories.py --schedules`
with the [two-T4 setup](#regenerating-measurements-on-gpus). Extract
each archive into `RUN/worker0` or `RUN/worker1`, keeping the calibration
subdirectories. Run `python tests/check_schedules.py RUN`, then
`python reproduction/schedule_table.py --input RUN/batches.npz`.

## LM1B medium transfer

Run `python reproduction/medium_table.py --check` with NumPy to reproduce
the [size transfer results](../TINYSTORIES.md#lm1b-medium-results).
The [measurements](medium.npz) contain one float64 array per policy.
Each array has two workers, 264 batches and three columns for seconds,
GPT-2 loss and Pythia loss. Pythia is absent for the 44 calibration
batches. The 220 test batches per worker each contain 16 scored rows.
There are no article texts, training examples or model weights.

The original audit uses row-level gains and routing decisions. Here
we reconstruct the expected random loss as the average loss of the two
full branches. Subtracting actual selector loss gives the same ranking
advantage because both selectors reproduced the intended branches
on every test row. The exporter rejects discrepancies. We recalibrate
each selector's mixture on GPT-2 separately by device and use the same
weights under Pythia. We pair 10,000 resamples within devices using
seed 20261225. The small selector versus its mixture is secondary.
The joint decision should be false because the GPT-2 interval for
medium minus small crosses zero.

To regenerate the batch data, run the [medium protocol](../TINYSTORIES.md#lm1b-small-to-medium)
and archive audit first, then use
`python reproduction/medium_table.py --export RUN --input fresh.npz`.
RUN contains the worker ZIPs. The script also computes estimates from
the new export. Reserve `--check` for the published measurements.

## LM1B medium training size

Run `python reproduction/scale_table.py --check` with NumPy from the
repository root. The [measurements](medium_scale.npz) cover twelve
policies, two devices and 528 batches per device. The columns are
seconds, GPT-2 loss and Pythia loss. Each device has 48 calibration
batches without Pythia scores and 480 paired test batches. The script
calibrates fixed schedules on GPT-2, then resamples whole batches
within devices with seed 20261226. It checks the [digest](medium_scale.sha256),
all ten gains and intervals, both sets of timing ratios, dominance and
the joint decision against the [audit](../results/tinystories/medium-scale-v1/analysis.json).
All ten lower bounds should be positive. The nested 4,096-pair fit
trails the 16,384-pair fit by 0.00294 and 0.00347 nats/token.

To regenerate, follow the [training size protocol](../TINYSTORIES.md#lm1b-medium-training-size-protocol).
Keep both original worker ZIPs as well as the extracted audit inputs.
After the audit, use
`python reproduction/scale_table.py --export RUN --input fresh.npz`.
The exporter uses the actual routed texts for both losses, including
any mismatches with the full-batch branches.

## XSum summarization

For the [near-duplicate audit](../TINYSTORIES.md#xsum-near-duplicate-audit)
run `python -I tests/check_xsum_overlap.py` with the project dependencies
and SciPy (tested with 1.18.1). It uses the pinned public dataset, GPT-2
tokenizer, split manifest and batch archive. No generator is loaded.
The paired bootstrap uses seeds 2026123110 and 2026123111.

Run `python reproduction/xsum_table.py --check` with NumPy. The
[measurements](xsum.npz) contain seven timed policies and five replays.
Each array has two devices, 217 batches and nine batch means, in order
of seconds, ROUGE-L, ROUGE-1, ROUGE-2, words, unmatched name and number
flags, then name and number mention flags. F1 and flags are fractions.
Replay times are zero placeholders.

The first 28 batches per device calibrate fixed depth mixtures. The
remaining 189 per device cover 6,048 articles. The script verifies the
[digest](xsum.sha256) and recalculates both decisions, mixture weights,
means, timing summaries and paired intervals against the [audit](../results/tinystories/xsum-v1/analysis.json).
Both decisions should pass. Omit `--check` for the full numeric output.
Checking the model, branch tokens, reference flags and original splits
requires the private workers and the public XSum release. To generate
new measurements, follow the [XSum protocol](../TINYSTORIES.md#xsum-comparison-protocol)
and pass the new path to `python reproduction/xsum_table.py RUN/batches.npz`.

## Replay the transfer analysis

The [ranking analysis](../TINYSTORIES.md#why-does-transfer-fail) uses
the same NumPy environment. From the repository root run

```sh
python -I reproduction/selection.py --check --json selection-report.json
python -I reproduction/selection.py --check --binary reproduction/binary.npz --json binary-report.json
```

The second command adds the [binary-label comparison](../TINYSTORIES.md#is-the-direction-of-improvement-enough).
The [companion file](binary.npz) contains four 520 × 16 uint8 arrays
of within-batch ranks, one per session and checkpoint. Each ridge fit
uses the same training rows, standardization and penalties as the
local selector. Its target is the indicator of a strict GPT-2 loss
reduction. The scores rank drafts before decoding. The analysis checks
the [companion digest](binary.sha256) and every rank permutation.
The original numeric archive remains unchanged.

In either command, `sign_only` is the expected gain over random if
the true sign were known and ties were broken uniformly. The script
checks this against the random and full hindsight bounds in every
batch. `local_over_sign` and `local_over_binary` use paired draws.
The latter requires the companion. `positive_gains` and
`avoided_losses` sum to `local`, the ranking advantage over random.

For the [rank curves](selection.png), install Matplotlib (tested with
3.11.2) and append `--plot ranks.png`. Both output flags are optional.
The check verifies the [input digest](selection.sha256), four mixture
weights and twelve previously reported gains. It allows 1e-8 absolute
error for separately batched GPT-2 scores in the replication and 1e-11
for the other gains. The calculation uses the full branches throughout.

[selection.npz](selection.npz) contains only numeric arrays, keyed by
`run/target/field`. For each session and checkpoint, `q` is the original
mixture probability of full refinement. The two 520 × 16 loss arrays
contain direct minus refined loss per token for GPT-2 and Pythia. Six
rank arrays order the same rows from 0 (first choice) to 15. They cover
the local fit, transferred fit, entropy, transferred slopes with local
normalization and two fits using averages across latent channels.
The opposite policy takes the transferred fit's last eight. The
hindsight bound selects the eight greatest realized gains separately
for each scorer. All uncertainties resample entire batches with the
same draws for all policies and scorers within each session and task.
Seeds 20261238–20261241 follow session order (first study, replication)
and within each session TinyStories then LM1B.

To regenerate the numeric inputs from the original worker archives,
use the project environment and a root containing extracted
`transfer-gain-v1` and `gain-repeat-v1` workers, each run's audited
`analysis.json` and the two Pythia ZIPs in `rescore-v1`. Run
`python tests/export_selection.py ROOT new-selection.npz --binary new-binary.npz`. The exporter
checks shared draft hashes, split separation, fits, rankings, texts,
scorer inputs and mixture calibration. Use `--input new-selection.npz --binary new-binary.npz`
without `--check` to analyze another export with the same design.

## Break-even analysis

Run `python reproduction/break_even.py --check` with NumPy from the
repository root. The script imports the two neighboring analysis modules.
Append `--plot reproduction/break_even.png` with Matplotlib installed to
rebuild the [figure](break_even.png). The [derivation and results](../TINYSTORIES.md#when-does-selection-pay-for-itself)
describe when a selector benefits from ranking drafts at a fixed budget.

The check verifies both input digests and recalibrates each original
fixed mixture. It matches the branch gains in [selection.npz](selection.npz)
to the losses in [batches.csv](batches.csv) in every test batch. The
absolute tolerances are 1e-7 for GPT-2 on separately scored routed texts
and 1e-12 otherwise. The analysis uses only the 4,096-pair replication.

For each scorer and checkpoint, resample 520 test batches with replacement
10,000 times using the [main table seeds](#measurements-and-splits).
Keep policies, loss measurements and times paired. For both rankings,
divide the mean gain from selected rows (counting skips as zero) by
the full mean gain. All denominators were positive. For the local
time margin, each draw uses the actual timed outputs. Recompute the
minimum time to reach the selector's mean loss using all feasible single
settings and pairs of the seven fixed settings. Subtract the selector's
mean time. Report marginal percentile intervals conditional on the
session and trained selectors. This retrospective comparison reuses
test outcomes to estimate the boundary. It does not replace the main
test with frozen calibration weights.

## Predicting the refinement budget

Run `python reproduction/predict_budget.py` and
`python -I tests/check_forecast.py` with NumPy. The [study record](../TINYSTORIES.md#predicting-the-refinement-budget)
separates the FP32 backtest, regrouped drafts and future hardware test.
The code verifies digests for `budgets.npz`, `selection.npz` and
[forecast.npz](forecast.npz). The last contains two arrays per corpus.
`ordered` is 80 × 16 direct-minus-mean12 GPT-2 loss differences from
budget calibration in predicted order. `pooled` is 260 × 32 row indices
sorted by original predictor scores across consecutive replication
batches. It preserves every within-batch rank. No text is included.

The test bootstrap uses the original three-budget seeds. Calibration
resamples use 2026123102 plus device index and recompute both curves.
For the width comparison, each calibration draw picks a count even if
it recommends against selection. Look up the chosen count's advantage
on the unchanged test panel, then average and subtract the advantage
of twelve. Each count faces its own matched-time control mixture.
The separate regrouping resamples pairs of batches using 2026123100
plus device index. Each calculation uses 10,000 draws. Rebuild the
companion with `python tests/export_forecast.py ROOT new-forecast.npz`
using extracted `budgets-v1` and `gain-repeat-v1` worker folders under
ROOT. The exporter checks calibration means, row alignment, draft
hashes and rank agreement with the public data.

## Difficulty and improvement

Run `python -I reproduction/difficulty.py --check` with NumPy to
reproduce the [CPU replay](../TINYSTORIES.md#should-the-hardest-drafts-get-another-pass).
The check verifies the [digest](difficulty.sha256) and reconstructs the
original selector's advantage over expected random in all 2,520 batches
under both scorers from [selection.npz](selection.npz) and
[medium.npz](medium.npz). No model weights or raw texts are required.

[difficulty.npz](difficulty.npz) stores test batches in seed order by
run and worker. Each row has GPT-2 and Pythia measurements. For each
scorer the six columns are direct and refined mean losses for the whole
batch, the eight rows selected by predicted gain, and the eight selected
by predicted direct loss. The `/changed` arrays count decisions that
differ between the two rules. For a selected half, subtract half its
mean loss reduction from the full batch's direct loss to reconstruct
mean routed loss. The easier half is the complement of the harder half
after stable tie breaking. Random means the expectation over uniform
eight-row choices.

Intervals use 10,000 paired bootstrap draws within each worker. The
first four groups use the transfer analysis seeds above. For medium,
seed 20261225 draws 220 batches per worker separately before pooling.
The printed direct and refined gaps compare the predicted hardest half
to the entire batch on each branch.

To regenerate the aggregate inputs, use the project environment with
the extracted workers from the two gain studies, the two rescore ZIPs
and the extracted `medium-v1` workers under the same root. Run
`python tests/export_difficulty.py ROOT fresh.npz`, then
`python -I reproduction/difficulty.py --input fresh.npz`. The exporter
refits the direct-loss baseline using training rows alone and checks
the original fits, draft hashes, decisions, scorer inputs and branch
means. Reserve `--check` for the archived inputs.

## Repeat counts and affected passages

Run `python -I reproduction/repeat_table.py` with NumPy. The script
checks the archive digest and reproduces the totals in the generation
audit for each device. This post hoc analysis uses all 20,480 test
drafts from the continuity experiment, before sampling pairs for readers.

The only array in [repeats.npz](repeats.npz) is `counts`. Each of two
devices contributes 640 batches of 16 after excluding 80 calibration
batches. Each row gives the learned policy's number of repeated pairs
and number of affected passages, then the same two counts for random
allocation. An adjacent pair counts when the lowercased words match
and only spaces or tabs separate them. Three identical words in a row
give two pairs in one passage.

The first pair in a passage costs one and each additional pair costs
$\lambda$. The crossing gives the weight at which the two policies
tie. It describes sensitivity to a choice of metric. It does not
estimate readers' preferences. Intervals use 10,000 paired bootstrap
draws within device (seed 20261229). To regenerate counts from the
extracted generation workers, run
`python tests/check_readers.py ROOT --repeat-batches fresh.npz` in
the project environment. The exporter reads no ballots or assignment keys.

## FP16 allocation

Run `python reproduction/latent_quality.py` to reconstruct the exploratory
comparison of latent 12/16 with the calibration-weighted 37-control
mixture. The text-free `latent_quality.npz` contains six 1,044 × 4 integer
arrays indexed by worker and policy. Columns count unique within-passage
word triples pooled within a batch, total triple positions, passages with
adjacent equal words, and words. Triples never span two passages. Each
policy uses its own complete strings. The replay weights batch metrics by
calibration probabilities. It omits schedule dispatch and assignment noise.
Four more arrays under `paired/worker/component` have shape 1,044 × 2 × 4.
The sides are latent and control. For each pair of outputs, keep the
shorter word count on both sides. Each batch records the number of
passages with an adjacent repeat by word five, anywhere in the matched
span, or separated only by spaces or tabs within that span, followed by
the number of repeated pairs in the span. Overlapping pairs count.
The five-word split was chosen after inspecting the data.
The optional `--build PATH_TO_ORIGINAL_OPTIMIZED_ZIP` regenerates counts
from the checksum-verified private archive.

The FP16 analysis also compares the same test batches under nested
menus of 13, 37 and 52 policies. Intervals resample paired batches and
recompute all three optima. For an optional loss-versus-time plot, install
Matplotlib and run `python reproduction/optimized_table.py --figure optimized.pdf`.
The numerical replay needs no plotting library.

Run `python reproduction/optimized_table.py` to reproduce the
[all-width comparison](../TINYSTORIES.md#optimized-allocation-results).
The [text-free archive](optimized.npz) contains the ordered policy
names and four arrays. Worker 0 is TinyStories and worker 1 is LM1B small.
Calibration has 168 batches by 56 paths with generation seconds and
mean GPT-2 passage loss. Test has 1,044 by 58, adding the two separately
executed schedules and a third column for Pythia loss. The first 37
paths are the seven whole-batch policies plus random and entropy at all
15 widths. The next 15 add latent-only ranking. The last four calibration
paths use the full and retuned predictors at 12 and 8.

The replay uses 10,000 paired batch draws per checkpoint conditional
on the original calibration. A supporting-line search independently
reconstructs the two test frontiers. The contrast with 37 controls
is exploratory. To regenerate the archive from the original private
output, run `python tests/audit_optimized.py PATH_TO_ZIP` with the project
environment and cached TinyStories vocabulary and BERT tokenizer.
The original script and support bundle are pinned to the issued notebook.
The audit reads saved per-text score totals without running the generators
or scorers. No generated text, per-text scores or weights are released here.

## Batch 32 and repeated words

Run `python reproduction/batch32_quality.py` to reproduce the
[session 1 sensitivity analysis](../TINYSTORIES.md#how-much-credit-comes-from-drafts-with-more-repeats)
and the [session 2 replication](../TINYSTORIES.md#batch-32-session-2).
The comparison is latent 24 minus the executed untrained schedule for
counts and the opposite direction for loss. Each row of
[`batch32_quality.npz`](batch32_quality.npz) or
[`batch32_quality_s2.npz`](batch32_quality_s2.npz) summarizes 32 paired
drafts. The axes of `batches` are worker, test batch (268) and field
(17). TinyStories runs on worker 0 in session 1 and worker 1 in
session 2. LM1B small runs on the other worker. Columns in order contain

* Differences in affected passages and then in repeated pairs, each
  under the original and spaces/tabs definitions.
* Counts of drafts with more repeated pairs under the original,
  spaces/tabs or either definition.
* Mean loss reductions on all drafts, then the contribution of the
  union of flagged drafts to these means, always GPT-2 then Pythia.
* Positive credit removed per draft for each of the three flags,
  in the same scorer order. Each mean has denominator 32.

The original paired bootstrap resamples batches with their assigned
schedule components. Component frequencies can vary. The `schedule`
array records the component on each worker and batch. The post hoc
check draws 10,000 samples separately within each component and
weights its mean by its original batch share. The seed is the primary
seed plus 1,000. We report the variance of component means weighted
by batch share as a fraction of total paired gain variance. The
post hoc intervals do not enter the planned decision.

To regenerate the public aggregates
after the [private audit](../tests/audit_batch32.py), append
`--build PATH_TO_BATCH32_S1_ZIP PATH_TO_BATCH32_S2_ZIP`. The exporter
pins both digests and checks counts, component assignments and losses
against the worker outputs. The public files contain no passage text.

## Repetition-aware ranking

`python reproduction/quality_ranking.py` reproduces the
[exploratory ranking comparison](../TINYSTORIES.md#can-a-repetition-penalty-improve-ranking)
using only NumPy and the text-free `quality_ranking.npz`. It selects a
weight using session 1 out-of-fold results and reports paired session 2
intervals. The script prints **benefits** for loss and repetition. The
research log reverses these signs to report changes in the metrics.

The checkpoint order is TinyStories, LM1B small. The two objectives
are incidence and guarded pair count. Each `cv` entry contains session 1
gains over uniform selection by checkpoint, objective, batch and price.
The five measures are GPT-2 loss, incidence under the original and
spaces/tabs rules, then pair counts under those rules. The file stores
the price grids and selected indices. Session 2 `gains` use the same
measures by checkpoint, batch and rule (latent, incidence, guarded
count). `distinct` contains each rule's batch Distinct-3 fraction.
`swaps` counts replacements relative to latent for each candidate.

To regenerate the aggregates from the two audited private archives,
install the project dependencies including PyTorch and run
`python reproduction/quality_ranking.py --build PATH_TO_BATCH32_S1_ZIP PATH_TO_BATCH32_S2_ZIP`.
This reads the FP32 fit features and paired outputs, checks the archive
digests, alignment, counts, labels and original fit, then refits on CPU.
The public aggregates support weight selection and uncertainty analysis.
Refitting requires the private inputs.

## Adaptive width

Run `python reproduction/adaptive_width.py` with NumPy. The
[audited T4 results](../TINYSTORIES.md#adaptive-width-results) use
`adaptive_width.npz` and its SHA-256 checksum. Each of two panels has
531 batches × 59 policies × three measurements (seconds, GPT-2 and
Pythia passage loss). The file includes policy names, width choices,
executed component indices, pooled text metrics and the original
numerical reports. It contains no text, tokens or model weights.

The replay recomputes the six intervals per comparison and time ratios,
checks them against the reports and verifies each chosen path's losses.
It uses the same 10,000 paired resamples as the experiment. It also
reports conditional intervals holding component counts fixed and
the expected loss from permuting widths across batches. Each resample
recomputes width frequencies and mean losses. Neither diagnostic
changes the decision. Pooled text metrics are archived summaries.

The [fixed-count check](../TINYSTORIES.md#does-the-ranking-help-at-exactly-twelve)
uses the same paired draws. Each `*_stress` array stores five columns
per batch for latent 12 relative to one comparator. These are changes
in affected passages and repeated pairs, the number of passages with
more pairs under either definition, and the positive GPT-2 and Pythia
gains withheld on those passages divided by 16. The export reuses
the batch-32 word-pair and loss calculations. The 55-control replay
excludes latent 12 from the 56 static paths. It minimizes loss at
matched mean time and time at matched loss, checks both point estimates
by enumerating pairs and reoptimizes each resampled mixture.

With the private archive, first run `python -I tests/audit_spark.py
adaptive-v1.zip` to check tokens, text metrics, fitted rules and schedules.
Then append `--build adaptive-v1.zip` to the replay command to regenerate
the text-free export. The export checks the input archive digest.

## Weighting the hierarchy

Run the following commands in a checkout with NumPy to verify the two
continuation logs and replay the paired [training comparison](../TINYSTORIES.md#level-weighting-results).

```sh
python -I tests/audit_scale.py results/tinystories/level-balance-v1 --reports-only
python -I tests/analyze_level_balance.py results/tinystories/level-balance-v1/paired.npz
```

Compare the second command's output with `comparison` in
[analysis.json](../results/tinystories/level-balance-v1/analysis.json).
For each arm, `early` holds 256 means over four windows each and
`coverage` is the fraction of passages with a scored token. The 64
rows of `batches` store total GPT-2 negative log likelihood, scored
tokens, repeated pairs, adjacent pairs, within-batch distinct triple
fraction and words. Here adjacent identical words count across
punctuation too. Both arms use the same order. The analysis resamples
groups and batches separately, keeping arms paired in each draw.

To regenerate the archive with private worker files, run
`python -I tests/analyze_level_balance.py ROOT --export fresh.npz`.
Running the first command without `--reports-only` requires both
private checkpoints. The [tensor audit](../results/tinystories/level-balance-v1/audit.json)
records SHA-256 digests of both checkpoints and their corresponding logs.
