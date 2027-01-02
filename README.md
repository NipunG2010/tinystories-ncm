# TinyStories NCM

We study **how to make next-concept text generation faster and what
changes in the stories it produces**. Which stages can we skip? Can
we repair the resulting text? If there is time to refine only eight
of sixteen drafts, which eight should we choose?

[Next Concept Models (NCMs)](https://github.com/HazyResearch/ncm) start
with a rough representation of a whole passage and add detail in stages
before decoding it into text. Each stage costs time, and some drafts
benefit much more than others.

We test early exits, parallel editing, CUDA graph replay and contextual
token choices. Our **selector** predicts how much an extra pass will help each draft
and sends the most promising ones through that pass. We train only the
selector in these comparisons, keeping the [released NCM weights](https://huggingface.co/hazyresearch/ncm-checkpoints)
fixed. A separate [training pilot](TINYSTORIES.md#two-t4-training-results)
measures the memory and time needed for the first 512 updates of dense
1B and 2B generators on two T4s.
This repository contains the PyTorch implementation, benchmark
scripts and measurements from TinyStories, the One Billion Word Benchmark
(LM1B) and XSum news summarization.

[Main results](#main-results) · [Reproduce on CPU](#reproduce-on-cpu) · [Code](#code-guide) · [Research log](TINYSTORIES.md) · [Research plan](JMLR_PLAN.md)

## Main results

**Six systems on the same two T4s.** Our revised nine-level NCM generated
**11,104 words/s per card**, or **4.57×** cached TinyStories-33M GPT-Neo
(95% interval 4.54–4.59) at batch 16. It reached **1.78×** the throughput
of the edited twelve-level NCM and met all preset automatic tolerances
against that reference. Collapsing longer word runs reduced repeated
pairs from 683 to 154 across 8,192 excerpts. GPT-Neo still had lower
GPT-2 perplexity and higher lexical diversity. SNCM was fastest.
[All six results and reproduction instructions](TINYSTORIES.md#six-system-results)
include the differences in runtime configuration and the limits of this test.

**What changed in the stories?** In a [blinded comparison](TINYSTORIES.md#six-system-judge-results)
of 32 excerpts per system, three AI judges flagged fewer substantial
error categories for revised nine than for original NCM or SNCM.
GPT-Neo did better, averaging **0.60** categories per excerpt against
**0.94** for revised nine. The largest gap involved tracking characters
and speakers. This exploratory comparison used the pilot's formatting
recovery for one judge. Both other judges also favored GPT-Neo.

**Generation speed.** [CUDA graph replay](TINYSTORIES.md#replay-results-december-20)
raised throughput **19.2%** and reproduced all 2,048 measured excerpts
of the eight-level system. In a separate [matched depth test](TINYSTORIES.md#eight-versus-twelve-levels),
stopping at eight levels instead of twelve increased throughput from
5,738 to **12,775 words/s per T4** at batch 16 (2.226×, 95% interval
2.220–2.233). Single-request latency fell from 54.02 to 35.35 ms.
GPT-2 perplexity rose 3.57% and repeated pairs rose from 31 to 875
across 8,192 excerpts per depth. Both exceeded the prespecified limits.
On [fresh seeds](TINYSTORIES.md#three-depth-results), nine levels
delivered **1.789×** the throughput of twelve and met the perplexity
limit. Repetition still exceeded its allowance. Runs of three or more
identical words accounted for 558 of the 678 repeated pairs.

**Training larger models.** The [1B and 2B runs](TINYSTORIES.md#two-t4-training-results)
both passed the checkpoint audit. Peak allocated memory on the busier
card was 4.52 GiB and 8.65 GiB, respectively. At 512 updates, 2B
achieved slightly lower validation loss on concept targets and took
76% more update time. We then [continued the same 1B checkpoint](TINYSTORIES.md#level-weighting-results)
under two training objectives. At 2,560 updates, equal weight per code
beat equal weight per level on both early code prediction and GPT-2
loss on generated text. The released NCM still scored better on both.

**Training for a shorter path.** In a [single-T4 experiment](TINYSTORIES.md#colab-dual-exit-results)
with the 88.6M generator, we trained the model to make its final prediction
with three intermediate stages missing on half the examples. Compared
with standard training, final-stage code loss fell **39.5%** on the
short path and rose **2.2%** on the full path. We used reference codes
for the preceding stages. The effect on generated stories remains open.

**Refinement allocation.** The experiments below use unedited drafts.

In the [FP16 CUDA graph experiment](TINYSTORIES.md#optimized-allocation-results),
the original learned selector **lost to a cheaper learned schedule** on
both checkpoints. Across 33,408 test drafts, the schedule lowered GPT-2
loss by 0.02056 nats/token on TinyStories and 0.00438 on LM1B small at
nearly equal mean time. It used a predictor based only on the draft's
latent representation and sometimes refined more rows. This comparison
tests allocation within NCM, separate from the 4.57× systems result.

A [replay on those same FP16 drafts](TINYSTORIES.md#which-controls-changed-the-fp16-result)
separates the effects of adding subset sizes and adding learned rankings.
The cheaper ranking reversed the comparison on LM1B small. On TinyStories,
the original predictor already lost to the narrower menu. In a separate
[quality check](TINYSTORIES.md#latent-ranking-and-text-quality-in-the-fp16-archive),
repeat incidence fell on TinyStories and rose on LM1B small.

**Does the cheaper selector replicate?** Across [two T4 sessions](TINYSTORIES.md#batch-32-session-2)
with 34,304 new drafts, selecting 24 of 32 reduced GPT-2 and Pythia
loss against the best time-matched mixture of 69 untrained controls.
**The joint test failed.** In session two, all four intervals against
the schedule chosen in advance and run on the GPU included zero.
Pooled word-triple diversity declined slightly in both sessions.

**Should the number of refinements vary by batch?** On [16,992 fresh
drafts](TINYSTORIES.md#adaptive-width-results), varying the count showed
no clear loss advantage over the schedule run on either checkpoint.
Separately, ranking a fixed 12 of 16 beat the executed schedule of
untrained alternatives on TinyStories. On LM1B small the executed
comparison was inconclusive and 59 more passages contained a repeated
word. [Replay both comparisons on CPU](reproduction/README.md#adaptive-width).

**Which drafts benefit?** In an [exploratory replay](TINYSTORIES.md#does-the-ranking-help-at-exactly-twelve)
with every policy refining exactly twelve, ranking by draft features
lowered both losses relative to random and entropy selection on both
checkpoints. The gains survived withholding credit for improvements
on passages with more repeated pairs. When the control could instead
mix 55 alternatives at the same mean time, including learned rankings,
only LM1B showed a clear advantage for latent 12.

**Earlier FP32 comparison.**
Across **16,640 held-out drafts**, the selector reduced average passage
loss at nearly the same generation time as three alternatives. We compared
it with choosing drafts at random, choosing the most uncertain drafts by
entropy, and refining entire batches on a fixed schedule. Mean generation
time on an NVIDIA T4 differed by **less than 0.6%** in each comparison.

The table shows the reduction in loss against the **fixed schedule** in
nats per token. Positive values mean the scorer found the generated text
more predictable. Each row uses a separate selector trained on 4,096 pairs.

| NCM checkpoint | Test drafts | GPT-2 gain (95% CI) | Pythia-410M gain (95% CI) |
|---|---:|---:|---:|
| TinyStories | 8,320 | 0.01743 (0.01457–0.02028) | 0.01371 (0.01092–0.01649) |
| LM1B small | 8,320 | 0.01132 (0.00881–0.01385) | 0.01334 (0.01067–0.01605) |

GPT-2 supplied the training labels. Pythia-410M scored the same passages
independently. In the [full comparison](TINYSTORIES.md#smaller-fit-results),
all 12 confidence intervals lay above zero (two checkpoints, three
alternatives and two scorers). The intervals measure variation across
batches within each run.

Compared with entropy selection, the learned rule produced a slightly
lower fraction of unique word triples and more adjacent repeats on both
datasets.

In a separate [blinded TinyStories study](TINYSTORIES.md#reader-study-results),
the learned selector scored **49.33%** for story continuity against
time-matched random allocation (95% interval 47.16–51.50%, parity 50%).
The loss improvement did not translate into a demonstrated reader advantage.
The 35 panels came from one public event and agreement was unusually high.
Across the [20,480 drafts behind the study](TINYSTORIES.md#counting-repeats-and-affected-passages),
learned allocation produced 5,196 fewer repeated pairs, but 533 more
passages contained at least one repeat.

### Can the decoder reduce repeated words?

On [26,880 TinyStories drafts](TINYSTORIES.md#contextual-decoder-gpu-results),
letting neighboring tokens influence each other cut the rate of consecutive
repeated words by **71.7%**. Mean generation time rose **0.49%** on a T4.
GPT-2 and Pythia loss fell by 0.244 and 0.243 nats/token. The share of
distinct word triples fell from 31.84% to 30.05%. The generator and
refinement choices stayed fixed.

On [30,720 fresh drafts](TINYSTORIES.md#selector-and-decoder-results),
penalizing unlikely neighbors without rewarding common ones cut the
repeat rate by **62.3%** versus ordinary decoding. It recovered 38% of
the phrase diversity lost under full contextual decoding and kept about
88% of its loss improvement under both scorers. Retraining the selector
on contextual outputs gave a small gain under GPT-2. The Pythia interval
included zero, so the selector missed its joint criterion.

Whether readers find the stories easier to follow remains open.
Further reader studies are deferred. In a [blinded model evaluation pilot](TINYSTORIES.md#model-evaluation-pilot),
three judges detected all 14 altered controls each. They agreed on all
seven severity scores for 9 of 58 generated excerpts with exact quotations.
The pilot tests the measurement and leaves generator rankings open.

### Does it work for summarization?

On [6,048 held-out XSum articles](TINYSTORIES.md#xsum-results), the
selector scored **29.19 ROUGE-L**, ahead of the calibrated schedule
(28.96), random selection (28.98) and entropy (28.78). Mean times
differed by less than 0.23% per GPU. Continuing every draft through
the last two levels scored 29.44 and took 6.9% longer on average.

Here the selector learned to predict the change in overlap with a
reference summary. All fitting, calibration and evaluation articles
came from disjoint parts of the released test set. This internal
comparison leaves factual accuracy and human preference open.

## How the selector works

For TinyStories and LM1B we use the following procedure.

1. **Measure the benefit of a pass.** During training, decode each draft
   twice, once directly and once after refinement. The target is the
   drop in GPT-2 loss per token between the two versions.
2. **Learn to predict that benefit.** Fit a [ridge regression](kaggle/gain.py)
   using the model's uncertainty and summaries of its internal representation
   at level eight. The selector can then rank new drafts before seeing any
   decoded words.
3. **Spend the budget.** During [generation](kaggle/transfer_timing.py),
   rank 16 drafts and send the top eight straight to a single pass at
   level twelve. Leave the other eight unchanged, then decode the whole
   batch once. Neither scorer runs during generation.

Why predict improvement? On LM1B, the hardest drafts improved on
average, but other drafts improved more. In an [exploratory replay of
40,320 drafts](TINYSTORIES.md#should-the-hardest-drafts-get-another-pass),
prioritizing the hardest half did worse than random selection on both
LM1B models. Predicting the gain beat both strategies on all three checkpoints.

## Reproduce on CPU

From the repository root, run the following commands in a fresh Python
3.13 environment. The analysis uses the [recorded batch measurements](reproduction/batches.csv)
and needs only NumPy. It runs without a GPU, model downloads or a Kaggle account.

```sh
python -m pip install numpy==2.5.5
python -I reproduction/main_table.py --check
python reproduction/break_even.py --check
python reproduction/xsum_table.py --check
python reproduction/scale_table.py --check
python reproduction/budget_table.py --check
python reproduction/schedule_table.py --check
```

The first check recalculates the two fixed schedules, 12 loss differences
with intervals and six timing ratios. The second checks the break-even
estimates below. The remaining checks reproduce the XSum, LM1B medium
training-size, three-budget, scheduling and decoder comparisons.
To generate new passages and measure latency on two T4s,
follow the [GPU reproduction guide](reproduction/README.md#regenerating-measurements-on-gpus).

## When does selection pay for itself?

Ranking takes time. We used separate calibration batches to find the best
fixed schedule within the selector's time budget. While the selector
refines **50% of drafts** in every batch, the fixed schedule can afford
to refine **about 53% of whole batches** and skip the rest. We estimated
that it would need to refine **55–56%** to match the loss of a selector
trained on the same checkpoint.

The advantage disappeared when we swapped selectors between TinyStories
and LM1B small. In the [break-even analysis](TINYSTORIES.md#when-does-selection-pay-for-itself),
the fixed schedule could match those transferred selectors by refining
just 48–51% of batches.

![Break-even refinement rates on TinyStories and LM1B small. For both scorers, the local fit lies above the 53% time budget and the transferred fit lies below it.](reproduction/break_even.png)

## Transfer and open questions

- **A larger model on the same corpus.** On [7,040 LM1B medium drafts](TINYSTORIES.md#lm1b-medium-results),
  the small model's selector beat its time-matched fixed schedule under
  both scorers. The study missed its joint criterion because GPT-2 showed
  no clear additional benefit from refitting on medium.
- **More training pairs.** On [15,360 fresh LM1B medium drafts](TINYSTORIES.md#lm1b-medium-training-size-results),
  increasing selector training from 4,096 to 16,384 pairs lowered loss
  by 0.00294 nats/token under GPT-2 and 0.00347 under Pythia. Training
  pairs cost extra GPU time. Generation time changed by less than 0.1%.
- **Different budgets.** On [20,480 fresh drafts](TINYSTORIES.md#refinement-budget-results),
  the same selectors beat the three original controls at 4, 8 and 12
  refinements per 16 drafts. A stronger control could mix those budgets
  across batches. Only **12 of 16** beat that control on both checkpoints
  under both scorers. The test across all budgets missed its joint criterion.
- **Scheduling across batches.** On [53,760 fresh drafts](TINYSTORIES.md#scheduled-refinement-results),
  alternating between zero and twelve refinements lowered loss against
  always refining eight on both checkpoints. Mean times differed by
  less than 0.7%, while 95th-percentile latency rose about 7%. The
  two comparisons against the strongest TinyStories control were
  inconclusive. Ten of twelve loss comparisons passed, short of the
  required twelve.
- **Human preference.** The [blinded pilot](TINYSTORIES.md#blinded-reader-pilot)
  tested entropy. The [main study](TINYSTORIES.md#reader-study-results)
  tested the learned rule on 560 fresh pairs. Both comparisons with
  random allocation were inconclusive.

## Code guide

| Goal | Start here |
|---|---|
| Inspect the selector and its training targets | [Features and regression](kaggle/gain.py) · [Paired generation and timing](kaggle/transfer_timing.py) |
| Follow a draft through the model | [NCM runtime](runtime/) · [Refinement pass](kaggle/refinement.py) |
| Check the evidence | [Reproduction guide](reproduction/README.md) · [Main audit](results/tinystories/gain-repeat-v1/analysis.json) · [Validation scripts](tests/) |
| Explore other tasks | [LM1B medium](kaggle/medium.py) · [XSum generation](kaggle/xsum.py) · [XSum timing](kaggle/xsum_timing.py) |

## Run a small benchmark

This example generates text with the original TinyStories NCM and
GPT-Neo. It checks that both systems run locally. The main selector
experiment has its own [reproduction instructions](reproduction/README.md).

Use Python 3.11 or newer in a virtual environment and a PyTorch build
appropriate for your hardware. CPU execution is supported. Choose a
fresh output directory. The first run downloads pinned public checkpoints
and validation data into `.cache/`.

```sh
python -m pip install -r requirements.txt
python tests/check_tinystories.py
python kaggle/tinystories.py --out results/tinystories/local --samples 4 --batch 4 --seeds 42 0 1
python tests/check_tinystories.py results/tinystories/local
```

## Earlier experiments and transfer

The [research log](TINYSTORIES.md) records the protocols, results and
failed tests. The [earlier report](TINYSTORIES_REPORT.md) summarizes the
first comparisons with GPT-Neo and Sparse NCM (SNCM).

<details>
<summary>Throughput and diversity on TinyStories with GPT-Neo, SNCM and edited NCMs</summary>

### Results from the temperature sweep

The [temperature sweep](results/tinystories/diversity-v1/pooled.json) includes
[TinyStories GPT-Neo](https://huggingface.co/roneneldan/TinyStories-33M)
and [Sparse NCM](https://github.com/skal65535/ncm/tree/sncm). Each setting
generated 2,048 excerpts on two Tesla T4s. Throughput is per GPU at batch
size 16, including text decoding. Generation perplexity (PPL) measures
predictability under GPT-2. Distinct-3 measures the fraction of unique
word triples across excerpts.

| System | Words/s | GPT-2 PPL | Distinct-3 |
|---|---:|---:|---:|
| GPT-Neo with KV cache | 2,440 | 14.19 | 60.07% |
| SNCM with the released training sampler | 12,495 | 247.93 | 63.95% |
| Refined NCM, first two predictions at 1.25 | 10,010 | 15.47 | 48.59% |
| Direct NCM with cleanup, first two at 1.00 | 13,733 | 15.50 | 46.11% |

Direct decoding skips a full-resolution refinement pass. A learned predictor conditions neighboring early concepts, then two parallel edits and a duplicate filter repair the draft. Most of the original diversity gap came from reusing phrases across stories. Characters still change names and roles.

These are exploratory comparisons of different pretrained systems. NCM and SNCM used CUDA graphs, while GPT-Neo used cached generation. Parameter counts, training histories and tokenizers differ. The speed ratios apply to these implementations. Readers have yet to compare these systems head to head.

</details>

<details>
<summary>Earlier gain predictors, transfer tests and entropy baselines</summary>

The [first study](TINYSTORIES.md#gain-prediction-results) used 16,384
training pairs per checkpoint. The selector beat random selection,
entropy and a calibrated mixture of fixed policies on both released
models. At nearly the same generation time as the mixture, it
reduced GPT-2 loss by **0.02443 nats/token on TinyStories** and **0.01660
on LM1B small**. Each model had its own fit and 8,320 held-out drafts.
GPT-2 supplied both the training labels and the test metric. Word-trigram
diversity was slightly lower than with entropy on both datasets.

**[Pythia-410M](TINYSTORIES.md#pythia-results) also favored the local
selector in all six comparisons.** Rescoring the same texts with this
independent model gave gains of 0.01924 nats/token on TinyStories and
0.01959 on LM1B against the frozen mixture. The TinyStories selector
won only 50.09% of passages where it differed from entropy. That
comparison used Pythia as the judge.

**Transfer failed between TinyStories and LM1B small.** In a
[replay on the same drafts](TINYSTORIES.md#cross-corpus-results), moving
the LM1B fit to TinyStories increased GPT-2 loss by 0.02829 relative to
the fixed mixture. In the opposite direction the increase was 0.00865.
Using only 4,096 local training pairs recovered most of the original
gain on each model. On [fresh seeds](TINYSTORIES.md#smaller-fit-results)
the smaller fits beat all three controls on both corpora under both
scorers at matched generation time. [Replacing the labels with Qwen
preferences](TINYSTORIES.md#preference-prediction-results) worsened
both losses on both corpora. In the [reader study](TINYSTORIES.md#reader-study-results),
the unscaled GPT-2 fit missed the prespecified threshold for a useful gain.

**How much will refinement help?** In an [exploratory replay](TINYSTORIES.md#is-the-direction-of-improvement-enough)
on 33,280 previously evaluated drafts, training on the size of the
loss reduction beat training on a yes/no improvement label in all
eight comparisons. With 4,096 training pairs, the additional Pythia
loss reduction was 0.02281 nats/token on TinyStories and 0.00843 on
LM1B small. Each rule refined eight of sixteen drafts.

An [offline correction](TINYSTORIES.md#can-the-small-selector-guide-a-medium-refit)
showed no clear improvement when refitting on LM1B medium.
[Reproduce the transfer estimates](reproduction/README.md#lm1b-medium-transfer).

In the [fresh-seed repeat](TINYSTORIES.md#transfer-repeat-results),
sending the highest-entropy half of each batch from level eight to a mean pass at
twelve reduced GPT-2 loss on released TinyStories by 0.03118 nats/token
versus random allocation and 0.01401 versus the calibrated fixed mixture.
The time differences were below 0.3%. LM1B failed both comparisons.
Level nine again beat random but lost to the mixture on both models.

Refining the most uncertain half of a batch reduced mean GPT-2 loss
relative to random selection in [two timing sessions](TINYSTORIES.md#conditional-execution-results).
The [repeat](TINYSTORIES.md#repeat-results) had a smaller gain and its
95% interval included zero. On 8,192 fresh drafts, [selective level nine](TINYSTORIES.md#level-nine-results)
reduced loss by 0.00495 nats/token versus random selection and 0.00672
versus a calibrated mixture of fixed settings, using less than 1% extra
time in each comparison. It repeated more words than selective level
twelve. Direct eight remains the speed default.

On [two released models](TINYSTORIES.md#transfer-pilot-results) without
our learned edits, the same rule beat expected random allocation by
0.00979 nats/token on TinyStories and 0.00784 on LM1B small. This pilot
computed all branches. In [timed generation](TINYSTORIES.md#transfer-timing-results)
on 8,192 fresh drafts per corpus, entropy beat random by 0.00653 and
0.00432 but lost to a mix of direct eight and mean twelve by 0.01636
and 0.05628 at nearly identical time. The fixed-budget advantage on
the edited model did not transfer.

</details>

<details>
<summary>Run earlier GPU studies, experimental decoding options and offline tests</summary>

### Reproduce the GPU studies

The [main replication](reproduction/README.md#regenerating-measurements-on-gpus)
uses public checkpoints. Some earlier experiments below require private
weights. Use the dependencies in `requirements.txt` for these studies.

To try the [scaled mean pass](TINYSTORIES.md#where-do-repeated-words-enter)
with the public checkpoint, append `--depth 8 --mean12-scale 1.1298460161182238`
to the benchmark command. Use `--depth 8 --mean12-scale 1` as the control
with the same seeds. The scale multiplies a single final residual before
decoding. It was estimated on TinyStories and remains experimental.

1. [Train the neighbor predictor](kaggle/coupling.py) and [parallel editor](kaggle/edits.py) using the procedures in the [research log](TINYSTORIES.md#can-neighboring-concept-choices-improve-generation). Exact replay requires the original private checkpoints. The loaders verify their hashes in [coupling.py](kaggle/coupling.py) and [verify_edits.py](kaggle/verify_edits.py).
2. Run `python kaggle/package_tinystories.py --diversity` to build a private dual-T4 script. Packaging does not submit a job. The supplied metadata references the original private Kaggle inputs. Other accounts need their own input references and verified checkpoint hashes.
3. After running the job, extract each worker archive into its own `worker0/` or `worker1/` directory under a fresh run folder. Run `python tests/check_diversity.py <run-folder>` to audit and pool the results.

For the conditional refinement studies, replace `--diversity` with
`--routing`, `--routing-repeat` or `--level9`. Use
`python tests/check_routing.py <run-folder>` for those archives.
The CPU model checks in `python tests/check_routing.py` require the
verified predictor and editor weights.

The [transfer pilot](TINYSTORIES.md#frozen-transfer-pilot) uses only
public checkpoints. Run `python tests/check_transfer.py` for the offline
architecture checks, then build with `python kaggle/package_tinystories.py --transfer`.
Audit the extracted outputs with `python tests/check_transfer.py <run-folder>`.
For the timed study, build with `python kaggle/package_tinystories.py --transfer-timing`
and audit with `python tests/check_transfer_timing.py <run-folder>`.
Build the [fresh-seed repeat](TINYSTORIES.md#transfer-timing-repeat)
with `python kaggle/package_tinystories.py --transfer-repeat` and audit
with `python tests/check_transfer_timing.py <run-folder> --repeat`.
The repeat report keeps the original eight-policy result in `passed`
and the full-resolution test in `level12_passed`. Keep all three runs
in separate directories. They use only public checkpoints.

The [gain prediction study](TINYSTORIES.md#predicting-the-benefit-of-refinement)
fits a separate linear selector on each corpus. Build it with
`python kaggle/package_tinystories.py --transfer-gain` and audit the
extracted workers with `python tests/check_transfer_timing.py <run-folder> --gain`.
The evaluator refits the predictor and checks the timed decisions.

Run `python tests/check_codec.py` on CPU to [compare reconstruction
and generation](TINYSTORIES.md#where-do-repeated-words-enter) with
public checkpoints. To replay the [compact selector](TINYSTORIES.md#compact-selector-replay),
run `python tests/check_compact.py results/tinystories` with the three
local archives described in the log. For new fits, use
`gain.features(z, entropy, compact=True)` and
`gain.fit(x, direct, refined, latent_penalty=4.)`. The predictor infers
the feature set from the coefficient count. The default and the
frozen reader fit still use all 1,153 features.

Run `python tests/check_rescore.py <gain-folder>` for the GPT-2 replay,
including the smaller local fits. For [independent scoring](TINYSTORIES.md#independent-scoring-and-cross-corpus-selection),
build with `python kaggle/package_tinystories.py --rescore` and point
`kernel_sources` to your completed gain job. Keep the two new worker ZIPs
in a separate folder. Run `python tests/check_rescore.py <gain-folder> <score-folder>`.
The audit uses the extracted gain workers and the original gain analysis.

With the project dependencies installed, run `python tests/check_xsum.py`
and `python tests/check_xsum_timing.py` to check generation and analysis
offline with synthetic inputs.

</details>

## Attribution and access

The repository includes selected summaries and review samples. Full worker archives, generated bundles, model weights, and local viewers stay outside Git.

The [upstream runtime](runtime/) comes from [HazyResearch NCM at af2cf6f](https://github.com/HazyResearch/ncm/tree/af2cf6f63d4b4a1f8b0906a16388d6753f240992) under its [MIT license](runtime/LICENSE). Local changes support early exit and preserve FP32 in the first learned upsampler to prevent overflow. Model and dataset terms apply separately. The SNCM loader downloads and verifies the authors' pinned training bundle before importing inference code.
