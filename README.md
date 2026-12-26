# TinyStories NCM

**Which drafts benefit enough from another generation pass to justify its cost?**
We study [HazyResearch Next Concept Models](https://github.com/HazyResearch/ncm)
on TinyStories, LM1B and XSum. A linear predictor scores each draft before
text decoding. The generator spends the extra computation on eight of
sixteen drafts and decodes the batch once.

[Reproduce on CPU](reproduction/README.md) · [Research log](TINYSTORIES.md) · [Research plan](JMLR_PLAN.md) · [Earlier speed comparisons](TINYSTORIES_REPORT.md)

## When does selection pay for itself?

On **16,640 held-out drafts** across TinyStories and LM1B small, the
[local selectors](TINYSTORIES.md#smaller-fit-results) reduced passage loss
against random selection, entropy and calibrated fixed schedules at
matched generation time. Each fit used 4,096 training pairs. GPT-2
provided the labels. Pythia independently confirmed the direction of
all six comparisons. Trigram diversity declined slightly relative to
entropy. Reader preference for the learned rule remains open.

**How much will refinement help?** In an [exploratory replay](TINYSTORIES.md#is-the-direction-of-improvement-enough)
on 33,280 previously evaluated drafts, training on the size of the
loss reduction beat training on a yes/no improvement label in all
eight comparisons. With 4,096 training pairs, the additional Pythia
loss reduction was 0.02281 nats/token on TinyStories and 0.00843 on
LM1B small. Each rule refined eight of sixteen drafts.

A fixed schedule could refine about **53%** of batches in the same
time. Our [break-even analysis](TINYSTORIES.md#when-does-selection-pay-for-itself)
estimates that it would need **55–56%** to match the local selectors'
loss. Moving the selector between corpora erased this advantage.

![The local selectors cross the fixed schedule at 55–56% refinement, above the 53% time budget. Transferred selectors cross at 48–51%.](reproduction/break_even.png)

Reproduce both tables from public numeric measurements with Python and
NumPy. No GPU or model downloads are required.

```sh
python -I reproduction/main_table.py --check
python reproduction/break_even.py --check
```

## XSum summarization

In the [CPU rehearsal](TINYSTORIES.md#xsum-cpu-rehearsal), all **288
routed summaries** matched their intended seven- or nine-level outputs
token for token. A selector fitted on 32 articles scored **32.19 ROUGE-L**
on 64 other development articles, below entropy (32.76) and random
selection (33.17). The [GPU comparison](TINYSTORIES.md#xsum-comparison-protocol)
uses 4,096 training pairs, 6,048 reserved articles and measured T4
latency. These are internal splits of the released XSum test data.
We submitted the run on December 26. Results await an audit.

With the project dependencies installed, run `python tests/check_xsum.py`
and `python tests/check_xsum_timing.py` to check generation and analysis
offline with synthetic inputs.

## Earlier experiments and transfer

The [learned selector](TINYSTORIES.md#gain-prediction-results) beat random
selection, entropy and a calibrated mixture of fixed policies on both
released models. At nearly the same generation time as the mixture, it
reduced GPT-2 loss by **0.02443 nats/token on TinyStories** and **0.01660
on LM1B small**. Each model had its own fit and 8,320 held-out drafts.
GPT-2 supplied both the training labels and the test metric. Word-trigram
diversity was slightly lower than with entropy on both datasets.

**[Pythia-410M](TINYSTORIES.md#pythia-results) also favored the local
selector in all six comparisons.** Rescoring the same texts with this
independent model gave gains of 0.01924 nats/token on TinyStories and
0.01959 on LM1B against the frozen mixture. The TinyStories selector
won only 50.09% of passages where it differed from entropy. Reader
preference remains unknown.

**Transfer failed between TinyStories and LM1B small.** In a
[replay on the same drafts](TINYSTORIES.md#cross-corpus-results), moving
the LM1B fit to TinyStories increased GPT-2 loss by 0.02829 relative to
the fixed mixture. In the opposite direction the increase was 0.00865.
Using only 4,096 local training pairs recovered most of the original
gain on each model. On [fresh seeds](TINYSTORIES.md#smaller-fit-results)
the smaller fits beat all three controls on both corpora under both
scorers at matched generation time. [Replacing the labels with Qwen
preferences](TINYSTORIES.md#preference-prediction-results) worsened
both losses on both corpora. The blinded reader pilot tested an earlier
entropy rule. The learned selector still needs a human comparison.

**Transfer worked from LM1B small to [LM1B medium](TINYSTORIES.md#lm1b-medium-results).**
On 7,040 held-out drafts the frozen small selector beat random allocation
in expectation under both scorers. It also beat its time-matched fixed
mixture in a secondary comparison. The full study missed its joint
criterion because the extra benefit of refitting on medium was uncertain
under GPT-2. [Reproduce the estimates](reproduction/README.md#lm1b-medium-transfer).
An [offline correction](TINYSTORIES.md#can-the-small-selector-guide-a-medium-refit)
showed no clear improvement. A [second GPU study](TINYSTORIES.md#lm1b-medium-training-size-protocol)
submitted December 26 tests the effect of training on four times as
many pairs on 15,360 fresh drafts.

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

## Results from the temperature sweep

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

## Run a small benchmark

Use Python 3.11 or newer in a virtual environment. Select a PyTorch build appropriate for your hardware. The first benchmark downloads pinned public checkpoints and validation data into `.cache/`. CPU execution is supported.

```sh
python -m pip install -r requirements.txt
python tests/check_tinystories.py
python kaggle/tinystories.py --out results/tinystories/local --samples 4 --batch 4 --seeds 42 0 1
python tests/check_tinystories.py results/tinystories/local
```

Choose a fresh output directory for each run. This small benchmark exercises the original hierarchy and GPT-Neo. The edited variants need additional checkpoints.

To try the [scaled mean pass](TINYSTORIES.md#where-do-repeated-words-enter)
with the public checkpoint, append `--depth 8 --mean12-scale 1.1298460161182238`
to the benchmark command. Use `--depth 8 --mean12-scale 1` as the control
with the same seeds. The scale multiplies a single final residual before
decoding. It was estimated on TinyStories and remains experimental.

## Reproduce the GPU studies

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

The repository includes selected summaries and review samples. Full worker archives, generated bundles, model weights, and local viewers stay outside Git.

The [upstream runtime](runtime/) comes from [HazyResearch NCM at af2cf6f](https://github.com/HazyResearch/ncm/tree/af2cf6f63d4b4a1f8b0906a16388d6753f240992) under its [MIT license](runtime/LICENSE). Local changes support early exit and preserve FP32 in the first learned upsampler to prevent overflow. Model and dataset terms apply separately. The SNCM loader downloads and verifies the authors' pinned training bundle before importing inference code.
