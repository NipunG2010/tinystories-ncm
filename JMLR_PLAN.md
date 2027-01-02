# When Does Selective Refinement Pay in Next-Concept Models?

Research plan, January 2, 2027. These are proposed experiments and
internal decision criteria. JMLR sets no specific speed, dataset count
or benchmark threshold.

## Submission progress

Each of these ten milestones counts for 10 percentage points. This is an
internal checklist. The items differ in effort and the score says nothing
about the likelihood of acceptance. An audited negative result counts as
completed work and may narrow the paper's claim.

- [x] Define the research question, compare prior work and close the [memory study](TINYSTORIES.md#memory-results).
- [x] Verify shared drafts and evaluate the selection rule on [held-out data](TINYSTORIES.md#adaptive-refinement-pilot).
- [x] Time actual conditional generation on the edited model, including the [failed repeat](TINYSTORIES.md#repeat-results) and [level-nine controls](TINYSTORIES.md#level-nine-results).
- [x] Test the frozen rule on [two public checkpoints](TINYSTORIES.md#transfer-pilot-results) without learned edits.
- [x] Audit and report the [timed transfer study](TINYSTORIES.md#transfer-timing-results) against random and calibrated fixed policies.
- [x] Independently [replicate the timing comparison](TINYSTORIES.md#transfer-repeat-results) on fresh seeds, including diversity and sensitivity to the time budget.
- [x] Complete the [blinded reader pilot](TINYSTORIES.md#blinded-reader-pilot) and use observed disagreement to [size the main study](#sizing-the-confirmatory-study).
- [x] Lock and run the [confirmatory reader study](TINYSTORIES.md#reader-study-results) and report its uncertainty and limitations.
- [x] Reproduce the [main table](TINYSTORIES.md#smaller-fit-results) from a clean checkout with [accessible inputs and instructions](reproduction/README.md).
- [ ] Finish the [manuscript and submission materials](#manuscript-and-submission) and check them against the JMLR author instructions.

## Claim to test

When does ranking drafts lower external scorer loss relative to the
best measured schedule at the same mean generation time? The strongest
existing evidence is for 12/16 under FP32 eager execution. The joint
three-budget test failed. The [retrospective margins](TINYSTORIES.md#timing-sensitivity-after-review)
are small enough for changes in precision or batch width to reverse
the answer. The [FP16 experiment](TINYSTORIES.md#optimized-allocation-results)
reversed the result against a broader menu that includes a cheaper learned
ranking. The [independent batch-32 test](TINYSTORIES.md#batch-32-session-2)
found that the cheaper rule reduced loss against mixtures at matched
time but missed the joint criterion against executed schedules.
Keep execution, editing and training as separate studies.

**Execution and early exit.** [Graph replay](TINYSTORIES.md#replay-results-december-20)
raised throughput by 19.2% while preserving the measured outputs.
Skipping the final mean pass raised throughput by 45.1% and 37.3%
in two sessions and increased repetition in both.
In the [calibration comparison](TINYSTORIES.md#calibration-results)
the uncalibrated direct system generated 2.11 times as many words per
second as the original graph sampler, with lower word-triple diversity.
No human study compared those two systems.
The [matched depth experiment](TINYSTORIES.md#eight-versus-twelve-levels)
isolated the effect of stopping at eight levels instead of twelve in
the edited system. Throughput rose 2.226×, but GPT-2 perplexity and
repetition exceeded the planned tolerances. No eight-level temperature
schedule qualified on calibration. Keep the earlier 2.11× figure
attributed to the full systems. The [three-depth follow-up](TINYSTORIES.md#three-depth-results)
found 1.789× throughput at nine levels, with repetition the only failed
check. Test any change to long runs on new seeds. The unstarted
[continuity rating pilot](READER_RATINGS.md) and further reader
recruitment are deferred. The [judge pilot](#model-judge-pilot)
found strong detection of controlled changes and uneven severity agreement.

**Established so far.** A selector fitted separately on 4,096 paired
drafts per checkpoint reduced average passage loss against random
selection, entropy and a calibrated mixture of fixed policies. The
[replication](TINYSTORIES.md#smaller-fit-results) passed all 12 comparisons
across TinyStories and LM1B small under GPT-2 and Pythia. GPT-2 supplied
the training labels. Both models lost some diversity relative to entropy.
On [LM1B medium](TINYSTORIES.md#lm1b-medium-results), even the frozen
small-model selector beat its time-matched fixed mixture on both
scorers. Refitting on 4,096 pairs was inconclusive under GPT-2.
A [16,384-pair fit](TINYSTORIES.md#lm1b-medium-training-size-results)
beat both smaller fits on fresh drafts. On [XSum](TINYSTORIES.md#xsum-results),
selecting for predicted ROUGE-L improvement beat all three controls
at matched time on an internal split.
In a separate experiment, the 16,384-pair fits [failed to transfer
unchanged](TINYSTORIES.md#cross-corpus-results). The [reader pilot](TINYSTORIES.md#blinded-reader-pilot)
tested an earlier entropy rule and found no clear preference.

**Historical reader result, outside the primary analysis.** The [planned study](TINYSTORIES.md#reader-study-results)
found no clear continuity advantage over random refinement. The primary
95% interval included parity and excluded the target gain of 2.50 points.
Keep the claim to predictability and summary overlap at matched time.
The [post hoc repeat analysis](TINYSTORIES.md#counting-repeats-and-affected-passages)
found fewer repeated pairs but more passages with a repeat. A future
reader test could measure the size of a repair on each branch. The decision
to set aside this binary endpoint came after seeing the results. Keep
the outcome and timing of that decision visible in the study record.
No votes enter judge calibration, model selection or the new analysis.

**Budget result.** On [20,480 fresh drafts](TINYSTORIES.md#refinement-budget-results),
the largest advantage over fixed schedules occurred at 12 of 16 rows
as predicted. Five of 48 comparisons were inconclusive, all against
the control that could mix refinement budgets across batches.
Only 12 of 16 cleared every comparison on both checkpoints.

**Scheduling result.** [Alternating between zero and twelve refinements](TINYSTORIES.md#scheduled-refinement-results)
reduced loss relative to always refining eight at matched mean time.
Both tail latency checks passed. The comparison with the expanded
TinyStories control was inconclusive under both scorers, so the joint
test failed.

**Decoder result.** On [30,720 new drafts](TINYSTORIES.md#selector-and-decoder-results),
penalty-only decoding passed the diversity, repeat, loss retention and
timing criteria. Both the selector comparison and the joint control test
fell short under Pythia. Further reader studies are on hold.

**Training scale.** The [two-T4 pilot](TINYSTORIES.md#two-t4-training-results)
passed the checkpoint and training audit for both sizes. At equal
update counts, 2B finished 0.04582 nats per concept target below 1B
and took 76% longer. At similar elapsed times 1B had lower loss.
This feasibility study adds no evidence about generated text.

**Training objective.** In the [paired 1B continuation](TINYSTORIES.md#level-weighting-results),
equal weighting across levels increased first-80 loss by 0.0238 nats
per code and GPT-2 loss by 0.0816 nats per scored token. Both arms
missed the coverage floor. Keep per-code training. To test where errors
propagate, compare sampled prefixes and suffixes from the continued
and released generators under the same codec and root draws.

**Open questions.** How does the [contextual decoder](TINYSTORIES.md#contextual-decoder-gpu-results)
affect story continuity and wording? Factual accuracy, speedups at matched quality and
architectural superiority over GPT-Neo or SNCM remain unresolved.

## Research roadmap

### Path to a submission draft

1. Close the queued XSum comparison. Audit both workers and the shared
   fit. Report the two control menus separately, including any failures.
2. Use calibration data to predict the time margin for latent 12/16
   versus the 55 alternatives on each checkpoint. Freeze the forecasts,
   schedule weights, uncertainty method and decision criteria before
   opening fresh test batches. Include an inconclusive outcome when
   timing uncertainty spans the predicted advantage.
3. Execute those schedules in independent sessions. Swap the checkpoint
   assignments across the two T4s. Compare predicted and observed margins,
   fixed-count gains, tail latency, repetition and diversity. The earlier
   2% time screen alone cannot resolve the [sub-millisecond margins](TINYSTORIES.md#does-the-ranking-help-at-exactly-twelve).
   Retain the original decisions for completed experiments.
4. Keep the main claim specific to NCM and external scores. A second
   architecture, another GPU class and reader-visible gains each need
   separate evidence before extending that claim.
5. In parallel, verify the reader records and reporting permissions,
   citations, authorship and disclosures. Rebuild the public analyses,
   revise the manuscript, then use the final review before submission.

### Next experiments

**January 2 priorities.** Keep the frozen revised nine-level system
after the [paired decoder audit](TINYSTORIES.md#paired-decoder-results).
Pause additional decoder fits and judge packets. The 3.5× throughput
target belongs to the systems comparison. It provides no timing
evidence for the unedited selector. Preserve existing notebook protocols.

1. **CPU calibration completed December 31.** The [15-rule replay](TINYSTORIES.md#ranking-controls-for-optimized-execution)
   selected latent-only ridge penalties 4 on TinyStories and 1 on LM1B
   small. Freeze these controls for fresh drafts. Keep the original
   selector primary and the separately tuned full fits exploratory.
2. **FP16 all-width comparison audited January 1.** The
   [full selector lost](TINYSTORIES.md#optimized-allocation-results)
   at 12/16 and 8/16 on both checkpoints and scorers. The calibrated
   schedules mostly used the latent-only selector. Its advantage over
   37 alternatives without trained rankings is exploratory.
3. **Batch-32 replication audited January 2.** The full predictor lost
   against 100 controls twice. Latent 24 against 69 untrained controls
   passed [session 1](TINYSTORIES.md#batch-32-session-1) and missed
   [session 2](TINYSTORIES.md#batch-32-session-2) on the executed
   schedule intervals. The matched-time and matched-loss comparisons
   passed in both. Keep fixed-component resampling exploratory.
   Withholding positive credit on drafts with more repeats left little
   LM1B gain in either session. In a [CPU replay](TINYSTORIES.md#can-a-repetition-penalty-improve-ranking)
   an incidence reward increased total repeated pairs and GPT-2 loss on
   TinyStories. A follow-up that guarded both incidence and counts
   selected zero penalty on both checkpoints. Keep the original ranking
   for the planned runs. Require evidence on both repeat measures and
   diversity before spending GPU time on a replacement.
4. **Width forecast audited January 2.** The [CPU replay](TINYSTORIES.md#predicting-the-refinement-budget)
   tied a fixed three-quarter rule at batch 16. At batch 32 all four
   forecasts correctly advised against the full selector. The predicted
   widths improved on 24 in point estimates, but both TinyStories
   intervals in session 2 included zero. A positive use decision remains
   untested.
5. **Check scope.** The [XSum overlap audit](TINYSTORIES.md#xsum-near-duplicate-audit)
   retained a positive gain under both screens. In the [ranking replay](TINYSTORIES.md#xsum-ranking-direction),
   neither 8 nor 12 showed a clear gain over the best mixture at equal
   mean refinement count. Time both the original 34-control and expanded
   79-control [subset schedules](TINYSTORIES.md#xsum-subset-schedules).
   The GPU comparison remains open.
   The [TinyStories replay](TINYSTORIES.md#matching-tinystories-diversity-and-time)
   retained the advantage under a tighter time limit alone. Requiring
   at least the entropy baseline's lexical diversity removed evidence
   of an advantage. Preserve that comparison in the paper.
   Defer further readers until oversight and consent
   records are verified. A new continuity claim needs isolated graded
   ratings against the strongest timed schedule.
6. **Before submission.** Verify reader provenance, instructions, compensation
   and oversight status. Inventory public reconstruction versus private
   artifacts, pin dependencies, verify related work and finalize disclosures.
   Keep negative studies and exploratory analyses identifiable.

### Two-T4 execution order

Use free T4 sessions first. The two batch-32 archives passed the joint
audit, including the check for reused draft batches.
The [same-panel FP16 reanalysis](TINYSTORIES.md#which-controls-changed-the-fp16-result)
finds that adding the latent alternative changes the sign on LM1B small.
The [fresh batch-16 test](TINYSTORIES.md#adaptive-width-results)
passed the full latent criterion only on TinyStories. Neither checkpoint
passed with variable counts. Retain fixed 12/16 as a reference for
future work. The next test concerns conditional generation on XSum.
These are maximum session lengths, including setup.

| Notebook | Limit | Frozen comparison |
|---|---:|---|
| NCM-adaptive-v1-T4x2.ipynb | 10 h | Adaptive count against 56 static alternatives, separately latent 12/16 against 37 untrained policies |
| NCM-xsum-subsets-v1-T4x2.ipynb | 9 h | XSum gain at 8 and 12 against executed 34- and 79-control mixtures |

Build both with `python kaggle/package_allocation.py` from the private
checkout containing the original fit data. The files go in
`results/tinystories/allocation-kit`. Use a fresh private T4×2 notebook
with Internet enabled, no attached inputs. Retain private ZIPs and
logs. Run the [CPU rehearsal](tests/check_allocation.py) and
`python -I tests/check_xsum.py` before launch. For the returned outputs use

```sh
python -I tests/audit_spark.py adaptive-v1.zip
python -I tests/audit_xsum_subsets.py xsum-subsets-v1.zip
```

The adaptive session uses one card per checkpoint and separate draft
seeds from the [Spark protocol](SPARK.md). Add 100,000 to its generation
seed ranges. Freeze nine rotations (531 test batches, 8,496 drafts per
checkpoint). The two comparisons have separate joint screens using the
same acceptance criteria as the Spark study. Report p95 and repetition
even if the screens pass. No same-quality speed claim follows. XSum
keeps the [historical split](TINYSTORIES.md#xsum-subset-schedules).
Report both time ratios, the per-device ROUGE-L changes and the pooled
stratified 95% interval. Keep partial outputs diagnostic only.

The remaining XSum job uses up to nine hours. Retain the original
bootstrap for both decisions. As a secondary check, also resample
within executed schedule components at their fixed counts. Report
both intervals and each component's frequency and mean contrast.
If time overhead absorbs the gain, profile routing.
If loss improves, test diversity and repetition constraints before
scaling. A second architecture first needs reproducible paired
continuations, a rights-cleared checkpoint and a CPU validation.
The XSum CPU rehearsal verified execution on one development batch
per phase. We submitted the private XSum run on January 2. Its GPU
results are pending. The adaptive audit and fixed-count sensitivity
are complete. On LM1B the estimated benefit of assigning counts to
batches was smaller than the gap between randomly assigning those
counts and the best static mixture at the adaptive policy's time.
Profile dispatch separately before attributing this gap to overhead.

The [fixed-count replay](TINYSTORIES.md#does-the-ranking-help-at-exactly-twelve)
separates ranking from execution time. At twelve, latent beat entropy
and random selection on both checkpoints under the repetition check.
Only LM1B retained a clear raw loss advantage over mixtures of 55
alternatives at matched time. Before another allocation run, freeze
the candidate and control menu, including the retuned full predictor.
Use separate calibration and fresh test batches. Compare the same
count and the executed time-constrained schedule separately. Report
timing drift, tail latency, diversity, both repeat measures and the
existing no-credit sensitivity. Treat a control chosen from test
means as a diagnostic. Do not use it to replace the executed test.

### Additional hardware and transfer

If a separate GPU class is available, start with one six-hour session. The [single-GPU protocol](SPARK.md)
uses a fresh test of the [adaptive-width rule](TINYSTORIES.md#adaptive-width-on-a-single-gpu)
and a separate replication of latent 12/16. Keep batch-32 Kaggle
sessions independent. Audit the first hardware run before committing
more hours. If dispatch consumes the projected margin, isolate timing
overhead and report the failure before revising the policy.

For a larger allocation, budget three more six-hour sessions conditionally.
Use the second for an independent repeat with fresh seeds, the third
to measure a second model family with two valid continuations and
matched compute, and the fourth to test the frozen rule on held-out
examples. Prepare and validate the second model's adapter before its
reservation. Keep factuality, diversity and reader outcomes separate
from external scorer loss. These are planning estimates only.

### Separate systems and training work

Can an NCM decide when to spend more computation and still deliver
coherent text at least 3.5 times as fast as cached GPT-Neo? Separate
the cost of the hierarchy from editing, runtime optimizations and the
choice of reference model. These studies extend the evidence behind
the paper. Queue status does not advance the submission checklist.

| Order | Test | What would change the conclusion |
|---|---|---|
| 1 | [Same-session comparison](TINYSTORIES.md#six-system-results) on two T4s | Audited December 30. Revised nine cleared the speed floor at 4.565× cached GPT-Neo and passed the depth margins against edited twelve. Both stretch goals remained unmet. |
| 2 | Two 4B training experiments on separate eight-chip TPU sessions | First compare [recomputed versus original targets](TINYSTORIES.md#can-six-predictions-replace-eleven) on a fixed short path. Then test whether one generator can support two exits from the same prefix. Compare training arms only within each session at equal updates. |
| 3 | Predict which stories benefit from extra levels | Estimate the benefit from prefix features alone. Lock the budget and prediction before scoring held-out generations. Compare against random allocation, entropy and the best calibrated fixed mixture. Include routing and batching costs in any speed claim. |
| 4 | [Validate model judges](#model-judge-pilot) | Pilot and [six-system comparison](TINYSTORIES.md#six-system-judge-results) audited. Test sensitivity to local repairs separately. Keep TPU results separate. |
| 5 | Test transfer and explain failures | Predict the best budget from calibration costs and expected gains on a new checkpoint before the test. Report frozen transfer separately from refitting. Test speaker, object and role retention on held-out exchanges before adding persistent entity state. For XSum, check factual support separately from overlap. |

Report both words per second and single-request latency. A useful
system should clear the speed floor without trading away coverage,
variety or continuity. Track GPT-2 perplexity ≤14.5 and pooled
Distinct-3 ≥55% on the fixed 8,192-story panel as stretch goals.
Report scorer disagreement and affected passages alongside repeated
pair counts. Even a pass on every automatic measure leaves reader
quality open. Do not infer an architecture advantage from differently
trained checkpoints.

**Original compute allocation.** The six-system comparison is complete.
Use one v5e-8 session at a time, up to 11¼ hours for Six Step and
8¼ hours for [Dual Exit](TINYSTORIES.md#two-exits-from-a-shared-prefix).
These are runtime caps. Recheck free quota before the second job.
Use [Colab](https://colab.research.google.com/github/NipunG2010/tinystories-ncm/blob/main/colab/dual_exit.ipynb)
for a 90-minute training budget per available single T4 or v5e-1.
Evaluate both exits at matched updates within each run. Compare
devices only at a common recorded update.

**[Colab T4 result](TINYSTORIES.md#colab-dual-exit-results), December 30.**
At 2,048 paired updates, mixed training lowered final-stage loss by 39.5%
on the short path and raised it by 2.2% on the full path. Prioritize
testing whether the benefit survives when earlier codes come from the
generator. Keep the 4B evaluation and its decision criteria unchanged.

### Model judge pilot

**December 30, before any judge responses.** The goal is to measure
whether a judge detects specific changes in severity. Single out
character or speaker errors, objects, causality, time, grammar, accidental
repetition and plot continuity. Use the same four severity levels
(0–3) with short, exact supporting quotations. Treat each excerpt
independently and ignore truncation at the end.

Each of three model families receives the same 96 assignments in 12
separate contexts. Randomize order and opaque identifiers independently.
Keep variants and hidden repeats in different contexts. Record model,
version, date, settings, refusals and malformed output. Retain first
responses. No reader forms, votes or identifiers enter the packets.

* Sample six distinct blocks per T4 and one row per block from the
  [depth audit](TINYSTORIES.md#three-depth-results). Keep all three
  depths, including a naturally identical pair, for 36 outputs.
* Use 12 more drafts from the archived generation experiment where
  learned and random selection differed. Exclude the previously shown
  pairs and their texts. Sample three distinct batches per device and
  per policy that refined the draft. Score both versions for 24 outputs.
  These conditional examples cannot estimate overall policy preference.
* Include two clean and two altered stories per dimension, matched within
  14 pairs. Repeat eight generated excerpts under fresh IDs. These short
  controls test simple errors and may be easier than natural text.

Use [the checker](tests/score_judges.py) on the private pilot directory
with `--responses <folder>`. Report targeted severity increases out of 14,
clean stories flagged, exact repeat agreement and pairwise absolute score
differences by field. Inspect whether quotations support each claim.
String matching alone cannot establish that. Keep all judges visible.
This pilot is too small to rank generators or establish human preference.

**After the [December 30 audit](TINYSTORIES.md#model-evaluation-pilot).**
All three judges detected all 14 alterations. Exact repeat agreement
ranged from 5/8 to 6/8. A binary substantial-error flag was stable on
repeats but unanimous for both versions in 8 of 10 complete allocation
pairs. Keep all three judges. For the next calibration, vary one local
error while holding a second substantial error fixed. Include unchanged
pairs and meaning-preserving rewrites. Blind the order, reverse it in
fresh contexts, and ask which errors disappeared, persisted or appeared,
with quotations and an explicit tie or uncertain option. Measure false
repairs, missed repairs and order sensitivity before using paired judgments.
Reserve this comparison for versions of the same draft.

Before the main evaluation, lock fresh controls, model versions, prompts,
handling of missing scores, sample size, margins and uncertainty analysis.
Use the audited [six systems](TINYSTORIES.md#same-session-systems-test)
for a comparison against cached GPT-Neo at measured throughput. Compare
unconditional samples as distributions, since equal seeds across
architectures do not imply identical stories. Evaluate TPU training
arms separately within each audited session at matched updates. Require
actual decoded excerpts for story judgments. Code losses alone cannot
establish narrative quality.

### Six-system judge comparison

**December 30, before version 2 results.** Run an exploratory comparison
after both [worker archives](TINYSTORIES.md#same-session-systems-test)
pass the integrity audit. Include all six systems regardless of their
speed or perplexity. Sample one row per system per test block on each
card, giving 32 excerpts per system and 192 total. Use Python
`random.Random(2026123002)` with one `randrange(256)` per block in
worker then block order. Reuse each offset across systems. Retain
duplicates and short outputs, reporting empty generations separately.
Keep excerpts from the same block in separate contexts. Use the pilot
rubric, fresh IDs, independently shuffled packets and first responses
from the same three judge settings. Record any model changes.

Compare the revised nine-level system to cached GPT-Neo first, then show
all other contrasts to the same nine-level system. For each judge report
the mean number of fields rated 2 or 3 per excerpt (0–7, lower is better)
and the seven field rates. Average judges within excerpt before computing
the pooled difference. Report 95% percentile intervals over 10,000
resamples of aligned blocks within each card. Keep all three judge
reports visible. Exclude blocks with empty, missing or invalid ratings
on either side of each contrast, report coverage and bound sensitivity by
assigning missing scores both extremes. Never replace a story or retry a
rating. Check fresh controls and hidden repeats separately.

This small sample estimates the direction and precision of differences.
It cannot establish equivalence, human preference or a benchmark win.
The separate local-repair calibration above concerns versions of the
same draft and does not gate this distributional comparison.

**December 30, after the [systems audit](TINYSTORIES.md#six-system-results).**
The fixed draw yielded 192 nonempty excerpts with 162 distinct texts.
The nine-level variants matched exactly in 30 of 32 blocks. Keep all
duplicates and interpret differences on that contrast cautiously. Use
the full 8,192 excerpts per arm for the repetition comparison. Each
judge receives 29 fresh contexts of eight items, including 14 new
clean/altered pairs and 12 hidden repeats (two per system). The private
packets passed layout checks.

**December 30, after collection.** The [audit](TINYSTORIES.md#six-system-judge-results)
matched all 87 prompts and all 696 response IDs. Strict JSON parsing
left no complete three-judge contrasts. With the pilot's paste recovery,
revised nine averaged 0.333 more substantial error categories than
GPT-Neo per excerpt [0.042, 0.615]. The two unaffected judges alone
also favored GPT-Neo. Revised nine scored better than original NCM and
SNCM. Treat these estimates as exploratory. The clearest follow-up is
to test character tracking on fresh excerpts with a fixed latency budget.

### Where do character names change?

**December 30, before the T4 run.** The [character diagnostic](kaggle/characters.py)
uses the systems-v2 nine-level recipe. Continue each draft to twelve
levels, holding both edits and whole-run cleanup fixed. Compare the raw
decode, first edit, second edit and cleanup at both depths. Verify the
final tokens against standalone generation on each card's first batch.
No training or judge responses enter this diagnostic.

* Reuse the 1,024 validation openings from the semantics study. Include
  every eligible recurring-name substitution from its original rule.
  Encode both versions separately through levels 5, 7 and 9. Couple the
  remaining sampling draws across versions. The primary diagnostic is
  the change from raw to cleaned nine-level output after seven encoded
  levels in the fraction of pairs retaining the exact ordered sequence
  of listed names in **both** versions. Match whole words before EOS,
  allowing shifts from editing. Report gains and losses separately.
  Compare with twelve levels and show every cut and stage. Resample
  source pairs within card for a paired 95% interval (10,000 draws).
* Generate 512 fresh batches of 16 per card, 16,384 drafts in total.
  Count changes in the ordered name list between adjacent stages and
  between depths. Keep empty outputs and passages without listed names
  in the denominator. Report transitions from and to an empty list.
  Use the 16 names in `semantics.SWAP` throughout.

If most loss precedes editing, prioritize training the generator to
preserve identities. If edits remove correct names more often than they
restore them, test a constrained editor. A changed name in free text
has no known correct target. Neither diagnostic measures speaker or
pronoun correctness, reader preference or throughput. Reserve a fresh
timed and blinded comparison for any proposed fix.

### Paired decoder adaptation

**December 30, prepared before training.** Can additional supervision
for distinguishing names and pronouns improve reconstruction without
adding inference work? The [notebook](TINYSTORIES.md#paired-decoder-adaptation)
compares frozen nine-level decoding, ordinary decoder fine-tuning, and
fine-tuning with the additional loss. Each T4 fits both objectives on
the same sampled latents with the same update count. The two cards use
independent shuffles and suffix draws. Each fit uses the final weights
at the time budget. Report steps, skipped updates and elapsed time for
each card. Do not select checkpoints or hyperparameters on the test set.

The primary comparison is additional loss minus ordinary fine-tuning
on the proportion of 1,024 validation pairs retaining both ordered name
lists after six encoded levels, three sampled levels, two edits and
cleanup. A pair contains the original and a version with all occurrences
of one name changed. Keep sampling draws matched across versions. Omit
the earlier semantics panel, exclude exact original and modified test
windows from decoder training, and reuse the same panel on both cards.
Report paired 95% percentile intervals from 10,000 resamples of source
pairs separately for each fit. Report five and seven encoded levels,
raw decoding, pronoun sequences and the frozen arm as secondary checks.

On each card time 4,096 fresh attempts per system at batch 16, including
cached GPT-Neo. Rotate order across 16 blocks. Use 10,000 within-card
block resamples. Advance the candidate to blinded review only if both
replicas improve the primary point estimate, neither loses to the
frozen decoder on that endpoint, and both meet these engineering checks:
the lower 95% throughput ratio against GPT-Neo exceeds 3.5, the upper
GPT-2 perplexity ratio against frozen is at most 1.03, the lower
block Distinct-3 difference is at least −0.01, the upper space-repeat
rate difference is at most 0.0005, and score coverage is at least 99%.
Report uncertainty even when the point estimates qualify. Two fits on
the same stories do not double the effective test size. These checks
cannot establish a gain in narrative continuity.

**December 31 decision.** [Hold](TINYSTORIES.md#paired-decoder-results).
The candidate gained 3 and 2 pairs over ordinary fitting, with both
intervals spanning zero. Against frozen it lost 9 pairs and tied.
No further evaluation of these weights is scheduled.

### Completed work and submission

The remaining milestone covers the revised manuscript, evidence checks
and supporting materials. The new research priorities above precede submission.
Keep the reader result separate from the budget experiment. The
[weighted student](TINYSTORIES.md#repeat-weighted-distillation-results)
failed its repeat criterion and will stay out of the main comparison.

| Priority | Work | Estimated duration | Deliverable |
|---|---|---|---|
| 1 | Explain when selection helps and why transfer can fail | Audited December 27 | [Budget ordering passed, joint test failed](TINYSTORIES.md#refinement-budget-results) |
| 2 | Test conditional summarization on XSum | Audited December 26 | [Seven policies](TINYSTORIES.md#xsum-results) on overlap, time and source support |
| 3 | Complete blinded TinyStories evaluation | Audited December 27 | [49.33%, 95% interval 47.16–51.50%](TINYSTORIES.md#reader-study-results) against random selection |
| 4 | Test a larger generator | Audited December 25–26 | [LM1B small versus medium](TINYSTORIES.md#lm1b-medium-results) and [nested fits](TINYSTORIES.md#lm1b-medium-training-size-results) |
| 5 | Write and verify the paper | First draft, December 29 | Final author review, reproducibility checks and submission materials remain open |

### Explain when selection helps

For each draft let `g = direct loss − refined loss`. Positive values
favor refinement. If gains add across rows and each pass costs the same,
selecting exactly `k` of `n` rows maximizes expected gain by picking the
`k` largest conditional expected gains given the available draft features.
Exchanging a selected row for one with a larger expected gain improves
the objective by their difference. This argument assumes a fixed count.
It gives no guarantee about GPU latency or human preference.

Use the [paired archives](TINYSTORIES.md#gain-prediction-results) to
separate two effects. Write `p = k/n`, let `s` indicate selection, and
take means within a batch. The gain over expected random allocation is
`mean((s − p) × g)`. Against a mixture that refines a whole batch with
probability `q` independent of its contents and otherwise decodes it
directly, the expected advantage is
`mean((s − p) × g) − (q − p) × mean(g)`. The second term accounts for
the difference in refinement budgets at matched time. In the replication,
the selector refined 50% of drafts while the fixed mixture could refine
52.94% on TinyStories and 52.98% on LM1B.
Use this identity only for the same two branches. Compare other fixed
depths and any partial-batch discrepancies using measured outputs.

**December 25 [break-even analysis](TINYSTORIES.md#when-does-selection-pay-for-itself).**
For positive mean improvement the fixed schedule catches up at
`q* = mean(s × g) / mean(g)`. The local crossings were 55.18–55.84%
across checkpoints and scorers. The transferred rules crossed at
48.01–50.93%, below the local time budget. Allowing mixtures of all
seven fixed settings, extra cost of 4.27–5.41 ms per batch of 16 would
erase the local advantage at unchanged loss. These are retrospective
estimates conditional on the T4 sessions. For XSum use the full menu
of fixed depths and compare measured scores even if the mean benefit
of two extra levels is near zero.

**December 24 [archive analysis](TINYSTORIES.md#why-does-transfer-fail).**
The transferred rule picked a worse half than uniform random selection
on TinyStories. On LM1B it picked a better half, but the advantage was
smaller than the value of the extra passes the fixed mixture could
afford. Both sessions and both scorers gave this pattern. Reversing
the decisions, replacing feature normalization and averaging channels
all failed to beat the mixture. The local fits cleared it in all eight
comparisons. These are exploratory results from previously studied drafts.
Changing corpus and checkpoint together leaves their effects unresolved.

**December 25 [difficulty comparison](TINYSTORIES.md#should-the-hardest-drafts-get-another-pass).**
On 40,320 archived drafts, a selector trained to predict direct loss
identified high-loss passages on all three checkpoints. Giving those
passages priority beat expected random on TinyStories and lost on both
LM1B sizes. Training on the change in loss beat both orders of the
difficulty ranking under GPT-2 and Pythia. These exploratory comparisons
hold the number of refinements fixed. The direct-loss baseline requires
fewer training outputs and has no measured timing comparison.

**December 26 [binary target replay](TINYSTORIES.md#is-the-direction-of-improvement-enough).**
Across 33,280 archived drafts the gain predictor beat both a binary
ridge fit and uniform selection among known positive gains. All eight
paired lower bounds against each alternative cleared zero. These
comparisons reuse drafts and hold selection count fixed. Check whether
the pattern survives a task where more drafts get worse after refinement.

### Test summarization on XSum

**December 25 [development results](TINYSTORIES.md#xsum-development).**
The [released XSum configuration](https://github.com/HazyResearch/ncm/blob/af2cf6f63d4b4a1f8b0906a16388d6753f240992/config/eval/xsum.yaml)
uses nine levels and a 512-token source prefix. Verified the full
decoder and three independent early exits on the first CPU batch.
On 128 development articles, continuing from seven to nine raised
mean ROUGE-L from 29.39 to 31.28 but hurt 38 articles. Use seven
as the draft depth. The [split manifest](results/tinystories/xsum-dev/analysis.json)
reserves 4,096 fit, 896 calibration and 6,048 held-out articles.
These are disjoint subsets of the released test set. Limit any
claim to this internal experiment.

**December 25 [conditional generation check](TINYSTORIES.md#xsum-conditional-generation).**
Using 32 development rows for temporary ridge fits and 32 others for
verification, all 96 routed outputs matched their intended branches
across random, entropy and predicted gain. This checks the cached
seven-to-nine implementation.

**December 25 [CPU rehearsal](TINYSTORIES.md#xsum-cpu-rehearsal).**
All 288 routed summaries matched their selected branches. With 32 fit
examples, predicted gain scored 32.19 ROUGE-L on 64 development articles,
below entropy (32.76) and random selection in expectation (32.68).
The name check also flagged 40 of 64 references. Report source overlap
separately from factual accuracy. Retain the reserved study as planned.

**December 26 [audit](TINYSTORIES.md#xsum-results).** The larger fit
passed the [December 25 protocol](TINYSTORIES.md#xsum-comparison-protocol)
and the secondary difficulty comparison. The 6,048 test summaries
gained 0.235 ROUGE-L points over the fixed schedule (95% interval
0.171–0.300). All time ratios and lexical checks passed. No routed
tokens differed from the intended branches. Report the internal split
and the full-depth result alongside the selector. Reserve any claim
about factual accuracy for a separate evaluation.

### Test whether readers notice the difference

**Deferred December 30.** The protocols below describe the historical
work and possible future studies. No further recruitment is planned for
this submission. Disclose the earlier null result and its limitations
separately from the primary machine evaluation.

The [paper protocol](READER_STUDY.md) specifies the [prepared comparison](TINYSTORIES.md#fresh-reader-comparison)
of the original unscaled selector against time-matched random refinement.
The [December 27 audit](TINYSTORIES.md#reader-study-results) covered all
35 panels, 560 differing pairs and 1,680 judgments. The learned rule
scored 48.66% on differing texts and 49.33% overall. Neither interval
excluded 50%. Record the unusually high agreement, event recruitment
and limits of the collection records in the paper. Verify the ethics
and consent documentation, compensation terms and retention policy
against the coordinator's records before submission.

**Separate decoder pilot.** The [December 28 GPU audit](TINYSTORIES.md#contextual-decoder-gpu-results)
confirmed lower loss under both scorers and a 71.7% reduction in the
immediate repeat rate at 0.49% extra mean generation time. Word-triple
diversity fell. The [12-reader pilot](READER_PILOT_V2.md) tests wording and continuity
separately. Its packets are ready. It cannot replace the original
allocation result or support a claim about GPU speed.
The [full study protocol](DECODER_STUDY.md) specifies the continuity
test and separate wording analysis for 360 new adults. See the
[power calculation](DECODER_STUDY_PLAN.md) for sensitivity to agreement.
Review the pilot and resolve ethics, consent and collection arrangements
before full recruitment. Keep the original allocation result separate.

### Test a larger generator

**December 25 [audit](TINYSTORIES.md#lm1b-medium-results).** Five
of six primary lower bounds cleared zero. Both timing checks passed.
The joint prediction failed. The frozen small selector retained a
ranking advantage of 0.02312 GPT-2 and 0.02386 Pythia nats/token on
medium drafts. Refitting improved those rankings by 0.00218
(−0.00080 to 0.00512) and 0.00488 (0.00187 to 0.00788), respectively.
The local fit beat its calibrated mixture by 0.01510 and 0.01800.
In a secondary comparison the unchanged small selector beat its own
mixture by 0.01259 and 0.01277. Both selectors lost diversity relative
to entropy. [Reproduce these comparisons](reproduction/README.md#lm1b-medium-transfer).

**December 26 follow-up.** [Learning a correction](TINYSTORIES.md#can-the-small-selector-guide-a-medium-refit)
to the frozen small selector showed no clear advantage over the ordinary
local fit on the archived drafts. In the [fresh comparison](TINYSTORIES.md#lm1b-medium-training-size-results),
the 16,384-pair fit passed all ten loss comparisons and all timing
checks on 15,360 held-out drafts. It gained 0.00294 GPT-2 and 0.00347
Pythia nats/token over the nested 4,096-pair fit. Both corrections
remained inconclusive. Diversity and repetition still favor entropy.

The [December 25 protocol](TINYSTORIES.md#lm1b-small-to-medium) fixes
two independent 4,096-pair medium fits and 7,040 held-out drafts.
Extra training pairs are reserved for an exploratory learning curve.

Compare [LM1B small and medium](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/main/lm1b)
with a shared tokenizer. Measure peak memory on one T4 before scheduling
the full run. Hold decoding settings, training-pair count and batch size
constant across sizes. Compare the frozen small-model selector and a
fresh medium fit on the same medium drafts. Repeat the [matched-time
controls](TINYSTORIES.md#smaller-fit-and-blinded-model-comparison) within
each size, including both scorers, diversity and actual branch checks.
Report whether refitting restores any lost gain. Two checkpoints can
test robustness across sizes but cannot establish a scaling law.

**Prediction for fresh LM1B medium drafts.** With a shared tokenizer,
the frozen 4,096-pair small fit should retain a positive advantage over
expected random selection. Predict a larger ranking advantage for a
4,096-pair medium fit and a positive gain for that fit over its own
time-matched mixture. Evaluate these three contrasts separately under
GPT-2 and Pythia. Use paired whole-batch intervals and report each
failure, including a positive ranking effect that falls short of the
measured budget. Require positive lower 95% bounds on all six contrasts
for the joint prediction. Freeze seeds, sample size, timing and controls
before generating test drafts. A positive result would support transfer
within this model family. It would leave the cause of the cross-corpus
failure open.

### Manuscript and submission

The first draft starts from the released NCM and a cached next-token
baseline. It traces the effects of early exits, mean residuals, coupled
sampling, token editing and CUDA graph replay before introducing
selection. [Prior work](#1-establish-what-is-new-and-close-the-memory-study)
already predicts the value of extra computation. The allocation study
measures how much of that value survives the cost of grouping drafts.
The final experiments separate reader judgments, contextual decoding
and the cost of training larger generators.

The local review PDF built with the official style. The source archive
compiled independently with identical extracted text. Four figures and
two generated tables reproduced byte for byte from an isolated copy of
the recorded inputs. The final milestone remains open for author and
study documentation, final evidence checks and submission materials.

Use the [Manusights guide](https://manusights.com/blog/journal-of-machine-learning-research-submission-guide)
to check each claim against the evidence. The journal's [review criteria](https://jmlr.org/reviewer-guide.html)
govern our assessment of significance and scope.

| Finding | Evidence and alternative tested | Limit on the claim |
|---|---|---|
| A shorter path can save time while losing variety. | The [direct decoding comparison](TINYSTORIES.md#direct-decoding-results) includes SNCM and cached GPT-Neo. The calibration experiment includes the original graph sampler. | Training, size and sampling differ. Neither session measures speed at equal reader quality. |
| Penalties for unlikely neighbors remove many immediate repeats. | [Fixed allocation](TINYSTORIES.md#selector-and-decoder-results) on 30,720 drafts reduced the repeat rate by 62.3%. | Diversity fell. This decoder has no audited reader comparison. |
| Local selection lowers loss at matched generation time on two checkpoints. | [All 12 loss comparisons](TINYSTORIES.md#smaller-fit-results) favored the selector on fresh drafts against random, entropy and calibrated fixed schedules. Pythia was independent of the GPT-2 training labels. | Timing excludes fitting. Diversity fell slightly. Neither scorer measures reader preference. |
| The benefit depends on which batch sizes the control can use. | The [three-budget study](TINYSTORIES.md#refinement-budget-results) passed all eight contrasts predicting the largest advantage over fixed schedules at 12 of 16. | Five comparisons at 4 or 8 were inconclusive against the expanded menu of controls. The timing pattern may depend on hardware. |
| Concentrating refinement can lower loss at the same mean time. | The [executed schedules](TINYSTORIES.md#scheduled-refinement-results) beat always refining eight on both checkpoints under both scorers. | Tail latency rose about 7%. Two of 12 comparisons were inconclusive against the expanded TinyStories control. |
| A useful ranking can still lose at the available budget. | In the [LM1B small replay](TINYSTORIES.md#why-does-transfer-fail), the transferred 4,096-pair fit gained 0.00303 GPT-2 nats/token over expected random. The fixed schedule's extra passes were worth 0.01289. In the reverse direction the ranking itself failed. | The replay uses the local selector's time budget. Corpus and checkpoint changed together. |
| Some transfer survives a change in generator size. | On [LM1B medium](TINYSTORIES.md#lm1b-medium-results), the frozen small fit beat expected random on both scorers. Its advantage over its own fixed mixture was secondary. | The joint prediction failed on GPT-2 refitting. Two sizes with a shared tokenizer cannot establish a scaling law. |
| More local training helps on one larger generator. | [Two nested fits](TINYSTORIES.md#lm1b-medium-training-size-results) gave small, positive differences under both scorers. | One budget and two data sizes leave the shape of a learning curve unresolved. |
| The decision also works for summary overlap. | [XSum](TINYSTORIES.md#xsum-results) passed all three timed controls and the secondary difficulty comparison. | All splits came from one released test set. ROUGE-L and lexical checks cannot establish factuality. |
| The loss gains did not establish a reader benefit. | The [main study](TINYSTORIES.md#reader-study-results) found no clear preference for learned selection over random. | One event, one checkpoint and unusually high agreement limit generalization. |

**Secondary prediction for XSum.** The [prespecified replay](TINYSTORIES.md#xsum-comparison-protocol)
favored predicting gain by 0.430 ROUGE-L points over predicted hardest
and 0.094 over easiest. Both paired intervals excluded zero. The second
lower bound was only 0.009. The replay cannot establish a latency advantage.

Before submission, reproduce every headline table and figure from a
clean checkout. Release permitted inputs and aggregate results, keeping
reader keys and individual responses private. Verify the study records,
author list, contact information, funding and conflicts. Review the
[submission requirements](#compute-and-submission), finalize the separate
cover letter and reconcile all public descriptions with the final text.

## Study record and protocols

### 1. Establish what is new and close the memory study

**Prior work limits the novelty claim.** In its first future direction,
[SNCM v3, p. 20](https://huggingface.co/skal65535/ncm-omp-xsum/resolve/main/sncm.pdf)
already proposes choosing sparsity and stopping depth for each input.
Our question is whether a decision made before decoding can predict the
incremental benefit of a pass on a shared draft. A useful contribution
would explain where the prediction works, where it fails and what the
decision costs in actual generation.

| Reference | Decision and signal | Comparison to carry forward |
|---|---|---|
| [NCM Appendix H](https://arxiv.org/html/2610.14162) | Fix, mix or perturb coarse codes, then sample the suffix | Qualitative changes in characters and events motivate controlled prefix interventions. |
| [SNCM v3](https://github.com/skal65535/ncm/tree/sncm) | Select sparsity and depth by task, informed by reconstruction quality | Compare fixed depths at measured latency. Dynamic stopping is a proposed extension. |
| [Jitkrittum et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) | Defer classification according to expected error reduction and cost. Confidence alone can fail. | Compare predicted draft error with predicted improvement on the same articles. Report the extra cost of generating paired labels. |
| [Damani et al., Learning How Hard to Think](https://arxiv.org/abs/2410.04707) | Predict marginal reward from the input and allocate computation across queries. | Credit the allocation principle. Test the value of refining a shared latent draft against fixed schedules at measured GPU time. |
| [Kuzborskij and Orabona, ICML 2013](https://proceedings.mlr.press/v28/kuzborskij13.html) | Fit a regularized correction to a source predictor. | Test whether a frozen small selector improves a local refit when the tokenizer is shared. |
| [Subramanian et al., Glance preprint](https://arxiv.org/abs/2612.21516) | Separate improvements and regressions when escalating to a larger model. | Decompose selection gains on a shared draft and compare with a rule that only knows the sign of the change. |
| [Manvi et al., ZIP-RC](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b22c5b6a87d259769fd186b016412f6a-Abstract-Conference.html) | Predict reward and remaining length during token generation to guide sampling. | Distinguish a single decision on a frozen generator's latent draft from repeated decisions on token prefixes. |
| [CALM §3.5](https://arxiv.org/html/2207.07061v2) | Exit Transformer layers per token using confidence, including a top-two probability gap | Calibrate against sequence-level quality. Report actual runtime and task scores as well as layers used. |
| [AdaDiff](https://arxiv.org/abs/2309.17074) | Learn uncertainty at intermediate layers of each image denoising step | If learning a selector, compare it to cheap uncertainty measures and charge its inference cost. |
| [Fast-dLLM](https://arxiv.org/abs/2505.22618) | Accept parallel token predictions above a confidence threshold | Test whether the fraction of uncertain positions predicts passage-level benefit. Separate caching from the selection effect. |

The pilot averages gaps in **logits**. The timed study also tests a
CALM-inspired mean top-two **probability** gap. This adapts a confidence
measure to concept positions. CALM's exit policy operates on tokens.

**Memory study closed on December 21.** The [two replicas](TINYSTORIES.md#memory-results)
both improved name recall with carry at the final probed width. Neither
established a free-generation benefit. Recovery at a fixed position was
zero in all arms. Keep memory out of the routing experiment. For future
role studies, require a positive reconstruction control and report errors
before and after editing, allowing the target sentence to move. The
[control](TINYSTORIES.md#why-did-the-transfer-test-return-zero) found
496 intact transfers after editing at full depth. Only 27 stayed in place.

### 2. Find out whether the benefit is predictable

**Passed the pilot criterion.** On 2,048 confirmation drafts the
entropy rule improved the GPT-2 score by 0.01034 nats per token over
expected random selection (95% batch interval 0.00763–0.01314).

* The [paired pilot](TINYSTORIES.md#adaptive-refinement-pilot) uses the
  frozen eight-level model. Save each draft's codes and decode its latent
  twice, directly and with the final mean refinement. Keep
  early temperatures, neighbor conditioning, editor and cleanup identical.
  Verify identical prefix codes. Splitting draws by shared prefix prevents
  the same draft entering development and test sets.
* Start with mean entropy of the last sampled level, computed from logits
  already available at decision time. Compare against a confidence margin
  and a random score. Predict the **change** from refining each draft.
  Difficulty alone may identify drafts that neither branch can repair.
  Never give the selector a future output, reference text or GPT-2 score.
* Use a small development pilot to plot changes in predictability, phrase
  repetition and blinded continuity by uncertainty group. Show how much
  improvement would be possible with hindsight as a diagnostic upper bound.
  If there is little benefit to capture or the ordering fails on fresh
  draws, stop scaling this selector. Check whether errors were already
  fixed in the earlier concepts by intervening at different levels.

### 3. Compare policies at measured cost

**First timing session.** In the [conditional test](TINYSTORIES.md#conditional-execution-results),
entropy improved predictability over random selection by 0.00876 nats
per token (0.00396–0.01331) for 0.56% more batch time. The probability
gap was competitive. There is no evidence of a uniquely effective
entropy formula.

**Independent repeat missed the statistical criterion.** On another
1,536 held-out drafts, the [gain](TINYSTORIES.md#repeat-results) was
0.00425 (−0.00055 to 0.00892) for 1.35% more batch time. Both devices
showed positive point estimates. Refining the skipped drafts helped
more in this session, narrowing the gain from selection. Keep this
result separate from the first session and from the offline pilot.

**The [level nine study](TINYSTORIES.md#level-nine-results) passed.**
The 8,192 held-out comparisons gave 0.00495 nats/token over random and
0.00672 over the calibrated mixture at 0.56% and 0.66% extra time.
Both workers favored entropy. The level-twelve result was also positive
in this session. Nine provided 7.45% more words/s than twelve, but
repeated more adjacent words. Keep the earlier failed repeat in the
record. An efficiency claim about story quality still needs independent
readers, a matched time budget and measurement across sessions.

Test always direct, always refined, random refinement, the closest prior
method and the proposed selector. Use the same drafts across policies.
Compare random selection both at equal fraction refined and at equal
measured time. Lock a primary budget on development data before testing.
Report the full speed and quality curves, including fixed depths.

Time the actual conditional execution including scoring, grouping drafts,
GPU synchronization, editing and conversion to text. Computing both paths
and selecting offline cannot establish speed. Measure batch 1 and 16,
median and p95 latency, words/s and peak memory per device. Reverse run
order across devices and repeat sessions. Report setup cost separately.

Use original NCM, SNCM and an optimized KV-cached GPT-Neo as external
references. Separate eager and CUDA graph timings where supported.
The project's 3× GPT-Neo throughput goal is secondary. An architecture
superiority claim would require controlling corpus, tokenizer, training
compute including the codec, and parameter budget.

### 4. Confirm quality and transfer

**Pilot audited December 22.** The [reader results](TINYSTORIES.md#blinded-reader-pilot)
cover 48 differing pairs and 144 complete ratings. Entropy scored
47.92% against time-matched random allocation, or an estimated 48.99%
including identical texts (approximate 95% interval 44.16–53.83%).
Neither policy has a clear advantage. These readers evaluated the
earlier edited model. The learned selector remains untested by readers.

**Reader pilot design.** Use only the first timing session's 1,536
held-out indices. Of these, 795 have identical texts under entropy and
time-matched random selection. Assign each a tie. Draw 48 of the
remaining 741 uniformly without replacement using seed 20261222.
Give all three readers these same pairs with independent order and
left/right assignments. Omit model identity, scores and routing flags.
Ask which excerpt more consistently tracks characters, objects, actions
and consequences. Ignore a final unfinished sentence caused by the
length limit. Allow ties when neither version is clearly better.

Average the three ratings per pair. For the whole population estimate
use `(795 × 0.5 + 741 × mean on differing pairs) / 1536`. Report the
conditional mean separately. This pilot estimates disagreement, ties
and likely effect size for planning. Reserve new seeds and readers for
confirmation.

The [audit](tests/check_routing.py) writes the three shuffled JSON files
to `reader-pilot/` in the first run folder and stores the private keys
separately in `reader-keys/`. Each file contains the same 48 pairs with
reader-specific identifiers. Only the corresponding packet goes to
each reader. Keep responses private and keyed by reader and item.

**Reader materials prepared December 22.** After the routing audit,
install PyMuPDF (tested with 1.27.2.3) and run
`python tests/reader_pilot.py`. It verifies the sample against both
workers and writes three blank fillable PDFs and a coordinator guide
under `results/tinystories/routing-v1/human-review/`. Send only the
assigned numbered PDF to each reader after settling consent and
study arrangements. Keep the guide, ZIP and keys with the coordinator.
Printed pair numbers are one above the zero-based IDs.

Keep returned forms in a separate private directory as `reader-1.pdf`,
`reader-2.pdf` and `reader-3.pdf`. Run
`python tests/reader_pilot.py --score <returned-directory>` to align
votes by draft, count missing responses and assess agreement on
complete triples. The script excludes blanks and skips from ties
and withholds the preference estimate if any response is missing.
For typed answers, use the same command with a CSV in place of the
directory. Use the header `reader,pair,choice` and rows such as
`reader-1,1,Skip` with the printed pair number. The original responses
and normalized CSV remain outside Git. The coordinator confirmed
independent review without AI and permission to use the ratings.
Record recruitment, compensation, consent procedures and applicable
ethics requirements separately before publication. The
[Qwen comparison](TINYSTORIES.md#smaller-fit-and-blinded-model-comparison)
uses different models and drafts. Keep it separate from human ratings.

#### Sizing the confirmatory study

**Planning estimates, December 22.** The pilot had 42 ties in 144
ratings, 62.5% exact pairwise agreement and 5 of 48 pairs with opposing
votes. Use the observed variance of the three-reader pair means
(`s² = 0.13431`) to retain ties and within-pair disagreement. For a
two-sided 5% test of 50% with 80% power, the approximate independent
pair count is `ceil((1.960 + 0.842)² × s² / delta²)` using unrounded
normal quantiles. Delta is the target improvement on differing texts.
No finite-population discount is assumed for new drafts.

| Target on differing pairs | Independent pairs | Pairs with panel adjustment | Ratings at three per pair |
|---|---:|---:|---:|
| 53% | 1,172 | 1,536 | 4,608 |
| 55% | 422 | 560 | 1,680 |
| 57.5% | 188 | 256 | 768 |

**Provisional design.** For a five-point gain, budget 35 independent
panels of three new readers each (105 people), with each panel judging
16 distinct pairs. The adjusted counts multiply the unrounded size by
`1 + 15 × 0.02` and round up to full panels. The assumed correlation
of 0.02 between pair means within a panel is a sensitivity scenario.
One pilot panel cannot estimate it. The calculation assumes independent
drafts across panels. Account for shared generation batches and panel
effects in the final design and uncertainty analysis. Recheck power
for the selected design, including missing ratings, before locking it.

Propose the locally learned TinyStories selector against time-matched
random allocation as the primary human comparison. Use fresh seeds,
new readers and practice examples for ties. A five-point conditional
gain would translate to 2.41 points overall at the pilot's differing
fraction of 741/1,536. Measure this fraction anew for the selected
policies. Lock the minimum useful overall gain and analysis before
collecting confirmatory votes. The pilot does not predict that gain.

**[Reader preparation audited December 24](TINYSTORIES.md#reader-preparation-results).**
The new differing fraction was 10,232/20,480 (49.96%). A five-point
conditional gain would translate to 2.50 points overall. The frozen
comparison took 0.11% longer than random on one T4 and 0.18% less
on the other. The prespecified sampling rule produced 303 and 325
candidates, enough for 280 per device. Preparation preceded rating.

**December 26 paper study.** The [protocol](READER_STUDY.md) fixes the
five-point conditional target, device weighting, missing-rating rules,
panel intervals and reader instructions before collection. The revised
two-sided t approximation gives 78.6% power with 16 complete pairs per
panel under the planning assumptions. All 105 blank packets and the
matching response rows passed the [print checks](TINYSTORIES.md#paper-packets).

**December 27 [audited result](TINYSTORIES.md#reader-study-results).**
All device-panel cells had eight complete triples. The primary interval
was 47.16–51.50%. Neither decision criterion passed. The negative result
completes the study milestone. Keep the exploratory comparison of
refined and direct text separate from the allocation test.

#### Confirmation criteria

* **Primary endpoint.** Blinded human preference for story continuity
  versus time-matched random refinement. Score wins as 1, ties as 0.5
  and losses as 0. Identical outputs count as ties. Randomize left and
  right presentation. Use the pilot to plan for reader disagreement
  and ties, with three independent readers per pair.
  Record reader instructions, consent, compensation and applicable ethics review.
* **Decision.** Before the final test, lock the selector, comparison,
  minimum useful effect, diversity tolerance, seeds and analysis. Require
  a 95% interval above 0.5 for the primary preference score, a practically
  useful gain, and no competitive fixed policy that is both cheaper and
  better. Report reader agreement and account for repeated readers and
  shared drafts. Resample whole batches within runs for speed. Report
  passage length, endings, name and ownership errors, external GPT-2
  perplexity, matched-length Distinct-3 and reuse across passages.
* **Transfer.** The [frozen pilot](TINYSTORIES.md#transfer-pilot-results)
  passed on released TinyStories and [LM1B small](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/main/lm1b/small)
  without learned edits. At level nine the gains over expected random
  were 0.00979 and 0.00784 nats/token respectively, both with positive
  lower 95% bounds and positive point gains over direct. At level twelve
  the LM1B interval included zero. The [timed test](TINYSTORIES.md#transfer-timing-results)
  on 8,192 held-out drafts per corpus beat random by 0.00653 and
  0.00432 but lost to the fixed mixture by 0.01636 and 0.05628,
  respectively. The selection effect transferred. The fixed-budget
  advantage did not. The [repeat](TINYSTORIES.md#transfer-repeat-results)
  reproduced both findings at level nine. At twelve the primary
  eight-row test beat both controls on TinyStories and neither on
  LM1B. The four- and twelve-row budgets also failed to establish a
  joint advantage on LM1B. LM1B packs sentences, so also assess
  sentence quality before claiming a reader benefit. Report recalibration
  separately. For a stronger task test, use XSum with source-grounded
  entity checks and ROUGE. Restrict claims if transfer fails.

**The [gain prediction study](TINYSTORIES.md#gain-prediction-results)
passed on both released models.** With a separate fit on each corpus,
the learned selector beat entropy by 0.01239 nats/token on TinyStories
and 0.02980 on LM1B. It beat the calibrated fixed mixture by 0.02443
and 0.01660 respectively at nearly identical generation time. GPT-2
provided both the labels and the outcome. This timing evidence covers
one fit per corpus. The later reader comparison used a separate fit.

**Unchanged transfer failed.** In the [cross-corpus replay](TINYSTORIES.md#cross-corpus-results),
the transferred fits lost to the frozen mixture by 0.02829 GPT-2
nats/token on TinyStories and 0.00865 on LM1B. Replacing only the feature
normalization did not solve this. Locally fitting on 4,096 training
pairs beat all three controls by point estimate in four blocks per
model. All blocks shared test drafts. The smaller fit was subsequently
tested on new seeds.

**The [independent Pythia test](TINYSTORIES.md#pythia-results) passed
for the local fits.** All six lower 95% bounds were positive. The
gains over the original mixture were 0.01924 nats/token on TinyStories
and 0.01959 on LM1B. Transferring weights still failed. On TinyStories,
the local selector achieved lower Pythia loss on only 1,143 of 2,282
drafts where it differed from entropy. The same test texts were reused.
This result supports an average predictability gain across scorers.
The [reader study](TINYSTORIES.md#reader-study-results) tested a smaller fit.

**The [4,096-pair repeat](TINYSTORIES.md#smaller-fit-results) passed
all 12 matched-time loss comparisons.** On fresh seeds, the gains over
the fixed mixture were 0.01743 and 0.01132 GPT-2 nats/token and 0.01371
and 0.01334 Pythia nats/token on TinyStories and LM1B respectively.
Both checkpoints showed slightly lower diversity than entropy. Qwen
gave the selector 50.12% and 51.05% against entropy. Both intervals
included 50%, with substantial sensitivity to presentation order.

**The [preference replay](TINYSTORIES.md#preference-prediction-results)
failed the joint test.** Against the GPT-2 fit, the Qwen fit scored
51.14% on TinyStories and 50.18% on LM1B under Qwen. The LM1B interval
included 50% and both loss measures worsened on both corpora.
Qwen made a stable choice on 15 of 48 human pilot pairs, agreeing on
eight. Keep the GPT-2 fit for the [fresh TinyStories comparison](TINYSTORIES.md#fresh-reader-comparison).
Both devices generated pairs for this one comparison.

**December 23 local follow-up.** The [compact selector](TINYSTORIES.md#compact-selector-replay)
used one third fewer features. The eight archived point estimates
favored it, with four intervals including zero. Keep it separate from
the frozen reader study. The [codec diagnostic](TINYSTORIES.md#where-do-repeated-words-enter)
showed that early decoding alone can create duplicates even with
real encoded stories. Increasing the residual strength to 1.129846
saved 0.04057 GPT-2 nats/token on 64 generated drafts with every row
refined. On 64 separate reconstruction targets, adaptive and fixed
scaling tied at 32 errors out of 8,192 tokens.

**December 24 [strength results](TINYSTORIES.md#refinement-strength-results).**
On 19,200 new TinyStories drafts, the original selector with a fixed
1.129846 multiplier passed the joint test against unit strength. GPT-2
and Pythia loss fell by 0.01613 and 0.01643 nats/token at matched time.
The adjacent repeat rate fell by 0.0770 percentage points and Distinct-3
fell by 0.0665 points. Adaptive scaling failed to improve reliably on
fixed scaling. The compact selector's loss advantage remains uncertain.
Use the original selector with fixed scaling for future automatic tests.
The confirmatory reader comparison retained its original settings.

**December 24 [allocation study](TINYSTORIES.md#repeat-aware-allocation).**
On two previously examined TinyStories archives, increasing the fit
from 4,096 to 20,480 training pairs improved both loss estimates.
Rewarding repeat removal as well saved 1,148 pairs relative to the
original selector but left 75 more passages with at least one repeat.
These replays informed the weighting. On [19,200 new drafts](TINYSTORIES.md#allocation-results)
with fixed strength, the repeat-aware selector removed 960 pairs but
affected 143 more passages. Neither loss reduction was conclusive.
Hindsight could have removed 12,324 pairs at the same allocation of
eight passes per batch. This bound requires both possible outputs.
Increasing training data alone helped both losses but the repeat-rate
interval included zero.

**December 24 [local distillation](TINYSTORIES.md#local-distillation-for-skipped-drafts).**
On 64 exploratory drafts a linear correction brought eight-level
latents closer to the teacher but increased repeat counts from 304
to 574. On [11,520 new drafts](TINYSTORIES.md#distillation-results),
training on teacher tokens and correcting only the skipped half saved
0.03364 GPT-2 and 0.03606 Pythia nats/token at matched time. It added
5,331 repeated pairs. Latent supervision performed worse. Both
selective paths also differed from the full teacher on a single
shared row. Keep the original selector with fixed strength as the
automatic baseline. Neither study changes the reader comparison.

**December 24 [weighted follow-up](TINYSTORIES.md#repeat-weighted-distillation-results).**
On 8,960 fresh drafts the weighted student lowered GPT-2 and Pythia
loss by 0.04137 and 0.04304 nats/token at matched time. It removed
2,065 pairs versus an equally trained student, with inconclusive loss
differences between students. It still added 1,778 pairs versus direct
decoding on skipped drafts. All branch checks passed. Keep the original
selector with fixed strength for automatic tests and the unscaled
selector for reader confirmation. Kaggle reported 2.435 free hours
remaining after this run with paid scaling off.

## Compute and submission

Kaggle reported 13.66 free GPU hours remaining after the transfer pilot on
December 21, with a December 26 reset. The repeat log spans about
409 seconds, level nine about 1,092 seconds and the transfer pilot
about 374 seconds. Transfer timing took about 3,415 seconds. On
December 22 the transfer repeat took 6,389 seconds. Kaggle reported
10.93 free GPU hours remaining afterward, with paid scaling disabled.
The gain study finished in about 4,966 seconds on two T4s, including
parallel training and scoring. Preparing the two selectors took 879
and 945 seconds respectively. The subsequent Pythia evaluation used
577 and 503 seconds of scoring on the two T4s in parallel, excluding setup.
In the 4,096-pair repeat the fits took 281 and 265 seconds, Pythia
scoring took 2,227 and 1,909 seconds, and Qwen scoring took 179 and
305 seconds plus about 101 seconds of setup per device. The follow-up
had 7.334 free hours available before submission and a 2.5-hour cap.
Preference replay scoring took 4,364 and 4,962 seconds in parallel
plus about 82 seconds of setup per device. The reader preparation
job was queued December 23 with 5.918 free hours available, paid
scaling disabled and a 2.5-hour cap. Strength v1 ran under a 90-minute
cap. The workers recorded 1,247 and 1,424 seconds of timed generation
across all six arms, plus 428 and 486 seconds of Pythia scoring.
These component times exclude setup and GPT-2 scoring.

LM1B medium v1 finished December 25. The log reached 8,548 seconds,
including supplemental training pairs. Kaggle reported 216.871 free
seconds left, zero reservations, paid scaling off and the next reset
on December 26. Recheck available free quota before any new submission.

**December 26.** XSum and medium-scale completed. Kaggle reported
25.736 free hours remaining before the [three-budget run](TINYSTORIES.md#refinement-budget-protocol).
Submitted one private two-T4 job capped at four hours, with paid scaling
off. The log reached 8,863 seconds. The [December 27 audit](TINYSTORIES.md#refinement-budget-results)
verified both workers and independently reproduced the comparisons.
The separate ordering prediction passed. This additional study does
not change the checklist.

**Clean checkout verified December 23.** A local Git clone of
`9179d1f` and a new Python 3.13.0 environment with only NumPy 2.5.5
reproduced the [matched-time table](TINYSTORIES.md#smaller-fit-results)
from 12,000 batch measurements. Running `python -I reproduction/main_table.py`
computed the table without reading the prior audit. Adding `--check`
verified both calibrated mixtures, 12 gains and their 95% intervals,
six time ratios and both pass decisions. The checkout stayed clean.
This reproduces the table analysis from recorded measurements. A fresh
GPU run would measure new timings. The [instructions](reproduction/README.md)
cover both paths.

Before submitting, report uncertainty, failures, costs and limitations.
Explain what the results teach beyond TinyStories. A null result needs
a replicated explanation with useful predictions to support a general paper.

Recheck the [JMLR author instructions](https://jmlr.org/author-info.html)
before uploading. Compare the abstract, tables, README and cover letter
for consistent claims, including which results are exploratory.

* Use the [official LaTeX style](https://jmlr.org/format/authors-guide.html)
  unchanged. Inspect the PDF for corresponding author name, postal and
  email addresses, running title of at most 50 characters, five keywords
  and abstract of at most 200 words. Keep the upload below 5 MB.
* Confirm author order and consent. Check for earlier author publications
  with substantial overlap. Where applicable, cite and attach the earlier
  paper and explain the new contribution. Avoid simultaneous submission.
* Prepare a separate PDF or plain text cover letter with overlap, consent,
  conflicts including recent action editor collaborators, article keywords,
  and 3–5 conflict-free suggestions each for action editors and reviewers.
  Verify the last 36 months of funding, cloud support and competing
  interests with each author. Distinguish applications from support received.
