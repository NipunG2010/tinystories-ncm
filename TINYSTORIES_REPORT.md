# TinyStories NCM | 22 December 2026

**Learning which drafts to refine worked on both released models.**
The [selector](TINYSTORIES.md#gain-prediction-results) ranked sixteen
drafts before decoding and gave eight a level-twelve mean pass. We fit
it separately on each dataset. The table shows reductions in GPT-2 loss
in nats/token on 8,320 held-out drafts per model.

| Released model | vs random | vs entropy | vs calibrated fixed mixture (95% interval) |
|---|---:|---:|---:|
| TinyStories | +0.04113 | +0.01239 | +0.02443 (0.02175 to 0.02715) |
| LM1B small | +0.02972 | +0.02980 | +0.01660 (0.01393 to 0.01929) |

All six intervals excluded zero. Mean generation time differed by at
most 0.61% from the controls. On LM1B, entropy alone again lost to the
fixed mixture. The learned rule changed 4,970 decisions there. Distinct-3
fell from 71.92% to 71.60% on matched excerpts. GPT-2 supplied both
the training targets and the test metric. Reader preference is unknown.

**[Pythia-410M confirmed the direction of all six gains](TINYSTORIES.md#pythia-results).**
This independent scorer evaluated the saved texts. The original
generation decisions, timing and control mixture stayed fixed.

| Released model | vs random | vs entropy | vs fixed mixture (95% interval), Pythia nats/token |
|---|---:|---:|---:|
| TinyStories | +0.03585 | +0.01270 | +0.01924 (0.01661 to 0.02192) |
| LM1B small | +0.03396 | +0.03536 | +0.01959 (0.01697 to 0.02226) |

Where the learned rule and entropy chose different texts, the learned
rule had lower Pythia loss on 50.09% of TinyStories drafts and 51.77%
of LM1B drafts. The size of the changes matters for the average gain.

**Weights did not transfer unchanged.** With the LM1B weights on
TinyStories the [replay](TINYSTORIES.md#cross-corpus-results) lost
0.02829 nats/token to the fixed mixture. With TinyStories weights on
LM1B it beat random by 0.00447 but lost 0.00865 to the mixture.
Adjusting only the normalization left both deficits in place.

Each of four disjoint local fits per model using 4,096 training pairs
beat all three controls in mean GPT-2 loss on the same test drafts.
The average gains over the fixed mixture were 0.02057 on TinyStories
and 0.01314 on LM1B. These exploratory fits used one quarter of the
original pairs each. They retained 83% and 82% of the corresponding
full gains under Pythia. The transferred fits lost to the mixture
under Pythia on both models.

**Earlier entropy test.** Selective level twelve beat both controls
on TinyStories only.
In the [fresh-seed repeat](TINYSTORIES.md#transfer-repeat-results),
refining the eight highest-entropy drafts out of sixteen reduced
GPT-2 loss by 0.03118 nats/token against random and 0.01401 against
the calibrated mixture on TinyStories. It used 0.28% and 0.11% more
time respectively. LM1B tied random within uncertainty and lost by
0.01304 against the mixture. Both models repeated the earlier
level-nine finding below. Human preference remains unknown.

**First timing session at level nine.** Each model generated 8,192 held-out
passages per policy. The table gives reductions in mean GPT-2 passage
loss for selective level nine in nats/token with 95% batch intervals.

| Released model | Gain over random | Gain over calibrated fixed mix |
|---|---:|---:|
| TinyStories | +0.00653 (0.00334 to 0.00976) | −0.01636 (−0.01929 to −0.01345) |
| LM1B small | +0.00432 (0.00159 to 0.00699) | −0.05628 (−0.05903 to −0.05368) |

The fixed mix sent about 30% of whole batches straight from level
eight to a mean pass at twelve and decoded the rest directly. Its
expected mean time was within 0.07% of selective nine on both models.
The [timed test](TINYSTORIES.md#transfer-timing-results) therefore
failed its joint criterion.

## What changed with our learned edits?

**Selective level nine passed both tests on 8,192 held-out drafts.**
It refined the eight most uncertain passages in each batch of 16.
The gains below measure reductions in mean passage loss under GPT-2.

| Level-nine comparator | Gain in nats/token | 95% interval | Extra batch time |
|---|---:|---:|---:|
| Random half | 0.00495 | 0.00328 to 0.00666 | 0.56% |
| Calibrated mix of direct and full refinement | 0.00672 | 0.00557 to 0.00788 | 0.66% |

Selective nine generated 11,677 words/s per T4 versus 10,867 for
selective twelve, with 754 versus 353 repeated word pairs. Direct
eight was fastest at 13,064 words/s. No reader study has established
whether people prefer the outputs.

[Level nine results](TINYSTORIES.md#level-nine-results) · [Protocol](TINYSTORIES.md#level-nine-study)

## Does the rule transfer without learned edits?

**Yes against random allocation in the pilot.** Both released models
passed the [paired pilot](TINYSTORIES.md#transfer-pilot-results).
Each had 2,048 drafts. The control is the expected loss for a uniformly
random half of each batch. Gains are in nats per token.

| Released model | Gain over random | 95% interval | Gain over direct |
|---|---:|---:|---:|
| TinyStories | 0.00979 | 0.00524 to 0.01418 | 0.16621 |
| LM1B small | 0.00784 | 0.00426 to 0.01143 | 0.08196 |

Most of the loss reduction came from the extra pass itself. When
jumping to level twelve, the gain over random on LM1B shrank to
0.00012 with an interval spanning zero. The pilot decoded every
branch. The timed comparison above used new drafts.

## Earlier level-twelve sessions

**The first gain shrank in the repeat.** In two separate T4 sessions,
NCM refined the eight most uncertain drafts in each batch of 16 or
eight chosen at random. Each session held out 1,536 drafts. Both
devices favored entropy in both sessions. The repeat's 95% interval
included zero, so it missed the confirmation criterion.

| Session | GPT-2 loss reduction, nats/token | 95% interval | Extra batch time |
|---|---:|---:|---:|
| First | 0.00876 | 0.00396 to 0.01331 | 0.56% |
| Repeat | 0.00425 | −0.00055 to 0.00892 | 1.35% |

| Repeat policy | Words/s per T4 | GPT-2 PPL ↓ | Repeated word pairs ↓ |
|---|---:|---:|---:|
| Direct eight | 14,074 | 15.378 | 115 |
| Random half | 11,646 | 15.101 | 67 |
| Entropy half | 11,503 | 15.045 | 39 |
| Probability gap half | 11,466 | 15.049 | 39 |
| Direct nine | 11,159 | 14.939 | 105 |
| Refine all at eight | 10,046 | 14.823 | 15 |

Entropy retained 61% of full refinement's reduction in mean passage
loss in the repeat, down from 73%. It generated 14.5% more words per
second than full refinement. Direct eight remained fastest. Direct
nine improved predictability at a small time premium but repeated more
words. These results motivated the comparison with a calibrated mix.

[First session](TINYSTORIES.md#conditional-execution-results) · [Repeat](TINYSTORIES.md#repeat-results) · [Reader pilot design](JMLR_PLAN.md#4-confirm-quality-and-transfer)

## Memory and recall

**Memory improved name recall without a clear gain in generated stories.**
Two T4s each trained a matched pair for 7,200 steps. Passing four slots
from level to level raised ordered two-name recall from 169/236 to
227/236 eligible validation openings. On a separate synthetic test,
matching events across changes in word order got worse in both replicas.

| System | Words/s per T4 | GPT-2 PPL ↓ | Distinct-3 | Repeated pairs ↓ |
|---|---:|---:|---:|---:|
| Cached GPT-Neo | 2,425 | 14.17 | 60.20% | 20 |
| Direct NCM | 11,577 | 15.45 | 46.02% | 202 |
| Reset slots | 11,276 | 15.53 | 46.39% | 187 |
| Carry slots | 11,270 | 15.47 | 46.34% | 224 |

Carry generated 4.65× as many words per second as cached GPT-Neo
at batch 16, but trailed it by 13.86 points in Distinct-3. A shuffled
AI continuity review favored GPT-Neo over carry 20–2 with 2 ties.
No human ratings are available. Keep direct NCM as the default.

[Memory results](TINYSTORIES.md#memory-results) · [Paired refinement pilot](TINYSTORIES.md#adaptive-refinement-pilot) · [JMLR plan](JMLR_PLAN.md)

## Calibration and SNCM comparison, December 20

**Calibrating early concepts reduced phrase reuse across stories.** The gain cost 2% of direct NCM’s throughput. The [Kaggle run](https://www.kaggle.com/code/nipung2010/tinystories-ncm-calibration) covered 18 settings with 2,048 excerpts each on two T4s at batch size 16.

| System | Words/s per T4 | Distinct-3 | GPT-2 PPL ↓ | Repeated pairs ↓ |
|---|---:|---:|---:|---:|
| GPT-Neo, cached | 2,385 | 60.02% | 14.25 | 32 |
| Original 12-level NCM | 6,207 | 52.01% | 19.83 | 631 |
| SNCM, training sampler | 11,314 | 64.21% | 250.06 | 7,675 |
| Refined, first two at 1.25 | 9,324 | 48.47% | 15.59 | 140 |
| Direct, first two at 1.00 | 13,083 | 45.93% | 15.53 | 244 |
| **Direct, full calibration** | **12,819** | **46.99%** | **15.74** | **246** |

Both direct settings use cleanup. Pairs count consecutive equal words separated by spaces or tabs. Distinct-3 measures the share of unique word triples. The gain held at 80 words per excerpt, from 45.89% to 47.14%. Passages repeating a six-word phrase fell from 77 to 55.

Calibrated direct NCM ran 5.37× as fast as GPT-Neo and 1.13× as fast as default SNCM. It missed the 55% diversity target by 8.01 points. GPT-2 perplexity measures predictability. The systems differ in size, training and inference code.

**Keep the previous direct setting.** In a shuffled AI review of story continuity, it won 14 pairs against 5 for calibration, with 5 ties. No human readers evaluated this comparison.

[Calibration results](TINYSTORIES.md#calibration-results) · [Measurements](results/tinystories/calibration-v1/pooled.json) · [Previous sweep](TINYSTORIES.md#temperature-sweep-results)
