# TinyStories decoder study

Protocol v1, December 27, 2026. The private workbook is preparation
material. Recruitment is on hold. No full-study ratings have been
collected. This is a separate question from the [allocation
study](TINYSTORIES.md#reader-study-results).

## Release conditions

Before recruiting, document the [pilot review](READER_PILOT_V2.md#new-reader-task),
including all four usability checks, and the [GPU decoder
audit](TINYSTORIES.md#scheduled-refinement-protocol), including any missed
targets. A wording or loss improvement cannot substitute for continuity.
Resolve any pilot usability flags before release. If the task changes,
pilot it again with fresh readers and lock a new version before use.
Never use pilot preference direction to choose sample size or items.

Confirm applicable ethics requirements and obtain any required review
before recruitment. Record the contact, retention and access rules,
withdrawal method and deadline, compensation and recruitment cutoff.
Follow the [consent and privacy steps](READER_STUDY.md#before-anyone-participates).
Give participants their codes for withdrawal. Explain the instruction
checks, generated text risks, private storage, aggregate reporting and
the right to skip, pause or stop. Keep identifiable records separate.
This protocol supplies neither consent nor an ethics determination.

## Comparison and sampling

Compare the [fixed contextual decoder](READER_PILOT_V2.md#model-and-automatic-screen)
with ordinary argmax on the same FP32 logits. Keep the frozen 4,096-pair
selector, eight-level draft, eight refinements per 16 rows, unscaled
mean pass at level 12, training prefix, top eight candidates, weight 1
and one even/odd sweep. Preserve padding, EOS and the suffix after EOS.
Do not pool with the pilot or the separate timed GPU comparison.

Generate 1,000 independent TinyStories batches on two T4s using seeds
826000–826499 and 826500–826999. Audit the selector ranking, input
hashes, candidates and protected tokens before building packets.
Collapse whitespace and preserve all other text. A pair is eligible
when both excerpts are nonempty and differ. Report eligibility among
all 8,000 rows on each route. Assign even seeds to direct decoding
and odd seeds to refinement before sampling. Choose one eligible
row uniformly on the assigned route in each usable batch, then sample
480 batches without replacement per route. Stop if either pool is too
small. Never select by quality, repeats, score or apparent benefit.

**Compute contingency, December 27, before sampling.** The T4 job
remained queued for over 45 minutes. A parallel CPU job uses seeds
824000–824999 with the pilot's FP32 generation path. If both GPU
archives are available when building, use the GPU source. Otherwise
require all 1,000 CPU batches and apply the same parity rule, quotas
and sampling. Never combine sets or switch after viewing outcomes.
The CPU files retain selection masks and candidate logits. Verify
eight refinements in every batch, then independently replay routing
and token choices for the first and last batches. Only the GPU files
include features to recompute rankings for all 1,000 batches.
Record the source with the assignment. The separate scheduled GPU
comparison still requires review before recruitment.

Use [360 new readers](DECODER_STUDY_PLAN.md#how-many-readers) in 120
panels of three. Each panel shares eight comparisons, four per route,
with no shared batches across panels. Shuffle order independently.
Balance sides two each per route per packet. Show each comparison
in both orientations across readers. Insert one identical pair and
one author-written role reversal per packet, on different pages.
Store the randomization and input commitments outside the workbook.

## Collection

Recruit independent consenting adults comfortable reading English.
Exclude previous participants, researchers and people already familiar
with the material. Use multiple sittings where possible. Number
sessions without names. Issue F001 through F360 in order, one packet
per reader, ending after 360 issues or at the recorded cutoff. Never
replace an exposed packet. Log recruitment, departures and exclusions
separately. Give everyone the printed first page. No discussion, AI,
hints, watching choices or time pressure. Keep the original forms secure.

Collect **Story** first for continuity and **Wording** second for
naturalness. Either rating can be a tie. Ignore an incomplete last
sentence. Use the pilot's A2, A1, T, B1, B2 and S codes. Transcribe
twice independently from paper, including both checks. Enter Yes only
for an eligible return. Set Void and erase votes for withdrawn or
ineligible packets. Leave unused rows empty. Use S for a marked skip,
blank for a missing or ambiguous response. Reconcile against paper and
record deviations. Close withdrawals, validate both entries and freeze
the workbook before opening the key. Publish only reviewed aggregates.

## Prespecified analysis

The primary outcome is continuity preference among the sampled
differing texts, balanced across routes. Give a contextual preference
1, a tie 0.5 and an ordinary preference 0, regardless of strength.
Skips and blanks are missing. For each outcome use comparisons with
all three valid votes. Require at least three such comparisons on
**each** route in a panel. Average votes within comparisons, comparisons
within routes, routes equally within panels and qualifying panels
equally. Report a two-sided 95% Student t interval over independent
panel means. A primary benefit requires the lower bound above 0.5 and
at least 108 qualifying panels. Below 108 flag low coverage and treat
the result as descriptive. Report negative or inconclusive findings.
Wording is secondary and cannot rescue a failed primary test.

Report validity, missingness, side counts, direction by orientation,
route means, all five signed frequencies and descriptive signed mean.
For complete triples report pairwise direction, magnitude and exact
agreement. Count ties on both identical items' scales and coherent
role choices on Story. Neither check affects inclusion. Bound the
all-assigned mean by giving all missing votes 0 then 1 across 2,880
experimental slots. Report the number of sessions and the range of
means after dropping, in turn, all panels touched by each session when
estimable. Discuss shared settings, convenience sampling and unusual
agreement. No claim about identical texts, all drafts, generation
speed, GPT models or SNCM follows from this comparison.
