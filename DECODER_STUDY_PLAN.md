# Planning the full TinyStories decoder study

December 27, 2026. These calculations inform the [full study
protocol](DECODER_STUDY.md). The issued [12-person pilot](READER_PILOT_V2.md)
comes first. Its packets, scoring rules and thresholds stay unchanged.
Keep those readers and all earlier participants out of the full study.
The [original allocation result](TINYSTORIES.md#reader-study-results)
stands regardless of what happens here.

## Question

Does using neighboring token information help readers follow who did
what in a story? Compare contextual decoding with ordinary argmax
on the same TinyStories drafts, under the same learned eight-row
allocation. Wording is a separate secondary outcome. A wording gain
alone supports a narrower claim about wording.

## Before recruitment

1. Confirm ethics requirements and any required review before either
   collection. Set the study contact, retention period, compensation,
   withdrawal deadline and consent process. See the [collection
   safeguards](READER_STUDY.md#before-anyone-participates).
2. Audit pilot completeness, control responses, scale use and agreement.
   Apply the [pilot's review rules](READER_PILOT_V2.md#new-reader-task)
   regardless of which decoder leads. If the task needs changes, test
   the revised instructions on a new pilot first.
3. Audit the [GPU comparison](TINYSTORIES.md#scheduled-refinement-protocol)
   for input and route equivalence, loss, repeats, diversity, latency
   and decoding errors. Record misses even if the reader study proceeds.
4. Freeze the decoder, fresh seed list, packet sampling, reader count,
   outcome, missing-data rules and analysis in a dated public protocol
   before issuing any full-study packets. Keep the side key private.
   No benefit estimate from the pilot determines the sample size.

## How many readers

Plan for **360 new adults**, in 120 independent panels of three. Each
reader sees eight experimental pairs and two instruction checks. That
gives 960 distinct pairs and 2,880 experimental judgments per outcome
if complete. One panel shares eight pairs. Readers work independently
and never see each other's responses.

Target 90% power for a five-point difference from 50% on the primary
direction score among differing texts, with a two-sided 5% test.
These are planning assumptions. The [calculation](tests/decoder_power.py)
allows responses to correlate within story and within reader. It uses
the maximum individual variance 0.25, a normal approximation for panel
means and a noncentral t distribution for power. With m pairs per panel,
each vote shares its story with two votes and its reader with m − 1.
Assuming no further dependence, the variance of a panel mean is

    0.25 × [1 + 2 × story correlation + (m − 1) × reader correlation] / (3m).

| Pairs with three ratings | Story correlation | Reader correlation | Panels for 90% power | Readers allowing 10% panel loss | Power with 108 panels |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.25 | 0.05 | 83 | 279 | 96.0% |
| 8 | 0.50 | 0.05 | 105 | 351 | 90.8% |
| 6 | 0.50 | 0.05 | 134 | 447 | 83.0% |
| 8 | 1.00 | 0.00 | 134 | 447 | 83.0% |
| 8 | 0.90 | 0.10 | 156 | 522 | 76.9% |

Run `python tests/decoder_power.py` with NumPy and SciPy. The 360-reader
target rounds up the second row. The last rows illustrate incomplete
panels and unusually high correlation. Four pilot panels cannot
estimate these correlations precisely. Review feasibility and coverage
before fixing one count. Do not add readers after looking at results.
If a shared venue or session influences votes, the independent-panel
calculation can overstate precision. Recruit across sessions and
report session counts and a sensitivity analysis by session.

## Proposed collection and analysis

Use fresh batches excluded from development, GPU tests and pilots.
Choose at most one pair per batch. Balance four refined and four skipped
drafts per panel. Randomize within route among nonempty, differing
printed pairs. Record the eligible fraction by route. Do not filter on
quality, repetition, automatic scores or perceived improvement. Keep
both orientations of each pair across its three readers. Balance sides
within route and vary order as in the pilot.

Invite consenting adults comfortable reading English, one packet per
person. Permit breaks, ties, skips and withdrawal. Give no hints and
do not observe choices. Preserve signed consent separately from
coded paper forms. Enter marks twice from the originals, independently.
Reconcile discrepancies against paper, log deviations, close withdrawals
and freeze the workbook before opening the key. Publish aggregates only.
Instruction checks never justify removing individual votes.

For continuity, score either magnitude in favor of contextual decoding
as 1, either magnitude against as 0 and a tie as 0.5. Retain magnitude
frequencies and the pilot's signed scale as descriptive outcomes.
Skips and unclear entries are missing. Average complete triples within
route, give routes equal weight and average across panels with at least
three complete triples per route. Report a two-sided 95% Student t
interval over panel means. Show coverage, worst-case bounds for missing
marks, orientation, agreement and both control results. Flag low
coverage if fewer than 90% of panels qualify. Report wording separately.
The primary population is route-balanced, differing texts. A win there
cannot by itself establish a benefit on all drafts or over another model.
