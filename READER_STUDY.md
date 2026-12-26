# TinyStories paper study

Paper protocol v1, December 26, 2026. This specifies the analysis before
collecting ratings. It does not document ethics clearance or consent.
The [generation and sampling plan](TINYSTORIES.md#fresh-reader-comparison)
and [preparation audit](TINYSTORIES.md#reader-preparation-results) fix the
two policies, the held-out drafts and the sample. Use the original unscaled
selector and time-matched random policy. Do not mix in the earlier pilot,
web practice stories or other model variants.

## Before anyone participates

Confirm the applicable ethics requirements and obtain any required
approval **before** recruiting. Set a contact, data access and retention
period, withdrawal method and deadline, and any compensation terms.
Give everyone the same information about the research, possible upsetting
computer-generated text, voluntary participation, skipping and stopping,
private storage of coded ratings and publication of aggregate results.
Explain how to use the packet code for withdrawal before the deadline.
Obtain and document informed consent for research use separately. Keep
names and contact details out of the packets and workbook.

Recruit 105 new, independent, consenting adults comfortable reading
English, excluding pilot readers, researchers and anyone who has seen
the materials. Each person gets the next unused packet, once. Each
successive group of three packets is one panel. Stop after 105 issued
packets or at a recruitment cutoff recorded before starting. Document
recruitment, refusals, exclusions and departures from the plan without
identifiers. Do not replace a packet once someone has seen it. Do not
select readers or stop based on votes. Report convenience sampling and
the supervised setting as limitations.

Seat readers so they cannot see one another's work. Monitor logistics
only. Do not watch choices, point to differences, explain a story, give
feedback or require a minimum reading speed. Read the same instructions
to everyone. Readers may return sheets face down. Secure the originals
and enter responses privately after the session.

> Read each pair on your own, without discussion or AI. Circle the
> version that keeps the characters, objects, actions and consequences
> easier to follow. Consider wording only if it affects meaning. Ignore
> a final sentence cut short. Choose Tie if neither version is clearly
> better, even if both are confusing. For example, if one version calls
> a dog Pip throughout and the other calls it Max throughout, the name
> difference alone is a tie. Skip any pair, take a break or stop whenever
> you wish. Please leave your name off the packet.

## Assignment and handling

Use the audited sample of 280 differing pairs per device, one per
generation batch at most. Split each device's sampled order into 35
groups of eight. All three readers in a panel see its same 16 pairs.
Shuffle the pairs independently per packet and randomize which eight
show the learned policy on the left. Collapse whitespace for print,
preserving all words and punctuation. Never edit or select by quality.

Each packet has eight pages, two judgments per page. Print one copy
of each packet in order. Duplex on A4 with long-edge binding. Check a
single packet before printing the rest. Keep each packet together.
Keep the coordinator workbook private. Mark Use as Yes only for an
eligible, independently completed, consented return. Use Void for an
invalid or withdrawn packet and clear its votes. Keep unissued rows
empty. Transcribe the one unambiguous final mark for each printed
number. Enter explicit Skip as Skip. Leave missing or ambiguous marks
empty. Check the transcription twice against paper. Retain a private
frozen copy after the withdrawal deadline and before unblinding.

## Outcomes and uncertainty

Decode each A or B using the assignment for its exact packet and printed
item. There are no objectively correct answers. Score a learned win as
1, a random win as 0 and Tie as 0.5. Exclude missing and skipped ratings
from the complete triples. For each panel and device average the three
ratings per complete pair, then average those pair scores to obtain
`m0` and `m1`. Calculate the following per panel.

* Conditional score on differing texts
  `C = (5062 × m0 + 5170 × m1) / 10232`.
* Primary score across all held-out texts, giving identical texts a tie
  `P = (10248 × 0.5 + 10232 × C) / 20480`.

Give panels equal weight. Use mean P and a two-sided 95% Student t
interval across the 35 independent panel scores (34 degrees of freedom),
and report the analogous interval for C. This keeps shared readers and
drafts together. Condition on the two archived runs. Do not treat 1,680
votes as independent. Require all 35 panels with at least six complete
triples per device per panel for a confirmatory analysis. Otherwise
describe available panels with both devices as exploratory and report
coverage. Never impute skips as ties. Show sensitivity bounds by
assigning every missing vote first 0 and then 1 on the full design.
Report missingness, ties, opposing votes, pairwise agreement and A/B
position counts. Flag conclusions sensitive to missingness.

For evidence of a useful improvement require a primary lower bound
above 0.5 and a point gain of at least `0.05 × 10232 / 20480` (about
2.50 percentage points overall). This does not establish that the
lower bound exceeds the useful-effect threshold. Report all results
regardless of direction. As context, require the existing timing checks,
no faster fixed policy with lower GPT-2 loss and at most 0.10 percentage
points lower matched-length Distinct-3 than random on each device.
The diversity tolerance is a reporting choice made **after** seeing
the automatic results. It is not independent confirmatory evidence.

The [pilot variance](JMLR_PLAN.md#sizing-the-confirmatory-study) of
0.13431 and assumed within-panel correlation 0.02 give an approximate
panel variance of `0.13431 × (1 + (k − 1) × 0.02) / k` with k complete
pairs. Using a noncentral t distribution with 34 degrees of freedom,
noncentrality `0.05 × sqrt(35 / panel variance)` and two-sided 5% level
gives about 78.6% power with 16 complete pairs per panel and 69.1% with
12 evenly split. These planning approximations ignore the small device
weight difference. They refer to detecting a nonzero difference, not
meeting both decision criteria. One pilot panel cannot estimate the
correlation. Missingness may be informative.
