# TinyStories decoder pilot

December 27, 2026. This local plan follows the [original result](TINYSTORIES.md#reader-study-results).
That result stands. This is a separate exploratory study of decoding,
with 12 new adults. It cannot establish superiority over other models.

## Model and automatic screen

Keep the TinyStories NCM checkpoint, eight-level draft, 4,096-pair
selector, eight refinements per 16 drafts and original unscaled mean
pass at level 12. Compare the ordinary token argmax against contextual
decoding of the very same logits. The only extra data are the first
16 MiB of the pinned TinyStories training split. No human answers or
validation stories enter fitting.

For each candidate token, add its compatibility with its neighbors.
For ordinary tokens i,j the pair score is
`clip(log((count(i,j)/p(j) + 64)/(count(i) + 64)), −5, 5)`.
Here p is the add-one unigram estimate, excluding special-token counts.
Store scores rounded to units of 1/24. Ignore transitions involving EOS
or padding. Begin at the argmax and reconsider the top eight candidates
at even positions, then odd positions. Each half can update in parallel
because none of its positions share an edge. Keep EOS, padding and the
suffix past EOS fixed. This improves or preserves the combined local
objective at each step. It cannot guarantee a better story.

After examining edit counts and adjacent token repeats on 64 development
drafts (seeds 821000–821003), fix the weight at 1.0. Test 16 new CPU
batches of 16 (822000–822015). Compute the mean paired reduction in
per-passage GPT-2 loss with the repository's 128-token scoring limit.
Bootstrap whole batches with 10,000 draws, seed 822016. Also report
space-separated repeated words, affected passages, EOS, length and
Distinct-3 on common first-80-word excerpts. Report failures. Measure
token selection time separately. The two policies use the same number
of refinements but the contextual decoder does extra work. Do not
claim matched latency. Keep the reader pool (823000–823005) disjoint.

## New reader task

Use four groups of three new readers. Each group sees the same eight
new comparisons, four from each refinement route, in different orders.
Draw uniformly within route from differing, nonempty printed texts
without replacement. No filtering by score, repetition or perceived
quality. Use each draft in only one group. Randomize sides with two of
each route per side in every packet. Each comparison appears in both
orientations across its three readers. Include one identical pair and
one author-written role reversal per packet as instruction checks.
These checks never enter the model comparison. Do not replace readers
or exclude votes because of a check.

Give two independent ratings per comparison. Use A2 or B2 for much
clearer, A1 or B1 for slightly clearer, T for no clear difference and
S to skip. First judge continuity of events and characters, then
wording. Ignore a sentence cut short at the end. A smoother sentence
can leave continuity unchanged. Allow a tie even if both stories are
poor. Skips, uncertain marks and blanks are missing, never ties.

This is a pilot of the measurement. Report completion, all five rating
frequencies, side counts, both control results, and agreement on
direction and magnitude. Keep continuity primary. For each scale code
strong preference for the new decoder as +2, slight as +1, tie as 0,
and preference for the original as −1 or −2. Summarize each comparison
across three valid ratings and give the four groups equal weight.
Report route-specific means and coverage as well. With incomplete
triples label summaries descriptive and show missingness. The ordinal
mean is a descriptive convention. Report no significance claim. Do
not extrapolate to unchanged stories or pool with the previous event.

Before a larger study, review the form if fewer than 10 of 12 readers
tie the identical pair on both scales, fewer than 10 choose the coherent
version on the role check for continuity, fewer than 90% of experimental
ratings are present on either scale, or any one magnitude (tie, slight,
strong) accounts for over 90% of ratings on either scale. Apply these
rules to task usability regardless of the direction of the result.

## Collection

Confirm applicable ethics requirements and obtain any required review
before recruitment. Follow the [consent and privacy steps](READER_STUDY.md#before-anyone-participates)
with the new study's contact, retention period, compensation and
withdrawal deadline. Explain that some pairs check the instructions.
Recruit 12 new consenting adults comfortable with English, excluding
earlier readers, researchers and anyone who has seen the materials.
Issue one packet per person in order. Record any deviations separately.
Keep names and consent records outside the workbook.

Give everyone the printed instructions. Allow breaks, skips and stopping.
Keep readers apart. No AI, discussion, hints, time pressure or observation
of choices. Store the original forms securely. Make a second independent
entry from the paper and reconcile discrepancies before freezing the
workbook. Use Void and clear withdrawn or ineligible responses. Close
withdrawals before decoding assignments. Keep responses and keys private.
