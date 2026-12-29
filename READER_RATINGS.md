# TinyStories continuity rating pilot

**Protocol only.** The [earlier paired study](READER_STUDY.md) asked
readers which version they preferred. This pilot tests whether readers
use a range of scores when they see one version at a time. It concerns
allocation on the frozen generator, separate from the edited depth tests.

## Running the pilot

1. Before recruitment, confirm the applicable ethics review or exemption,
   consent procedure, privacy and retention plan, compensation terms and
   withdrawal deadline. Explain the purpose, possible upsetting content,
   voluntary participation and how to withdraw by packet code. Obtain
   consent for research use. Keep any consent records separate.
2. Recruit 12 new independent adults who can read English and have not
   taken part in the earlier studies. Print the single sheet on A4.
   Check the first packet for clipping. Group the four pages bearing
   each code C01–C12. Shuffle the packets and give each person one unique
   packet. Keep the workbook and other packets out of view.
3. Readers work alone without discussion or AI. Ask how easy it is to
   follow who does what, which objects they use and how events fit
   together. Ignore an unfinished ending. For each of 12 excerpts mark
   1 (very hard), 2 (hard), 3 (mixed), 4 (easy), 5 (very easy) or Skip.
   People may pause or stop at any time. Do not collect names on packets.
4. Enter marks in a copy of the workbook by packet code and story
   number. Leave unmarked or ambiguous answers blank and log ambiguities
   separately. Keep explicit skips distinct. Double-check every cell
   against the original forms. Record deviations and withdrawals. Freeze
   the verified returns after the withdrawal deadline before opening
   the sealed assignment. Keep all individual records private.

## Sampling and analysis

The [packet generator](tests/reader_ratings.py) samples 72 drafts
from 72 distinct held-out batches in the original reader experiment.
It excludes the 560 previously displayed pairs and their texts. On each
of two devices it takes 18 drafts refined only by the learned policy
and 18 refined only by random allocation. The alternatives must differ.
Six panels of two readers each see complementary versions of the same
12 drafts in the same randomized order. Each reader sees three direct
and three refined texts in each disagreement group.

Report packet returns, missing and skipped marks, the score distribution
by reader and the number of complete draft pairs before interpreting
differences. As a feasibility target, seek at least 60 of 72 complete
pairs and at least three distinct scores from at least nine readers.
If either target fails, revisit the instructions or scale before sizing
a larger study. Keep all valid ratings even if a reader uses one score.
Never impute missing scores or replace readers based on their answers.

For each complete draft subtract the direct score from the refined
score. Within each panel subtract the mean change on random-only drafts
from the mean change on learned-only drafts. Show each panel contrast,
their equally weighted mean and the range of means when omitting one
panel at a time. Report any panel missing an entire group separately
and omit it from the contrast. Each difference uses two different
readers. These are descriptive comparisons on an ordinal scale with
six reader pairs. They do not establish a population effect. Keep this
sample separate from the earlier votes. Plan a larger study with a
prespecified meaningful effect and allowance for reader and draft
variation before testing a claim about continuity.
