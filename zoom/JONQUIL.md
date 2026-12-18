# Does showing the deciding phrase lead to the right answer?

[Which sentences changed?](evidence/CATNIP.md) · [Can we detect an impossible decision?](evidence/THISTLE.md) · [Readers](evidence/MYRTLE.md) · [Stronger alternatives](evidence/LAVENDER.md)

The new display reveals differences between versions on more questions. It could also remove context or highlight an irrelevant difference. To isolate the effect of this change, read the new sentence selections at 48 and 112 words with the same two earlier readers. Reuse the unchanged question-only and complete-passage answers as exact controls. Count all 7,240 requests, 2,057 groups and 1,402 complete quartets. The entire passage fits at 224, so a change of display alone cannot have a positive effect there. Whole groups correct through expansion are a separate outcome.

## Fixed inputs

Compare four display choices made on a single question and its unmarked passage, in CATNIP order 0, 34, 14 and 106. Those are the earlier display, the grouped selector chosen in development, the individually trained endpoint control and the simple score control. All four keep sentences whole, protect the same cue boundaries, carry exact source addresses and keep each earlier word. The address itself must never be shown to the model. At test time no answer, edit identity or companion text can enter the rendering or inference. First freeze token sequences and their original request locations. Continue to require literal equality of all earlier sequences.

## How to avoid unrelated variation

If two displayed strings on one request are identical before tokenization and give the same input IDs, transmit the very same numerical answer to both. Reuse earlier scores only for these exact inputs, including the same question. Recompute new scores in the earlier sorted batches. Preselect a range of old inputs by length for a blind recomputation to measure numerical sensitivity. Repeat the test of padding new sequences to 512 positions. Save exact decisions and compare to their independently rematerialized copies. Never share decisions across requests. This is a paired outcome experiment. No timing saving is inferred from this reuse. Charge the counterfactual cost of reading each requested display separately when reporting work.

## Fixed contrasts

The primary uses the grouped selector and the grouped MYRTLE reader. Compare the earlier display at the same reader and compare the ordinary MYRTLE reader under the new selection. Include both readers on all four displays. Count changed answers and when extra visible evidence converted an error into a correct decision. Identify newly exposed groups with the same definition as CATNIP, keeping also the lost, always and never exposed. These strata describe mechanisms only. Do not select or filter requests by them at inference. The main denominator always includes all cases. Compute passage-paired intervals including controls on every view, as well as comparison with earlier readers. Freeze any additional combination using development data before test grading. This is an exploratory follow-up on familiar test passages.
