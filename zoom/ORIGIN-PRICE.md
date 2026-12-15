# Can we refuse individual computations safely?

The development choice uses 16 possible starts, 512 candidates, clipped conditional corrections of four logit units, double strength and an equal log-odds blend with the original independent score. It uses the original logits as hazards. The ordinary winner uses two possible starts and two units of clipping. Two cheap ones can defeat an adaptive computation that reproduces sixteen perfectly. This experiment measures both.

## Guarantees to test

With all individual and later logits known, use the mass remaining before each candidate to bound its unknown contribution. Compare row-only purchases with a finer option that buys only entries involved in a possible change in membership. Check all of the following views.

* The unordered sets of 8 and 32. Candidate order and tie resolution are defined by the original ranking followed by the new scores with stable ties.
* One independent 1,024-word display and four locked displays at 256, 512, 1,024 and 1,536 words. The outputs are membership sets of full paragraphs. Emit selected paragraphs in source order. The proof does not promise identical scores, a full ordering, or unchanged answers from a stochastic writer.
* Jointly request all these views on one query. Compare the number of purchased starts, evaluations and rounds with computing all 16 by 512, the meaningful upper triangle and the same computations after removing only trivially impossible inputs. Count any extra feature work for skipped pairs separately. Include widths 2 and 32. Check the numerical answers against a separately computed fully observed matrix, resolving unstable ties explicitly if needed.

Use positive bounds and test the display rule against exhaustive small boxes, permutations of endpoints, random mixtures, ties and hostile costs. Freeze the adaptive settings on the eight development titles. Report every actual start and pair that had to be opened or scored, including control computations. For the primary speed comparison start from the same existing source representations and individual ranking, use the same numerical policy and compare the fastest evaluated exact full implementation with the chosen sparse implementation. Separately compare the faster approximate controls including the unchanged ranking and one or two active starts. Include the price of reading the pooled model and features in the new component, disclose everything precomputed upstream, and do not call the speed ratio an end-to-end gain.

[First event factorization](ORIGIN.md) · [Decision rule](ORIGIN-LAW.md) · [Earlier admission guarantees](ADMISSIONS.md)
