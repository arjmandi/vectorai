# Freeze the source boundaries and retrieval diagnostic

[Common reader](CARAWAY-READ.md) · [Location controls](CARAWAY-LOCATE.md) · [Original scorer](https://github.com/google-research-datasets/natural-questions/blob/master/nq_eval.py)

## What is protected

Build sentence boundaries on **all visible words of the page**, before taking candidate or reader excerpts. Preserve the existing sentence heuristic, including abbreviations and case. A covered word in a protected sentence requires every word in that sentence. Original display coordinates are half-open visible word intervals. Never cut the visible parts of a single released token. Retain the original marker set. The extended guard adds the challenge vocabulary from TULIP, common separated negative contractions and a small explicit exclusion vocabulary. Record an all-sentences alternative. The strongest linguistic guarantee available here concerns complete mechanically segmented sentences. Markers do not independently establish truth or scope.

## What counts as finding evidence

The original human panel has five labels per evaluation question and one per training question. Count at least two nonempty votes on evaluation and one in training, separately for short and long. Count a yes/no vote in the short total, including when it disagrees with a textual voter. For a qualified question keep every non-null alternative. Matching an entire set of source-token spans from one annotation, ignoring order and duplicates, counts as a correct literal address. An explicit yes or no must match one of the eligible votes. Count a correct refusal only when the corresponding vote threshold failed. Report decisions separate from positive successes. The first-pass long candidate metric requires exact long token boundaries. The parent metric requires **one** proposed interval to contain all human short token spans of one qualified annotation. No text metric rewards a yes/no-only or empty answer.

Use all 27 rankers and the shared interleaved direct order. Compare transport with the best of every rival (including its own top-level preference and a fusion containing it). Also show a direct-only comparison. Keep every row, and separately report conditional recall. Use paired resampling by normalized title, with the highest-scoring control recalculated inside each draw. Include diagnostics on prior question overlap and a comparison using only those without a known prior question in MRQA. This is a full-page candidate screening task, with no neural solution or full-service timing claim.

## What is possible

For each marked alternative count all non-HTML words in the answer and then all words forced by sentence closure. The union of forced intervals is the least possible exposure, even with unlimited discontinuous fragments. Record individually feasible short, long and same-annotation pairs at every allowance. Record whether a single-interval reader receives every marked word and whether an entire exact source span can be emitted. Keep impossible lengths, multiple answers, conflicting votes and nonanswers as zero contributions to positive successes under the full denominator.

Fit and inspect the training and selection splits first. The evaluation label file stays separate until the entire downstream reading and display policy is sealed.
