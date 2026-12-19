# From full articles to a common neural reading test

[Panel](CARAWAY.md) · [Ranker](CARAWAY-LOCATE.md) · [Direct shortlist](src/caraway_rank.py) · [Baseline reader](https://huggingface.co/deepset/minilm-uncased-squad2)

This is a follow-up to the book results. Full-page validation answer grades remain unopened. In particular no label, answerability flag or opinion of a reader trained on these new target sentences chooses the supplied candidates for the validation panel.

## Candidates

Rank every supplied long-answer candidate. Keep the 27 controls defined in the ranking code, including the first top-level candidate, the nine basic orderings in total, the three fits, two reciprocal rank fusions and the 13 stable rerankings that put top-level candidates first. A rank starts at one, fusion adds $1/(10+r)$, and equality preserves source order. The direct fusion uses BM25, coverage, two local concentration measures and the lexical and context fits. Another fusion includes transport. To give every reader an identical and independent input, interleave the ranks of the **direct context fit, that fit with top-level priority, and direct fusion** in this order at each rank. Drop only repeat candidate identifiers. Stop at 16 candidates or the end of the page. Keep duplicate text and nested intervals. This choice intentionally requires no field values. Out-of-fold predictions on fitting rows omit the normalized title of the page. The 887 selection rows and 7,830 evaluation rows get the full fit. Check that the locator sees no answer annotations when placing its selections.

## Neural observations

Use the local unmodified deepset MiniLM SQuAD2 checkpoint from the earlier work. It receives each candidate once with the complete question up to a fixed maximum. Use an input budget of at most 256 WordPieces, with at most 60 question tokens. Wrap the question and one literal candidate excerpt in the tokenizer's regular classification and separator tokens. Select the longest feasible excerpt around the strongest direct 12-word local concentration point, splitting ties toward the earlier start. In candidates shorter than the allowance retain every word. Preserve the mapping to original word and token identities. A word too long to fit has no answer observation. All skipped, empty or zero-candidate rows remain in the denominator. The neural input can be cropped independently of the final protected display.

Keep the start and end logits at source word boundaries and the classification position. Use a single specified numerical implementation per comparison and measure discrepancies from full float32 on a development pilot before freezing that implementation. The experiment is for quality and identification of bottlenecks. Hardware timing while another model runs, a single excerpt and the cost of a stored neural response are all ineligible as full service comparisons.

## Decisions yet to freeze

Before grading full-page evaluation labels, freeze reader features, answer endpoints, abstention rules, placement policies, direct alternatives and the evaluation definitions. Use only fitting or selection grades for any of these choices. Evaluation must include the best direct neural alternative at every width, and keep absence, contradictory answers, split source tokens, unanswerable pages and hard examples. Do not rank these systems against official leaderboard F1 on the basis of coverage under word budgets.
