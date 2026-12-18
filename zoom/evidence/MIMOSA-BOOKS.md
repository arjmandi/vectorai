# How far did more possible quotations help on 60 books?

[Plan](../MIMOSA-VIEWS.md) · [Development results](MIMOSA-VIEWS.md) · [Inputs](MIMOSA-FORECAST.md) · [Choices](../results/mimosa_decision.csv) · [60-book grades](../results/mimosa_test_books.npz) · [Reference ceilings](../results/mimosa_test_bounds.csv)

**Finer resolution helped principally between 16 and 1,024 possible spans.** For the same fixed question and reader, the last expansion from 1,024 to all spans changed the three totals by 0, 0 and +1. The source budgets never changed. These are exploratory counts on known books. The primary tests against the full competitor pool require a separate reselected comparison.

A candidate is an interval in one of the five retrieved passages. A display can cover several likely intervals. Before rounding, the solver adds the probabilities of the intervals made visible by a choice of source words. The reader predicts a distribution first, then decides which words to retain while making the earlier selections permanent. The experiment varies how much of that distribution is used. It does not time an early exit from the underlying neural computation.

## Exact support in 1,800 questions

| Method | 48 words | 112 words | 224 words | Questions dropping earlier words |
|---|---:|---:|---:|---:|
| First 16 spans, whole sentences | 693 | 1,076 | 1,200 | 0 |
| First 1,024, whole sentences | 700 | 1,105 | 1,270 | 0 |
| **All spans, whole sentences, joint** | **700** | **1,105** | **1,271** | **0** |
| All spans, whole sentences, independent | 704 | 1,108 | 1,274 | 1,469 |
| Guarded alternative chosen on development books | 735 | 1,109 | 1,269 | 0 |
| Direct method chosen on development books | 730 | 1,107 | 1,270 | 693 |
| Highest observed per width among all 480 settings | 743 | 1,113 | 1,280 | varies |

The first four lines use the same extended transport model. The registered primary retained every earlier word and broke zero source guards. Its 13 empty first views count as failures. The independent alternative dropped 20,686 earlier positions across expansions, despite its slightly higher recovery. The guarded variant accepts some partial sentences. No method is credited with understanding negation from these numerical checks alone.

## How much room remains?

Even with the reference, an unrestricted source window could show 1,271, 1,494 and 1,501 literal targets within the three budgets. The cue guard gave corresponding upper bounds of 1,185, 1,479 and 1,498, and a whole-sentence rule gave 1,113, 1,473 and 1,498. These are source limits before retrieval. They include the same 299 missing targets at every width. Changing a rule changes the ceiling and the risk of misrepresenting an answer.

The [view receipts](../results/mimosa_test_views.csv) cover 2,592,000 displays and 5,815,345 source runs. Repeated construction and address checks reproduced the counts. The [grade record](../results/mimosa_test_record.csv) covers 160,625 distinct displays as counted within books. Outcomes, solver totals and loss of earlier words can be replayed by book from the public grades. The reference marks were used for scoring after placement.
