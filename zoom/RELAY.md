# Can repeated names share a single pass through the evidence?

**Why this matters.** A model has already read a passage, and each word has two endpoint scores. The last part of the task is to decide what to show. In a [live service](evidence/CLERK.md) the larger reader spent 8.23 of its 36.23 seconds on those decisions. The protected student spent 8.61 seconds on them, even though its neural pass took only 11.35. We want to spend this time on harder questions or give it back to readers.

## Science

Under the [four-count model](TALLY.md) an answer is a **distinct normalized string**. It can be supported at several locations. Adding the probabilities of individual occurrences can double count, and pretending each is independent can misprice a list. The [existing exact calculation](native/census.cpp) can scan a passage again for each repeated answer. A repeated paragraph can have quadratically many such strings.

Can we recover **every** name probability, conditional on the number of source intervals, in time proportional to the number of possible pairs plus preprocessing? The new method must give the same canonical source span for each name, preserve the probability of silence, handle overlapping occurrences and work when some words normalize to several symbols or none at all. It should use only nonnegative sums and products on the underlying weights. Subtraction of nearly equal probabilities would make a rare name difficult to trust.

## Architecture

Compile a range table of transformations acting on partial answers. A transformation returns both the change to completed paths and the mass of starts **created inside the range**. That extra channel lets a reader temporarily withhold a matching start without subtracting it from a total. Use a queue for pending matching starts. Output a membership probability by identifying the first successful occurrence in each full answer. Compare an indexed version for all names with selective access to the same transformations.

Include the previous dense and screened readers and an option to tighten the screen for one forecast. When the [second opinion](evidence/GRAFT.md) needs the entire old table for its features, preserve the table. Give the single-forecast shortcut only to requests that need the displayed quotations alone. Denote changes in precision and identify every change in a display or an address.

## Comparisons

[Semiring algorithms](https://aclanthology.org/D09-1005/) are a standard way to propagate numerical quantities over structured language decisions. We use four saturated counts. [Disjoint sparse tables](https://algorithm.tamnd.com/disjoint-sparse-table/) give constant-time access to a precomputed product over an interval. [Power-of-two substring ranks](https://cp-algorithms.com/string/suffix-array.html#comparing-two-substrings-of-a-string) permit exact grouping. Our question is whether these techniques can be combined with the matching-occurrence exclusions to avoid a whole scan per repeated string, including the category for three or more hits in the interval-set model.

Start with exhaustive enumeration, adversarial repeats and checks against the old calculation. Then measure the existing requests. Observe separately how much a speedup of the decision step could ever reduce the total. The same code improvements should be available to each competing service.
