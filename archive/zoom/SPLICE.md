# How costly is it to score every change to a reading view?

[Chapter study](DISTINCTION.md) · [Derivation](THEORY.md#742-joining-two-ordered-matches-with-a-short-table) · [First measurements](results/distinction_margins.csv)

## Matching the task

We first compared a routine for first differences to one that also calculated the interactions between neighboring units. That gave the older algorithm more work. This comparison asks all implementations to compute just the same first differences and unmodified scores. It is a test of the price of constructing *training targets* for a writer.

The inputs are tokenized source units, a tokenized human account, and a table of visible units. Compare three compiled procedures on one CPU thread.

1. Store the integer row of longest common subsequence lengths after every unit boundary. Keep one rolling suffix row. Skip words missing from the target. For a change, split the target where the partial lengths add up to the largest value.
2. Use [Allison and Dix's bit recurrence](https://www.cantab.net/users/mmlist/ll/Publications/1986IPL/) with a common visible prefix. For each change, play the rest of the visible words forward. This implementation has no prefix table, reverse masks or split calculation.
3. Use the same bit recurrence for both directions and the [eight-position join](native/ordered_margins.cpp) from the chapter study. This shares both sides.

Test the 24 archived fitting examples first. Require the previous integer hashes to match. Add synthetic cases with very repetitive text, mixed vocabulary or sparse overlap. Vary target length from one to 8,193 positions. Include fully hidden and fully visible groups as well as very short views. Check all three on the entire collection. On smaller randomized and boundary-length tests independently recompute individual scores with RapidFuzz.

## Timing and interpretation

Warm each method once on every input. In five rounds randomize the order of the problems and the three methods independently. Measure two intervals per method. Start once from token codes and once from tokenized words, with the second timing including conversion to codes. Both include masks, allocations and returning the arrays. Exclude compilation, loading books and checking results. Repeat a fixed number of times for small cases to reduce timer effects. Use medians over whole rounds, separately by collection and timing definition. Check the arrays after timing. Report the fastest competitor even when it beats the proposed procedure.

Provide the actual size of each prefix allocation. This is a component of memory. It excludes term dictionaries, match masks, lookup tables, temporary buffers and the inputs and outputs. A smaller table is not sufficient to conclude that peak process memory fell. The computer can also be serving the book experiment on the GPU. These measurements do not measure text quality, the cost of serving a question or the price of compiling an entire book.
