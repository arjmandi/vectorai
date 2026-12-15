# Can another person compile a new book with no learned weights?

[Reader](CATALOG.md) · [Graph equation](THEORY.md#399-a-book-writer-that-needs-only-the-source) · [Earlier tests](evidence/BOOKS.md) · [Reader code](src/catalog.py)

The primary reason to supply a separate writer is practical. Local checkpoints and the original training texts are not needed to build an ordered book from new text. A second reason is scientific. Does the propagation through repeated words and neighboring sentences change anything that a reader could notice?

**Before applying the open writer to the BookSum test books.** The same books have already been examined in earlier studies. No new parameter search is planned. Use all 17 volumes, all 467 supplied chapters and their 949 synopsis queries in the 15 volumes with chapters. Use the existing exact source spans, supplied ranges, [paired limits](PROMISE.md) and unstemmed ROUGE-L calculation. Compare three writers with identical word limits and protection of supplied chapters. Every chapter view must retain every sentence of its corresponding book view in that chapter.

* **Source.** A frequency and location model computed from the current manuscript alone. Solve the word-and-sentence diffusion until the estimated residual in the maximum norm is less than one part in a million. Retain the complete wording, locations and display plan.
* **No diffusion.** Use the input to the diffusion unchanged, keeping every subsequent step including the local adjacency and coverage bonuses. This isolates what propagating information through the book changes.
* **Learned.** Rebuild the previous reader with supervised sentence scores and a trained normalization for chapter retrieval. Charge its shared model separately. It also retains the original text.

For lookup use the same compact offline vocabulary and known spellings. Test both a full description and its first 24 words. Supply the book, require only the correct chapter, and count a missing match as a failure. The first two writers have identical lookup scores by design. Check their actual decisions. Average queries per chapter, then chapters per book, then titles equally. Compute descriptive paired intervals across titles using 10,000 resamples with seed 9452. Keep the 17-title overview and 15-title chapter panels separate. Record the size of the full text, archive, additional search file, number of words, solver steps and residual. Do not treat the side file alone as the price of storing a book. Timings during concurrent training are for resource accounting.

Separately compile the four public demonstration books with the source-only procedure and replay their example searches, including all requested widths at 1, 21, 39 and 119 words, checking address integrity and containment. A user can repeat that check with the repository and a CPU installation. Those queries are illustrations. No benchmark accuracy follows from them.
