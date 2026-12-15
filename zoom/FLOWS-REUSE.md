# Can we afford to retain the winning phrase of every property?

[Archive protocol](FLOWS-ARCHIVE.md) · [Position alphabet](THEORY.md#326-a-finite-address-space-conditional-on-the-source)

## Why try again?

The first [complete archive](results/fact_apr_dev_archive.csv) for 45,940 articles exposed a failure. We used the optimal fixed width for a vector of arbitrary addresses in an article, then compressed it with the article. Its 8-article blocks took 15,909,343 bytes. The simple 64-bit addresses compressed with the same articles took **less**, 15,581,741. A direct bit width per address did better still. The common text-only archive was 12,280,315. We know the counts and file sizes. We have yet to test the new design. Neither this experiment nor its predecessor looks at any development questions or answers to choose a quotation to store. The workload selected which articles to retain.

The 1,702 control articles contain 34 proposals each, with on average only 10.31 distinct answers counting character locations. Some properties consistently pick the same location, even when the relationship is absent. Among 17,542 distinct locations, 17,261 have no alphanumeric character immediately before or after their quotation. Most start in the first sentence. We can make common locations cheap without preventing the writer from pointing inside a word.

## Test

Keep the common text file exactly unchanged with eight articles per block. Add a separately seekable stream bound to its content. Fit cheap prefix codes on the **control** articles for references to earlier roles, likely starts and distances to ends. No network, attention, language-specific word list or second tokenizer at read time. Count the codebook, block index, integrity information and padding as extra bytes. Report overlap of the two collections. Also measure efficiency on the articles that did not occur in control.

1. For a comparison with the same access pattern, try the fixed 64-bit vector, the packed choices and easy direct alternatives that exploit repeated addresses. Include the price of reading the same text and direct lookup. Show the outcome if the direct method wins.
2. An engineering goal is a side file no larger than one tenth of the same searchable source. No claim that this is a universal lower bound. Keep total file sizes primary. Hold input, exact outputs and query language fixed. Assume a compatible decoder. Measure setup and 10,000 random lookups separately, repeated three times. Report preparation work once and seek overhead separately from reading, training and answering a multi-article question.
3. Require agreement in **every** role with the already verified archive, even for nonsense requests. Include a text-only control. Exercise empty and partially blank sources, absent codes, repeated phrases, non-letter scripts, corruption and incorrect source identity. The previous mixed code suffices for the fictional offline demonstration. Do not select more favorable cases for the size comparison.

A positive result establishes the cost of retaining this particular answer interface. A simpler process that directly predicts the same addresses can use the same compression. A cheap high-confidence error about a role the article never discussed is still an error.
