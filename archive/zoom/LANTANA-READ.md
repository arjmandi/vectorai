# Can we measure every local change in the answer?

[Hypothesis](LANTANA.md) · [Identification limits](THEORY.md#1031-what-can-another-reading-reveal-about-a-fixed-answer) · [Sentence masks](src/lantana.py)

Use the unchanged [grouped English model](evidence/LOBELIA.md), its previously chosen checkpoint and the same inference precision. Capture the three raw scores for every subset within a request. The empty subset is the original question-only observation. Each request must get an independent complete set of observations even when another request has the same question. Use no labels during capture or any derivative calculation.

- Pack consecutive complete requests into blocks of at most 8,192 sequences. Expand each original display alone and check every subset against the rendering from the full request. Regenerate and hash the exact unpadded IDs for each block. For all four ordinary views compare these IDs with those used before.
- Bucket lengths upward to multiples of eight and fill batches to 16 using repeats. Charge the padded work. Log unpadded tokens, padded tokens, batches, elapsed inference and setup per block, plus fingerprints. Require all four original logits per request (each a triple) to match the corresponding earlier observation exactly.
- Make a second forward pass after shuffling items independently within length buckets and changing batch slots. Require identical scores, token totals and full output hashes. Keep private block files only for equality checks and interruption recovery. A block reported as recomputed must have a fresh forward pass.
- Include both development and comparison panels. Count the price of reading all subsets versus reading only the original views or only the empty, full, single-sentence and single-removal panels. Record real elapsed work under its actual conditions. No shared machine timing will count as evidence for a speed claim.

This test measures the consequences of changing which evidence is seen. The model generates the scores. The gradient of their extension can then be computed exactly. No interpretation of generated pixels or changes to the given equation are required.
