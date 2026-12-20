# Which prediction is doing the compressing?

**On these measurements, generic coding saved zero bytes.** We paid for 280 real lossless records, restored each, and checked a SHA-256 reference covering the full normalized angular record. Even the shortest controlled alternative costs 492 B. A single conditional update using the paid regions and the public prior costs 405.40 B on average for the identical path, with a maximum of 446. The field costs 407.55 B on average. These comparisons concern the measured binary path only.

[All receipts](generic-raw.csv) · [Totals](generic-summary.csv) · [Cost](generic-audit.json) · [Encoder and decoder](generic_wire.py) · [Tests](test_generic_wire.py) · [Exact conditional prices](compact-price.md) · [Related work](RELATED.md#predicting-paid-binary-observations)

## Same data, no additional model

Take each [checked 512 B measurement](front-records.json) on the five seen source quartets. Its body is 480 B of ordered compressed region assignments and packed angular signs. Each new record has a 12-byte header covering the version, method and scope, geometry, byte counts, ordering, schedule, one reserved bit and checksum. The body either keeps the region assignment unchanged and codes only signs, or codes the entire body. This leaves 436 body bytes at a 448-byte cap. The nominal 20-byte saving from the packed header is already given to every arm. Nothing is selected using subsequent questions.

| Program | Mean total B, signs only | Mean total B, whole body | Fits at 448 B / 40 |
|---|---:|---:|---:|
| Unchanged body | 492 | 492 | 0 |
| Raw DEFLATE, level 9 | 497 | 497 | 0 |
| Raw LZMA2, preset 3, 64 KiB dictionary | 496 | 496 | 0 |
| Binary count model | 493 | 492.95 | 0 |
| Context-tree weighting, depth 4 | 493 | 492.95 | 0 |
| Context-tree weighting, depth 8 | 493 | 493 | 0 |
| Context-tree weighting, depth 16 | 493 | 493 | 0 |

All compressors reset at every document. We allowed the longer records so we could check actual lossless restoration. They are **ineligible** for a 448-byte semantic score. Counting only the better of the two coding scopes or selecting across all these records does not help. The raw option is always shortest or tied. Against the selected conditional direct program the field still costs 2.20 more bytes [1.10, 3.90] in the [paired comparison](compact-price-comparisons.csv). The unchanged-body method has an exactly constant 492-byte charge on this set. The zero fits do not imply a zero population probability.

## A reference with no learned weights

The [context tree](binary_tree.py) uses the binary context-tree weighting algorithm. Pad the history with zeros. At a node with counts of zeros and ones use the half-count predictor. At maximum depth its accumulated probability is the node's mixture probability. At smaller depths average the node's own accumulated probability with the product of its children's mixtures, with unseen nodes initialized to one. The predictive probability is the corresponding posterior mixture of the local predictor and the relevant child. Use the same 16-bit binary split and the exact shortest byte-aligned [dyadic index](dyadic_price.py) for each tree. [Tests](test_binary_tree.py) compare the online product with independent recursive enumeration for all 64 length-six binary words at four depths.

The [runner](generic_price.py) used Python 3.13.2, zlib 1.2.12 and the Python LZMA binding on the M1 Pro. Total time for all 280 encode/decode checks was 15.38 s with peak RSS 28,049,408 B. The [cost table](generic-summary.csv) includes per-program encoding and decoding times. The initial embedding fit is shared with the conditional comparison. There are no additional model weights.

The failure has a specific scope. With the projection positions and signs separated from the public candidate geometry, bits can look unpredictable to these sequence models. This does not imply incompressibility. A conditional coder knows the next paid region and plane, so it can already predict a sign that looks new in the raw stream. The next controlled comparison should keep that information fixed while changing how the probability changes between blocks.
