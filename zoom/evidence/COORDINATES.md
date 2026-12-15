# Can yesterday's evidence survive a change of edition?

**Yes, under a specific test of compatibility.** We moved all 30,687 marked sentences from the December source to the April source with every visible position intact. Carrying the old sentence numbers failed on 289 addresses, including 70 now outside the document. Searching for each normalized quote also recovered every one. The equation gives a precise guarantee under resegmentation. A direct position index gives the same guarantee.

[Plan](../COORDINATES.md) · [Reader comparison](TWOWIKI.md) · [Proof and limits](../THEORY.md#314-integrating-a-coordinate-through-changes-of-sentence-boundaries) · [Mapping](../src/two_coordinates.py) · [Experiment](../experiments/two_coordinates.py) · [Tests](../tests/test_two_coordinates.py)

## First, keep the answer fixed

The authors released two versions of [2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop). All 12,576 public development question strings, candidate title sets and reference addresses matched. We collapsed duplicate titles to one article per title within a question. All **125,237** resulting article pairs had the same ordered Unicode code points after removal of whitespace. No marked quotation was empty or incompatible. This unusual natural experiment separates article identity, sentence boundaries and the underlying source.

The task here supplies the earlier quotation. Define a density of one at every non-whitespace code point, zero elsewhere. Its integral counts positions from the beginning of the article. Store the ranks of the quotation's first and last included characters. The same ranks identify that occurrence in an edition whose visible stream passes the compatibility test, even when the quote repeats. Taking whole new sentences that intersect the ranks can add characters. Reversing this transformation to reproduce spaces and line breaks requires the original surface.

| [Where to look](../results/twowiki_coordinates_rules.csv) | Exact addresses | All quotations exact, questions | Missed positions | Added positions |
|---|---:|---:|---:|---:|
| Same sentence number | 30,398 | 12,295 | 21,729 | 12,386 |
| Most similar single sentence by character multiset F1 | 30,480 | 12,372 | 2,268 | 6,890 |
| Select whole intersecting sentences | 30,518 | 12,409 | 0 | 8,955 |
| First matching normalized substring | 30,687 | 12,576 | 0 | 0 |
| Require a unique normalized substring | 30,687 | 12,576 | 0 | 0 |
| Exact endpoints, fixed or adaptive | 30,687 | 12,576 | 0 | 0 |

All counts charge the union of positions within an article and question. There were 3,393,292 distinct required visible positions when counted this way. **None of the reference quotations repeated** in its own normalized article, so this panel cannot establish an accuracy advantage over substring search. In a source with two occurrences of “yes”, the two positions differ even when their substrings are identical. Whitespace normalization can collapse “now here” and “nowhere”. This method should refuse incompatible streams and preserve the original characters for literal use. These are counts of positions, not adjudications that two texts have the same meaning.

## Does more resolution help?

Reveal one binary digit of each endpoint's normalized location per level. Show everything from the beginning of the first possible cell to the end of the last one. Every level retains the target. The reader can see exactly what uncertainty is being removed. Here higher resolution *narrows* a known location. Adding explanatory context around a selected passage is a separate operation.

| Bits per endpoint | Cells per article | Exact question sets | Surplus positions | Mean position F1 |
|---:|---:|---:|---:|---:|
| 0 | 1 | 207 | 11,823,826 | 44.95 |
| 4 | 16 | 325 | 620,405 | 91.26 |
| 8 | 256 | 4,981 | 27,026 | 99.53 |
| 10 | 1,024 | 11,052 | 2,271 | 99.96 |
| 12 | 4,096 | 12,572 | 4 | 99.9999 |
| 13 | 8,192 | 12,576 | 0 | 100 |
| 20 | 1,048,576 | 12,576 | 0 | 100 |

The cells are mathematical possibilities. The index does not allocate a bitmap of that size. The first universally exact uniform level in this run spent 797,862 endpoint bits. Direct integer ranks sized to each article spent 544,256 bits. Stopping whenever the next endpoint was forced spent 522,936. The adaptive saving over direct ranks was **3.92%** on the endpoint stream, before source identifiers, lengths, text, compatibility checks, reader weights or any other information. The [proof](../THEORY.md#315-exact-depth-for-an-adaptive-endpoint) caps the saving at one bit per endpoint under this convention. The result gives no evidence that one can compress an arbitrary book into a few equation parameters.

## Now change the reader

Both frozen readers were also run directly on each edition. The question, addresses and title classifier stay the same. The source inputs and sentence classifier change independently. Scoring here uses the actual benchmark indices.

| [Sentence model](../results/twowiki_cross.csv) | December input, EM / F1 | April input, EM / F1 |
|---|---:|---:|
| Trained on December | **91.09 / 95.41** | 89.62 / 94.69 |
| Trained on April | 89.82 / 94.85 | **88.98 / 94.41** |

The 2.12-point diagonal difference is not a pure effect of edition. With the December coefficients fixed, 1.48 points disappear on the later source. With April coefficients fixed the same change costs 0.84 points. Changing inputs can also invalidate an article table keyed by exact wording and line boundaries.

There are **281** questions where at least one original reference points to different visible positions. On these, December got 246 exact benchmark sets and April got 120. On the other 12,295, the counts were 11,210 and 11,070. The shifted group therefore accounts for 126 of the 266 net difference, with 140 on the stable group. This is a decomposition of paired outcomes. These groups can differ in difficulty. On 6,489 stable questions needing a later line, April still missed **1,116**. Address drift explains only part of the gap.

## Did the retrieved words change?

In this last comparison the earlier labeled positions define the target. We transport **predictions**, never a reference, then compare them with reading the new source. The upstream decisions were independent. The underlying word boundaries need not match. “Complete” permits extra text while “exact” requires the same position set and nothing else.

| [Primary reader on 12,576 questions](../results/twowiki_coordinates_transfer.csv) | Exact | Complete | F1 | Visible positions per question |
|---|---:|---:|---:|---:|
| Keep December predictions as tight intervals | 91.09% | 91.12% | 95.25 | 269.53 |
| Expand them to April sentences | 89.93% | 91.16% | 95.14 | 270.25 |
| Keep December numbers unchanged | 89.14% | 89.54% | 94.69 | 268.82 |
| Run the April reader afresh | 88.43% | 89.31% | 94.54 | 269.37 |

Between the two readers 616 sets of numbers changed and 682 visible position sets changed. In **124** cases the numbers agreed but marked different text. In 58 the numbers differed and marked the same text. Even among the 11,089 questions both readers scored exactly right on benchmark addresses, 115 displayed different positions. This is why a saved prediction needs both a source version and an explicit coordinate convention.

The [difference](../results/twowiki_coordinates_effects.csv) in exact position sets between transporting predictions and recomputing them was +2.66 points [2.06, 3.10], with 432 improved cases and 97 declines. The corresponding change was +2.40 points without a role table and +2.58 for adaptive readers. These are exploratory 95% resamples of linked groups using the **older reference convention**, which favors predictions made in that system. They do not prove that the older output is more truthful. The [consistency check](../results/twowiki_coordinates_check.csv) and [per-question measurements](../results/twowiki_coordinates_cases.csv) support inspecting this distinction directly.
