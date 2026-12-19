# How many perfect checks settle three differences?

**A fixed order with early stopping beat both proposed lookahead rules.** Testing the longest relevant passages first took 7,591 containment checks on the 1,800 book questions. Asking every indispensable question up front took 18,488. Checking in display order took 9,390 checks but inspected fewer words. The check count alone rewards long queries.

[Study plan](../ASTER.md) · [What the earlier grid loses](ANEMONE.md) · [Proofs](../THEORY.md#927-which-containment-probes-are-necessary) · [Book counts](../results/aster_books.csv) · [Paired comparisons](../results/aster_summary.csv)

## Only the measurements change

The policies receive the two actual screens at each width. Their task is to determine the three signed differences in complete-phrase hits. Each question to a perfect oracle names one contiguous source interval in one passage. The reply is one bit. The questioner cannot consult the hidden quotation or a list of correct positions. Credits can be established by any occurrence. We verified agreement with the literal source checks and with the earlier saved grades. The estimates are exploratory. All 1,800 requests remain present. The two readers differed on one or more grades for 157 questions. On only 52 questions could the three differences be proved from screen geometry alone.

| How to choose the next check | Checks | Source words examined | Reached the minimum on available runs |
|---|---:|---:|---:|
| All indispensable runs, no stopping | 18,488 | 824,471 | — |
| Grade each screen with propagation | 10,133 | 427,782 | 403 |
| Shortest first | 14,595 | 481,084 | 113 |
| Random fixed order | 9,953 | 477,919 | 234 |
| First appearance in the six screens | 9,390 | **420,319** | 370 |
| Longest first | **7,591** | 531,146 | **568** |
| Minimize sum of remaining sizes after one step | 9,590 | 428,469 | 384 |
| Minimize worst remaining size after one step | 8,579 | 482,573 | 257 |

All orders after the first row skip resolved work and can stop early. A yes implies yes on enclosing runs. A no implies no on subintervals. A comparison can also finish when both unresolved disjunctions become identical. One common run cannot simply be deleted at the outset. If one reader alone has another matching excerpt, the common run can decide between a tie and a win.

The longest-first rule used 2.44 times fewer checks than the shortest universal fixed list and read 1.55 times fewer words. Against the best fixed order with stopping, the balanced and worst-case lookahead rules **added** 1.111 [0.889, 1.339] and 0.549 [0.477, 0.623] checks per request. Whole-book draws reselected the best order 10,000 times. The worst-case rule also lost on words to display order. Longest first had the lowest check count against all five fixed rival choices.

## What further adaptations could achieve

Using true outcomes **after the runs** we computed the smallest possible certificates. With queries restricted to the displayed runs this cost 4,991 bits. Even a reader that always found such a certificate could improve on 7,591 by at most 1.52×. Allowing any contiguous probe reduces the lower bound to 3,616. A factor of two would now require a procedure within 179 checks of this clairvoyant count. An oracle that returns a sentence-sized bit and one returning a passage-sized bit have different physical costs. Neither computation is a timed reader.

The [448,940 earlier apertures](ANEMONE.md) already settle the vector of three differences on 1,008 requests. Starting there, longest first needs another 2,188 probes. That makes **451,128** total probes and 13,882,332 inspected words. Including preparation changes the comparison to the fixed list of remaining checks from 1.70× to 1.003×. This is a direct warning against counting only the last stage.

## Independent checks

On [512 screen configurations](../results/aster_exact.csv) the smallest fixed query set agreed with exhaustive search over every possible measurement subset. For 16,128 combinations of hidden world and initial information, both certificate calculations agreed with the respective exhaustive minima. Across 112,896 policy outcomes every transcript excluded all possibilities with a different correct answer. The tests include displays of zero length and matching evidence sets of arbitrary multiplicity on up to four positions.

The primary comparison uses the same fixed leaders as [ANEMONE](ANEMONE.md). These are theoretical and simulated costs of **checking a comparison**. No language model learned to produce these perfect bits, no new answer was generated and no inference speed claim follows.
