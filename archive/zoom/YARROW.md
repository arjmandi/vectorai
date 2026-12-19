# Can finer search recover the quotations the benchmark asks for?

[Original task](GUTEN.md) · [Frozen rankers](GUTEN-RANK.md) · [Prior results](evidence/GUTEN-RETRIEVAL.md) · [Goals](GOALS-UPDATE.md)

This is an exploratory audit after the original measurements on 3,000 questions from 100 books. We already know the recall curves at 1, 2, 5, 10 and 20 and the original availability ceiling. No ranker, book, target, question or display is being changed.

## Where did evidence disappear?

For each question, count the first original passage with the exact nonempty lowercased substring. Reconstruct the original per-book counts of hits, discounted hits, generating passages and words searched from all twenty rankings, and add rank three. Contrast the frozen complete reader with the strongest of the nineteen other rankings, reselected separately for each metric, cutoff, panel and whole-book bootstrap sample. Report the same decomposition on the 60 evaluation books, and for all 100. Use 10,000 paired draws per panel, seed 281218 plus the number of books. Give both pointwise and joint checks across cutoffs. Keep all questions including failed and impossible ones.

Among strict misses at every cutoff isolate unavailable text, available text beyond the cutoff and ranker success. Also report when the ranked list reached the original generating passage even though the required exact phrase was unavailable there or anywhere. Such cases cannot establish a semantic or retrieval error from this measure alone. Check the first and last covered word offsets and the original 48, 112 and 224 word ceilings independently.

## What kind of mismatch?

For attribution only classify absent phrases by the **first** successful test anywhere inside one released passage. Try trimming and collapsing whitespace, then NFC and typographic quotation and dash substitutions, then a sequence of contiguous alphanumeric tokens, then the same sequences ignoring diacritics. Also test a stream of tokens across original passage boundaries to diagnose segmentation. Mark empty requests and remaining failures. Give separate outcomes at the generating address. Normalize neither the ranker's inputs nor the official metric. Crossing a boundary, editing the text, finding a related passage and approximate matching never earn a hit.

As an independent diagnostic, compute minimum unit token insertions, deletions and substitutions against a contiguous substring anywhere inside the generating passage. Audit exact equality of a contiguous token match with distance zero. Count one-edit and larger discrepancies, and report when target negation cues have no counterpart **anywhere in that passage**. This only tests a small explicit inventory and never licenses removing, supplying or correcting a cue. Release no source prose, questions, answer keys or normalized strings.

## External references

[TopoChunker, Table 1](https://arxiv.org/pdf/2603.18409#page=6) reports recall and discounted gain at three and five. [The original study](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4) reports five other cutoffs on the release. [Passage segmentation](https://arxiv.org/pdf/2501.09940#page=4) reassigns some targets, and [the six-method replication](https://arxiv.org/pdf/2602.16974#page=6) defines paragraph overlap. Discuss these differences before comparing any numbers. An unpaired published result with a different segmentation, model, scoring rule or denominator cannot establish a win on this task, particularly for a continuous 48-word view.
