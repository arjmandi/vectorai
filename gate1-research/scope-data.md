# Is the denial bound to the right word?

The [first polarity repair](polarity.md) recovered a word at a position where a direct rule had inserted a spurious negation. There was only one independent occurrence. This new test changes **which word precedes the denial** while keeping the entire wordpiece multiset fixed. We can separately move the two words, move the marker pair, or do both.

[Source census](scope-inventory.json) · [Filter census](scope-census.json) · [Source selection](scope_sources.py) · [Split and positions for grading](scope-split.json) · [Overlap audit](scope-audit.json)

## The four versions

The first development excerpt has the following two fragments. Only the first row is original. The other three are artificial counterfactuals, sometimes grammatically or factually wrong.

| Version | Fragment A | Fragment B | Required word before “was not” |
|---|---|---|---|
| Original | rendition was not released | song was originally intended | rendition |
| Swap left words | song was not released | rendition was originally intended | song |
| Swap adverbs | rendition was originally released | song was not intended | song |
| Both | song was originally released | rendition was not intended | rendition |

A single exchange changes the required answer. Doing both exchanges restores the original answer at **the other location**. A fixed guess, a bag of words or a fixed evidence position will fail at least two of the four versions. A rule using only the two swaps' parity can still return the wrong position. With the full same question and word histogram, a reader using only that histogram cannot get the four different combinations of answer and evidence location correct. Four independent writes and reads prevent a difference mask from supplying the answer.

The controlled relationship is **lexical adjacency to a polarity marker**. The word before the auxiliary may be the tail of a multiword expression. For example, “fuel are also expensive” begins inside a phrase. These left words need not be individual grammatical subjects. The test makes no claim about semantic entailment, the full scope of a negation or natural correctness of the artificial passages.

## Which sources entered?

The [TriviaQA paper](https://aclanthology.org/P17-1147/) describes reading comprehension with evidence documents. The local input is the [MRQA shared task release](https://github.com/mrqa/MRQA-Shared-Task-2019) of TriviaQA Web development data. Its 7,785 records and published MD5 match the local copy. SHA-256 is `faf8add436de5a5fa81071a4e7190850d7e9a20acc811439e8a127ba8ec25640`. We use the contexts for this new task. Original MRQA question strings enter grouping only.

1. Deduplicate complete contexts by digest. Among 7,720 unique strings, 3,525 contain a qualifying negative expression in the [broad pattern census](scope_inventory.py). Restrict further to *not*, a second listed adverb, a common auxiliary, different adjacent words on both sides, a 75–1,250 character gap and the [lexical filters](scope_census.py). There are 63 contexts with at least one such pair.
2. In each context try larger gaps first, then earlier offsets. Require a space before each selected word and exact token boundaries. Swapped elements must have equal piece lengths. Take a centered 320-piece excerpt and require the complete fragments to fit with room in the width budget. All four variants must round-trip exactly and contain each selected auxiliary-adverb phrase exactly once. Keep the first valid pair. The filter rejected 23 attempts for unequal lengths, one for width, five for boundaries and 18 for ambiguity. These are attempts and can overlap within a source.
3. Group transitive overlaps of any of the four variants, using 24-piece runs, 16 case-folded whitespace words, the original question or the anchor-pair prompt key. Sort by context digest and take the first fifth of components for development. The [audit](scope_audit.py) also checks every intervention and both NewsQA calibration pools. It found zero 24-piece overlaps with those pools or across splits. Prior exposure by pretrained models remains possible.

| Population | Sources | Records | Total pieces | UTF-8 bytes | Marker separation in pieces |
|---|---:|---:|---:|---:|---:|
| Development | 5 | 20 | 6,400 | 29,864 | 17–290 |
| Reserved | 20 | 80 | 25,600 | 113,288 | 24–298 |

Each record has its own cap. The pilot uses 448 and 512 bytes, including the 32-byte header. The grader can inspect all four versions and the two fragment locations. The writer and reader can see neither. The pilot checks reconstructed words before the contextual lift and downstream QA. The twenty reserved sources have no model outcomes in this inventory.
