# Can we stop while a quotation score remains uncertain?

[Design](../HOLLY-PATH.md) · [Refinement proof](../THEORY.md#1048-refining-only-an-undecided-path) · [Shared-run proof](../THEORY.md#1051-a-certificate-for-the-difference-between-two-rounded-displays) · [All counts](../results/holly_path.csv)

**All 157,807 decisions agreed with direct enumeration**, including every tie. A decision is one distribution and one of 13 starting or stopping rules. These rules share 12,139 small integer distributions. Enumerating all the feasible nested triples amounts to 6,022,226 triples across the distributions before repeating the comparisons.

Use all subsets of one to five words as potential displays. For $n$ words, allow at most $\max(1,\lfloor n/3\rfloor)$, $\max(1,\lfloor 2n/3\rfloor)$ and $n$ words across the three screens. Score each display by its enclosed mass divided by two and rounded down. Add the three resulting integer scores. Break path ties by the increasing bit masks of the three displays, in order. Never choose between ties using an answer key.

| Prior information | Decisions without any extra measurements | Distinct extra measurements in total | Most rounds |
|---|---:|---:|---:|
| Only total passage mass | 120 | 130,198 | 15 |
| Elementary, one cell | 5,891 | 9,661 | 5 |
| Ordered, one cell | 9,827 | 2,678 | 4 |
| Elementary, four-word cells | 9,138 | 3,511 | 3 |
| Ordered, four-word cells | 11,100 | 1,097 | 2 |
| Elementary, two-word cells | 11,884 | 255 | 1 |
| Ordered, two-word cells | 11,934 | 205 | 1 |
| One-word cells, either bound | 12,139 | 0 | 0 |

An extra measurement is the probability mass of **one contiguous run** in the source, reused in every display and paid for once per decision. In each round measure the unresolved runs of the path with the largest upper score unless the answer is already certain. The ordered and elementary rules start from the exact same marginal record. The figures exclude the cost of obtaining it. The one-word record already reveals the full distribution.

**What did not help?** The additional comparison that cancels common runs gave exactly the same results and measurement counts as the ordered rule at every cell size. A total of 12,126 of the 12,139 distributions had multiple maximizing paths. Revisiting the same runs, a zero score for small masses and ties are common in this population. The tests include arbitrary menu omissions, distinct physical passages, invalid measurements and an example where ignoring the remainder in rounding changes who can win. The exhaustive population is deliberately small. It makes no claim about saving time on books.
