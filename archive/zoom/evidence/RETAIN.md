# Can we protect the first quotation?

**On 109 contracts, the short view offered at least one correct quotation on 917 of 1,047 relevant statements, up from 868.** Two initial views were empty, down from 135. The overall cost was four fewer complete evidence sets on net, out of 3,141 views. A simpler scoring rule produced one more complete set than ours.

[Design](../RETAIN.md) · [Choice rules](../RETAIN-FIT.md) · [Fitted choices](../output/retain.json) · [Proof](../THEORY.md#305-a-guaranteed-minimum-chance-of-finding-at-least-one-source) · [Code](../src/retain.py) · [Source counts](../results/retain_docs.csv)

## Protect the chance of a hit

The [earlier study](ELASTIC.md) let a reader shift words among 17 questions on one document. This improved the number of views showing every marked passage. It sometimes meant that a hard question received nothing. Keeping the highest-scoring passage that the fixed reader had shown was a costly way to prevent this.

Here the first view must offer at least 1% of the fixed reader's estimated chance of displaying a relevant quotation, and must be nonempty whenever the fixed reader had an excerpt. Both constraints are on predicted usefulness or display behavior. Neither supplies a true quotation. Every additional predicted chance of a first hit gets one fifth as much credit as the same increase in the chance of finishing the whole evidence set. We [chose the fraction and bonus](../results/retain_choice.csv) on the 61 development documents. Once a quotation enters it must stay. All plans receive the same evidence forecasts and the same total word allowances per contract. The reader has already consulted 800 of 13,004 specialist windows across all 123 contracts.

| Display | First blank | At least one true quote at first | All evidence at first | Complete across all levels | Words across all levels |
|---|---:|---:|---:|---:|---:|
| Fixed | 4 | 750 | 374 | 2,146 | 698,792 |
| Unprotected | 135 | 868 | 742 | 2,678 | 698,791 |
| Preserve the highest score | 3 | 883 | 668 | 2,600 | 698,786 |
| Preserve the least expensive | 3 | 872 | 736 | 2,673 | 698,788 |
| Hit floor alone | 3 | 881 | 738 | 2,676 | 698,791 |
| Protected direct control | 3 | 900 | 737 | 2,675 | 698,791 |
| **Floor and bonus** | **2** | **917** | **736** | **2,674** | **698,791** |

[All rows](../results/retain_scores.csv). The first three count columns use 1,047 mentioned statements. The fourth uses those statements at three stops. The word bill includes the other statements too. A blank is different from a wrong quote. The new reader still displayed text with no relevant quotation on 128 of the mentioned statements at the first stop. It lost 28 first hits from the fixed reader and gained 195. It gained 557 complete displays and lost 29.

## The three declared comparisons

[Paired intervals](../results/retain_effects.csv) use 5,000 resamples of the original purchase groups. The intervals below account for the three prespecified comparisons. These documents were reused after the problem was identified. The resampling does not cover that decision or other possible inventories of statements.

| Measurement | Comparator | Change in points | Adjusted 95% interval |
|---|---|---:|---:|
| First hit | Preserve highest score | +3.25 | +1.31 to +5.24 |
| Complete | Unprotected | −0.13 | −0.53 to +0.25 |
| Complete | Matched protected direct | −0.03 | −0.50 to +0.50 |

The first two pass their intended thresholds, including the one-point limit on lost complete views. Superiority over the other protected objective fails. The secondary first-hit comparison against that direct control favored the selected policy by 1.62 points [0.61, 2.73] before multiple testing. The two policies tied on **3,025** complete displays across the whole 123-contract panel, with 1,041 and 1,015 first hits respectively. The 14 higher-overlap documents contributed 351 and 350 complete displays.

**Interpretation.** Giving some credit for partial evidence helps. It brings a hard choice into the open. Some readers may insist that a particular citation never vanish. Others want a useful first answer with maximum coverage as they expand. The evidence supports the latter compromise on this inventory. The [transfer study](../TRANSFER-ZOOM.md) asks what survives on other questions.
