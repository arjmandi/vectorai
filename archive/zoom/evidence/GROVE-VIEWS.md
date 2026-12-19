# Does finer detail lead to better excerpts?

[Protocol](../GROVE-VIEWS.md) · [Measured numerical precision](GROVE.md) · [All 4,407 validation choices](../results/grove_validation.csv) · [Paired changes at constant settings](../results/grove_resolution.csv) · [All prices](../results/grove_prices.csv)

**Sometimes. Doubling the spatial resolution did not give a reliable increase.** The same set of words was encoded by the same model in one pass. Across 1,800 questions, we asked for excerpts of 48, 112 and 224 words. The score is a count of complete marked quotations, at most 5,400. It includes every case with no recoverable answer.

## Hold the decoder fixed

Train once with eight cells per region and half precision. Keep its scoring functions, the candidate regions, the book, the questions and the cost of each neural reader call fixed. Change only the partition that supplies a probability distribution over the local words. For the middle column keep the previous adaptive policy fixed too. It can still decide to make different calls because its inputs changed.

| Cells per region | No joint reads | Check after each read | Joint tokens in that column | All 32 reads |
|---:|---:|---:|---:|---:|
| 1 | 2,343 | 2,696 | 643,993 | 2,732 |
| 2 | 2,356 | 2,705 | 654,772 | 2,724 |
| 4 | 2,370 | 2,720 | 644,385 | 2,730 |
| 8 | 2,368 | 2,705 | 671,443 | 2,726 |

From one cell to eight with no paid answers, 89 excerpts acquired a complete quotation and 64 lost one. The gain was **0.46 percentage points** [−0.09, 1.02]. At all 32 answers, the same comparison gained 53 and lost 59, a change of **−0.11** [−0.72, 0.50]. In those two columns the number of reads and their inputs were identical. Four cells often looked good but were chosen here by inspection. These intervals resample all questions and widths together by book, 10,000 times.

The order of the cell values matters to the integral over any particular phrase. An additional decoder trained on the same permutation of the eight cells for every region kept the scalar moments and disrupted the physical order. The correctly ordered decoder led this control by 10 hits with no observations, by 17 with the common adaptive rule and trailed by 12 with all observations. All three paired intervals contain zero.

## Hold the resolution fixed

With eight cells and a fixed decoder we replaced each direction by a single signed correction to the whole region. A full half-precision direction costs 768 additional bytes per cell. The correction costs 50. Full precision had 3, 4 and 4 more successes in the three columns. With all observations the difference was 42 gains and 38 losses, or **0.074 point** [−0.389, 0.519]. This comparison constrains the effect of replacing an individual value. It does not show that either memory is needed.

| New decoder fitted to each memory | No reads | Same adaptive rule | All reads |
|---|---:|---:|---:|
| No subregions, previous reader | 2,364 | 2,717 | 2,749 |
| One sign layer from zero | 2,378 | 2,704 | 2,735 |
| One correction to the previous direction | 2,352 | 2,715 | 2,748 |
| Two corrections | 2,358 | 2,715 | 2,750 |
| Four corrections | 2,347 | 2,721 | 2,742 |
| Original half precision | 2,368 | 2,705 | 2,726 |

Two corrections made the same best-cell choice as half precision 91.64% of the time. With all neural answers the associated decoder corrected 50 failures of the old reader and introduced 49. The much better [numerical agreement at four corrections](GROVE.md) did not translate into better evidence recovery. At present keeping the older memory without these extra cells is a competitive choice.

## The validation decision and the price of reaching a target

The [primary choice](../output/grove-choice.json) was the single correction with one initial call and a second round that could reach eight. It found 702 matches in 1,440 validation views, meeting the target of 700. On evaluation it used 440,193 input tokens for 2,855 observations. It obtained 635, 908 and 1,091 complete quotations, **2,634 in total, 48 below the required 2,682**. The unrestricted validation winner, starting from zero with one sign layer, obtained 2,660. The primary method's change against exhaustive dense reading was −1.89 points [−3.30, −0.54]. It passed the original floor in 1,090 of 10,000 resamples and the stricter floor in four.

The [comparison](../results/grove_mixtures.csv) gave a fixed reader all 989 settings. Its optimal random mixture at 440,193 tokens found 2,633.90 quotations in expectation, nearly the same as 2,634. At the original quality floor it needed 672,577 tokens. The stricter floor of 2,699 cost 852,321. Neither figure is a saving for a policy that missed both targets. No selected schedule passed all the quality and cost tests. These are replayed costs for neural inputs only. They exclude the added memory, decoding and computation of local features and do not establish faster service.

The useful distinction is between a more faithful direction, a better ranking and a better answer. Only the first followed consistently from increasing precision. A semantic zoom control needs an objective specifying what information the reader should gain at the next level.
