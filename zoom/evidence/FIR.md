# Preparing to read 2,048 questions

[Question and decision rule](../FIR.md) · [Measurements](../results/fir_choice.csv) · [Checks of every array](../results/fir_equal.csv) · [Implementation](../src/fir_device.py)

**Distribute the independent neighborhood calculations across four workers.** The median for 2,048 requests fell from 3.191 to 2.536 seconds. All 13,641,213 values of the 18 exported arrays matched the serial calculation in each of three trials. The 1.26× factor covers the work from raw requests through scored neighborhoods, with the document index ready. The service still has to predict what to read, buy the passages, evaluate the answers and return the words.

The fastest schedule overlapped searching the next block, locating possible answers and scoring nearby words. It was ineligible. We published each difference, including the small ones.

| Reader preparation | Median seconds | Range | Original values on all three runs |
|---|---:|---:|---|
| Serial | 3.191 | 3.184–3.198 | Yes |
| Four workers for the neighborhoods | 2.536 | 2.515–2.579 | Yes |
| Overlap, one worker | 1.931 | 1.928–1.960 | No |
| Overlap, three workers | 1.887 | 1.886–1.900 | No |
| Overlap, five workers | 1.909 | 1.897–1.914 | No |

Each overlapping run changed the same 1,365 of 24,766 word gates and 20,669 of 1,228,800 downstream neighborhood values. The maximum absolute changes were $2.38\times10^{-7}$ and $7.63\times10^{-6}$. The words, candidates, locations and other inputs were identical. Even a small numerical change could cross a threshold in a tree or alter a later purchase.

The [document writer](../results/fir_write.csv) produced identical stored arrays for 2,177 paragraphs, 326,614 wordpieces and 58,608,933 bytes. Concurrent projection saved 0.166 seconds including reopening, from 7.151 to 6.985 seconds. This is a separate, one-time cost.

The [pilot](../results/fir_pre_prepare.csv) used 157 requests including a final short block. The [full comparison](../results/fir_prepare.csv) covered 16,384 candidate pairs per pass. It selected schedules on one familiar development collection, with three rotations after warm-up. These measurements do not establish accuracy, universal hardware gains or faster repeated inference by the field relative to another reader. Both readers can use this code.
