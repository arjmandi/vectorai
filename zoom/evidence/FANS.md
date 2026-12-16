# Can we lower the resolution of the question?

**Yes. Sixteen groups of directions were enough to recover 15,535 of 15,624 requested addresses.** Grouping the query and verifying 63 paragraphs took 1.917 seconds for 1,953 requests. A direct scan took 15.435 seconds. The same compact search with all 32 directions and its own calibrated verification rule took just 1.984 seconds. Most of the saving comes from knowing which paragraphs to inspect.

[Question](../FANS.md) · [Calibration and metric contract](../FANS-MENU.md) · [Proof and counterexample](../THEORY.md#467-an-exact-path-from-one-question-direction-to-many) · [Complete comparison](../results/fans_test_outcomes.csv) · [Paired uncertainty](../results/fans_test_effects.csv) · [Reproduce](../REPRODUCE.md)

## A concrete link between a differential equation and a passage

A trained question encoder supplies 32 directions. A prepared paragraph contains points representing its words. Each direction returns the largest dot product with any point. The full compact score averages those responses and adds a correction. For a first view, replace some directions with their sum. The same point now has to respond to all directions in each group. Splitting a group frees each child to choose its own word. That score increment is nonnegative.

Starting with one group, give each split a nonnegative amount of credit equal to its measured increment. A split needs its ancestors. When each required split has probability $t$, an increment $c$ requiring $d$ decisions contributes $ct^d$ in expectation. The derivative $dct^{d-1}$ is the field integrated from the initial single group. The resulting score at $t=1$ reproduces the compact calculation with every direction separate. This analytic trajectory uses actual book data. It requires the increments. We do **not** precompute it to select the cheaper live requests.

## Can an answer disappear while every score increases?

Yes. On the [first five questions from each edition](../results/fans_test_bounds.csv), 58 of 100 lost at least one final top-eight paragraph at an intermediate step of the discrete refinement. It returned by the end. On [nine observations of the continuous trajectory](../results/fans_test_curve.csv), 13 of the 100 displayed this behavior. An improving competitor can displace an earlier leader. These comparisons concern the compact score's eventual winners, independently of relevance.

| Directions after splitting | Mean score error | Final eight recovered | Lists in exact order | Paragraphs safely excluded |
|---:|---:|---:|---:|---:|
| 1 | 0.008626 | 14.50% | 0/100 | 0.00% |
| 4 | 0.005874 | 42.13% | 0/100 | 0.00% |
| 8 | 0.003518 | 73.38% | 1/100 | 0.05% |
| 12 | 0.001829 | 86.38% | 12/100 | 3.84% |
| 16 | 0.000823 | 93.88% | 22/100 | 22.56% |
| 24 | 0.000082 | 98.75% | 68/100 | 91.51% |
| 32 | 0 | 100% | 100/100 | 99.83% |

The error column averages each question's mean absolute score gap. For exclusions we pooled the 461,860 scored paragraphs at each width. We used the best universal support bound from the group response and a containing ball. No compact winner was removed. The test permitted a numerical slack of $2\times 10^{-8}$. The largest observed one-sided violation before slack was $1.12\times10^{-16}$ or less. At 24 groups a guarantee is possible on most excluded locations, after much of the cost has already been paid. This bound does not certify the ranking of the original model.

## Which route is fastest on a new question matrix?

For the [development choices](../results/fans_val_choices.csv) we used the direct calculator's addresses on 749 questions and no human labels. The primary method merged nearby directions and restored the length lost in each sum. It used the restored scores to choose 63 passages and then scored those original passages from their actual vectors. The restored approximation itself need not be a lower bound. The following clocks start with a new **32 × 96 matrix** and end with eight ordered addresses. Times are the means of two runs on one CPU thread in reverse orders. They exclude query encoding, writing, loading and subsequent answer generation.

| Method | Directions | Mean paragraphs verified | Seconds | Exact lists | All human evidence |
|---|---:|---:|---:|---:|---:|
| Direct scan | 32 | 4,717 | 15.435 | 1,953 | 626 |
| Compact search, fixed 32 checks | 32 | 32 | 1.616 | 1,652 | 622 |
| Compact search, margin | 32 | 57.18 | 1.984 | 1,875 | 625 |
| First directions | 24 | 114 | 2.513 | 1,842 | 621 |
| Representative per group | 24 | 57.10 | 1.932 | 1,871 | 625 |
| Plain sums | 16 | 62 | **1.908** | 1,877 | 624 |
| **Restored lengths, primary** | **16** | **63** | **1.917** | **1,879** | **624** |
| Fitted correction | 24 | 59.71 | 1.981 | 1,886 | 625 |
| Question-dependent grouping | 12.18 | 74 | 2.026 | 1,875 | 624 |
| Compact search, fixed 128 checks | 32 | 128 | 2.840 | 1,940 | 626 |

At the chosen point we recovered the full list on **96.21%** of requests and **99.43%** of individual addresses. The first and reverse passes took 1.923 and 1.912 seconds. Median request times and upper percentiles appear in the [full table](../results/fans_test_outcomes.csv). The faster 32-check row failed the agreement requirement. Plain sums were the fastest qualifying competitor on this workload, about 0.5% faster than the preselected method. The price of normalization, clustering and checking several more source paragraphs offsets much of the savings in the 32-direction search.

Giving each of 19 distinct works equal weight, the primary achieved 96.52% [**94.996%**, 97.99%] exact lists and 99.48% [99.26%, 99.70%] address retention. The adjusted lower limit for exact order narrowly missed 95%. Work-weighted complete evidence changed by −0.10 points [−0.32, 0]. The speed ratios were 8.22× [6.12, 10.36] against direct search, 1.31× [1.28, 1.36] against using the first 24, and 1.03× [0.96, 1.09] against the full-direction margin rule. These are paired work resamples with six-way adjustment. We cannot claim the intended twofold advantage over the best equivalent alternative.

Most importantly both the primary and direct readers assembled every required source on only **one of 509** four-source requests. This includes both editions and the full inventory of requests even where the source alignment was unavailable. The [four-source generator experiment](../CUBE.md) has narrower eligibility. Very accurate approximation of the teacher cannot repair its missing answers.

## Independent implementations and memory

We ran the [maxsim-cpu 0.1.0 wheel](https://pypi.org/project/maxsim-cpu/0.1.0/) and the [Col-Bandit distribution](https://github.com/roipony/ColBandit) on the same Apple ARM machine. The hardware, module and wheel hashes are in the [test receipt](../results/fans_test_hardware.csv). The [LIRK-Bench evaluation](https://arxiv.org/abs/2612.13986) motivates a check for negative scores and [SiftMax](https://arxiv.org/abs/2612.00706) is a relevant refinement method. There was no matched SiftMax run here.

* On a [constructed negative example](../results/fans_test_padding.csv), the variable-length interface changed 32 of 64 maxima, giving zero in place of −1 and changing the winner. Repeating a real final vector in each short row fixed it, as did batching only identical lengths. Both layouts returned all 1,953 lists correctly in 23.04 and 25.91 seconds. The original interface also returned every list on these books but took 108.28 seconds. A constant positive offset fixed the artificial example yet lost four orders on real data. Subtracting a constant after finite precision accumulation can still change close decisions.
* After the [six-coordinate repair](GAUGE.md), the stochastic pruning implementation at 0.2 and 0.4 took 26.86 and 44.26 seconds and reproduced 1,205 and 1,259 lists. The interface does not expose a trustworthy count of its internal document interactions. We use measured time and record unavailable counts as −1.
* The [twenty compact packets](../results/fans_test_records.csv) took 16.23 MB plus one shared 5.94 MB bank. The active compact arrays totaled 184.43 MB. Loading and expanding the packets took 0.815 seconds. Fitting the optional extra coefficient used another 1.451 seconds and 0.739 MB. The direct [normalized reference preparation](../results/fans_test_prepare.csv) took 0.766 seconds and its active arrays totaled 2.078 GB. **The shortlisted service needs both representations.** These are sums of array sizes, without interpreter objects or temporary workspaces. This run measures computation after preparation. It cannot establish a smaller total book memory.
