# Can deciding what to read twice make the service faster?

**The planner found 2,701 complete quotations in 16.54 seconds.** Three fixed reads found 2,684 in 20.29 seconds. The 1.23× speedup is real for these two implementations on this workload. At an equal expected cost, the best mixture of fixed reading counts would deliver about 2,652 matches. Giving more effort to some questions helped. Halving cost against the strongest competition is still out of reach.

[Trial plan](../CEDAR-LIVE.md) · [Settings chosen on validation](CEDAR.md) · [How to repeat the run](../REPRODUCE.md#ju-measure-two-stage-planners-on-prepared-books) · [All measured times](../results/cedar_live_summary.csv) · [Whole-book intervals](../results/cedar_live_comparisons.csv)

## What was the planner buying?

For each question, start with 32 candidate regions from the prepared book. A small forecast puts them in order. A joint neural model can now read the question together with one region in detail. It costs time, so we have to decide which regions deserve that work. One answer delivers three nested excerpts at 48, 112 and 224 words. A success requires an entire marked supporting phrase in the excerpt. The test has 60 books, 30 questions per book and **5,400 excerpts per method**.

The primary rule [models what an unread passage might reveal](CEDAR.md) using the final distribution of a noisy drift process, divided into eight bins. It can order a first batch, see those real observations, and then choose a second batch. We compare it with the earlier rules that check gaps between scores, ten fixed counts, and [six rules that learn directly from changes in past evidence](LARCH.md). Different numerical solvers compute identical or near-identical forecasts at different prices. We keep the original fitted model in every service. There are no calls to a second reader from outside that method.

The 30 measured methods all processed all 1,800 questions. In each block of 30 books, every method occupied each position in the order once. Each method re-encoded the questions, searched the index, decided which observations to request, ran the neural reader and returned real text. We counted all of this from receiving question text to delivery. The earlier creation of the book assets, common loading, warm-up, validation of receipts and grading were separate. These are familiar, repeatedly studied questions. All intervals below use 10,000 paired whole-book resamples. They describe this collection and device.

## Cost and output of the main readers

A read is a question paired with a region. Tokens count the actual input to that model before padding. Decisions, neural calls and total delivery are seconds. Neural calls include question encoding and the work of issuing the joint reads.

| Method | Reads | Tokens | Hits | Decisions | Neural calls | Total |
|---|---:|---:|---:|---:|---:|---:|
| **Plan twice, 8 bins** | 3,952 | 613,992 | 2,701 | 0.029 | 13.802 | 16.54 |
| Plan one batch | 7,514 | 1,173,265 | 2,741 | 0.020 | 23.787 | 26.59 |
| Replan after every reply | 4,077 | 632,669 | 2,706 | 0.063 | 15.635 | 18.52 |
| Plan a single read at a time | 4,077 | 632,669 | 2,706 | 0.057 | 15.855 | 18.77 |
| Earlier, after each | 4,367 | 679,083 | 2,717 | 0.058 | 16.980 | 19.92 |
| Earlier, twice | 4,665 | 726,242 | 2,713 | 0.031 | 16.074 | 18.94 |
| No joint read | 0 | 0 | 2,364 | 0.006 | 0.500 | 2.86 |
| One fixed | 1,800 | 276,616 | 2,558 | 0.012 | 6.559 | 9.15 |
| Two fixed | 3,600 | 557,813 | 2,637 | 0.012 | 12.082 | 14.79 |
| Three fixed | 5,400 | 839,384 | 2,684 | 0.013 | 17.494 | 20.29 |
| Four fixed | 7,200 | 1,120,586 | 2,705 | 0.013 | 22.984 | 25.86 |
| Five fixed | 9,000 | 1,402,005 | 2,722 | 0.014 | 28.184 | 31.00 |
| Six fixed | 10,800 | 1,685,450 | 2,732 | 0.014 | 33.438 | 36.29 |
| Seven fixed | 12,600 | 1,968,338 | 2,746 | 0.014 | 38.883 | 41.74 |
| Eight fixed | 14,400 | 2,252,015 | 2,745 | 0.015 | 44.240 | 47.10 |
| Nine fixed | 16,200 | 2,535,050 | 2,749 | 0.016 | 49.587 | 52.47 |
| Learn future choices | 12,600 | 1,968,338 | 2,746 | 0.080 | 43.525 | 46.73 |
| Learn next change | 4,063 | 630,870 | 2,680 | 0.104 | 14.766 | 17.65 |
| Learn from all eight | 11,046 | 1,723,665 | 2,744 | 0.235 | 38.929 | 42.27 |
| Predict current error | 11,887 | 1,859,578 | 2,746 | 0.213 | 42.168 | 45.55 |
| Learn one batch | 12,088 | 1,887,466 | 2,745 | 0.033 | 37.282 | 40.17 |
| Learn two batches | 9,027 | 1,407,623 | 2,737 | 0.047 | 29.161 | 32.07 |

The eight-bin planner found 665, 938 and 1,098 complete phrases as the word allowance rose. Two views moved relative to the earlier [replay](../results/cedar_live_origin.csv) but all 5,400 grades and all reading budgets were unchanged. Three fixed reads gained one hit in live delivery. The learned rule for future choices requested seven observations on every question. Ordering those observations one at a time took 840 neural batches. The fixed seven used 544. There were 240 changes in the shared numerical answers and four changes in the displayed locations, with no change in success labels.

## What did the adaptive choices buy?

Three different prices answer different questions.

- **Choose three reads in advance.** The planner repaired 64 misses and spoiled 47 matches relative to that policy. The net change was +0.31 percentage points [−0.17, +0.81]. The time ratio was 1.23 [1.20, 1.26]. Against the earlier two-round reader, planning saved 2.39 seconds and lost twelve matches. The ratio was 1.14 [1.12, 1.18] and the quality change was −0.22 points [−0.67, +0.19].
- **Match the time spent.** Allow a randomized policy that chooses its fixed count independently of the question. At 16.54 seconds the [best mixture](../results/cedar_live_mixtures.csv) uses three reads about 31.93% of the time and two otherwise. It would obtain 2,652.01 matches in expectation, a gain of **+0.91 points [+0.32, +1.42]** for the planner. Matching the planner's 2,701 hits instead would take 1.50× the time [1.16, 1.95]. The mixture could match that quality in 9,983 of 10,000 draws.
- **Meet a floor.** The original two reference readers set a [threshold of 2,682](../results/cedar_live_limits.csv). For that purpose a mixture can cost as little as 20.05 seconds, 1.21 times the planner's cost. The stricter requirement, within 54 of the best observed fixed quality too, needed 2,695 matches. The first fixed cost meeting it was 25.86 seconds for four reads, a 1.56× ratio. A mixture costs 23.21 seconds, a 1.40× ratio.

Reselecting the cheapest qualifying fixed method in every sample widened the original time ratio to [0.88, 2.52]. Only 4,087 draws chose three. None qualified in 88 draws. The primary method qualified in 7,115 samples at the original threshold and 5,273 at the stricter one. The lower quality differences to those references were −1.93 and −1.94 points. The limits exclude a reliable equal-quality claim. See [the full distribution of fixed winners](../results/cedar_live_winners.csv) and [the other qualifying methods](../results/cedar_live_fastest.csv). Another version of this same planner using 128 bins took 16.50 seconds. The tiny reversal between these versions is within measurement uncertainty.

## What did finer numerical resolution buy?

Hold the model, reference law and reading price fixed. Compare methods that sort the possible observations, merge sorted lists or use [integral bounds](ALDER.md). The last method also works without bins on a continuous distribution.

| Outcomes | Method | Reads | Hits | Decision time | Total seconds |
|---|---|---:|---:|---:|---:|
| 8 | Sort | 3,952 | 2,701 | 0.029 | 16.54 |
| 8 | Merge | 3,952 | 2,701 | 0.026 | 16.50 |
| 8 | Bound | 3,952 | 2,701 | 0.028 | 16.51 |
| 128 | Sort | 3,970 | 2,703 | 0.139 | 16.70 |
| 128 | Merge | 3,970 | 2,703 | 0.085 | 16.62 |
| 128 | Bound | 3,970 | 2,703 | 0.029 | 16.50 |
| 4,096 | Merge | 3,970 | 2,703 | 1.898 | 18.29 |
| 4,096 | Bound | 3,970 | 2,703 | 0.033 | 16.52 |
| Continuous | Bound | 3,970 | 2,703 | 0.032 | 16.51 |

The [matched service audit](../results/cedar_live_matched.csv) found **zero changes** in the bought evidence, observed scores, word starts and grades when using different solvers at the same resolution. One decision used an exact fallback at 4,096 bins. None needed it for the continuous calculation. Changing from eight to 128 bins paid for eighteen more observations, moved seven excerpts and restored two complete phrases. The 4,096-bin and continuous versions made the same purchases and delivered exactly the same answers as the 128-bin version. There is no evidence that larger grids reveal information beyond those purchases.

At 4,096 outcomes the 58-fold reduction in the time spent deciding gave only **1.11×** faster service [1.10, 1.12]. Eight bins with merging had already reached the same practical speed and gave up only two successes. Improving the expensive version of a calculation does little when a much smaller version works.

## What would have to get faster?

The [component measurements](../results/cedar_live_components.csv) show **13.80 of 16.54 seconds** in neural calls. The joint model alone executed for 11.91 seconds. Halving the time of three fixed reads requires **10.14 seconds**, leaving a 6.40-second shortfall. Removing all work outside the networks still leaves the neural calls 3.66 seconds over budget. Keeping the rest constant requires these calls to fall to 7.40 seconds or less. A free equation solver alone would save at most 29.5 milliseconds here.

Opening the [60 prepared indices](../results/cedar_live_books.csv) took 8.20 seconds. Adding that once to each service reduces the fixed-three ratio to 1.15×. [Model loading, compilation, fitting the alternative estimators and warming up on one training book](../results/cedar_live_device.csv) were common setup for the study. Verifying the deliveries separately after each book took 221.63 seconds. No competing measurement ran on the accelerator.

## What the verification covers

We checked the [per-book order and positions](../results/cedar_live_times.csv), [the observation receipts](../results/cedar_live_checks.csv), the number of purchased observations, word costs, source identity and all three nested views. For each of the 1,800 book and service combinations we rebuilt choices from the initial predictions and the observations purchased by that service. The fixed-count services need no decision replay beyond their counts. The [grading pass](../experiments/cedar_live_grade.py) rebuilt the actual source strings and checked their byte counts and fingerprints against the timed deliveries before counting a match. See the [5,400-view totals by method](../results/cedar_live_grades.csv) and [input to the forecasts](../src/cedar_service.py).

A correct phrase can leave out a qualification that appears elsewhere. A higher score here does not establish a more faithful summary. The time comparison concerns several complete reading strategies on this machine. A state-of-the-art claim would require direct comparisons on additional, unused books with the same task and costs.
