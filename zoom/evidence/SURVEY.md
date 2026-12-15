# Can an audit make the service cheaper?

**Yes compared with reading every candidate.** On 10,000 distinct questions, a reader using a small neural priority took 93.21 seconds including index construction. It inspected 20,436 of 80,000 possible passages and changed the winning address 88 times. Reading all eight took 283.82 seconds. An earlier two-round policy using the same audit took **94.51** seconds, with four fewer changes and slightly higher answer F1. The advantage over this competitor was only 1.014× in this run.

[Contract](../SURVEY-SERVICE.md) · [Reader](../src/survey_read.py) · [Complete table](../results/survey_live_test.csv) · [Breakdown](../results/survey_live_test_setup.csv) · [Pairs](../results/survey_live_test_diff.csv) · [Numerical audit](../experiments/survey_live.py) · [Proof](../THEORY.md#204-which-agreement-can-a-finite-sample-guarantee)

## What the timer includes

Use the known SQuAD collection of 2,067 paragraphs. Build and reopen each index variant once and charge each arm the cost of the variant it needs. Each arm encodes every question afresh, ranks the paragraphs and sends requests to a 384-token MiniLM reader through a callback. It pays for marker scores where used, scheduling, reading, decoding and construction of returned source excerpts. A separate model setup takes approximately 0.11 seconds, plus less than 0.003 seconds for the secondary model. A service can share these weights. The assisted index occupied 37,666,472 bytes versus 5,653,800 for exhaustive direct search. This is a batch throughput comparison on one Apple device under shared load. Neither interactive latency nor a general speed ratio follows.

### One winning address per request

| Rule | Rounds | Reads | Seconds | Changes | F1 | Source hit |
|---|---:|---:|---:|---:|---:|---:|
| Eight, fixed shapes | 1 | 80,000 | 283.82 | 0 | 83.42 | 88.27 |
| Eight, flexible shapes | 1 | 80,000 | 269.34 | 1 | 83.41 | 88.26 |
| Three, no survey | 1 | 30,000 | 118.42 | 362 | 83.70 | 89.00 |
| Equal depth with survey | 2 | 70,291 | 260.26 | 25 | 83.41 | 88.33 |
| Original feedback | 9 | 24,639 | 120.69 | 28 | 83.50 | 88.39 |
| Early gap rule | 9 | 19,271 | 101.55 | **176** | 83.62 | 88.68 |
| Two-round priority | 2 | 22,394 | 94.51 | 84 | 83.58 | 88.61 |
| Predicted value | 9 | 23,607 | 101.72 | 31 | 83.53 | 88.45 |
| End-to-end field | 9 | 28,722 | 118.71 | 23 | 83.47 | 88.36 |
| Direct neural priority | 9 | 20,436 | **93.21** | 88 | 83.47 | 88.43 |

The direct neural control was fastest among the audited rows. It used 3.66 million actual reader tokens and 4.38 million after padding. The two-round rule used 4.06 million and 4.56 million. Starting fewer rounds offsets part of a lower token bill. Against exhaustive reading the direct neural priority saved 3.04× in total time. Its paired answer F1 difference was +0.052 points [−0.066, +0.170] and source hit changed by +0.160 [−0.029, +0.357]. Against the two-round rule the F1 difference was −0.118 [−0.237, −0.008]. These nominal intervals use 5,000 resamples of 48 source articles. They quantify quality, not uncertainty in the elapsed time. The 1.30 seconds separating the two fastest offers could change on repetition.

## What failed

At the fixed random seed each protected controller saw the **same 291 questions** in full, spending 2,328 reads before any saving on the rest. A [uniform finite survey](WITNESS.md) misses all of a specified 101 late questions with probability 4.989%. For a frozen nested policy, exceeding 100 disagreements requires at least that event. A draw of 290 would give 5.041%. This is a bound on the chance of a bad draw for each policy, with a fixed set of possible responses. It is not a deterministic limit or permission to look across runs, choose the cheapest and attach the same confidence.

The recorded early gap rule did exceed the limit, by 76 questions. Keeping the original seed is essential to reporting the failure. Even this rule and the unprotected three-read control scored higher against human answers than the exhaustive reader. Agreement with a reader and truth are distinct outcomes.

**Numerical check.** Independently repeated fixed-shape calls matched all paid reply vectors in the exhaustive table exactly, including the reverse-order run. Flexible padding changed 35,054 reply vectors and one returned winner. A vector includes discrete positions, so its maximum numerical difference is not a calibrated probability error. Use fixed shapes for the survey contract.

### A stronger output contract

Require the union of all winning candidates over a continuous range of marker weights. Full service returned 10,516 addresses in 330.58 seconds. The selected field returned 10,488 in 107.76 seconds. It changed 29 ordinary winners and missed part of the continuous offer on 31 questions. A direct price rule took 112.15 seconds with 15 incomplete offers. The field gained 3.07× against the full service and **1.04×** against the direct alternative. The [full comparison](../results/survey_live_test_diff.csv) shows a +0.058 point change in ordinary F1 versus that alternative [0.021, 0.102]. The precision of this narrow difference does not remove the need for replication on a new collection.
