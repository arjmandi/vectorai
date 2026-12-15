# Can a single pass predict the verdict and the supporting text?

**Choosing the right passage length matters more here than choosing a dependent chain.** The short-first reader lost over five points to a direct alternative. Committing to the broadest view first recovered nearly all the score possible with independent reselection at each length. Even very fine numerical integration could not repair the original decision rule.

[Task](../CLAUSES.md) · [Reader](../CLAUSES-FIT.md) · [Selection](../CLAUSES-CHOICE.md) · [Nested follow-up](../COUPLED-VIEWS.md) · [Resolution](../CLAUSES-MESH.md) · [Reproduction](../REPRODUCE.md#aw-seventeen-statements-one-reading-pass)

## What is encoded

[Koreeda and Manning's ContractNLI](https://stanfordnlp.github.io/contract-nli/) gives 17 statements about each document and boundaries for the source segments. The official training, development and test sets contain 423, 61 and 123 documents. We trained a 34,007,560-parameter reader from [BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5). It groups neighboring spans into inputs and predicts labels for all 17 statements in parallel at layers six and twelve. Long segments may lose some middle tokens in the encoder. Returned spans use the uncut source. Our evaluation uses the supplied segmentation. Extending it to new statements or raw text would require further work.

Among 2,091 test decisions, 903 have no mention, 968 support a statement and 220 contradict it. Several tasks have different denominators. Evidence AP below ranks the spans within each mentioned document and statement, then averages over mentioned pairs. Precision at 80% recall pools the candidate spans of all mentioned pairs. The five-metric mean combines accuracy, positive and negative verdict F1 averaged by topic, evidence AP and precision at 80% recall. It differs from the later [packed-reader measurements](CLEAN.md).

| [Reader after development calibration](../results/clause_scores_test.csv) | Verdict accuracy | Support F1 | Contradiction F1 | Evidence AP | P at 80% | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Lexical | 81.68 | 77.71 | 28.51 | 86.42 | 54.58 | 65.78 |
| [Public specialist](https://huggingface.co/nikotang/span-nli-bert-base) | 86.90 | 81.26 | 29.88 | 89.28 | 70.19 | 71.50 |
| Shared, six layers | 85.80 | 80.83 | 27.98 | 90.26 | 70.48 | 71.07 |
| Shared, twelve layers | 86.13 | 82.31 | 29.77 | 91.45 | 72.55 | 72.44 |
| Two input orders averaged | 86.94 | 82.70 | 36.86 | 91.04 | 73.66 | 74.24 |

The twelve-layer gain over the public specialist in mean AP was [2.17 points](../results/clause_scores_test_diff.csv) [+1.02, +3.35]. Mean score improved 0.94 [−0.67, +2.94]. Contradiction performance is poor for both. The two-order control needs both readings. The claimed speed of a single pass does not carry over to it.

## What the equation solves

Consider an unmarked or marked span followed by a new one. Let $p$ and $q$ be its mark probabilities under those two conditions. For the fitted chain $0\le p\le q<1$. If $d=q-p>0$, set $\lambda=-\log d$, $a=p/(1-d)$. Integrate $\dot m=\lambda(a-m)$ over the span. Its exact endpoint is $p+d m(0)$. At $d=0$ set $m=p$ immediately. The field is the negative gradient of a quadratic. After skipping the span, multiply the survival probability by $1-m$ and reset $m$ to zero. This single running value tracks the chance that every required mark has been included. See [derivation and bounds](../THEORY.md#213-the-last-missing-span-as-a-two-state-gradient-flow).

For a mentioned statement, success requires both a correct verdict and every marked span. Each of the 1,188 mentioned statements has its own expanding view. Keep the forecast and marginal probabilities fixed. The following percentages are measured at each cap and averaged with equal weights.

| [Display rule](../results/clause_view_shared_test.csv) | 48 words | 112 | 224 | Mean |
|---|---:|---:|---:|---:|
| Short first, linked | 29.55 | 52.61 | 71.97 | 51.37 |
| Short first, independent | 29.63 | 53.54 | 72.31 | 51.82 |
| Broad first, independent | 29.46 | 63.72 | 76.68 | 56.62 |
| Broad first, linked | 29.55 | 63.64 | 76.77 | 56.65 |
| Linked, can change earlier choices | 29.55 | 63.47 | 76.77 | 56.59 |

The [two original tests](../results/clause_view_shared_test_diff.csv) failed. Linking neighboring marks starting from the shortest view lost 0.45 points [−0.87, −0.08] to independence under the same commitment direction and 5.25 [−6.41, −4.10] to independence with the broad view chosen first. These intervals use 5,000 document draws and adjustment for two comparisons. A [three-budget joint optimizer](../results/clause_joint_shared_test_word_diff.csv) reached 56.59 against 56.65 for the simple broad-first linked rule. The predicted reward bounds [remained open](../results/clause_joint_shared_test_word_trace.csv) on 72 of 2,091 decisions after 128 expansions. The [common screen](SHARED.md) is a separate task with a single word budget shared across all 17 statements.

## What more steps did

In a [numerical experiment](../results/clause_mesh_shared_test.csv) the three views were independently reselected at the same fixed budgets. A step count describes the Euler recurrence per span. We evaluate its endpoint algebraically with clamping, including for the 734,598,321,405,952 nominal steps of the last case. None of these counts is a measured raster allocation or a number of model calls.

| Steps | Changed views / 6,273 | Largest loss under fitted law | Verdict and all evidence | Decisions within 0.001 certified at all three caps |
|---:|---:|---:|---:|---:|
| 1 | 3,338 | 0.31564 | 55.36% | 1 |
| 4 | 2,442 | 0.07714 | 56.06% | 1 |
| 16 | 1,011 | 0.01170 | 56.51% | 6 |
| 64 | 302 | 0.00119 | 56.62% | 112 |
| 256 | 71 | 0.00043 | 56.59% | 1,744 |
| 4,096 | 3 | 0.00002 | 56.59% | 2,091 |
| 1,048,576 | 0 | <0.00001 | 56.59% | 2,091 |
| 4,294,967,296 | 0 | <0.00001 | 56.59% | 2,091 |
| Exact | 0 | 0 | 56.59% | 2,091 |

[Adaptive refinement](../results/clause_mesh_shared_test_adaptive.csv) reached its bound on every decision. Most stopped at 256 steps. A further 347 needed 4,096. The maximum measured loss was 0.000445 and 93 views differed. Running all necessary refinement passes took 9.80 seconds compared with 0.25 seconds for direct exact selection. Even the exact model is fallible. At 64 steps the slightly inaccurate solver actually scored a little better on human marks.

## What gets cheaper with reuse

On the separate [12-document sequential test](../results/clause_service_test_average.csv), going from one to 17 statements took the shared system from 0.595 to 0.600 seconds on average because it already computed the full set in one pass. The specialist went from 1.404 to 22.208 seconds. The six-layer reader used 0.319 seconds at all 17 and a purely lexical model 0.036. These are warm means from two passes. Earlier exits [gained 0.18 points](../results/clause_exit_test_matched.csv) on the raw five-metric score over the matched fixed mixture for the selected policy, but lost 1.12 in contradiction F1. The [later comparison](CLEAN.md) runs all 123 documents against a competitor that can also share the reading.
