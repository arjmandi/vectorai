# Can interactions recover literal wording?

**One original story and its counterfactual, exploratory.** At 2,048 bytes each, the field reproduced both contextual arrays exactly. It recovered all 16 verified answers and all 16 literal source windows at each of 48, 112 and 224 words. A direct reader reproduced the same results. At 1,280 bytes each the field got just 10/16 verified and zero exact windows. The strongest direct method retained 16/16 answers with evidence and 16, 6 and 4 exact windows respectively. There is only one source, so no population interval. This is a working example of literal zoom and a failure of the proposed allocation. Gate 1 remains open.

[Try it](SURFACE-DEMO.md) · [Reader archive](surface-kit.zip) · [Rehearsal](surface-kit.json) · [All scores, timings and mistakes](surface-demo.json) · [Diagnostic](surface-diagnosis.json) · [Original passage](pier.txt) · [Edit and questions](pier_story.py)

## First change the assumption

With the earlier uncased encoder the distinction was already lost upstream. Eight variations in the capitalization of “paper”, “covers” and “soft” produced [identical states and identical packets](bias-collision.json) for each method at 2,048 bytes. Each distinct input was written from scratch. Requiring all three capitalizations on equally likely inputs gives an exact success ceiling of 1/8 for any reader with this information. [Reason and earlier repair](bias-repair.md).

For the follow-up, replace the encoder with the first three blocks of the public [deepset RoBERTa QA model](https://huggingface.co/deepset/roberta-base-squad2). This representation retains case and whitespace through byte-level BPE. The two versions have 691 positions with 768 channels each, processed in 128-position blocks with start and end markers. They cost 3,174 and 3,175 UTF-8 bytes uncompressed. The field below additionally interacts across blocks.

* On the original version a linear inverse recovered 683/691 pieces. A continuous correction gave 687/691. Eight [case probes](surface-fit.json) had distinct contextual arrays. That alone did not recover their text.
* Test five public alternatives from the continuous inverse at each location against the contextual state. Recompute the three blocks with each trial's own query, self key and self value and a common estimate of the neighbors. Use squared error to form a soft combination of directions. [Checking the operator](surface-check.json) showed all 691 correct when reading full states in each version. The input implementation also reproduced the original network states on this example. The network with true pieces answered 8/8 per version.
* The first writer aggregated the soft mass of those alternatives by public region at temperature 8. This excluded **seven newlines**, despite each being the best individual trial. At position 79 the correct trial's cost was 0.046, while the other four ranged from 4.029 to 4.968. Pooling let several weak alternatives outvote it. [The vote test](surface-vote.json) found complete coverage at temperature 4. We took the first smaller temperature that fixed both versions and kept the original projection mix. All comparisons below use that correction. [Earlier sweep](surface-pilot.json) and [code](surface_pilot.py) retain the failed temperature.
* In the separate [eight-case replay](surface-cases.json), the field and the row reader each produced eight distinct packets and exact states and strings in 8/8 cases. This is a same-process diagnostic with restored bytes. The two-version answer and wording results use an isolated worker.

## What is paid for

The [writer](surface_observe.py) receives the hidden states only. In each of 1,024 regions there are 49 or 50 public lexical directions. The region vote is entropy-coded with a ten-bit fallback. The residual measurements are signs of real planes on a mixture of the continuous inverse (65%) and the soft correction (35%), using a fixed normalized projection bank. The newlines are subject to the same rules as every other row. This is a highly lexical vector quantizer. It transmits no token IDs or text. The regions, ordering and signs can nevertheless be sufficient to recover effectively all word identities. In the first pilot, 334 different source symbols gave 481 different full sign-and-region patterns, so the measurements also vary in context.

All [four records](surface_wire.py) at a given rate and version have a 32-byte header, 634 bytes for ordered regions and no padding. The field, direct belief propagation (BP) and single update pay 2,764 joint bits, leaving 8,292 single-site bits at 2,048 B and 2,148 at 1,280 B. The row reader spends those 2,764 bits on additional single-site measurements, for totals of 11,056 and 4,912 respectively. The sign order is determined by the public prior and preceding paid signs using the same integer variance rule as the [uncased protocol](qa-registered.md). The profile, method, lengths, gain, flags and checksum occupy the paid header. The choice of method is independent of the question. No access to other versions, passage content, truth or state arrays is available to the [worker](surface_isolate.py).

## Different equation, different test

For each site make two edges, joining it to offsets 1 and 137 modulo the number of sites. Each edge carries two mixed signs. Each sign observes half of the sum of a difference of two projections at the first site and the sum of two other projections at the second. With the ten leading local candidates fixed, use the local log prior plus a log-sigmoid likelihood for individual measurements as $L_i(a)$. Apply the same signed log-sigmoid likelihood to mixed predictions at a pair to get $\log K_{ij}(a,b)$ up to a shared scalar. The slope is 6. The [field](surface_field.py) has one vector for each directed edge and starts at zero.

$$
q_{i\setminus j}(a) \propto \exp\left(L_i(a)+\sum_{k\in\partial i\setminus j} m_{k\to i}(a)\right),
\quad
\dot m_{i\to j}(b)=C_b\left[\log\sum_a K_{ij}(a,b) q_{i\setminus j}(a)\right]-m_{i\to j}(b).
$$

$C$ subtracts the vector maximum. Small positive floors keep all logs finite. The neighbors' estimates change at every derivative evaluation. The softmax has bounded derivative and the maximum is Lipschitz. Fixed finite factors with positive floors give a bounded Lipschitz message map, hence a unique solution at any finite depth. Feedback excludes the reverse message. In the [derivative test](surface_diagnose.py), perturbing a long incoming message changed a short outgoing derivative by −0.994 per unit at the lower rate. The reverse entry was zero. This measured asymmetry is consistent with the direction of message passing.

Integrate to depth eight with 16 RK4 steps. On the four deployed records a 64-step double-precision message reference differed in relative score norm by less than 0.0000025 and changed zero winners. The direct BP control applies 16 parallel message updates without integration. The single update uses one. The row control uses no messages. A common hard lift runs the three public attention blocks on the winning vectors. All methods then use the same [state readout](surface_map.py) and full extractive QA model. The first state estimate does not see the questions. Public layers are recomputed at the readout. There is no claim of reduced inference cost.

## Where the few bits went

| Budget and reader | State error before / after | Pieces before / after | Verified before / after | Changed pairs | Exact raw windows, 48 / 112 / 224 |
|---|---:|---:|---:|---:|---:|
| 2,048 B, all four readers | 0 / 0% | 691 / 691 | 8 / 8 | 6 of 6 | 16 / 16 / 16 |
| 1,280 B, field | 29.657 / 29.833% | 555 / 556 | 4 / 6 | 2 of 6 | 0 / 0 / 0 |
| 1,280 B, direct BP | 29.657 / 29.833% | 555 / 556 | 4 / 6 | 2 of 6 | 0 / 0 / 0 |
| 1,280 B, one update | 30.421 / 30.521% | 551 / 552 | 4 / 6 | 2 of 6 | 0 / 0 / 0 |
| 1,280 B, row | 2.750 / 2.750% | 688 / 688 | 8 / 8 | 6 of 6 | 16 / 6 / 4 |

Each version has 691 pieces and eight questions. Only a verified normalized answer with the right annotated range and all pieces correct within it is eligible for a literal window. [The grader](surface_grade.py) centers nested windows on that range, counts whitespace-delimited words and checks all interior text including capitalization, punctuation and spacing. There are 16 windows per width across both versions. These are separate definitions from the older uncased windows.

At 1,280 bytes the field answers “east gate” for the gate that was **not** opened in the original, instead of “west gate”. The edit changes the correct answer to “east gate” and the field repeats it. For the number of chairs it says “three” and “16” instead of “nine” and “eleven”. The row reader answers both pairs correctly but changes “minutes” to “hours”, “along” to “across” and “Tuesday” to “Monday” elsewhere. Exact responses to selected questions cannot certify the passage.

At the lower rate, the original field began with 488 correct choices. It corrected 97 and damaged 30 to reach 555. Against one update the margin was 11 wins and seven losses. The row reader lost two positions that the field recovered, including “along” at position 512. **Direct BP got exactly the same choices as the field**, including every recovery. With true neighbors and the entire region available, the conditional score recovered 582, far below the row reader's 688. This diagnostic is not an upper bound. The actual shortlist excludes 27 required choices, a hard limit on the discrete stage. Across the two versions the [diagnostic](surface-diagnosis.json) points to how many bits left the local measurements. The next comparison should spend pair bits only on uncertain sites and allow the same selection to a direct reader.

## Cost and reproducibility

[Public input hashes](surface_fit.py) pin revision adc3b06f79f797d1c575d5479d6f5efe54a9e3b4. The model, tokenizer and config total 497,610,153 B. The [inverse](surface-fit.json) trained on 32,768 NewsQA pieces costs 2,756,344 B. The [region calibration](surface-regions.json) costs 20,020,440 B. These are shared across documents. The combined fits took 3.44 s excluding model loading and input preparation. The input filter excluded training passages sharing any 24-piece run with the MRQA DROP input. DROP quality has not been graded here. [MRQA](https://aclanthology.org/D19-5801/) and [DROP](https://aclanthology.org/N19-1246/) describe the external data.

At 2,048 B the field took 0.650 / 0.637 s to write and 3.639 / 3.517 s to read each version. The row control took 0.671 / 0.662 s to write and 3.492 / 3.518 s to read. The common encoder cost 0.065 / 0.058 s. Timings include the shared observation step per writer and eight questions per reader. Peak process memory reached 1,199,128,576 B at the writer and 1,562,263,552 B at the reader. These are exploratory M1 Pro CPU runs concurrent with another study. [Replay instructions](REPLAY.md).
