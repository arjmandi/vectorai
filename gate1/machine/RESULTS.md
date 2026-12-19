# Choosing an equation from the embeddings and the intended use

**The selector learned something useful.** On 135 unseen collections, using the input and the requested application reduced the corresponding weighted loss against the best fixed ODE design for **seven of ten** preferences. **Zero of ten** cleared the strongest measured static alternative. None of the three priority applications has passed its full test. A purpose can change the best representation even when the equation itself contributes no measurable gain.

[Try the writer](../KIT.md) · [Ten settings](profiles.json) · [Design](STUDY.md) · [What the weights measure](CHOICE.md) · [How to reproduce](../REPLAY.md)

## What was selected

The input was an ordered sequence of 24-channel contextual statement embeddings, a byte ceiling and the caller's requested use. The writer examined content statistics and public readout predictions, including repetition, attribute changes and the spectrum of the state covariance. A development-trained regression estimated **differences** in 15 kinds of loss among candidates. The chosen preference vector combined those estimates. A single trained writer then generated the coefficients of the winning design. The reader used a serialized record and shared weights. No source-specific hidden trajectory or token IDs were available at read time.

For example, the first development collection has 428 statements and a ceiling of 253 bytes. Semantic zoom chose four attention heads with memory and global coupling. Repeated inference chose four heads with memory and local coupling. Adaptive computing also used local coupling and added a hierarchy of spatial coefficients. All three kept the whole budget, with 138 bytes independently readable. The selector can also spend less. Adding a different tag to otherwise identical coefficients does not improve the reconstruction.

Training, development and testing were separated by whole story. The grammar and many constituent sentences are familiar. Each of the 135 held collections contains 20 stories and 100 questions. The 53,616 statements span 200–706 positions per collection. A cap of 2% of each collection's UTF-8 bytes covers the header, coefficients and metadata. No answer, question, evidence, scene start or task label entered dispatch. The [4,050 per-family and per-use choices](../results/machine-choices.csv) were [sealed](../MACHINE-CHOICES.sha256) before evaluating all 9,180 held candidates.

## The ten tests

Each column gives a reduction in **weighted loss points**, positive for a better joint ODE choice, followed by simultaneous limits. The best single ODE can differ per use. Static challengers include 32 separately learned direct options, four vector-tree options and their own four deployable selectors per family. Every draw reselects the strongest rival. These are selection scores on controlled stories. A positive row is **not** a demonstration that the named application works.

| Intended use | Versus best fixed ODE | Versus best measured static |
|---|---:|---:|
| Semantic zoom | **+1.43 [1.14, 1.69]** | +0.13 [−0.24, 0.48] |
| Cheaper repeated inference | −0.06 [−0.22, 0.08] | −6.31 [−6.62, −6.03] |
| Adaptive computing | −0.03 [−0.39, 0.32] | −4.40 [−5.00, −3.90] |
| Long-range reasoning | **+1.59 [1.17, 1.91]** | +0.06 [−0.38, 0.48] |
| Long-context memory compression | **+0.92 [0.78, 1.07]** | −0.13 [−0.33, 0.08] |
| Traceable knowledge generation | **+1.05 [0.74, 1.33]** | +0.16 [−0.22, 0.57] |
| Progressive information transmission | **+0.49 [0.34, 0.64]** | +0.18 [−0.09, 0.44] |
| Semantic version comparison | **+1.50 [1.06, 1.94]** | +0.11 [−0.40, 0.62] |
| Persistent AI memory | +0.89 [−0.60, 2.13] | −1.03 [−2.82, 0.55] |
| Large-scale knowledge synthesis | **+1.30 [1.01, 1.55]** | +0.19 [−0.16, 0.52] |

These were 10,000 paired whole-collection resamples stratified by the four construction groups. Bold gains pass both the 20-comparison Bonferroni limits and a simultaneous check against all individual fixed alternatives. Near ties can make resampling after rival selection unstable. Inference is conditional on the fitted library and this split. [Predefined comparisons and ordinary intervals](../results/machine-comparisons.csv) · [Separate analysis of conditioning](../results/machine-attribution.csv)

The more distant applications use **proxies**. Long links can cross unrelated stories. Version comparison here measures transitions, and persistence measures recent occurrences. A separate [independent revision test](../EXCEPTION-RESULTS.md) directly changes meaning. The synthesis setting uses attribute distributions. Nothing in this panel measures hundreds of pages of reasoning, a live memory service or thousands of independent publications.

## Did actual answers improve?

For semantic zoom the ODE used seven distinct design and rate combinations. Inspecting the content changed 126 of 135 choices relative to the purpose-only rule. Removing the application lowered the measured preference gain by 0.98 points [0.77, 1.20]. The effect on verified answers was smaller at +0.40 [−0.46, 1.25]. These are exploratory 95% intervals.

| Semantic zoom on the same 13,500 questions | Correct | Correct with all evidence |
|---|---:|---:|
| Original uncompressed embeddings | 13,489 | 13,489 |
| One fixed ODE chosen on development | 4,736 | 1,816 |
| ODE chosen by purpose alone | 4,736 | 1,816 |
| ODE chosen by content alone | 4,921 | 2,019 |
| ODE chosen by both | 4,947 | 2,073 |
| Matched direct writer chosen by both | 4,886 | 2,026 |
| One fixed direct design chosen on development | 4,956 | **2,082** |

The 257 additional verified answers versus the development-fixed ODE are a +1.90 point gain [1.05, 2.78]. The strongest available static verified-answer control exceeds the joint ODE by 0.07 points, with the ODE difference [−1.10, 0.67]. These are descriptive comparisons, separate from the preference table. The uncompressed interpreter's 11 misses all involve a later transfer between the same two people. The supplied support referred to the earlier one. All 11 remain in the denominator.

The joint ODE's relative state error was 71.97%. It retained only 27.88% of complete facts and 4.05% of whole statements. Of 2,292 true denials it retained the denial marker on 1,852, all attributes on just 377, and introduced 255 additional denials. Aligned words reached 22.14%, 15.39% and 12.57% for nested trailing views of 48, 112 and 224 words. **Zero of 13,500** views were exact at each scale. The full-budget eligible counts were 13,226, 12,718 and 11,901. These suffix views test literal fidelity, with no passage selection. [All policy results](../results/machine-summary.csv) · [Evaluation details](EVALUATION.md)

## The four expressivity choices

Average marginal gain across eight refitted, paired architectures at the full cap. Positive values improve the objective. State here is the mean of per-collection relative root squared errors. The preference score uses a separate bounded transformation of squared error. An architecture can help the first packet while making the full trajectory worse.

| Change to the ODE | State error reduction | Verified answer gain on full packet | Verified answer gain on prefix |
|---|---:|---:|---:|
| Additional evolving memory | +0.42 | +0.23 | +0.08 |
| Entire graph instead of 16-site groups | −0.63 | −0.58 | −0.02 |
| Four heads instead of one | +0.47 | +0.12 | +0.11 |
| Multiscale coefficients | −6.96 | −0.79 | +1.26 |

Across this one training seed, the hierarchy improved prefix verification by 1.26 [0.93, 1.59] and hurt completed verification by 0.79 [0.29, 1.31]. For the progressive setting, completing the record corrected 1,776 formerly unverified answers and lost 210 previously verified ones. For the adaptive setting the full read gained 681 and lost 496 relative to the midpoint. Added information can reverse good decisions. [All lever contrasts](../results/machine-levers.csv) · [Cross-purpose transfers](../results/machine-switches.csv)

## Costs and checks

Each entry is wall time in seconds for 135 calls, each serving one collection's 100 questions together. The clock includes selection, one chosen writer, one full reconstruction, the readouts, query interpretation and JSON formatting. Start with embeddings and warm shared assets. No natural-text embedding or external evidence verification was timed. The machine was also fitting the independent whole-book experiment and checking its numerical accuracy. Family order was randomized within use and collection. Treat the absolute values as an indicative local sample.

| Setting | ODE | Direct | Tree | ODE verified | Direct verified |
|---|---:|---:|---:|---:|---:|
| Semantic zoom | 11.397 | 0.921 | 0.556 | 2,073 | 2,026 |
| Repeated inference | 1.974 | 0.611 | 0.540 | 1,864 | 2,033 |
| Adaptive computing | 2.358 | 0.835 | 0.532 | 1,968 | 2,049 |

The repeated-inference ODE spent 1.462 seconds reconstructing state out of 1.974 seconds. Its direct competitor spent 0.099 seconds on that step. This sample offers no support for a 2× advantage or a safe adaptive exit. It cannot certify 10,000 independently arriving requests. A true prefix used only the delivered bytes, but reconstructing it for semantic zoom took 10.747 seconds versus 10.868 for the complete state. Fewer transmitted bytes saved little compute. [Timing protocol](VALIDATION.md) · [Timings and medians](../results/machine-timing-summary.csv)

The ODE library costs 2,244,497 public bytes including selector, readouts, writers, readers and preferences. Reader-only assets occupy 328,826 bytes. The matched direct library has identical size. The tree library costs 185,953 bytes. This excludes executable code and the upstream embedding encoder. Semantic zoom records for all 135 test inputs total 31,441 bytes against 1,569,158 source bytes. Adding the ODE library gives **2,275,938 bytes**, larger than the text. Across all ten uses a single document needed 4.15 distinct designs on average. A lower estimate for storing their distinct payloads is 126,281 bytes across the panel plus a mapping from applications to records. [Shared costs](../results/machine-costs.csv) · [Payload sharing](../results/machine-reuse.csv)

The high-accuracy calculation across four collections, 16 designs, two rates, two depths and both delivery states found 20 changed facts among 205,312 comparisons and four changed ordinary answers among 51,200. The largest relative discrepancy was below 0.000185. The original measurements stand. More numerical precision alone is unlikely to recover the many absent distinctions in this family. [Numerical audit](../results/machine-numerics.csv)

**Decision.** Keep application-dependent allocation and measure its contribution with strong direct controls. Seek a representation that protects rare distinctions and source words. The static rivals here are [local baselines](RELATED.md). None of these comparisons demonstrates a general state-of-the-art result or authorizes moving to learned field solvers.
