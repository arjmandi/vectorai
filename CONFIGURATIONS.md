# How the writer chooses an equation

[Applications](APPLICATIONS.md) · [Machine-readable configurations](configurations.json) · [Implementation](gate1/machine/writer.py) · [Results and uncertainty](gate1/machine/RESULTS.md)

The caller supplies an **ordered embedding array, a purpose and a byte ceiling**. The writer inspects the array before encoding. A manual prepared for quotations should preserve precise wording. The same manual prepared for frequent short requests might spend more of its budget on low-cost decoding. When these choices require different records, pay for each.

For example, one development input contained 428 statements with a 253-byte ceiling. Semantic zoom selected four heads with memory and global interactions. Repeated inference kept the heads and memory and restricted the interaction range. Adaptive computing also used local interactions and added a hierarchy of coefficients. Each produced a readable 138-byte prefix. This [observed choice](gate1/machine/RESULTS.md) illustrates the mechanism. Other inputs can lead to different choices.

## The ten profiles

Each row sums to 100. Unlisted criteria have weight zero. Lower predicted loss is preferred. The [JSON snapshot](configurations.json) also records what to protect, external evaluation, a failure example and extra inputs relevant to deployment. It matches the [profile file read by the experiment](gate1/machine/profiles.json) byte for byte at this checkpoint. The research CLI reads that latter file. Preserve the frozen profiles when interpreting published scores.

| Use | CLI key | Nonzero weights in percent |
|---|---|---|
| Semantic zoom | `semantic_zoom` | facts 22, polarity 15, wording 25, scales 20, early 10, state 8 |
| Cheaper repeated inference | `repeated_inference` | facts 25, polarity 10, wording 15, state 10, links 10, work 30 |
| Adaptive computing | `adaptive_computing` | early 27, unsafe 24, facts 19, polarity 10, links 10, work 10 |
| Long-range reasoning | `long_range_reasoning` | links 42, facts 23, polarity 15, scales 10, state 10 |
| Long-context memory compression | `memory_compression` | state 45, facts 15, polarity 10, scales 10, rate 20 |
| Traceable knowledge generation | `traceable_generation` | wording 48, facts 22, polarity 20, links 10 |
| Progressive information transmission | `progressive_transmission` | prefix 32, revision 14, state 15, facts 15, scales 14, rate 10 |
| Semantic version comparison | `version_comparison` | changes 40, polarity 25, facts 25, links 10 |
| Persistent AI memory | `persistent_memory` | recent 30, changes 20, facts 20, polarity 15, links 15 |
| Large-scale knowledge synthesis | `knowledge_synthesis` | aggregate 28, links 20, polarity 18, facts 14, scales 10, wording 10 |

### What the terms mean

| Criteria | What is measured during development |
|---|---|
| `state`, `scales` | Squared error divided by input energy plus squared error, and its average after grouping consecutive states in 4s, 16s and 64s |
| `facts`, `polarity`, `wording` | Disagreement on a complete typed fact, balanced error on denial versus other statements, and mismatches over the union of occupied word slots |
| `links`, `changes`, `recent` | Errors on pairs of occurrences at least 16 positions apart, failure to retain both facts across changes, and errors at last occurrences |
| `aggregate` | Average total variation between corresponding attribute histograms |
| `early`, `unsafe` | Fact error at half depth, and early error on the most confident half |
| `prefix`, `revision` | Fact error when only packet one is delivered, and how often the full record changes that first reading |
| `work`, `rate` | Relative dense multiply-add count for reconstruction, and actual record bytes divided by the cap |

Development losses use input embeddings and shared readouts. Held answers, source language and support labels are graded independently. A change from prefix to completion can correct a mistake. Low revision alone cannot establish truth. The work estimate excludes memory traffic and much of the service. Use elapsed time for a speed claim. [Exact metrics and edge cases](gate1/machine/CHOICE.md)

## Which decisions are implemented?

1. **Inspect content.** The current writer expects one finite 24-channel row per statement in the trained MiniLM projection. It measures length, payload per position, covariance spectrum, variation, repeated patterns, lag correlations and predicted attribute changes. It sees neither the future question nor the correct support.
2. **Choose within a family.** The caller specifies `ode`, `direct` or `tree`. A ridge model estimates how the candidate losses differ from the within-input average. The selector minimizes the predicted weighted sum. There is no automatic switch from the differential family to a static one when reporting an ODE score.
3. **Write once.** Run the selected writer, transmit settings and coefficients and charge all metadata. Changing the purpose tag alone has no effect on reconstructed content if the selected design, rate and coefficients stay the same.
4. **Read independently.** Given the record and shared assets, reconstruct the states and decode predictions. Compare early and final depth on the same bytes. Compare the first packet and complete record at the same final depth. A prefix cannot use a future checksum or undelivered coefficient.

### Family, architecture and rate

For `ode` and `direct` add the values of the enabled flags. The flag number is an architecture index from 0 to 15. The direct family receives matching design options and its own learned parameters.

| Bit value | Off | On |
|---|---|---|
| 1 | One 24-channel state | Memory state in the ODE or access to the first input in the direct control |
| 2 | Interactions inside 16-position tiles | All positions interact |
| 4 | One attention head | Four heads at the same total width |
| 8 | Flat coefficients | Two-level Haar coefficients ordered coarse to fine |

The [ODE](gate1/machine/EQUATIONS.md) starts at zero and evaluates attention on evolving states. Eight RK4 steps give 32 derivative evaluations to depth one. The direct rival uses two residual updates. The [tree](gate1/machine/TREE.md) offers two progressive vector quantizers, one using states and one informed by predicted facts during training. Each design has rates `3` and `4`. The allowed size is $32+\lfloor(C-32)r/4\rfloor$ bytes for rate $r$, subject to payload capacity. The 32 bytes of overhead include the 28-byte first header and the completion checksum. The first packet carries half the payload rounded down in whole bytes. Both packets need payload.

There are **68 options** across the three families, with 32 ODE, 32 direct and four tree choices. A user selects one of four controls within each family.

| Rule | Content features | Preference weights |
|---|---|---|
| `fixed` | Development average | Mean across applications |
| `purpose` | Development average | Requested application |
| `content` | Current input | Mean across applications |
| `joint` | Current input | Requested application |

The study fit the selector on 135 development collections and sealed 4,050 choices for 135 held collections across three families and ten uses before grading. The four rules isolate what came from inspecting the content and knowing the purpose. Offline enumeration lets the grader compare against the best fixed competitor per purpose. It is separate from the single deployed write. [Split and controls](gate1/machine/STUDY.md) · [Choice receipt](gate1/MACHINE-CHOICES.sha256)

## Inspect a configuration offline

Extract the [portable kit](gate1/output/Vectorai-Writer.zip) and run these commands from its `Vectorai-Writer` directory with Python 3.11+ and NumPy 2. Use fresh output filenames. The synthetic sample illustrates the interface and has no reference story.

```sh
python run.py profiles semantic_zoom
python run.py sample demo.npy
python run.py inspect demo.npy --cap 222 --json
python run.py write --embeddings demo.npy --cap 222 --use semantic_zoom \
  --family ode --rule joint --out story.full --first story.first
python run.py read story.first --predictions preview.txt
python run.py read story.full --predictions final.txt --states solution.npy
```

See [kit limits and usage](gate1/KIT.md) and [full research replay](gate1/REPLAY.md). The story grammar and the 24-dimensional projection constrain the current implementation. A generic embedding vector of the same width need not use the same coordinates. [External application tests](APPLICATIONS.md) remain separate from this configuration interface.
