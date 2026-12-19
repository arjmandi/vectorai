# Vectorai · Numerical pilot

**Can one differential equation stand in for thousands of readings?** On this pilot, yes for model-generated tides. The advantage shrank sharply on measured tides. Exact recovery requires keeping the information that the model misses.

[Read the research report](output/pdf/Vectorai.pdf) · [Open the offline experiment](output/Vectorai.html) · [View the reconstructed field](output/Direction-field.svg) · [Review the hypothesis](PROTOCOL.md) · [Inspect the file formats](DESIGN.md)

## Result

I selected hourly tides as a first structured source because a known family of equations generates a useful control and comparable real measurements are available. The project tests two independent ideas. A calibrated reader recovers a candidate initial value problem from the supplied picture. A progressive codec tests whether a compact dynamic model saves space on long records. The tide decoder uses no AI weights.

The proposed hurdle was at least **25% and 1,024 bytes saved per station-year** against the smallest tested generic alternative at the same 10 mm maximum sample error. At least 10 of 12 stations had to qualify in each year. These are pilot design choices, not limits set by mathematics.

| 2023 and 2024 combined | Usable station-years | 10 mm read | Generic 10 mm | Savings | Qualifying | Exact archive savings |
|---|---:|---:|---:|---:|---:|---:|
| Measured heights | 23 | 62,241 B | 68,729 B | 9.44% | 0 | 0.84% |
| Predicted heights | 24 | 3,960 B | 48,236 B | 91.79% | 24 | 79.35% |

The measurements fail the primary hypothesis. The predicted data are a favorable control because NOAA uses harmonic constituents. A direct harmonic sum on the same integer basis gives identical samples and costs the same as the oscillator representation. The gain comes from using an appropriate model. Shipping a separate 296-byte dictionary with every record instead of installing it once would change the measured 10 mm result to a **0.47% increase**.

At The Battery, New York, the first tested length meeting both goals was 5,040 hourly predictions. Across three stations, that first tested length varied from 2,880 to 7,200 hours. No measured record in the length study reached both goals. These crossings depend on the source, tolerance and baseline.

## Try it locally

The PDF and HTML need no installation. Open the HTML directly in a modern browser. It contains selected traces precomputed from the actual archives, a live initial-value solver and a break-even explorer.

For the reproducible Python study use CPython 3.13, tested on 3.13.2 on an Apple M1 Pro. To create a fresh environment with [uv](https://docs.astral.sh/uv/), run from the project root.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt .
python -m pytest -q
```

With a regular virtual environment, use `python -m pip install -r requirements.txt .` instead. For library use alone, install the package with `python -m pip install .`. The project-level scripts run from the checkout.

### Read the picture and ask for precision

```sh
python -m vectorai measure data/field.png
python -m vectorai solve 0 --ivp results/field.vaf --digits 50
python -m vectorai solve 1/3 --ivp results/field.vaf --digits 100
python -m vectorai render results/field.vaf field.svg --width 4096 --columns 76 --error 0.05
```

To create a new model file, add `--save candidate.vaf` to the measure command. This reader is calibrated for the supplied drawing. It estimates the arrows and the peak separately, rounds to a simple integer hypothesis, and checks its fit. The inferred equation is **y′ = y − x, y(1) = 1**, giving **y = x + 1 − exp(x − 1)**. The 13-byte model file stores only that hypothesis. Its solution can be enclosed to a chosen tolerance. It cannot restore the source pixels or guarantee the original author’s exact coefficients.

The [rendering check](results/render.csv) rebuilt the field at widths from 512 to 8,192 pixels. The largest sampled vertical discrepancy between the curve segments and the analytic solution stayed below 0.05 pixels. This measures geometric approximation relative to the equation, separate from uncertainty about the original image.

### Encode once, read at several precisions

```sh
python -m vectorai encode data/noaa/2023-8518750-hourly_height.i16 sample.vai
python -m vectorai decode sample.vai preview.i16 --tolerance 10
python -m vectorai decode sample.vai exact.i16
cmp exact.i16 data/noaa/2023-8518750-hourly_height.i16
```

The example reads 3,423 of 8,271 bytes at 10 mm. Requesting 5 mm reads through the 1 mm layer. Set a custom decreasing list with `--levels 50 10 5 1 0` at encode time. Use `--model zero` for the same progressive codec without the harmonic prior. The CLI creates new output files, refusing overwrites. Each file holds 1 to 32,768 signed little-endian 16-bit integers. The value −32,768 marks a missing reading. Hours, units, station, start and datum live in the external catalogue. The harmonic dictionary assumes hourly sampling.

## Reproduce the study

The frozen inputs and prebuilt archives are included. None of the following commands contact an AI service or NOAA. They regenerate results in place. Timings vary with machine and load.

```sh
python -m scripts.benchmark
python -m scripts.controls
python -m scripts.render_study
python -m scripts.challenge score
python -m scripts.sparse score
python -m scripts.lab
python -m scripts.report
python -m pytest -q
python -m scripts.bundle
```

The report is an authored interpretation of the supplied snapshots. Regenerating tables after changing sources or methods requires revisiting its prose. Optional browser checks use the Python Playwright package and an installed Chrome via `python -m scripts.check_lab`. Use `ruff check vectorai scripts tests` for lint.

## Evidence map

| File | What it contains |
|---|---|
| [Field measurements](results/field.json) and [model](results/field.vaf) | Arrow fits, holdout angles, curve errors and numerical integration tests |
| [Visual study](data/challenge/README.md) | Drawings, pre-recorded answers, answer-key hashes, limits and scoring |
| [Source catalogue](data/noaa/manifest.json) | Public API URLs, product, coverage and SHA-256 digests |
| [Per-record results](results/rates.csv) | 141 precision requests, comparator sizes, errors, payloads and in-memory timings |
| [Year and product summaries](results/summary.json) | Separate cohorts, exclusions and station bootstrap sensitivity |
| [Full archives](results/archives) | 47 self-contained value streams for installed decoders |
| [Lengths](results/lengths.csv), [noise](results/noise.csv), [permutations](results/shuffled.csv), [bytes](results/bytes.csv) | Sensitivity tests and negative controls |
| [Implementation](vectorai) and [tests](tests) | Encoder, partial reader, geometry, certified solution and regression checks |

The [NOAA CO-OPS API](https://api.tidesandcurrents.noaa.gov/api/prod/) supplies hourly measurements and predictions. [NOAA's harmonic description](https://tidesandcurrents.noaa.gov/about_harmonic_constituents.html) explains the model-friendly control. The original drawing is the file provided for this project. The researcher-facing report links the technical literature. This is a compression experiment. Do not use the reconstructed heights for navigation.
