# Vectorai writer

**Choose what the representation should preserve before generating an equation.** This kit takes an ordered array of projected contextual embeddings. The selector estimates how each design would trade off 15 kinds of loss. Your choice of use assigns those losses different weights. The writer emits one progressive binary record. The reader needs that record and the included public weights. No training, GPU, cloud access or original vector array is needed to read it.

This is an experimental tool for a restricted English story domain. It can produce wrong names and reverse negations. **Treat every word as a prediction.** Inspecting selection tells you what design the writer expects to work. Real grades need independent facts and source language.

## First run

Extract the archive. From the extracted folder use Python 3.11 or later with NumPy 2 installed. Python 3.13 was used for development. The optional environment variables limit CPU parallelism. The commands create new files and leave existing outputs alone.

```sh
python -m pip install "numpy>=2,<3"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python run.py profiles semantic_zoom
python run.py sample demo.npy
python run.py inspect demo.npy --cap 222
python run.py inspect demo.npy --cap 222 --json
python run.py write --embeddings demo.npy --cap 222 --use semantic_zoom \
  --family ode --out story.full --first story.first
python run.py read story.first --predictions preview.txt
python run.py read story.full --predictions final.txt --states solution.npy
```

The sample synthesizes a pattern of 384 continuous vectors from a public set of centers plus noise. It has no reference story. It illustrates the interface only. To use your own input supply a finite numeric NumPy array with one row per statement, 24 columns, in the trained MiniLM projection used by the experiment. Other embedding bases have different coordinates. The full repository includes the projection training and text encoding code. The optional `--statements` flag in the research CLI requires that environment.

## Read the choices

* `profiles` lists all ten settings. Each has a separate external acceptance test. The initial weights are research preferences.
* `inspect` reads the embeddings once. The joint choice uses both the embeddings and the requested application. The fixed choice is the strongest average design estimated on the development inputs. Predicted gains are points of weighted loss relative to that fixed choice within the family. The JSON shows contributions by criterion and the two intermediate choices. A negative contribution is a predicted sacrifice.
* `write` constructs the one selected record. Try `--family direct` for the matched two-layer neural alternative and `--family tree` for the progressive static quantizer. Within each family compare `--rule fixed`, `purpose`, `content` and `joint`. The suffix 4 offers the entire payload cap. The suffix 3 offers three quarters. The 32-byte overhead is additional to the payload and included in the ceiling. At very small caps both packets must still contain payload. The calibration experiment used about 200 to 700 statements at 2% of their controlled English text size.
* The first record is the literal initial segment of the complete file. It can be read in isolation. Reading a prefix tests transmission. Requesting `--stage early` returns the midpoint representation for a given complete or partial record. The inspection CLI computes both observations when returning one. Use the separate timing experiment to measure early exit.
* `read` supports a controlled question such as `--question "Who gave the apple?"`. Add `--sentence-count 32` to ask about the first 32 statements. Predicted supporting row indices start at zero. This deterministic interpreter covers a small story grammar. Without a trusted source, an evidence prediction cannot authenticate a quotation.

Full attention uses memory quadratic in the number of positions. Use the small test sizes above. The total installation cost includes the selector and public models. A small record does not establish an end-to-end speedup. See `machine/EQUATIONS.md` for the mathematical family, `machine/profiles.json` for the ten preferences and the full project for counts and paired results.
