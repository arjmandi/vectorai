# What travels with the reader

[Offline examples](REPRODUCE.md#open-a-record-with-no-downloads) · [How to train the document writers](REPRODUCE.md#f--scientific-articles-and-paragraph-evidence) · [Study design](PROTOCOL.md)

## Reading examples

The four book examples use the [public-domain editions and attribution notes](../bookfield/legal/NOTICE.md) already in the project. The [evening library notice](examples/route.txt) is an original example. The *Field* demonstration includes a small trained numerical model and a handful of scalar test cases. The *Quotations* demonstration includes its model description and notices in the offline file. See [the reproduction notes](REPRODUCE.md#cu-run-the-fixed-writer-on-new-text-without-a-server) for details. Small arrays named `moments.npy` and `speed.npz` parameterize a numerical integration test. None of these readers sends input text anywhere.

## Short-document writers

Han Jang, Junhyeok Lee and Kyu Sung Choi created [SciZoom](https://arxiv.org/abs/2603.16131). Its [dataset card](https://huggingface.co/datasets/hanjang/SciZoom) identifies the release as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The [download manifest](sources.json) records the source revision and hashes of shards used in this research. The authors did not evaluate or endorse this implementation.

The project derives numerical features of earlier papers and overlap targets for successive displays. It fits its own small decision trees. The public demonstration uses those coefficients to choose sentence positions on new input. The original paper corpus and its reference summaries are excluded. The following tables are numerical model parameters under `output/`.

| Files | Role | Fit |
|---|---|---|
| `sci-s0.cbm` through `sci-s2.cbm` and `sci-w0.cbm` through `sci-w2.cbm` | Sentence and word ranking | [Overview](experiments/sci_fit.py) |
| `joint-0.cbm` through `joint-2.cbm` | Conditional value of an additional excerpt | [Joint](experiments/joint_fit.py) |
| `view-0.cbm` through `view-2.cbm` | Quality of a display with several sentences | [Display](experiments/potential_fit.py) |
| `outline-0.cbm` through `outline-2.cbm` | Structure of the document and candidate path | [Outline](experiments/outline_fit.py) |

The three user-facing levels target 48, 112 and 224 words. The reader can also return the exact complete input. Optimizing overlap with academic summaries gives no guarantee of factual completeness in other domains.

## Passage ranking

The [Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/) was created by Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev and Percy Liang ([SQuAD 1.1 paper](https://aclanthology.org/D16-1264/)). The dataset is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Treat any material adapted from this dataset under those same terms. Our [passage-ranking program](experiments/rank.py) computes new numerical features and a binary relevance target, fits a small tree ensemble on the fitting partition and saves its coefficients as `output/prior.cbm`. This supplies a score for selecting candidate passages. The full pretrained encoder is a separate download.

## Whole stories and reusable model memory

[Pang and colleagues](https://aclanthology.org/2022.naacl-main.391/) released the [QuALITY corpus](https://github.com/nyu-mll/quality). We use the Gutenberg stories in the HTML-stripped training and development files in v1.0.1. The [input checks](src/folio_data.py) specify the archive digest and [story inventory](results/folio_inputs.csv). Both question sets for a single story stay together. The original source material, choices, answers and token arrays remain local. The [model manifest](../bookfield/data/llm.json) identifies the shared language model.

The comparison with [Attention Matching](https://arxiv.org/abs/2602.16284) uses a local copy of the authors’ [Qwen3-4B allocation](https://github.com/adamzweiger/compaction/blob/main/head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json) as one control. The [method note](MATCH.md) lists which features we implemented and where the comparison differs. We do not distribute the calibration inputs, model parameters or the external allocation.

## External material

Rebuilding individual experiments may require datasets, language models, trained task checkpoints, evaluation scripts or numeric intermediate arrays that do not accompany the public source. Their upstream licenses and terms remain relevant. The [experiment guide](REPRODUCE.md) identifies source manifests, expected local files and procedures. In particular, keep the Multi-LexSum experiments within the [dataset's stated research terms](https://huggingface.co/datasets/allenai/multi_lexsum). The public copy does not include that dataset, its fitted phrase predictors or generated case summaries.
