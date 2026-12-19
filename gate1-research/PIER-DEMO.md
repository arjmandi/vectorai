# Try an unseen question

This example reads a 2,048-byte record of a fictional ferry office and library. A second version changes several facts. The kit contains public transforms and ten records. Neither the original passage, the answer key nor its token sequence is included. The same record can be asked several questions. It is an offline passage memory experiment.

Use a Python 3.13 environment with NumPy 2.x, PyTorch, Hugging Face Transformers 4.57.3, tokenizers and safetensors. The recorded runs used CPU Torch 2.15.0. The optional setup step uses curl to fetch the public model and tokenizer, about 134 MB, with SHA-256 checks. Once prepared, the reader runs offline. Run these commands from the extracted kit directory.

```sh
shasum -a 256 -c SHA256SUMS
python read_pier.py --prepare
python read_pier.py records/before-field.bin "Who received the brass key?" --words 48
python read_pier.py records/after-field.bin "Who received the brass key?" --words 48
python read_pier.py records/before-once.bin "Who received the brass key?" --words 48
python read_pier.py records/after-once.bin "Who received the brass key?" --words 48
```

Try other questions about the inspector, the gate, the atlas, the chairs or the nurse. Use `--words 48`, `--words 112` or `--words 224` for a reconstructed window. The range is zero-based in normalized WordPiece coordinates with the end excluded. The word count uses alphanumeric word starts. The output is lowercased and detokenized, and can be wrong even when it reads smoothly. It cannot certify its answer or reproduce arbitrary punctuation and capitalization.

The `field` record uses evolving attention. The other records are direct comparisons. `local` uses only local evidence before the public attention lift. `once` performs one conditional update. `stack` uses four separately calibrated steps. `iter16` uses sixteen fractional updates. Each method paid for a separate choice of measurement schedule and readout. The method is read from the header. Renaming a file does not change it.

The shared anonymous region and sign tables come from a public vocabulary and NewsQA calibration. Public weights are attributed to [deepset/minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tokenizer is from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Exact revisions and digests are in `model.json`. The fitted projections, bisections and scores are experimental changes. The model publishers do not endorse this experiment. A warning about two unused pooler parameters is expected for the QA architecture.
