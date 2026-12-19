# Ask a new question and inspect the wording

These 16 demonstration records describe one fictional ferry office and a separately written revision. The original source, the questions used for scoring and the answers are absent. An ordinary extractive reader always guesses a span. It can sound convincing when it is wrong.

Use a Python 3.13 environment with NumPy 2, PyTorch, Transformers 4.57.3, the tokenizers package and safetensors. Extract the archive in its own directory. Verify the files and run the setup command to fetch four public model files totaling 497,610,153 bytes. Existing matching public files under `public/` can also be used. The setup checks each SHA-256 digest. The subsequent commands run offline.

```sh
shasum -a 256 -c SHA256SUMS
python read_surface.py --prepare
python read_surface.py records/before-2048-field.bin "Who received the brass key?" --words 48
python read_surface.py records/after-2048-field.bin "Who received the brass key?" --words 112
python read_surface.py records/before-2048-row.bin "Who received the brass key?" --words 224
python read_surface.py records/before-1280-field.bin "Which gate did the inspector not open?" --words 48
python read_surface.py records/before-1280-row.bin "Which gate did the inspector not open?" --words 48
```

Try other questions about the chairs, the boat or the library. You can ask the same record as often as you like. The requested size counts whitespace-delimited words. Each window comes from an entire reconstructed passage. The range refers to zero-based byte-level BPE positions with the end excluded. The code displays no correctness flag because it has no answer key.

The `field`, `bp` and `once` packets share the same paid pair measurements. The first uses evolving messages, the second uses direct belief propagation and the third uses one update. The `row` packet spends the same total byte budget on individual measurements. Motion is unnecessary when those measurements already resolve the uncertainties. The record header selects the method.

The public model and tokenizer come from [deepset/roberta-base-squad2](https://huggingface.co/deepset/roberta-base-squad2) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The revision and digests are in `model.json`. Additional linear readout weights and measurement directions are experimental modifications calibrated with NewsQA. No endorsement is implied. The calibration and demonstration records are separate from the model distribution.
