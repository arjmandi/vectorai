# Can a correct address stop pointing at its sentence?

This is a supplementary comparison set after the [April protocol](TWOWIKI.md) and before viewing either development panel. The diagnostic on buckets 0 through 4 showed 85 labeled sentences beyond the end of the relevant articles. Checking the [two releases](https://github.com/Alab-NII/2wikimultihop#new-update-april-7-2021) on the training split revealed a natural experiment in the meaning of a stored coordinate.

| Survey of 167,454 training questions | Count |
|---|---:|
| Difference in question string or candidate title set | 0 |
| Change in labeled set of title and sentence index | 0 |
| Change in text or segmentation of any article after matching by title | 63,386 |
| Same comparison on the supported articles alone | 57,345 |
| At least one impossible address in December | 0 |
| At least one impossible address in April | 1,990 |

Among 404,884 distinct marked addresses counted across questions, 2,007 are now beyond the last sentence. Another 53,246 point at a different token sequence after splitting on whitespace. A difference can be as minor as punctuation. This latter number is **not** a count of wrong facts. See [training audit](experiments/two_versions.py) and [totals](results/twowiki_versions.csv).

## Decisions before inspecting either public development file

1. Keep the unmodified April panel, primary goals and primary scores in full. Predict only addresses that exist in the exact input given to the reader. Include missing references among failures. Calculate the maximum feasible scores from the address space, and report a secondary view on questions for which all addresses exist. No substitution or repair of coordinates.
2. Run an additional reader on the [December release](https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=1) (SHA-256 `664013d34f169ed5223aedde0c8f013ac6be9568426966319240f722867c5b2d`). Keep the same question split and rules. Permit a shared April-trained title predictor since it is trained on exactly the same questions and candidate names. Fit sentence models from that version's own training examples. Also measure a frozen reader on the other version to isolate the effect of moving sentence boundaries. Never consult the other version of a development question at prediction time. Use the paired rows for analysis only, checking question, labels and candidate names before interpreting a change. Quantify different returned coordinates separately from changes in the text those coordinates denote.
3. Examine the original [Beam Retrieval stored passage predictions](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/2wiki_pred_best.json) after freezing all choices, if the files and ids match. A release-specific permutation can destroy the interpretation of a position, so show the alignment and validity for both, and make no paired claim without verifying them. Their [evaluation code](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/test_model_tmp.py) sets the 2Wiki hop count from the provided question type. We predict it from the question and articles. The index metric can differ from title-set match in the presence of duplicates. Report both where possible. Do not treat stored predictions as timings.
4. Any use of occurrence statistics from the training set must be contrasted with prediction without a per-article table, and broken down by prior exposure. Never copy a reference from another evaluation question or infer a location that does not exist. Source-specific reuse and generalization are distinct. This test cannot establish which archived corpus was used for every published number.
