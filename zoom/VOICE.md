# Can we anticipate how a reader will describe a chapter?

[BookSum](https://aclanthology.org/2022.findings-emnlp.488/) · [Partition](STORY.md) · [Reader test](CHAPTER_RETRIEVAL.md) · [First competition model](DISTINCTION.md)

## Why try another representation?

The same scene can be described without its distinctive words. A reference to a failed wedding, for example, might be expressed through what a particular person said at the altar. Our previous competition model predicts the words of a description directly from the source vocabulary. Here we will predict a direction for the description in a separate sentence encoder's space.

The question is closely related to dense retrieval using [hypothetical documents](https://arxiv.org/abs/2212.10496). Our input is a chapter. The unknown future object is a reader's description. The predicted direction never appears on screen. Every displayed word must come from the original edition. At query time the precomputed reading levels can be opened by position, without encoding the chapter again.

## Representation and tests

Use [BGE small, English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) on the intact source units in the same 128 fitting, 19 validation and 15 test books as the [previous study](DISTINCTION-MENU.md). Encode all words. Split long sequences into runs of at most 254 content pieces per call, include the two boundary symbols, normalize the first output vector of each run, average by content length and renormalize. Use the same encoding without a search prompt for fitting descriptions. Descriptions for validation and test books cannot enter this step. Retain the large intermediate arrays locally. Count both computation and storage.

Learn to predict a vector for each chapter from a weighted combination of its source unit vectors. Use the actual fitting descriptions as supervision. In addition to a direction predicting that chapter, estimate how its candidate excerpts will compete with other chapters' descriptions in the same book. Derive and check exact continuous dynamics for this competition, a direct approximation, a constant ranking and a simple average using the same inputs. Include a version that benefits from learned vectors without competition and a version with no sentence encoder. Preserve the earlier ordered-word control. Fix the competing rules and decision criteria before evaluating the new displays.

Keep MiniLM out of all fitting and all passage choices. The selection step can use validation scores to choose a single writer from a fixed menu. Commit the selected rule before writing test displays. Score every book by chapter, every chapter by its distinct references. Use the equal-weight mean over books and over 64, 144 and 256 words. The specialist remains the original comparator for the joint goal of gaining at least four points in identification and sacrificing at most half a point on ROUGE-L. Require the paired lower limits as well as the observed means to meet the thresholds. For attribution also compare against the earlier validation choice, a direct estimator using the same embeddings and the earlier writer with the highest validation identification that meets the overlap allowance. Report each scale and the number of chapters hurt by growing a view. Retain all earlier words at subsequent levels except in an explicit independent-level control.

These books have served repeatedly in development. A higher score here cannot establish transfer or faithfulness. An embedding can make a disjoint list of names easier to identify. Report the average and worst number of disjoint excerpts, the cost of the new writer, how much the user must retain to reopen each level, and the difference between recognition and ordered word match.
