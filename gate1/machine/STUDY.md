# Can the writer choose before it fits?

This is a new selection experiment, designed after the first small nonlocal negation result. Earlier fixed tests and their failures stay in the record. It asks whether a **measurable improvement comes from selection**, and whether the same option gives a static representation at least as much benefit. [Mathematical contract](../MACHINE.md) · [Ten adjustable configurations](profiles.json)

## Material and separation

Use the same [public English bAbI archive](../GATE.md) and frozen contextual projection as the original controlled test. Train the representation families only on the English 1k training statements. For each of tasks 2, 5 and 9 take the English 10k **training** stories and exclude every complete statement sequence present in the English 1k training or test splits. Deduplicate identical statement sequences. A structural inspection of counts and vocabulary gave 1,800 remaining stories per task. The grammar and almost all individual sentences are familiar. These are new combinations and orders, with no claim about new domains.

Randomly permute the eligible stories independently per task with seed 812703 plus the task number. Use the first 900 for choosing the writer, and seal the remaining 900 for final testing. In each half make 30 single-task collections of 20 stories for each task. Shuffle the remaining 300 stories of each task together with seed 85371 plus the half number and divide into 45 further collections of 20. This gives 135 development and 135 test collections, each with 100 reader questions. Check that all documents are disjoint at the complete-story level. Every collection has one record across all its questions. No question text, answer, literal identifier, support mark, task name, scene boundaries, version partner or held metadata enter the writer. It sees just an ordered array of continuous embedding vectors, a byte ceiling and the use profile. The grader retains offsets only to evaluate evidence. Give the reader an external question and prefix length, as in the original protocol.

Each cap is 2% of the collection's UTF-8 statements including a newline after each statement, rounded up. Charge family and use choice, every initial or spatial coefficient, any assignment, length, checksum and padding. No text-specific learned parameters can be hidden in shared weights. Count all training-only public models and the union for the selectable library. Report the resulting rate both with and without amortizing the public model. A smaller per-text record does not imply a smaller installation.

## Selection before encoding

For each family and rate fit reusable, content-dependent writers **on the training statements**. The calibrated policy receives only summaries of the input embeddings. Fit its estimates of every candidate's distortion on the 135 development collections. Candidate outcomes, embedding reconstructions and questions of new collections cannot enter the choice. Record and hash choices before inspecting their grades. Then run the fixed candidate library on those same collections to judge fixed designs, the selector and an unattainable hindsight choice. Report the cost of the deployed path separately from offline research enumeration.

Compare the following selection rules.

* One fixed design averaged over development collections and all ten purposes
* A different fixed design for each purpose
* A content-conditioned design averaged across purposes
* A content- and purpose-conditioned design
* The strongest single design selected in hindsight on each scored outcome
* The lowest-loss design for each collection selected after the fact, as a bound for this library

Give direct readers the same selection opportunity. Also measure conventional, static vector compression on the same cap. Preserve a clear distinction between improved choice of encoding and an intrinsic advantage of differential equations. Report signed paired differences against the strongest available fixed policy, repeating its selection within each resample. Use 10,000 paired resamples of whole collections stratified by the four construction groups. Apply simultaneous limits across the ten purpose-specific comparisons for any positive claim. Treat the results as exploratory.

## Meaning of a configuration

The coefficients in the JSON file are **initial research preferences**, chosen without access to the new grades. They sum to 100 and define a bounded selection loss. They are not a specification of what counts as a successful application. Each configuration specifies its own separate, external success criterion. Scores for collections of controlled stories can test selection and semantic preservation. They do not measure thousands of books, an enduring agent memory, a user's service traffic, or a full 48/112/224-word novel benchmark. Report the evidence class for every use. The original three applications keep priority.

Protect against easy but misleading wins. Never drop failed cases, missing responses or expensive reads. Distinguish position-accurate facts from guesses, prefixes from completed records, changes in compute from changes in bits and a shared decoder's output from the original text. A counterfactual or an exact span cannot be inferred merely from a good average embedding error.
