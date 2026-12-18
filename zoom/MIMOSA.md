# Can we infer a quotation as a field over the source words?

[Criteria](GOALS-UPDATE.md) · [Earlier reader](evidence/MARIGOLD.md) · [Source audit](evidence/YARROW.md) · [First measurements](GUTEN-RANK.md)

Exploratory follow-up. At 48, 112 and 224 words the earlier reader found 720, 1,071 and 1,252 exact phrases among 1,800 evaluation questions. In that reader's 451 placement rules, no proposal at all contained an affordable protected phrase on another 306, 248 and 159 requests. We need an independent generator of locations.

## Question

A candidate may contain a good answer but begin too late to include what it qualifies. Can a field **inside** a putative quotation identify both ends more accurately than choosing them from a start and an end score? Encode the whole source of each of the first five passages of the complete frozen ranking, independently of other test questions. Return an ordered field with an entry at every source word. Predict jointly how evidence enters, persists, and ends. Compare a model using accumulated internal evidence with matched direct heads including learned joint lengths, independent endpoints, and conventional local supervision. Use the same input states, training books and word budgets. Score the distribution over positions and lengths separately from the downstream decision to display it.

[Dense phrase retrieval](https://aclanthology.org/2021.acl-long.518/) motivates explicit addresses. [Boundary diffusion](https://aclanthology.org/2023.acl-long.215/) uses denoising to identify entities. Here the object is an entire supporting quotation in the original book. Its endpoints, internal dynamics and relation to the question matter. The experiment must permit the simple readers to win, and a field may turn out to be only a reparameterization. Show the difference mathematically before attributing an empirical gain to it.

## Unmarked input

For each of 100 original books and all 30 questions in that book take the same top five released passages in frozen order. Keep all source words including those producing zero wordpieces. Use a single unknown symbol if necessary and disclose all such changes. Otherwise reproduce the source and question wordpiece streams of the [existing MiniLM answer reader](https://huggingface.co/deepset/minilm-uncased-squad2). Verify source and question identities against the original observations. Never force a known passage into the shortlist.

Use at most 448 wordpieces including the question, both separators and the classifier. Keep both word and passage boundaries. On long passages divide into disjoint consecutive cores of capacity equal to the available space less two 48-piece margins. Allocate unused space approximately equally as nearby context without cutting a word. Every word has one owner even if the overlap lets the encoder see it repeatedly. Check full inputs by re-encoding exact source slices. Charge repetitions as work.

## Separation and scope

Reconstruct and seal all unmarked input before attaching fitting supervision. Only 24 fitting books may supply a teaching signal. As an additional training-only treatment, for requests without an exact label in the whole book allow the exact contiguous alphanumeric sequence located by the source audit. Keep the official criterion unchanged in every selection and evaluation. Compare with a literal-only fit, count off-list and otherwise impossible cases, and never expose aligned labels in reader inputs.

Use the 16 earlier development books to choose, then score all 1,800 previously inspected evaluation requests including the 299 unavailable targets. Preserve exact unaltered source addresses, original sentence cue protection, and nested containment. Keep broader protection and full-sentence controls separate. Compare against original matched and stronger direct baselines, including the 1,259 earlier protected successes at 224 words, and any later verified readers available before grading. Use 10,000 paired whole-book draws with the strongest control reselected per draw and per width. Require positive lower endpoints at all three widths and the mean, including simultaneous verification. A complete quote alone is insufficient proof of a correct answer or a complete semantic summary. A solver result by itself cannot demonstrate a service saving.
