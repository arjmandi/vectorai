# Can we replace both encoders and finish a request in 4.82 ms?

[Earlier end-to-end clock](evidence/LAST.md) · [The smaller models](evidence/TWINS.md) · [Relative measurements](evidence/ROLES.md) · [Criteria](PROTOCOL.md)

**16 December 2026.** A prepared reader running BM25 then the original 128-passage comparison has a 9.64 ms mean on 19 works. The question encoder alone took 8.76 ms, which rules out 2× at the same encoder cost. The previous student model with both sides replaced copied the matching computation and missed enough real evidence to matter. The earlier relative features were useful on a 512-candidate list built with a rich index. They did not tell us how cheaply we could compete using just one compact writer and a simpler proposal.

This is a new implementation on **familiar** books and prompts. We have seen their previous grades. Use the same frozen training, development and test editions. Reserve test outcomes for scoring after fixing all new models and comparisons. No generic state-of-the-art claim follows from beating one earlier control. The threshold is for one specific service on this machine.

## The contract

Start from an unmodified book and a title. Prepare a term index, a list of the source strings, and, for neural methods, a half-precision record of document vectors and its position directory. Use the earlier static means and two trained student pairs, with an independent check on the masked punctuation and the 300- and 32-piece conventions. The student services cannot call the original model while writing a book or receiving a question. Give the original control its own frozen book arrays, counting their earlier writing cost and the current opening cost separately. No current questions, ready similarities or evidence labels are in the book record.

A request provides the raw question string. Return the ordered eight source addresses and actual UTF-8 bytes for each. Measure the first three of this order and the full eight. Include tokenization, first ranking, every requested pair comparison, tree or other corrections, sorting, selection and the text response. One question at a time on one CPU thread. No shared prefix or reuse of the previous question, even for the reverse pass. Charge the shared weights separately from the written books, account for the original text, and report both warm times and the 10,000-requests-per-edition projection.

## The scientific question

In one paragraph the strongest word match for a question direction has two observable properties. Its absolute score says how similar the words are. Its score **relative to other paragraphs** says how unusual that match was for this particular question. A weak absolute score can be a highly informative exception. An ordinary average treats it as weak. Can the relative response restore the lost evidence without waiting for a full encoder?

Measure ordinary averaging and a calibrated reordering on common proposals. Include a correction using only lexical information, a correction with only the mean score added, a local response and a response relative to competitors. Compare the winner-trained student with the student trained to match vectors and with static word representations using the same fitted opportunity. Include the same reading features on the teacher. Compare genuinely fixed candidate counts and at least one attempt to vary the number of comparisons using only already paid observations. Set the choices and charges in a second protocol after checking the training data.

We are looking for **both** improvements on the reference. Achieve the previous reader's work-weighted hit rate at three and completion at eight to within one absolute point each and reach twice the measured speed. Repeat the quality and timing comparison against the fastest new fixed alternatives and inspect the four-source cases separately. Improvements over a large reader with no advantage over simpler direct approaches are useful engineering evidence but cannot establish a scientific benefit of solving an equation.
