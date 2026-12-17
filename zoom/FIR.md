# Can we hide part of the cost of deciding where to read?

[Cost of 30,000 answers](evidence/QUEUE-LIVE.md) · [Word interactions](evidence/GATHER.md) · [Shorter reader design](PINE.md)

The earlier queue spent 75.97 seconds outside the final answers. Our goal of beating an equally accurate alternative by a factor of two would leave only 7.43 seconds for 30,000 reads at that cost. Much of the preparatory work is useful to **both** readers. The first experiment here asks how fast we can reproduce it without changing the predictions.

## Fixed computation

Use the original retrieval encoder, tokenizer, source positions and hybrid prior. Keep eight candidate addresses. Compute exactly the same nine-layer token states, candidate-local answer logits, three distance scales and lexical features. No answer lookup, teacher or fitted replacement for any of the scores. Keep the 128-question blocks and the 128-candidate batches of the locator, including the original padded width of each batch.

* **Serial reference.** Execute the original search and neighborhood scoring with their original shapes.
* **Parallel CPU.** Keep the original search. Share the neighborhood jobs across CPU threads. Each job is responsible for a disjoint set of pairs and performs the original recurrences in double precision before storing the results in single precision.
* **Overlap.** While one block of requests is on the accelerator, rank a different block or evaluate earlier neighborhoods on the host. Process the locator batches with a one-batch delay to permit decoding a previous result while evaluating another. Try one, three and five neighborhood workers. Neither the output order nor the number of predictions changes. Time synchronization and joining the workers are part of the charge.
* **Writer.** Compare creating the two document projections sequentially with preparing the second projection on a worker while the next block is being encoded. The three stored files must yield identical numerical arrays, vocabulary, text and boundaries when reopened.

## Decision set

On the 2,048 distinct questions of the SQuAD training *tune* group with smallest identifier hashes under prefix `fir.`, choose the fastest median across three passes in a rotated random order. Rebuild and reopen the same collection for each writer in three rounds. Warm-up uses separate queries and includes native compilation. Use an extra short pilot to audit a final partial block. Record trial times and compare all materialized coefficients with the serial computation, including question vectors, candidates, locations and scores, neighborhood features, gates and lexical data. A mismatch disqualifies a contender from the exact replacement. The serial path is always an option. No answer reference is needed to choose a schedule.

The new time is the time to finish a **preparation stage**. Later model predictions, proposals, joint reads and formatting are still required. Each method will have to pay for the same selected implementation in any direct end-to-end comparison. A speedup shared by all methods alone does not establish a scientific advantage of the field.
