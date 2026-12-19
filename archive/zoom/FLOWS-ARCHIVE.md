# Can we turn the flow into a book of reusable answers?

[Operating cost](FLOWS-SERVE.md) · [Limits of one answer](PREDICATES-SETS.md) · [Exact source positions](evidence/COORDINATES.md)

The real question behind an article cache is **what must be kept**. After processing a document, discard the hidden states, endpoints, tokenizer and neural writer. Can we still answer a future query about a source and relation exactly as that writer would? If so, how large is the marginal record, and how much of the original question-answering system must remain?

## Contract

A request names an article and one of the 34 supported properties, and asks for the writer's highest-scoring valid span, the sentence and the complete unmodified body. Report the no-phrase sentinel. This is the single-object **peak reader**. There is no request-specific rescoring within a field. Given a fixed router, dictionary and prior, this suffices to reproduce its full answers, triples and quotes. Other stages of the multi-hop reader can still be expensive. In particular, a table of phrase addresses cannot reproduce all the probabilities, incorporate unanticipated questions into the map or recover a second value of the same property. Reversible original article text remains part of storage.

Build all roles for all distinct supplied articles in the 10,000-request April workload without finding the important articles first. Use the same writer pass and precision. Compare three representations of the exact location information. Use a direct 64-bit sentence and character address per role, a simple bit array assigning the same width per role within a source and a mixed-radix encoding using the available spans of that source. Include a compressed collection, human-readable source identity and a real seek table. Compare the same ordering and block sizes without any neural codes, and charge source text, directory, axes and sentinels. Also count the archive of raw logits and the smaller number of only the fields that were actually requested. Do not equate any of these with the size of the text in the absence of an index.

Check every stored channel, including ones no real question asked for. Validate the returned words and character endpoints. Test random access on a declared distribution of synthetic property requests with no label-dependent filter, distinguishing runtime and cold setup. Check out-of-range addresses, wrong inputs, empty lines, non-ASCII text, and repeated substrings. The result can qualify as a speed or size gain over one **specified field representation**, never as preservation of all meanings. Compare direct lookup under the same retained text and output requirement. A comparison with precomputed argmax is essential.

## A separate test of the contract

An address is not proof that the answer is present. For every nonempty article with an eligible span the bare peak predictor selects a phrase, even for an irrelevant property. Include a separate demonstration with original fictional records, present, missing, changed and negated relations and repeated names. Expose both the unfiltered proposals and an explicit refusal option. Label this as a test of the writer and a proof of the delivery contract. Such examples cannot estimate open-world accuracy.

## Check on fictional records

Before writing these fields, lock [16 original articles](experiments/fact_fixtures.py). A predicate and its title specify a request. Count a quotation only at a prepared occurrence. Require a single unambiguous supported answer for acceptance. For the two directors in a sentence, a one-address writer necessarily misses at least one assertion. In contradictory editions with no indication of which claim to prefer, abstain.

As a cautious, independently checkable control, accept only an affirmative single credit to one name with two to four capitalized words in a simple anchored sentence about the named film. Permit an introductory film description, a lone production credit before a director and a credit to “The film” after its title. Reject correction sentences, multiple credits to the requested role, uncertainty and denials. Support only direct forms of directed by, produced by and a score written by. The model-assisted version requires its address to equal the explicit credit. Measure how often the explicit rule can already do the work alone. These phrases deliberately inform the grammar. This is an illustration of a safety condition and an adversarial check on a frozen writer, with no claim of generalization or verification of truth.
