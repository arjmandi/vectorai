# Can we shorten a paid verification in an open collection?

[Previous timed queue](evidence/QUEUE-LIVE.md) · [Reader](PINE.md) · [Pipeline](FIR.md)

The passage reader has so far been developed with the annotated paragraph and one rival supplied. Real purchases are more varied. A shortened verification can give a good quotation on its own and still change a later purchase or give the wrong paragraph too much confidence. Measure that risk before timing a new service.

### Inputs fixed before the reader comparison

Use two development queues of 2,048 distinct requests each. Order by SHA-256 of `yew.` followed by the identifier, using *tune* for learning and *check* for comparison. Exclude all the requests in the respective 1,024-question diagnostic on each split, including repeated strings. This separation is within the same development titles. These are familiar training articles, not independent domain validation.

Search every paragraph in the appropriate collection with the original retrieval encoder and eight-candidate search. Use no supplied locations, answers or source hints when making offers. The fixture opening the public split will separate texts from references before the search. Record the original query and reusable document inputs needed for recomputing the scores locally. Predict the five position distributions for every candidate with the same small model as before. Use the complete reader, the adapted reader with the heat priority at all three rates and the matched, contiguous and one-block mixed controls at a quarter and half. Include full access for the adapted reader too. Use absolute positions, clamp the passage length once at the original 384-position limit including the new question, and charge every nonpadding row and every padded batch separately.

These are costly, **fully observed development tables**. Training labels or logged outcomes may be used for learning a policy on the first group. During replay, readers on the second group may inspect only the initial observations, paid shortlists, and the replies actually purchased. Include both short and full verification costs if a policy buys both. Training and replay do not establish online latency. Preserve the 30,000-queue comparison and hard groups, and choose a live policy in a separate step. Report the limits of transfer from these collections.

### Controls

Require the unrestricted original reader to reproduce the ordinary grouped span decoder on the same tokens. Check quoted strings against archived offsets and limit each quote to 30 **original** wordpieces. Keep both the original whole-pair charge for replaying a fixed policy and the accurate layer bill for the rows that actually ran. A model that buys half a passage has still acquired one observation. The cost of the new forecast must never be treated as free on a fresh request.
