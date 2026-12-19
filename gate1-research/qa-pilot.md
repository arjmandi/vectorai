# Can attention recover a local quantization error?

These are [development observations](qa.md). Every open-question packet so far is 2,048 bytes. These trials use the same public dictionary, uncompressed embedding head and model. No conclusion about a fresh generalization interval follows.

## Wire

The state is a contextual embedding $H_i$. The ridge head predicts a continuous lexical direction $v_i$ after centering and normalization. The public input embedding table is part of the frozen network. Exclude its first 999 reserved entries. Recursively bisect the rest by the median projection on an estimated local principal component. A cell contains 28 or 29 alternatives. A soft vote for a cell sums exponentiated cosine similarities with slope 24. Charge ten bits for its index. Within the cell, measure signs of projections of $v_i$ against random centered linear combinations of that cell's directions. Use up to 48 signs per position. Scale the planes so their root mean square response over the local prototypes is one. The posterior model uses the [training-only average transformation](qa-regions.json) from an input direction to its normalized inverse readout. A 32-byte header names the method, profile, lengths and checksum. The last bits of the final byte and any unused tail must be zero.

The first development passage has 831 rows. The [packet](qa-pilot.json) paid 8,310 region bits and 7,818 sign bits. Multiple words occupy a cell and the same word can generate different projections in context. This is a lexical quantizer, and the reader has a powerful learned dictionary. A high lexical rate would be a gain of the representation if direct readers also achieve it.

## The failed common correction

Let $r_{jk}$ be the expected response to sign plane $k$ of public alternative $j$ in this cell, and $b_{ik}$ the transmitted sign (zero when absent). The local score adds a log frequency prior and $\sum_k\log\sigma(3 b_{ik}r_{jk})$. Let $p_i$ be the softmax of evolving scores $z_i$, and $F(p)$ apply the three original attention blocks to a weighted input vector at each site. A natural bias estimate is the difference of the projected response of $F(p)_i$ and $\sum_jp_{ij}r_{jk}$. Apply that difference to **every** $r_{jk}$, compute new scores $L_i$, and evolve $\dot z_i=L_i-z_i$ to time 2. The decoded state is $F(p(2))$. The direct control can also apply $F$, and direct iterations recompute exactly the same messages.

[First passage](qa-pilot.json), descriptive. The ODE had 44.308% relative error, local had 42.687% and one full correction had 46.318%. The ODE and local each read 646/831 wordpieces, a four-update reader read 649. Each verified 2/7 answers. The uncompressed reader verified one. The extra match by itself says little about what survived compression.

Two explanations for the failure were that contextual bias has no usable information, or that its value at a mixed guess is a poor proxy for its value under an alternative. [Fifteen development passages](qa-bias.json) permit an intentionally inaccessible diagnostic. Supplying the true response difference for the correct alternative moved decoded accuracy from 8,149 to 8,404 of 9,775 and reduced error from 35.442% to 33.120%. Estimating the difference at the mixture lowered accuracy to 8,101 and raised error to 37.859%. A hard estimate reached 8,235 and 34.831%. On signed planes in the right cell the cosine of the mixed bias estimate with the true bias was 0.861 on correct local choices and 0.434 on misses. The hard estimate was even less transferable on misses at 0.364. The first explanation is too strong. A single predicted bias confounds the trial choice and its neighbors.

Across passages 9,771/9,775 rows had the correct training cell. Within each document, 116 identical local-code groups included more than one required label. A common deterministic prediction from a local code would lose at least 496 labels. The actual contextual decoder can use position and neighboring codes. The bound does not apply to it.

## Alternative-specific responses

The next [operator](qa_conditional.py) keeps the five most probable alternatives under the local code. Each trial gets its own query, self-key and self-value at each of three blocks. Other keys and values come from the current mixed trajectory at that block and are recomputed at every right-hand side evaluation. No document keys or values are carried in the file. The hypothetical change at a row therefore does not immediately modify the other rows in that trial. Neighboring guesses still change at the next derivative call.

For trial $a$ let $M_{iak}(z)$ be the resulting continuous response. Compute
$$
L_{ia}(z) = 0.6\log(c_a+0.5)+\sum_k\log\sigma(10 b_{ik} M_{iak}(z)),\qquad \dot z_{ia}=L_{ia}(z)-z_{ia}.
$$
The initial scores use only the paid region, signs and training prototypes. The frozen attention network uses positive layer-normalization epsilon. The inverse direction uses a positive floor for normalization. On this fixed candidate list all operations are locally Lipschitz, the responses are bounded, and the linear damping gives global existence and uniqueness over the finite horizon. No proof of computational necessity follows.

[Same first passage](qa-trial.json). The shortlist covered 826/831 words. A full-context oracle supplying the true neighboring inputs gave 30.212% error and 708/831. With only decoded neighbors one direct update reached 31.391% and 702, four full updates 31.192% and 705, and the ODE 31.644% and 704. Numerically the trial operator agreed within 0.00000242 in maximum absolute state error with the full contextual encoder when the local trial and all neighbors were true. Both useful gains and the remaining shortfall need a competitive writer test. The next comparison changes the allocation and includes the direct iterations.
