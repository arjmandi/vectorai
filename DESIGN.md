# What a Vectorai file promises

The project separates a symbolic object from measured samples. A VAF1 file describes one hypothesis about an initial value problem. A VAI1 file describes a finite source record, including the errors of its predictor. Either object can be drawn as a visualization. A drawing also contains styling, labels and sampling choices that the mathematical object does not preserve.

## 1. Formal problem and limits

Fix a source class, a target map T, a legal query set Q, a distortion measure d, a family of decoding algorithms and a shared finite specification S. Choose the encoder E, decoder D and prefix lengths k so that for every admitted source X, query q and tolerance ε,

    d(D(S, E(X)[0:k], q), T(X, q)) ≤ ε.

A practical objective is to minimize expected k over the query workload subject to a full-storage cap, a decode latency budget, and the distortion contract. If both storage and transmission are billed, minimize their weighted sum under a specified workload. Keep separate accounts for complete bytes, bytes fetched, compute, peak working memory and optional training. One optimistic comparison can treat all decoders as installed. Another can allocate any extra model, dictionary or service costs over a stated number of uses. Every file-specific prompt, seed, coefficient, exception, index and correction is part of the code.

This is related to [rate-distortion theory](https://gwern.net/doc/cs/algorithm/information/1959-shannon.pdf). The pilot enforces an absolute error at every observed position. An average distortion criterion can give a different answer. For words or binary files, use byte identity unless the user explicitly accepts a different task such as semantic retrieval.

**Capacity.** A B-bit description selects at most 2ᴮ reconstructions. One integer reconstruction can cover at most (2ε + 1)ⁿ strings of length n at a nonnegative integer maximum error ε. For all strings over K symbols, fixed-length B must be at least n log₂(K / (2ε + 1)), truncated below by zero. At ε = 0 there is no universal compression. An equation identifier has the same counting limit. Encoding a 1 MiB message as the binary expansion of an initial value requires retaining up to 8,388,608 significant bits for that initial value. An external database key shifts cost to the database.

**When a record is large enough.** For approximately linear byte counts B₀ = h + gn and B₁ = H + rn, require B₀ − B₁ ≥ A and B₁ ≤ (1 − α)B₀. If H > h ≥ 0, A ≥ 0 and 0 < α < 1, the necessary rate differences are g − r > 0 and (1 − α)g − r > 0. Then

    n_min = ceil(max((H − h + A) / (g − r),
                     (H − (1 − α)h) / ((1 − α)g − r))).

A collection of repeated curves may amortize a shared law over many short records. Count the initial state, timestamps, channel identifiers, model version, fitted precision and exceptions per record. Real rates need not be linear. The [measured sweep](results/lengths.csv) tests prefixes at specific lengths and makes no claim that the first successful tested length is a mathematical minimum. For example, the 165-byte complete-grid tide model alone needs a generic comparator of at least 1,189 bytes to save 1,024 bytes. Any refinements or dictionary charges raise that threshold.

## 2. From a picture to a mathematical object

A direction field for y′ = f(x,y) has tangent (1,f). It need not be a conservative gradient field. Direction measurement requires calibrated axes. If the screen uses p horizontal and q vertical pixels per unit, a screen arrow (u,v) with downward-positive v has slope −pv/(qu). A tangent direction does not, in general, specify the speed of a time-parametrized vector field. A unique solution through an anchor requires suitable regularity, for example continuity and local Lipschitz dependence on y. The affine candidate has a global solution.

[The plot-specific reader](vectorai/field.py) assumes the supplied axes, regular arrow grid, palette and an integer-valued peak. The full image is 1,322 by 950 pixels over [−4,4] × [−3,3]. Segment blue components, reject clipped or malformed arrows, estimate directions by principal axes, and snap the inferred tails to the grid. The holdout rule is (column + 2 row) mod 4 = 0. The remaining arrows fit the equation by robust angular regression. For the anchor, take the mean column of the top green row and the centre of the stroke through that column, then round in plot coordinates. The file writer accepts the rounded model only when the 95th-percentile direction discrepancy is at most 1° and the 95th-percentile vertical discrepancy at most three pixels. These plot-specific acceptance gates are engineering choices made after inspection. The holdout is a diagnostic within one known picture.

A finite grid cannot identify an unrestricted law. If x₁ through xₘ are sampled columns, adding any multiple of ∏(x − xⱼ) to f leaves all the sampled arrows unchanged. Adding a factor y − g(x) also preserves the entire observed curve g. Upsampling that image cannot select among these laws.

**Stability.** If the true right-hand side is L-Lipschitz in the dependent variable and the estimated field differs uniformly by at most δ on a common solution tube, the continuous solution error a time t from the anchor is at most

    exp(Lt) × anchor_error + δ × (exp(Lt) − 1) / L.

For L = 0 the second term is δt. This follows by bounding the absolute difference of derivatives by L times the current error plus δ and integrating with the factor exp(−Lt). Add any numerical solution error separately. A median angular discrepancy is not a uniform slope bound. Slope error can be large near a vertical arrow because the derivative of tan θ is sec² θ. The [worked bias test](results/field.json) uses the exact error dynamics of y′ = y − x.

**VAF1 layout.** Thirteen bytes consist of ASCII VAF1, five signed 8-bit integers (a,b,c,x₀,y₀) and a little-endian CRC32 of the preceding nine bytes. The convention is y′ = a x + b y + c, y(x₀) = y₀. The common plot domain is fixed by the format. The supplied hypothesis is (−1,1,0,1,1). The reader is tuned to the input diagram, while the [analytic evaluator](vectorai/affine.py) handles other integer affine laws in this format.

For nonzero b, let u = −a/b and w = (u − c)/b. The solution is u x + w + (y₀ − u x₀ − w) exp(b(x − x₀)). For b = 0 integrate the polynomial directly. For rational inputs the implementation uses exact fractions and bounds the exponential remainder by a geometric series once successive absolute term ratios are below one. It bounds the contribution after multiplication by the exponential coefficient and rounds the final endpoints outward. Asking for d digits requests a containing interval of width at most 10⁻ᵈ. The implementation uses one guard decimal. This is an absolute interval, without a guarantee of matching d leading decimal characters when the interval crosses a rounding boundary.

**Drawing at a new resolution.** The [SVG renderer](vectorai/render.py) reads the 13-byte model independently of the original picture. At each sampled location it draws a normalized tangent. On a segment of width h, linear interpolation has vertical error at most h² times the maximum absolute second derivative divided by eight. For these affine laws, the magnitude of the second derivative is monotone or constant, so the endpoint maximum suffices. Subdivide until the bound times the pixel scale is below the request. The [six-size check](results/render.csv) parses SVG arrow coordinates and compares angles at their centres with the rule, then samples 31 interior points of every curve segment against the analytic function. This is floating geometry before display rasterization. It excludes line thickness, antialiasing and the error of the original fit. At an increased zoom the pixel bound must be rescaled or the geometry regenerated.

## 3. From measurements to a progressive archive

The source is one regularly sampled vector of 1 to 32,768 signed int16 values. The reserved symbol −32,768 indicates absence. In this experiment a tick is one millimetre. The decoder returns a vector on the original grid. The catalogue supplies timestamps and units. Arbitrary access to an individual time is possible by indexing after block decode. Random byte seeking within an entropy-coded layer and error bounds on continuous interpolants are outside this format.

For 37 shared frequencies ωⱼ, model

    uⱼ″ = −ωⱼ² uⱼ,     uⱼ(0) = Aⱼ,     uⱼ′(0) = ωⱼ Bⱼ
    P(t) = d + Σ [Aⱼ cos(ωⱼt) + Bⱼ sin(ωⱼt)].

The [dictionary generator](scripts/dictionary.py) uses the order of the [recorded speeds](data/noaa/constituents.json), converts degrees per hour to radians per hour, and rounds each pair (cos ω, sin ω) times 2³⁰ to signed 32-bit integers. The resulting 296 bytes have SHA-256 `4779098a8c498f8fac08905d90d3b8700d6a4f3503f468422be906d10d54e64c`. Station-specific phases and amplitudes from NOAA are never decoder inputs. [The implementation](vectorai/harmonic.py) constructs successive blocks of the sampled complex basis by repeated doubling, rounding each fixed-point product in a defined order. Multiplication and summation use 64-bit integers. The cached basis is recomputable working memory, roughly 5.2 MB for a full year. A cold read builds it.

The encoder uses least squares on observed rows, dropping singular directions below 10⁻⁴ of the largest singular value. If predicted coefficients overflow the representation, retry 10⁻³, 10⁻² and 10⁻¹ before clipping. Short windows have closely correlated constituents. This refinement followed the exploratory length sweep and left all annual files byte-identical. Use eighth-millimetre ticks for the intercept and coefficients. Always decode the quantized predictor before computing residuals.

For residual r = X − P and next requested bound e, let s = 2e + 1 and q = floor((r + e)/s). The Euclidean remainder r + e − sq lies in [0,2e], so r − sq lies in [−e,e]. The next layer is computed against this new residual. Thus any finite sensor record can reach zero error, even with an inadequate model. A failed predictor costs more bytes. Intermediate predictions remain unclipped in the recurrence. Clipping the returned observation to its legal interval can only improve its error. The initial maximum is measured by the encoder and covered by the checksum. Further layers advertise their nominal bounds.

### VAI1 wire format

All multi-byte numbers are little endian. Fields are byte aligned.

| Field in stream order | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII VAI1 |
| Count | 2 | Unsigned number of samples |
| Flags | 1 | Bit 0 selects tides over a zero predictor. Bit 1 indicates a validity bitmap |
| Base bound | 2 | Maximum absolute error on valid samples before corrections |
| Validity bitmap | Optional ceil(n/8) | First sample is the least significant bit. One means present |
| Tide parameters | Optional 152 | Signed 32-bit intercept and 37 interleaved pairs of signed 16-bit coefficients |
| CRC32 | 4 | Everything above |
| Repeated correction block | 10 + payload | Unsigned 16-bit e, unsigned 32-bit payload size, payload and 32-bit chained CRC |

The default levels are 10, 1, 0. A sufficient base skips unnecessary higher tolerances. The next checksum uses the prior CRC as seed over the new block header and payload. The [reader](vectorai/archive.py) checks exactly the blocks needed. It rejects a truncated prefix when the requested bound has not been reached. The checksum detects accidental corruption of the bytes read. It does not authenticate a file or prove the encoder told the truth about the source. Use trusted archives for this research prototype.

**Integer payload.** The first byte chooses no prediction, first or second differences, a lag of 12, 24 or 25 samples, or a fitted autoregressive predictor of order 4, 12 or 25. An autoregressive tag is 128 plus the order. The following signed 16-bit weights are scaled by 4,096 and applied oldest to newest with zero initial history. The encoder evaluates alternatives after serialization and takes the shortest. The [packing module](vectorai/packing.py) specifies the byte-level details of zigzag packing, optional Zstandard frames and asymmetric numeral systems. The latter use a quantized Laplace model, uniform symbols or an explicit frequency table. Their parameters and payload lengths are charged. Use the pinned decoder dependency for this prototype. Cross-platform or long-term bitstream compatibility outside the verified environment remains untested.

## 4. Falsification and interpretation

The [protocol](PROTOCOL.md) sets the threshold and budget. The [benchmark](scripts/benchmark.py) encodes each year independently and verifies actual byte prefixes. It gives the generic comparator the best choice per target, with no extra mode selector charge and the tolerance supplied externally. The targeted predictive comparator encodes q = floor((X + e)/(2e + 1)) directly, using the same lossless integer payload options as the dynamic residual. An equally progressive zero-predictor version and independent raw, Zstandard and ZFP runs are also recorded. ZFP uses float32 to represent int16 exactly before fixed-accuracy coding, checks results after integer rounding and uses reversible mode at zero error. No results are pooled across products. Timing uses five repeated in-memory reads, reporting a median for each record, followed by the 95th percentile across those medians. Source snapshots, solver results and parameter choices are versioned in the files, with no service calls needed at retrieval.

The visual inference and numerical compression studies answer different questions. Correctly identifying a rule from a picture helps retrieve that rule. Correctly compressing samples requires accounting for departures from the rule. A vision model may propose a compact family, but its proposal alone cannot certify retrieval. If a family is rejected, retain the source or a verified fallback. A claim of general advantage would require direct comparisons with domain-specific codecs, a broader range of unseen sources and explicit charging of both the model and inference costs.
