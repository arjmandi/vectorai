# Can we always find the best exact quotation without trying every pair?

[What failed](evidence/CHORD.md) · [Count model](CENSUS.md)

The local test is fast in eight million-position examples. Smooth concave log scores defeat it everywhere. The obstacle is a quotation that can win below the minimum display price, since a reply must spend one display position even on silence. Finding every possible additional answer at positive price is already linear in the number of input positions for fixed price.

## A change in the computation

The earlier screen tries to store a menu covering every possible future mixture of count forecasts. We will also consider a fallback which knows the four count weights **at the time of this computation**. Retain the same answers, prices, address identity and tie order. Compute the best singleton once per new mixture. Count the cost of each such computation explicitly. Repeated changes of display price can still use the same winner. A proof for this fallback would leave open how small a universal menu can be.

Test a structural property of two candidate opening positions. When the end moves, the preferred opening should change at most twice. If true, combine lists of winning openings on common ranges of ends. The order-two sequence bound for such lists is classical. See [ETH Zürich's geometry notes, §10.10](https://ti.inf.ethz.ch/ew/courses/Geo23/lecture/gca23-10.pdf#page=22) and [LaValle's description of envelope sequences](https://msl.cs.uiuc.edu/planning/node304.html). Establish the hypothesis for this count distribution without assuming that log scores are smooth, comparable in magnitude or drawn from a corpus.

## Evidence required

* Give the exact-real argument with explicit handling of the admissible triangle and ties. Count the lengths of winner lists, comparisons and actual interval evaluations. Check the claimed shape and the maximum against exhaustive integer arithmetic on small cases, including exact ties. The floating-point implementation needs separate comparisons with full enumeration, with all mismatches classified.
* Keep all nine families from the interpolation test at sizes 64 through one million. Measure at least a three-way nonempty forecast on every size and test the pure counts as well. Report savings on those probes separately from the work of screening all additional answers. Include a mixture depending only on the ordinary partition, for which a linear shortcut exists. Use a minimum supported display price of 0.20. No materialization of a trillion entries.
* Compare the resulting address lists to the interpolation reader on all 1,574 MiniLM reserve requests, with all four earlier count forecasts, a balanced nonempty mixture and two asymmetric mixtures at four display charges. Record how often the first-place computation is avoidable because of silence or above-price items. Require independent testing of the first-place calculation even in cases where this bypass applies.
* Measure effects on the mathematical objective and winning addresses separately. A bound on exact arithmetic does not protect a nearly tied floating-point decision. No neural generation at a million tokens or speed record against question readers follows from the count argument.
