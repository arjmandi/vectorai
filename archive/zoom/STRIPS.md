# Can we integrate a large field without sampling every possible precision?

**16 December 2026 in Berlin.** [Reading problem](SCATTER-FIT.md) · [Earlier frequency calculation](evidence/HARMONIC.md) · [Proofs](THEORY.md)

## The obstacle

For a book question there are 512 possible purchases. A reference drawing of the rate of change needs 256 evaluations of an entire gradient to integrate its polynomial exactly by Gaussian quadrature. Growing the list to a million independent sites could make such a calculation impractical. We want every site's integrated price, including unequal word charges and site-specific response distributions. The number of reply values can be small while the number of possible complete response tables is exponential.

## The proposed result

Use the strips between successive **score** events to build one polynomial in **purchase probability**. Outside a changed site's interval its factor can be shared. Multiplication and addition of these shared factors form a circuit for a single integral over score height. Shift the opening probability separately at every site and differentiate this scalar circuit in reverse. This is a different order of the two integrations from [the depth sweep](native/scatter.cpp). A real-arithmetic complexity proof, an exact rational implementation on small problems and a high-throughput implementation on large ones are separate requirements.

We will distinguish three things.

* **An algorithmic statement.** Prove the number of arithmetic operations for all integrated marginal values, including sorting events. Extend the argument to a finite rank reward with an explicit rank dependence. Distinguish real arithmetic from bit complexity. Compare to the direct sweep at every exact-integration node.
* **A numerical test.** Check against independent enumeration on small rational examples, unequal costs, repeated heights, fixed sites and an instance where neither individual purchase has a positive one-step value. The large implementation should keep coefficients on the unit circle to avoid powers of large alternating coordinates. Check endpoints, symmetry, nonnegativity up to roundoff, conservation of total value, the single-competitor bound and changes in actual spending decisions. Report any detected failures.
* **A scale test.** On the first question of every evaluated edition in the [passage study](SCATTER.md), check prices before any optional purchase. Compare the direct sweep at its full Gaussian order, at five nodes and with a single initial derivative. Retain the same observation law and price per input token. On generated binary observations double the list on a logarithmic grid and include a regime with many nearly tied values. Report memory and elapsed cost, and record where an exact-order comparison becomes too expensive. Try at least 65,536 different sites and work toward a million. Run timing comparisons using the same interpreter, inputs, number of threads and randomized order under quiet conditions.

The accuracy target is a maximum price discrepancy under $10^{-8}$ against the full numerical integration on the book sample. An arithmetic speed improvement against full integration does not show lower end-to-end inference cost. A small fixed quadrature is a practical competitor. The construction owes the shared derivative principle to [Baur and Strassen](https://doi.org/10.1016/0304-3975(83)90110-X), and the game interpretation to [Owen](https://doi.org/10.1287/mnsc.18.5.64). [Quadrature for explanation trees](https://arxiv.org/abs/2605.04497) and [product-game pricing](https://arxiv.org/abs/2510.07572) solve related problems. The aim here is to handle a different collection of factors on each score interval without treating every interval as an independent game.
