# Can a writer reserve capacity for a reversal?

**New exploratory hypothesis after the first structured panel.** At 2,048 bytes the smooth spectral reconstruction passed 90.05% of the questions with evidence in collections with rare edits. Paired inspection revealed a much harsher failure. Only 25 of the 4,032 edited questions had correct answers and evidence on both versions. Most of the smooth representation's apparent success came from the unedited scenes. A period-sensitive static rival got all 4,032. This is a reason to change what the writer encodes.

## Add a second scale

Retain some of the global harmonics $B$ of the [inverse construction](INVERSE.md). Allocate the remaining bytes to groups of positions whose projected content would be lost if only smooth coefficients were kept. The writer does **not** receive an unedited version, a list of changes, an exception proportion, a sampling seed or any question. It can compare its input with a projection of that input. Use public attribute and word predictions only when the intended application needs them. A raw state-only control should also be possible.

Let $L$ be a sparse matrix with one column per group. An entry for an assigned row is $1/\sqrt{\text{group size}}$ in its column. No position belongs to more than one group. Thus $L^\top L=I$. Define $C=B^\top L$ and $H=I-C^\top C$. If $H=R^\top R$ with nonsingular upper triangular $R$, let

$$U=(L-BC)R^{-1},\qquad \tilde B=[B\ \ U].$$

Then $B^\top U=0$ and $U^\top U=R^{-\top}HR^{-1}=I$. For this fixed choice of supports the inverse existence, convergence and rounding bounds apply without modification. Reject ill-conditioned extensions and retain the pure spectral option. The added columns cover directions missing from the global subspace, even if a localized column initially overlaps it.

Use the same differential operator. Its parameters now include both the coefficients of the persistent structure and **where each exceptional correction applies**. Those locations are part of the mathematical record and must be charged. A shared correction acts on any number of sites. It contains no question or original token ID. A reader never has the original trajectory or any second version. If many distinctions are independent, storing the assignment can cost as much as an ordinary static code. Record both before and after compression of the support map.

## Compare the correct alternatives

A static map can make exactly the same change to the subspace. Refit the linear projection, a direct nonlinear function, the ODE and the fact-period control. Keep the global-only alternatives as controls. Attribute gains to changing the subspace unless the ODE also wins against a comparably optimized direct form. Include unchanged data and same-bag reordering, and measure **both** added and lost correct replies. For version comparison, require evidence in the original and the changed text, and penalize changed answers to reworded claims.

Use the earlier synthetic runs for development. Freeze the final options before evaluating a new set of random collections. Compare all records under the original 2,048-byte cap. Exact wording is a separate outcome. No threshold on an overall mean can hide failures on the changed facts.
