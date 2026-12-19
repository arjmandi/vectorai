# Can a learned equation improve a quotation before a full read?

[Why improve the opening?](evidence/LEVER.md) · [First answer uncertainty](evidence/HALO.md) · [Reusable word vectors](evidence/GATHER.md) · [Current search](evidence/RESCUE.md)

The best tested adaptive decisions still cost more than a full passage evaluation on average when we require the quality bounds on difficult cases. Most questions have a reasonable address. Many would need no large reading if the first quotation were a little better. Test whether a small second reader can repair that quotation using two word representations already paid for by the initial locator and the address model.

## Relation to previous work

[DeFormer](https://aclanthology.org/2020.acl-main.411/) separates early computations over questions and passages. [Decoupled Transformer](https://aclanthology.org/2021.ranlp-1.44/) includes a compact stored representation and trains with a teacher. [The Fast Bilateral Solver](https://arxiv.org/abs/1511.03296) uses optimization to smooth evidence across compatible locations in images. [OptNet](https://proceedings.mlr.press/v70/amos17a.html) develops differentiable optimization layers. We use the same broad ideas of computation reuse, edge-aware smoothing and implicit differentiation, here with a one-dimensional quadratic energy over **passage tokens**. This experiment tests a particular implementation. It cannot establish priority or beat implementations we have not run.

## What the equation should represent

Use the existing initial locator projection (96 numbers per document token, quantized) and the contextual word matcher (64 more). Combine them with the current question to predict a vector of local evidence values $u_i$, positive confidence $m_i$ and an edge conductance $c_i$ for each adjacent pair. The model generates numerical coefficients for each query. The book alone cannot determine which of its words belong together for that query.

For each of several channel groups solve
$$
\dot z_i=m_i(u_i-z_i)+c_{i-1}(z_{i-1}-z_i)+c_i(z_{i+1}-z_i),\qquad c_{-1}=c_{n-1}=0 .
$$
Use the unique equilibrium to predict the beginning, end and middle of the answer. Train through the exact tridiagonal calculation. The equation optimizes a trade between changing the local evidence and separating adjacent values. The equilibrium also admits exact elimination of alternate tokens. A coarser level can determine the solution at its retained sites and supply missing values on demand when the elimination records are available. An arbitrary answer decoder can still require inspecting every site.

## Experiment before assessing evaluation questions

* First compare a native CPU implementation to dense solves and gradients. Check the effect of removing boundary connections, row scaling and a second independent reconstruction on nonuniform chains. Account for all fine-scale data in reconstruction. Measure the scaling of the solve separately from the trained model.
* Train two otherwise identical readers from the same initial conditions with the same questions, teacher, word representations, number of passes and selection criterion. The primary uses the equilibrium. The control uses one simultaneous local update from $z=u$ with the diagonal of the system as the step divisor. Both receive the learned coefficients. Additional direct references are the original locator and the previous distilled locators.
* Train only on the already prepared four fitting collections. The full reader supplied endpoint distributions for positive and hard negative rows there. The first 2,048 eligible tuning examples with a fixed set of negatives determine the saved epoch. Keep the 3,072 design questions and all five previously studied assessment panels out of this fit. Publish the exact settings and model code before training.
* Compare ordinary word F1 and exact match on the initial paragraph with that address fixed, and on the correct paragraph when present. Then test whether a small reader reduces the need to pay. Count the extra inference and retained parameters. Use the same questions and evidence for the controls. A smaller numerical residual alone is insufficient.

The samples have already informed development of the idea. Estimate uncertainty by pairing observations on the same articles and describe any improvements as exploratory. A test of end-to-end speed requires rebuilding the index and timing the serving path.
