# Can we choose a different amount of context for each paid passage?

[Earlier one-read service](evidence/QUEUE-LIVE.md) · [Influence signal](evidence/ROWAN.md) · [Predictions](MAPLE.md) · [Reader levels](PINE.md) · [Candidate replies](YEW.md)

The earlier budget controls how many passages the reader inspects. That count can hide an important difference. A verification may need only a few words, while another may require a whole paragraph. Keep the earlier policy for buying observations and choosing the answer **exactly fixed**. Vary how much context a purchase receives. Run a second inquiry into changing the decision policy if the fixed mechanism loses quality.

## A model of what the answer needs

For each candidate the small reader provides probabilities for each endpoint, total influence, later influence and attention. For each of the nine shortened layouts, let $E$ contain positions kept for the initial six layers and $S\subset E$ positions kept for all twelve. The score for requiring both endpoints in $S$ is either their independent probability or their probability conditional on legal order and width. Legal answers use at most 30 original wordpieces. For an admissible interval $(i,j)$, use the product of the predicted start mass $r_i$ and end mass $s_j$. Compute the numerator and denominator with masked rolling sums.

Suppose two extra groups of context words are necessary. Their counts are independent Poisson variables of means $a$ and $a/4$. The first group samples from the predicted total influence $g$ and the second from the late influence $l$. They have to survive to the first and second depths respectively. Conditional on the fields these positions are independent of one another and of the answer endpoints. The model probability of retaining all required evidence is then

$$
P(S,E) =
\frac{\sum_{i,j\in S,\;0\le j-i<30} r_i s_j}
     {\sum_{0\le j-i<30} r_i s_j}
  \exp[-a(1-g(E))-(a/4)(1-l(S))].
$$

This model does not assert that the teacher's actual contexts are independent. Compare the same expression with mean received attention substituted for both fields. Also compare the factorized endpoint rule without legality constraints. The whole original passage has probability one in all modes. A case with no legal endpoint probability uses zero for all partial layouts. Fix the probability vectors before seeing any of the teacher responses.

The net utility is the retention probability minus a price per unit of neural work. Include every question position and separator in the work. Charge the sum of the numbers of positions processed at each layer individually, divided by $12n$ for $n$ total input positions to that candidate. Maximize this quantity at the stated price independently for each purchased pair. Break exact ties in favor of less work and then earlier layout. The rule cannot observe whether the paragraph is correct, the teacher's choice or the identity of a hard question. A smaller price can only increase the predicted work on a **fixed** pair. Changing the responses can change the next pair and therefore the total.

## Frozen panel and selection

Use the previously specified two queues of 2,048 development requests each. For the first queue, issue every predefined decision with the original causal one-read budget. Each rule has access to the initial index, the small proposal and only its paid replies. The policy may adapt its future purchases to those replies. A replay table knows every possible answer, so audit the actual ordered purchases and add up the real unpadded layer charges for those pairs. The unpurchased states may be used for separate labeled diagnostics only. A complete new run would still have to compute the word forecasts and spend time making these decisions.

1. Compare fixed substitutions of each of the 11 readers, including the unmodified reader, the adapted full reader and all nine shortened readers. Establish the four observed floors relative to reading every one of the original eight candidates, allowing the same one percentage point loss in answer F1, paragraph identity, low retrieval F1 and low locator F1. Also report the strongest full one-purchase policy and the original selective and independent alternatives.
2. Use five menus for choosing a layout at each paid address. Each includes the original complete reader. The first menu also offers all nine short layouts. The remaining four offer the layouts from just one selector at its available rates. For each menu vary $a$ over $0,0.5,2,8$ and the price over $0.01,0.03,0.06,0.10,0.15,0.20,0.30,0.50,0.75,1,1.5,2,4$. Give the legal endpoint and influence model, legal with attention, and factorized with influence the same settings. In each family choose the **least work** policy meeting all four floors, then the best overall F1 and then index order. If none meets every floor minimize the largest shortfall and report the failure.
3. Before using the second queue's grades, freeze these three decisions and the best fixed substitution by the same criteria. Keep all four quality screens on the second queue even if a small hard group changes the conclusion. Record costs relative to the original queue, the strongest qualifying fixed replacement and a mixture of fixed replacements, including the original. Compute a lower bound on possible costs of mixtures from their observed quality scores and costs. Preserve the unrestricted eight-read reference as an option for a second mixture. For each solution check feasibility and bound the cost from both sides with linear-programming duality.
4. To support a halving of neural work, require the primary legal-influence choice to meet all four floors and use at most half the full queue's token-layer charge. A win over a matched alternative additionally requires less work than the best eligible fixed mixture at those floors. Report paired article resamples of the quality differences, reflecting fixed observed answers. These two queues are small and repeatedly used development data. They cannot establish generalization, a live speedup or a certified error guarantee. Reference readings and priors must be consistent across the comparison.

The question of joint word survival is related to learning token interactions for retrieval, as in [TRIAL](https://aclanthology.org/2025.emnlp-main.854/) and [learnable late interaction](https://arxiv.org/abs/2406.17968). Those papers study document matching. Here a specific hypothesis about the survival of a span and its context guides the procedure for shortening a paid answer.
