# Can we plan the first view with the last one in mind?

**On 887 development questions, planning the three displays together found 19 additional complete answers at 224 words and lost two at 48.** The same reader went from 530 to 552 literal successes across 2,661 screens. Average improvement was +0.83 points [0.22, 1.46]. Direct rivals with access to the same design still led by 1.32 [0.71, 2.32].

[Failure to repair a late decision](ANISE-LIMITS.md) · [Study contract](../ANISE-PATH.md) · [Optimality bounds](../THEORY.md#966-a-certificate-for-planning-several-widths)

## Hold the answer probabilities and number of excerpts fixed

Use the selected averaged half-strength score with the same wide sentence guard, mandatory answer and at most three separated excerpts. Compare six possible orders of choosing the widths. A smaller view can stay inside either the chosen core or the whole padded larger view. The search tries these twelve orders without consulting the answer key. The finalist with the largest sum of predicted rewards wins, with ties favoring short-to-long planning. A conditional optimum can move a previously uncommitted screen. It can never remove a committed word from a wider view.

| Placement | 48 | 112 | 224 | Mean predicted reward, summed over widths |
| --- | ---: | ---: | ---: | ---: |
| Forward | 151 | 176 | 203 | 2.488 |
| Largest padded screen first | 149 | 177 | 220 | 2.576 |
| Joint search | 149 | 181 | 222 | 2.581 |
| Independent screens | 151 | 179 | 220 | 2.597 |

The independent score upper-bounds every nested path under the same weights. The search recovered 85.8% of the difference from forward to that bound. The remaining gap was within $10^{-9}$ on 296 of 887 cases. The three independent screens were already nested on only 203. These are certificates on the predicted objective. On human visibility the joint score was +0.08 [−0.19, 0.37] over independent screens. The 224-word gain over forward was +2.14 [1.02, 3.30]. The fitted probabilities do not guarantee that the marked text will appear.

## More runs with the same word budget

The preselected mixed display on a 3, 4 and 6 excerpt schedule reached 150, 194 and 229 complete short answers. Keeping up to six at all widths gave 161, 196 and 229. Both are selected on development and both trail direct alternatives with matching resources. At six slots the 48-word view had a mean 4.77 excerpts, including 2.11 of at most four words each. A vocabulary of fragments may give poor explanations even where it shows the right words. Retain the three-run comparison and actual answer scores. No inference-time advantage is established by evaluating these precomputed hypotheses.

[Choices](../results/anise_selected.csv) · [All screens](../results/anise_val_screens.csv) · [Paired uncertainty](../results/anise_val_paired.csv) · [Predicted bounds](../results/anise_val_utility.csv) · [Anonymous title counts](../results/anise_val_stats.npz) · [Private view hash](../results/anise_val_paths.csv)
