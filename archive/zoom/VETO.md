# Can we guarantee the visible words without knowing their scores?

[Earlier lower bound](evidence/GUTEN-INSPECTION.md) · [Measured time](evidence/GUTEN-LIVE.md) · [Public evidence estimates](GUTEN-CERTIFICATES.sha256)

The previous bound assumes a reader must return exact values as well as positions. It also lets a missing prediction place all of its weight on any word of a region. The actual reader knows possible punctuation boundaries in advance and displays text. We can challenge both assumptions without changing the model or the reference answers.

## Claims to test

1. **Scientific.** For a fixed list of allowed phrases per region and an upper bound on its total mass, derive an exact worst-case regret against all feasible completions of unread regions. Ask only for the earliest maximizing positions of three nested windows. Verify both directions of the test with exhaustive enumeration. Show cases where knowing the score costs strictly more. State the dependence on overlap and the cases where the guarantees still require the same observations.
2. **Architectural.** Separate three duties. The first is scoring every chosen position exactly. The second is returning identical positions under the fixed model. The third is returning positions attaining a chosen fraction of the full predicted utility. Identify which is actually paid for. A claim about predicted utility requires checking the achieved fraction on each request. Ground-truth containment and summary quality are independent outcomes.
3. **Engineering.** Generate the possible endpoints solely from the unmarked book and the known list of candidate core ranges. Use exact integer comparisons and independently verify each rival and the full result. Ranges, prediction weights, work and choices can be public. Source text and questions stay local. Keep compilation and selection overhead separate. Measure a real reader independently from these offline trajectories.

## Fixed comparisons

Use the same 60 books and 1,800 questions as the earlier trial. They have been graded, so this is a paired diagnostic. All methods inherit the earlier allowance-two masses. A paid read reveals exactly the response stored for that candidate and costs its original input tokens. Only the diagnostic verification may see all future replies. Test three main calculations.

- Original midpoint bound, must match positions and scores.
- Known possible phrases, must match positions and scores.
- Known possible phrases, must match positions only.

At each step select the highest optimistic *contribution* on the first winning plan for the score certificate. For the positions-only certificate select the highest potential *increase over the incumbent* on the first worst rival. Ties use the original order. Stop only when the corresponding certificate holds. Also compare both weaker stopping tests on the original order of individually selected observations, without seeing the remaining observations. This isolates the stopping condition from the effect of changing the order.

For approximate decisions take the earliest optimum on the paid terms, then demand at least 99%, 95%, 90%, 80%, 66 and two thirds percent or 50% of the possible complete forecast optimum under **every** allowed completion. Keep all test questions. At most 32 inspections per method. Upper bounds are computed before each new read. As a secondary check, remove any observations that turn out unnecessary from an already sufficient purchase in a separate hindsight calculation. Unpaid alternatives may place any nonnegative integer mass up to the cap over their public supports. Do not treat inaccessible future punctuation scores or the top 32 predictions as a public support list.

For exact decisions require equality of every address against the full numerical model, plus every score when requested. Report exact work, certificate tests, differences, stops, distribution of per-question reading costs and total recovered phrases by width. Separate gains from earlier choices that fail the fixed comparison. The target is to halve joint token use relative to the original adaptive rule, keeping the complete evidence average at most one percentage point below that rule. With approximate choices include paired 95% resampling intervals over books using 10,000 resamples and seed 201227. Preserve the final positions before computing any new grades. Report timing of the decision on this machine as a component measurement. There is no claim of a halved live time from counts alone.
