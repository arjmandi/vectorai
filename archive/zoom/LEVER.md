# Where would a better prediction save the most work?

[Current minimum](evidence/SWEEP.md) · [Decision model](TILT.md) · [Quality criteria](PROTOCOL.md)

## Separating two uncertainties

One paid check per question is out of reach with [the two current prices](SWEEP.md), even if chosen continuously and allowed to vary randomly across deployments. Does the main obstacle come from deciding who should pay for a first observation or from spending too much once the decision to read has been made?

Stay on the same 3,072 design questions, with the same four quality requirements, forecasts, orders, answer classes and reference. Leave the exhaustive answer available for eight checks. For each of the four terminal rules, give an oracle the following additional freedom.

- **Opening only.** Let it decline the first payment question by question, with access to the eventual outcomes. If it pays, every later action follows a single common price for the selected order.
- **Stopping only.** Keep a common opening rule and price for each component of the lottery. After it pays, the oracle can stop at any positive depth, knowing every later outcome. It must pay the entire prefix and cannot skip a passage in this order.
- **Both.** The oracle may choose any depth from zero through eight per question. It still pays for the ordered prefix.

The order for a component of a lottery is fixed across all questions, as in the earlier study. The decision to mix components does not use a question. Even with direct scoring the new rules require future information. Their costs are lower limits for more practical approximations. They are also feasible costs **with hindsight**.

## Decision criterion

Measure the change in exact minimum work under the three relaxations. The primary comparison is direct scoring. If changing only one of the decisions cannot reach a mean of one, do not invest in improving that decision alone for this target. If both can reach one separately, compare the room remaining under the budget, the opportunity for joint improvement and how many questions would ideally receive zero, one or several reads. Use the other three terminal rules to test whether that conclusion depends on the way we choose the final answer. The difference between optima is an opportunity, with no promise about how much can be learned.

Publish the price inequalities, feasible mixtures and work distribution. Require a second integer calculation or explicitly report a gap. Test agreement against enumeration on small inputs, including tied decisions. The calculation uses the [same rank archive](output/sweep-ranks.npz), without new access to validation data. No timing or out-of-sample benefit follows.
