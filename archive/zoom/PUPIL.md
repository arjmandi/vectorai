# Can a small reader learn the answers to questions about evidence counts that we did not ask?

[Why the first reader matters](evidence/GRAFT.md) · [Count law](TALLY.md) · [Earlier work on structural distillation](https://aclanthology.org/2021.acl-long.46/)

One question asks who came to a meeting. The model may think there is a single answer with probability .99. Suppose a reader looking at the source wants to know which *pair* would be plausible if a second person had been present. A student that matches .99 and locates the first name will pay little for an arbitrary answer about the pair. We will teach the smaller model to locate evidence inside unlikely count classes too. An imposed count is a hypothetical view. A system must label it accordingly.

## What we will test

Use just the same labeled data as [the large model](TALLY-LEARN.md). Run the fourth-pass teacher on its own 14,116 fitting cases. It has seen those labels. The student gets no held-out teacher predictions as training inputs. Use only the 1,574 training questions reserved by passage for any choice of operating prices, and keep the 1,959 expanded public validation questions for comparisons. Earlier public results guided this study. No private test scores are available. The [expanded board](https://multi-span.github.io/index.html) is a different evaluation. Do not equate public validation scores with entries there.

Three identical MiniLM readers start from the same pretrained extractive model. Put heads at 6, 9 and 12 layers. Preserve every source word and use the exact same word indices as the teacher despite the difference in tokenizers. The teacher never runs during service. Compare the following fits with the same steps, random orders, optimizer and starting weights.

1. **hard** uses labeled nonoverlapping intervals and their count classes alone.
2. **posterior** adds cross-entropy against the full teacher law of legal interval sets, including the classifier. Use the teacher's own posterior weights to average the losses within counts.
3. **guard** protects even a class that was unlikely. In the soft conditional loss replace half of the posterior-weighted divergence by the largest divergence among feasible count classes. Use the unmodified teacher posterior for the other losses. No validation labels or corrected teacher answers enter these targets.

We start from the [known tractability of structured distillation](https://aclanthology.org/2021.acl-long.46/). Our question is whether protecting the worst conditional discrepancy preserves location choices when the user can change the relative weight of counts at read time. Compare all three with each other, the earlier endpoint reader and the large count reader. Distinguish the ability to reproduce the teacher from actual answer quality.

## Primary outcomes

At depth twelve after four passes evaluate the mean, across questions, of the maximum forward conditional relative entropy from the teacher, using each model's raw endpoint scores. It is the worst cost of changing count weights **for each question**, with identical weights for teacher and student. Compute the teacher-weighted average as well. Test `guard` against `posterior` on both. Report whether a smaller maximum discrepancy also means better agreement about displayed names when imposing a single feasible count class. Report true F1 with an unforced predicted count distribution. Include `hard` as a control even if no distillation helps.

Use a separate, frozen evaluation design for the displays before observing any of the new validation fits. Charge the real arithmetic and separately measure service time. A useful outcome would keep exact F1 within one point of the large reader with no more than half its inference time. The larger goal requires beating the fastest competitive pipeline including other inexpensive readers. A reduction in divergence alone cannot meet this goal.

Before training, compare every partition, conditional moment, training objective and derivative against independent small-case enumeration, including infeasible classes, one-word passages, ties and overlapping occurrences. Verify wordpiece coverage, label isolation, dependence on the new variables, parity with the original pretrained encoder, and CPU and GPU behavior. Preserve all coefficients, training outputs and receipts of intermediate files. Keep private records, learned model files and answer arrays local.
