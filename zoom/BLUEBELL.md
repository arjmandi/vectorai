# Can we assign the answer without assuming two people or one action?

[Earlier repair](evidence/HYACINTH.md) · [CondaQA input](LILAC.md) · [Counts and hashes](results/lilac_inputs.csv) · [Evidence contract](GOALS-UPDATE.md)

The earlier two-name rule has zero coverage on the entire independently authored dataset. Replace named people with three **candidate answers**, the same for every question. Ask the model one ordinary question, then whether each proposed answer would be correct. Require a consistent assignment of one correct and two incorrect labels. Nobody has access to a second passage version during a prediction. Only the single displayed record can determine the reply. The earlier baseline collection is still running. No new development or test accuracy has been seen for this study.

## Three physical displays

Use every original question and the current passage from the pinned splits. At 48, 112 and 224 whitespace words expose nested exact source positions. Form sentence units by the earlier cue protection tokenizer. Keep entire units, including any negation it detects, even for sentences having no explicit cue. A very long sentence that cannot fit waits for a larger budget. A blank is allowed. The tokenizer is reproducible and imperfect. This check is literal. It cannot certify that a missing sentence does not change the answer.

Take a direct lexical selector shared by all methods. Match lowercase content terms including names and numbers, ignoring a fixed common function-word list. Score a sentence by the number of question terms it covers with a bonus for rare matches, the presence of a negation cue, and a small positive incentive to use leftover space. Fix the exact weights and tie behavior in code before any accuracy measurement. Optimize the additional units by exact integer knapsack with earlier decisions required. Preserve source order inside and between runs. Reproduce the exact original bytes of each UTF-8 encoded substring from its character span. Print an explicit gap only between non-adjacent excerpts. Verify nesting, word budget, sentence closure, and full passage coverage at 224, which is affordable for all current examples. Report the actual distribution of lengths and empty displays. An answer to the same question can change. Explicitly count earlier correct replies subsequently lost even if more evidence is visible.

## Ordinary and complementary responses

Use frozen FLAN-T5 small with no truncation. For each view predict one of `yes`, `no`, `don't know`. Also score each proposed answer as correct or incorrect by the likelihood of `yes` versus `no` on the verification prompt. Use the same displayed characters in every prompt. Take complete log probabilities including the end symbol, and separately the first token. Use the same neutral prompt as the earlier baseline. Add three more direct prompts with the option order rotated for a total of four ordinary alternatives. Include a no-evidence version for measuring the prior. Record raw scores locally and counts, signatures, costs and independent numerical checks publicly. Share an evaluation across identical input strings within a question only in the offline experiment. A real request would pay all logical calls it needs. Keep actual calls separate from hypothetical service costs.

For reply $i$ let $u_i$ be the original direct log score and $v_i$ the difference in yes and no log scores conditional on proposing that reply. The log likelihood of satisfying the complete assignment equals $v_i$ plus a constant. A common verification bias cancels. Integrate the probability flow
$$
p'_i=p_i(v_i-\sum_jp_jv_j), \qquad p(0)=\operatorname{softmax}(u).
$$
Its analytic solution is $\operatorname{softmax}(u+t v)$. The primary uncalibrated decision is the winner at $t=1$. Evaluate $t=0$, $1/4$, $1/2$, 2, 4 and the verification scores alone. A direct computation of the same quantities is an exact control. The scientific question is whether eliciting a complementary judgement adds evidence that using the same four calls for ordinary answer questions fails to extract.

## Testing

Preserve the LILAC denominators, including open strings outside the three choices. Retain the full question sets, all available edits, intact quartets and all available original/edit pairs. Report predictions under every exposure, the original question-only control, actual within-question reversals and correct-at-all-widths counts. For 10,000 paired passage draws reselect the best direct alternative and report pointwise 95% limits as well as a simultaneous check across the three widths and the mean. Primary group outcome is correctly answering every available edit of a question. Report individual accuracy and correct full quartets separately. Pairing is for analysis only.

Separate the value of more prompts from calibration and supervision. Before inspecting accuracy on the three widths, freeze additional calibration, selection and quality checks using only the training and development splits for fitting and selection. Provide the raw contrasts even if calibration performs better. Compare with the larger model separately. This focused test of a particular reading failure uses the supplied context. It cannot establish end-to-end retrieval cost or general state of the art.
