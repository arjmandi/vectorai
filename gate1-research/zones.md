# Can two local settings remove the schedule conflict?

The [one-pair bound](numbers.md#pilot-result-with-all-four-schedules) identifies two impossible combinations under the global schedule menu at 704 bytes. Across the two versions the field needs the unshifted active plan for 1966 at position 4 before the edit and 1975 there after it. Other dates require the shifted active plan. The direct prior has a conflict too. Both had all eight sites correct simultaneously with more bits.

**Hypothesis.** Give the writer two independently selectable thresholds within an existing 32-byte header. All observations still measure continuous vectors. Changing the allowed thresholds in one zone can change which positions receive a sign anywhere else. If those global changes undo the local repair, simply mixing two previous predictions is invalid. Serialize and replay the new measurements.

## Development only

Start on that same first pair. Evaluate 704 and 768 bytes per version, both in full, with independent fits and no question, answer, edit index or other record. Compare active and broad priors for the following six allowed masks for the translated planes.

* No row receives translated candidates, or every row can use them. These two global settings must reproduce the original sign arrays.
* Permit translations in only the first or only the second half of the document. Split after $\lceil n/2\rceil$ rows.
* Permit translations only in rows whose decoded region number is even or only in rows whose region is odd.

These were chosen after seeing the pilot, in which the conflicting positions occupy different halves and different region classes. The region numbers have no inherent semantic parity. The six settings must be kept visible in the diagnostic. In particular, if only the pattern based on region number works on this pair, that does not establish a general solution. Use all seven seen pairs before estimating how often it helps. This is separate from all registered comparisons.

Within each row use the same integer probabilities, prior, rotation, gain, variance criterion, batch size and exact tie rules as in the [previous writer](angular_planes.py). On an enabled row the offsets are $0,384,-384$ in units of $1/1024$. On a disabled row the only offset is zero. Across rows choose the best available measurements under that same score. Use all remaining bits after the header and the ordered region code. Signal the prior and schedule together in one existing 16-bit field with twelve legal values under a new record identifier. Enforce lengths, method, soft or hard choice, fill bits and checksum. The mask is reconstructed by the reader. No side list is permitted.

## What would refute the idea?

1. Regenerate and verify the four previous global measurement paths. For each of the 15 lexical readers compare both versions under all twelve schedules. First measure the new label-informed upper bound for **joint** first choices. It cannot fall because the previous menus are subsets. If the bound stays seven of eight on the first development pair, these masks do not resolve the observed conflict. Identify whether the required axis changed, sign supply moved, or the message reversed a compatible direction.
2. If the bound rises, test whether the original or digit-aware loss can actually choose a sufficient plan using states alone. Selecting for a named question or jointly across versions is excluded. If the oracle is ahead, report the gap. If a legal selection improves, test the final lift, state error, answer, evidence and nested views from the paid bytes. Include equally fitted direct methods.
3. Separate the value of the measurement from the value of dynamics. A matched direct improvement is evidence for better sensing. It cannot open the solver gate. Keep non-lexical direct state controls in any final competition. The plan screen alone has no comparison with state codecs that never predict an initial lexical direction.

## One-pair result

The [complete plan table](zone-pilot-plans.json) covers both 522-piece versions, both rates and all twelve schedules for 15 lexical readers. The [upper bounds](zone-pilot-bounds.csv) allow independent label-informed choices per version after the reads. A site counts only if both versions are correct. These are first choices before reconstruction and QA. This selected pair gives no estimate of uncertainty across sources.

| 704 B menu | Field | Direct local prior | Union of the direct methods |
|---|---:|---:|---:|
| Four global settings | 7/8 | 7/8 | 7/8 |
| Add half masks | 8/8 | 8/8 | 8/8 |
| Add region masks | 8/8 | 8/8 | 8/8 |
| All twelve | 8/8 | 8/8 | 8/8 |

At 768 B each column reached eight under the original menu. At 704 B only 268 bytes remain for signs after a 32-byte header and 404 bytes of ordered membership. All 2,144 signs are used. The result changes even though neither membership nor total sign price changes. Plan 3 enables shifted candidates only in the second half under the active prior. It translates 691 observations before the edit and 693 afterward. The same plan suffices for both readers on both versions. Plan 5, which enables them on odd regions, also suffices.

| Position and required piece | All shifted candidates allowed | All centered | Second half only |
|---|---|---|---|
| 4 before, 1966 | 1994 field, 1995 prior | 1966 | 1966 |
| 4 after, 1975 | 1978 field, 1975 prior | 1975 | 1975 |
| 433 before, 2015 | 2015 | 2002 | 2015 |
| 457 after, 2015 | 2015 | December | 2015 |

For the first row the original shifted plan buys four signs with three compatible directions. The successful half plan buys five with one compatible direction. At 433 the centered plan buys five signs and leaves two directions. The half plan buys seven and leaves one. At 457 after the edit, three centered signs leave four directions. The half plan buys six and leaves one. The mixed schedule fixes a real measurement conflict. A non-evolving local reader uses it equally well.

The [screen](zone_screen.py) took 43.32 seconds with 1,382,760,448 bytes peak process RSS for the entire grid. This diagnostic serializes and checks one physical packet per plan, replays its observations and evaluates each candidate probability rule on that same evidence. For the four global equivalents the body bytes and decoded arrays matched the old format exactly. The other rules are counterfactual first decisions, with no free access to the plan in a deployed read. The separate [writer](zone_fit.py) has to pay for its selected method, lift and plan, serialize its final choice, and send those bytes to a fresh reader before making any claim about answers.

## Full development menu

Across [all seven seen pairs](zone-dev-plans.json) the [first-choice bound](zone-dev-bounds.csv) covers 62 edited positions, 32 of them answer targets. There are 28 version and rate combinations and 336 serialized measurement packets. All 48 pilot packets and their predictions matched. The computation took 308.21 s with peak process RSS 1,388,478,464 bytes.

| 704 B plan set | Field | Best individual direct | Local prior | Field target dates | Best individual direct target dates |
|---|---:|---:|---:|---:|---:|
| Global only | 60/62 | 60/62 | 59/62 | 31/32 | 31/32 |
| Plus half masks | 62/62 | 62/62 | 61/62 | 32/32 | 32/32 |
| Plus region masks | 61/62 | 62/62 | 61/62 | 32/32 | 32/32 |
| Both | 62/62 | 62/62 | 61/62 | 32/32 | 32/32 |

The global field conflict occurred once on each of development pairs 0 and 2. Both disappear with half masks. The field still loses one non-target on pair 2 if only the region masks are added. The direct row model then reaches all 62. Every added mask leaves the original global choices available. At 768 B every one of the 15 lexical readers already has a global plan pair covering all 62 sites and all 32 targets.

The best individual direct column fixes the probability law across all sources. Each source and version has an oracle choice of schedule. Even this column is an optimistic bound. The direct union separately tabulated in the CSV also lets the law change between versions. These are finite enumerations, with no sampling uncertainty about the finite maxima. They do not measure predictive superiority. The possible 704-byte gain from adding plan choices is shared by the field and the best direct methods. The next comparison tests state-only selection and its transfer to final answers under both previously specified [objectives](numbers.md).

## Selection from embeddings on the pilot

The [independent read](zone-selected-pilot-audit.json) verified 160 serialized records, including the five generic state codecs. The writer received the contextual matrix, the public assets and flags, the byte cap and the objective. For each of the fifteen lexical methods it compared the twelve legal schedules with a hard or soft lift. Both objectives got the same 24 choices. The direct selector applied the same loss across the fourteen direct lexical methods. No objective or extra flag is needed at read time. The 50,265-byte shared digit flag vector is derived from the vocabulary.

| Budget and loss | Field paired answers | Best direct paired answers | Field edits in both | Best direct edits | Field centered error | Lowest direct error |
|---|---:|---:|---:|---:|---:|---:|
| 704 B, ordinary | 1/7 | 6/7 | 4/8 | 8/8 | 39.998% | 39.776% deep |
| 704 B, digits first | 6/7 | 6/7 | 8/8 | 8/8 | 47.527% | 44.891% fast |
| 768 B, ordinary | 6/7 | 6/7 | 8/8 | 8/8 | 10.967% | 9.258% once |
| 768 B, digits first | 6/7 | 6/7 | 8/8 | 8/8 | 10.967% | 9.258% once |

At 704 B the digit-aware field chose the half mask independently for each version, recovered 1966 and 1975, and achieved the eight-site maximum. Its ordinary objective chose plan 8 on both versions. On the first version that plan had zero observations at 433, leaving 49 nominal alternatives. It read “January” instead of “2015”. Five additional paired answers came back under the digit rule, while correct pieces fell from 912 to 884 of 1,044. The direct prior chose plan 3 under either objective and already verified six pairs. The digit-aware direct selector reduced first-choice numeric errors to zero. The field had one. The tie in questions is compatible with different reconstruction quality.

The remaining failure was a span that was too long even on full states. The [first version](zone-reads/00-704-before.json) needed just 2002 at [327,328). The [second](zone-reads/00-704-after.json) needed 2001. The digit-aware field and the prior restored both dates but returned [325,329), including the other year and the word “season”. None of the 704-byte controls or the field passed a 48-word exact view in both versions. At 768 B the field still had zero while a direct method reached six of seven at both 48 and 112 words. No tested compressed reader passed 224 words in both versions.

[All measures](zone-selected-pilot-summary.csv) · [Fits](zone-selected-pilot-fit.json) · [Read manifests](zone-selected-pilot-read.json) · [Costs](zone-selected-pilot-costs.csv) · [Digit certificates](zone-selected-pilot-bounds.csv)

For both versions together at 704 B with digit protection the field spent 12.695 s fitting and 3.414 s in the reader, versus 10.050 s and 3.437 s for the prior. The two headers cost 64 bytes, membership 808 and signs 536, with zero padding. Peak writer RSS was 1,410,138,112 bytes. Reader RSS reached 1,663,188,992 bytes and accelerator memory 1,221,654,492 bytes. Timings are under concurrent load. No interval from this single selected source. The direct prior ties the field on paired answers, and direct competitors beat its state error. Only the measurement and the application-specific choice have earned credit.
