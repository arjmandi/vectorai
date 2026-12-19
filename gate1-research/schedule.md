# Did the timing of the interactions affect a word?

**Yes. Early strong attention produced “airports are plenty film-safe”. The same strengths in reverse order produced “airports are also film-safe”.** Both reached 282/320 correct pieces on this artificial 448-byte example. Another position changed from the correct *and* to a comma. A direct update kept *also* and scored 288/320 at the original strength. A timing effect can be real while failing the compression test.

[Schedule definition](schedule_law.py) · [Two fixed-packet probes](schedule-pilot.json) · [Interventions](schedule-cause.json) · [Tests](test_schedule.py)

## How to reverse the schedule without changing its total effect on a frozen reader

Take the [attention and count equation](relation-law.md#equation) with $D=3$. Hold each receiving query at its initial value. Recompute keys, values and leave-one-out counts from the current states at every time. The attention mask still excludes the receiver. Write the new law as

$$
\dot q_i=F_i(q_{-i},a(r(t)))-q_i,\qquad
r(t)=\frac{e^t-1}{e^D-1}.
$$

Now no target $F_i$ depends directly on its own evolving row. The three scheduled strengths are $0.7r$, $0.7(1-r)$ and $0.35$. Also test the original constant strength $0.7$ with the same fixed query. Smoothness and positive priors give the same existence and uniqueness argument as before.

If every neighbor is fixed at its initial state, integrating and substituting $r$ gives

$$
q_i(D)=e^{-D}q_i(0)+(1-e^{-D})\int_0^1 F_i(q_{-i}(0),a(r))\,dr.
$$

Replacing $a(r)$ with $a(1-r)$ preserves this expression **for the entire nonlinear forcing**, even after the probability normalization. A schedule increasing linearly in ordinary depth would fail this check because the terminal kernel weights later times more heavily. The frozen control used 24-point Gauss–Legendre quadrature. Its largest discrepancy on reversal was $4.45\times10^{-16}$ rounded up. With moving neighbors, the corresponding differences were 0.277 and 0.239. This isolates an influence of changing other positions, subject to numerical accuracy. A feedforward sequence of updates can produce it too.

## Two seen development examples

Take the [original measurements](scope-pilot.md) unchanged and select the reader externally, as a within-packet diagnostic. No extra choice is selected per example by the writer. The two examples are the previously observed failures. They do not form an independent test and carry no population interval. Correct totals count the first hard choices before downstream decoding.

| Strength | First excerpt, position 67 | Correct / 320 | Second excerpt after adverb swap, position 97 | Correct / 320 |
|---|---|---:|---|---:|
| Constant 0.7 | never | 298 | plenty | 287 |
| Constant 0.35 | not | 299 | also | 282 |
| Rising | not | 298 | also | 282 |
| Falling | not | 300 | plenty | 282 |
| Direct single update at 0.7 | never | 298 | also | 288 |
| Direct single update at 0.35 | not | 297 | also | 286 |
| Direct 16 updates in time, rising | not | 298 | also | 283 |
| Direct 16 updates in time, falling | not | 299 | plenty | 283 |

On the first excerpt reversal changed two closing parentheses to closing parentheses followed by a comma. Both corrections favored falling attention. On the second it exchanged one correct adverb for one correct conjunction. Holding strength constant at half the maximum fixed both adverbs too. The full [trial](schedule_pilot.py) includes the direct frozen integrals and eight direct updates on uniform phase intervals. Eight versus 32 double-precision RK4 steps gave identical choices on these two examples for all four profiles, with worst relative probability difference 0.000162 rounded up. The full probe took 13.46 seconds and peaked at 782,139,392 bytes of process memory.

## A wrong word 115 positions away

The [edge intervention](schedule_cause.py) holds selected senders at their initial state only for the target at position 97. All other incoming messages at all other positions continue to evolve. The provisional scan used eight steps for the eight other sites with the same paid region and the nearest three neighbors on each side. The largest change for all three schedules was from position 212. Its required word was *much*. All three equations chose *plenty* there.

Reintegrate with 32 steps, changing only how position 212 contributes to position 97. The values below are the terminal mass on *also* minus that on *plenty*. A positive difference favors *also*. These were the actual competing winners.

| Strength | Unmodified | Hold the count contribution fixed | Hold the attention contribution fixed | Hold both fixed |
|---|---:|---:|---:|---:|
| Rising | +0.1090 | +0.5440 | +0.1099 | +0.5444 |
| Falling | −0.0050 | +0.5318 | −0.0040 | +0.5323 |
| Constant 0.7 | −0.4208 | +0.2147 | −0.4191 | +0.2164 |

The wrong choice traveled primarily through the count contribution on this edge. Freezing the attention contribution alone left both failed answers wrong. The intervention took 42.12 seconds and used the selected location for diagnosis only. A deployable reader would need a public rule to identify unreliable count messages from the paid observations. A useful next test separates a mistaken sender from positive feedback between the two positions, then gives the same reliability rule to direct and evolving readers.
