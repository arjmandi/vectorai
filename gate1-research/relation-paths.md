# Can the evolution recover a particular distinction?

**One apparent exception disappeared.** Across the 17,716 first choices on the [development screen](relation-development.md), no correct field choice escaped all six direct readers at 2,048 B. At 1,792 B exactly one did. In collection 3, at position 384, the field correctly recovered the **ñ** in “Señas”. The one-pass and frozen readers chose “'m”, the four-update reader “å”. Only two sign observations reached this position. The letter was outside the annotated answer spans.

The stronger test gave eight and sixteen direct fractional updates the same inputs. **Both also chose ñ.** Neither this recovery nor the extra seven correct positions overall in the screen shows that evolution recovered a missing relationship. [The raw intervention record](relation-paths.json) includes all the first-screen exceptions, not just a selected winner. [Reproduction](relation_paths.py) checks that the diagnostic packets match the saved field hashes. This is post-selection on development.

## Isolating two sources of change

For a fixed document let $M(q)$ be the attention message, $C(q)$ the contribution of the counts, and $P(M,C)$ the normalized forcing, including the fixed signs. Write $P_{10}=P(M(q(t)),C(q(0)))$, with 0 for an initial argument and 1 for a current one. Define $P_{00},P_{01},P_{11}$ analogously. The evolving law is $\dot q=P_{11}-q$. The direct frozen solution $b$ has forcing $P_{00}$ and the same initial value.

Evaluate three pieces **on the actual evolving path**. Start $a,c$ at zero and evolve

$$
\dot a=\tfrac12(P_{10}-P_{00}+P_{11}-P_{01})-a,\qquad
\dot c=\tfrac12(P_{01}-P_{00}+P_{11}-P_{10})-c .
$$

Then $q=b+a+c$ by summing the equations. This is an exact decomposition, with the mixed change divided symmetrically between attention and counts. Using the same stage evaluations also preserves the identity under a Runge–Kutta method in exact arithmetic. The largest observed discrepancy was $1.79\times 10^{-7}$ at 16 steps. To test causation separately, integrate again after **fixing** one input to its initial value, allowing the other to change along the new path.

| Cap / site | Truth vs strongest wrong choice at the deployed endpoint | Frozen margin | Attention term | Count term | Final margin | With counts fixed |
|---|---|---:|---:|---:|---:|---|
| 1,792 / 384 | ñ vs å | +0.1032 | +0.0708 | −0.1389 | +0.0351 | ñ |
| 2,048 / 122 | One newline vs two | −0.9980 | +0.0000 | −0.0003 | −0.9983 | Two newlines |
| 2,048 / 614 | Newline vs “oreAnd” | +0.2761 | −0.0048 | −0.9095 | −0.6383 | Newline |
| 2,048 / 971 | November vs October | +0.0044 | −0.0109 | −0.0427 | −0.0492 | October |
| 2,048 / 1,073 | Newline vs “oreAnd” | +0.3713 | −0.0020 | −0.4647 | −0.0953 | Newline |

A positive pairwise margin need not beat a third choice. The frozen forcing favored ñ over å while placing “'m” above both. When attention was held fixed and counts changed, the winning letter was still wrong. With attention changing and counts frozen, ñ won. Full evolution retained it. The direct eight-update margin was +0.0433 against å.

In the 2,048-byte collection the change from “29 November 1928” to “29 October 1928” is a factual error. Freezing either attention **or** counts alone still produced October. Freezing both restored November with a 0.0044 margin. The two other reversals were primarily caused by counts. Fixing those counts repaired both, with no change to document bytes. The one-vs-two newline error started at a deficit near one. Neither intervention repaired it. This is an example of a distinction that needs a better measurement, a different prior or a different allocation.

These examples motivate testing memory of the initial evidence on every development bundle. Distinguish fixing the counts, slowing them with an extra state, and limiting the influence of both sources when local evidence is strong. Each variant should face the same direct competitors and observation packets.

## Does slower feedback generalize?

[All choices](relation-memory.csv) · [Paired limits](relation-memory-checks.csv) · [Per-site changes](relation-memory.json) · [Code](relation_memory.py)

Freeze the sign payload selected by the field in each of the 14 development collections at each rate. Check its hash. Compare four laws without changing a single measurement. The test only varies the decoding law. It does not refit each competitor or measure final answers. Options are public fixed policies applied to the same observations. All are exploratory.

* **Immediate** updates counts and attention from $q$ at every evaluation.
* **Fixed** uses $q(0)$ for the counts while evolving attention.
* **Latent** adds a state $r$ with $\dot r=(q-r)/2$, $r(0)=q(0)$, and uses $r$ for counts. This stores no extra source values. It adds live state and work.
* **Trust** multiplies the combined correction over the local log prior by $\min(1,4(1-\max_a q_{ia}(0)))$. It suppresses neighbor influence at initially confident sites.

Each has an RK4 deployment, an analytical frozen-forcing reader, four direct updates and eight or sixteen direct fractional updates.

| Correct of 17,716 | 2,048 B | 1,792 B |
|---|---:|---:|
| Immediate field | 17,610 | 16,687 |
| Fixed counts field | 17,620 | 16,680 |
| Latent field | 17,614 | 16,684 |
| Trust field | 17,618 | 16,685 |
| Strongest direct | 17,621 trust, frozen forcing | 16,688 immediate, sixteen updates |

At 2,048 B freezing only the counts gained **10 choices** over immediate feedback, +0.056 points [0.028, 0.085]. At 1,792 B it lost seven [−0.153, +0.079 points]. The best observed field at each rate missed the best direct total by one. Their respective margins were −0.006 points [−0.034, +0.011] and −0.006 [−0.152, +0.017]. Intervals resample 14 whole collections 10,000 times with direct reselection. The CSV includes simultaneous limits over 24 checks. The best field at each rate was chosen after seeing these scores.

The extra latent state changed the result but did not solve the competition. The fixed-count field cost 6.24 s on the higher-rate payloads, compared with 0.39 s for the strongest direct option before contextual lift or questions. The earlier apparent lower-rate advantage disappeared when the direct set included the sixteen-update control. Keep the fully refitted, separately registered experiment distinct.
