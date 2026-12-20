# Can the projected bits reach the shortlist ceiling?

**They did on one previously examined source, for all 24 programs.** At the same 448 bytes the field recovered 308 of 320 first choices, versus 309 for an eight-step direct update. Both preserved the two local supports. The improvement on the [previous 302/320 example](sketch.md) comes from choosing and splitting better sets of alternatives. It is not evidence that a differential equation is required.

[Packet and results](contrast-pilot.json) · [Measured ceilings](contrast-plan.md) · [Builder](contrast_pilot.py) · [Wire format](contrast_wire.py) · [Geometry tests](test_contrast_planes.py) · [Corruption checks](test_contrast_wire.py)

## What is actually in the packet?

Take the first original excerpt where “his rendition was not released until 1992” lost its denial. Begin with the shared [checked inverse](front.md). Its prefix costs 32 header bytes, 252 bytes of ordered coarse regions and 1,248 angular bits. Reserve 64 bits for comparisons of continuous contextual states. A header code specifies which public conditional distribution, maximum number of extra bits per site and total number of comparisons to reconstruct. Compute the [allocation](contrast_plan.py) from the prefix alone. A site with $b$ comparisons gets the leading $2^b$ public alternatives. Positions and alternatives are recomputed by the reader. Each field or direct program constructs its own proposals, writes its own signs and sees no question.

For each alternative the [frame](contrast_frame.py) evaluates its own query and diagonal key and value in each of the public three attention blocks, with other positions on the provisional leaders. This gives trial responses $c_a$ in contextual space. Among unit directions from all pairs, [choose](contrast_planes.py) the direction $u$ with largest gap between the middle two projected responses. Let $d$ be the midpoint between them and $r$ half their gap. Measure the continuous bit $\mathbf 1\{u^\top H_i\ge d\}$. Keep the half consistent with that bit and repeat until the comparisons for this position are exhausted. The plane depends on the earlier branch. Every split is balanced and nondegenerate on this example.

These bits are highly lexical. On a noiseless finite shortlist each sign sequence can identify one candidate, even though no labels, text or candidate indices are transmitted. Treat this as a strong form of direct quantization. It can fail on targets outside the shortlist and can also send a member of the shortlist down the wrong branch when contextual interference is large.

**Sufficient condition.** Suppose the true candidate is in the list. At a node containing it, $|u^\top c_a-d|\ge r$. Cauchy–Schwarz bounds the change in this signed projection by $\|H_i-c_a\|$. If that norm is strictly below the minimum half-gap along the candidate's path, induction gives every decision correctly. This is a conservative post-read check on real arithmetic, evaluated numerically. It is independent of whether the list came from a field. Otherwise replaying the measured comparisons can still succeed. [Unit tests](test_contrast_planes.py) recover every leaf of synthetic response sets and perturb them strictly within the certified ball.

## Same information, different proposals

For the primary comparison the allocation can spend zero, one or two of the 64 bits at any single position. A field supplies its endpoint probabilities at depth three. Its [fixed-guide four-head law](cavity.md) couples every site to the others and updates directed recurrence messages. The older [direct updates](hop-registered.md) and prior get the same choice of planes. This law determines both allocation and candidate geometry. There is no second differential solve on the measured tail. No raw target is passed to the reader.

| Two-bit maximum | Measured positions | Sufficient margin | In shortlist / 320 | Recovered / 320 | Centered state error |
|---|---:|---:|---:|---:|---:|
| Field | 49 | 37 | 308 | 308 | 18.991% |
| One update | 55 | 44 | 308 | 308 | 21.639% |
| Eight phase updates | 52 | 41 | 309 | 309 | 18.501% |
| 32 time updates | 49 | 36 | 308 | 308 | 18.991% |
| Local prior | 55 | 45 | 299 | 299 | 32.395% |

All 24 tried programs preserved both quoted fragments. The unmeasured opening square bracket still became a parenthesis with a single update. With one extra bit at most per position the field recovered 305 versus 308 for the phase update. Allowing three gave 308 versus 309. There is no paired population interval with just one source.

The common original write took 0.856 s. The two-bit field took another 0.725 s to write, 0.658 s to recover its choices and 0.062 s to lift. The eight-phase direct method needed 0.456, 0.454 and 0.076 s. This in-process development check reached 1,196,638,208 bytes peak RSS with no new training. The next comparison uses all five seen sources and four versions. Fix maximum depth two and try 64 or 128 bits within the same 448 bytes. Charge the allocation, read serialized bytes in isolation and grade after the common projection and both question heads.
