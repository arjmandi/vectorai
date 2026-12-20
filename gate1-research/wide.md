# Can a wider split repair every measured sign error?

**Yes on the 22 observed reversals.** With the positions and public candidate lists fixed, replacing the pair-direction split with a maximum-margin split fixed all 22 and broke no previously correct first choice. The field still lost to a direct update at 64 bits and to frozen forcing at 128 bits. The binding failures in the 64-bit field cannot be repaired this way.

[Why the split failed](contrast-results.md) · [Plane construction](wide_plane.py) · [On-wire replacement](wide_wire.py) · [All 320 packet checks](wide-audit.json) · [Totals](wide-summary.csv) · [Paired uncertainty](wide-checks.csv) · [Tests](test_wide_plane.py)

## Geometry

Take four public responses. There are three balanced bipartitions into pairs. For each, the two convex hulls are segments $P,Q$. If they intersect, positive separation of that partition is impossible. Otherwise choose closest points $p\in P$ and $q\in Q$. The plane through their midpoint with unit normal $u=(q-p)/\|q-p\|$ achieves half-margin $\|q-p\|/2$. Indeed, varying $p$ or $q$ along its segment from the minimizing pair gives $u^\top(x-p)\le0$ for $x\in P$ and $u^\top(y-q)\ge0$ for $y\in Q$. No unit projection can put $p$ and $q$ farther apart than their distance. Any margin on the four endpoints extends by linearity to their hulls. Maximizing over the three partitions therefore attains the largest possible balanced Euclidean margin. The two remaining responses use their bisector.

The [solver](wide_plane.py) minimizes a convex quadratic on a square by testing the interior least-squares solution and the four edge minima. This covers parallel segments too. The achieved gap is checked against the closest distance. The argument concerns the public responses in exact arithmetic. It gives no promise about an omitted alternative, a corrupted prefix or changes in semantic accuracy.

## Paired development check

The same five quartets yielded 6,400 first choices per program. All 16 programs got 20 new 448-byte records apiece. The new version flag occupies the existing header. Region membership, angular prefix, allocation and candidates remain fixed. The signs in the final 64 or 128 bits were remeasured from the continuous states. The [in-process audit](wide_audit.py) reconstructed the public frame a second time from the new packet and checked the old observations against the original isolated result. This is a geometry diagnostic only. It did not issue new questions.

| Tail | Field before → after | Best direct after | Gain in points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| 64 | 5,945 → 5,945 | 5,980 single | −0.547 | [−1.156, −0.078] | [−1.469, −0.047] |
| 128 | 5,994 → 5,998 | 6,020 frozen | −0.344 | [−0.735, −0.094] | [−0.969, −0.047] |

The 128-bit field repaired “B” at position 177 of the third original excerpt and the three corresponding variants. Its gain against its earlier split was 0.063 points [0, 0.188]. All 402 remaining errors were exclusions. At 64 bits there were 455 exclusions, including the unresolved denial. Widening a plane cannot move an excluded candidate into the list.

Use 10,000 paired source-quartet resamples with seed 111360, reselecting the strongest of the seven matched direct alternatives in each draw. Simultaneous limits cover 16 within-program repairs and two cross-program comparisons. The full audit took 313.00 s and peaked at 1,173,946,368 B RSS. At 128 bits the field took another 14.17 s to write and 13.16 s to decode the first choices across 20 records, versus 7.40 and 7.53 for frozen forcing. These times exclude the unchanged prefix fit. Next change how much sign information the same bytes can carry.
