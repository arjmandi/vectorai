# Can a direct message recover the apparent bit saving?

**Yes.** On five development sources, the restarted field's [1.32-bit lead](prior-lag.md) over eight tied direct updates became a **1.14-bit deficit** when given nine further direct competitors. None of the 20 versions needed evolution to attain the field's ideal cost. Both sides still exceeded the 32-byte-header estimate for the same four versions. The positive result against tied updates remains in the table.

[First comparison](feed-pilot.json) · [Block costs](feed-ideal.json) · [Totals](feed-ideal-summary.csv) · [Intervals](feed-ideal-comparisons.csv) · [Direct architecture](feed_prior.py) · [Experiment](feed_test.py) · [Tests](test_feed_prior.py)

## What distinguishes these maps?

At every 256-sign block restart at public log prior $z_0$. Carry forward all paid likelihood evidence $L$. Let $F(z)$ be the shared attention and count message with this evidence fixed. The field integrates $\dot z=F(z)-z$ for one unit, then extracts its normalized forcing. A direct layer evaluates $F$ once at its input. The first such layer already costs less than integrating the original recursive law. The issue here is **which distribution assigns greater probability to the observed measurements**. No integration speedup or answer gain is implied.

### Deriving two direct controls

Consider a local change in message dependence. Put $f(w)=F(z_0+w)-z_0$, $a=f(0)$, $J=Df(0)$ and $H=D^2 f(0)$. For the argument only, write $w'=f(\epsilon w)-w$, $w(0)=0$. Work on a smooth neighborhood with fixed masks and no active numerical clamps. At zero dependence $w_0(s)=(1-e^{-s})a$. The term linear in $\epsilon$ is $w_1(s)=(1-e^{-s}-se^{-s})Ja$, by the integrating factor. Use the probability density $e^s/(e-1)$ over $[0,1]$. Averaging the forcing over this density gives
$$
a+\epsilon\mu Ja+\epsilon^2\left(\nu J^2 a+\tfrac12 m_2 H[a,a]\right)+O(\epsilon^3),
$$
where
$$
\mu=1-\frac{1}{e-1},\qquad \nu=1-\frac{3}{2(e-1)},\qquad
m_2=\frac{e-e^{-1}-2}{e-1}.
$$
These are the integrals of $1-e^{-s}$, $1-e^{-s}-se^{-s}$ and $(1-e^{-s})^2$ respectively. The expansion is for the exact continuous law. Deployment still uses the fixed numerical program in the original comparison.

The two-layer residual map $f(\epsilon\mu a)$ matches the first-order term. For three layers let $b=\nu/\mu$, $c=m_2/\mu$ and $d=\mu^2/m_2$. Use
$$
(1-d)a+d f\!\left(\epsilon c f(\epsilon b a)\right).
$$
Since $dc=\mu$, $dcb=\nu$ and $dc^2=m_2$, a Taylor expansion gives both second-order terms. All three weights lie in $(0,1)$. The [tests](test_feed_prior.py) check these integrals independently and the residual orders on an asymmetric nonlinear two-site example. Nothing guarantees agreement for full feedback $\epsilon=1$, the only value used in the comparison. All maps add $z_0$ back to express the resulting log prior. No new parameter was fitted.

### Which program gave the best probabilities?

The full direct menu includes the previous 16, variants with skips of 0.5 and 1, longer shared networks and two averages of the original eight messages. In a skip network each new layer uses the same restart state. For instance the half-skip network computes $u_1=F(z_0)$, $u_2=F((z_0+u_1)/2)$ and $u_3=F((z_0+u_2)/2)$.

| Forecast | Message calls per block | Mean ideal bits | Saved by field, bits, paired 95% |
|---|---:|---:|---:|
| Restarted extracted field | 8 | 1,073.31 | — |
| Tied, restart and extract | 8 | 1,074.63 | +1.32 [0.41, 2.50] |
| First-order match | 2 | 1,075.14 | +1.83 [0.41, 3.55] |
| Second-order match | 3 | 1,073.71 | +0.40 [0.10, 0.74] |
| Two full layers | 2 | 1,073.16 | −0.15 [−3.77, 3.33] |
| Three half-skip layers | 3 | 1,072.17 | −1.14 [−2.87, 0.33] |
| Best fixed direct, reselected per draw | varies | 1,072.17 | **−1.14 [−3.85, −0.20]** |

The best fixed comparison reselects among 25 eligible programs in each of 10,000 paired source draws at seed 645531. The simultaneous limits across 14 comparisons are [−5.45, −0.07]. The interval against the particular observed winner holds that method fixed. It is wider on the upper side because the field can beat that method on sources where another direct method is stronger. This is a small, adaptively explored development panel. The intervals describe these calculations only.

On the [first original](feed-pilot.json), two full layers took 984.76 ideal bits versus the field's 991.75. Four full layers were worse at 1,000.53. On source two the best direct predictor instead used eight layers with a skip of $\mu$. Choosing the least costly direct path per version would average 1,070.46 bits before serialization. The comparison recomputed the five relevant earlier laws and checked every block for exact agreement. The 280 forecasts took 83.14 s with peak RSS 755,318,784 B on the shared M1 Pro. The field's forecasting cost was 8.89 s and three half-skip layers took 3.40 s. Exclude target preparation and all later scoring from these costs.

## Physical check

[Format](feed_wire.py) · [First 29 packets](feed-price-pilot.json) · [Writer](feed_price.py) · [Tests](test_feed_wire.py)

Reuse the same 12-byte header with version 22. Its two three-bit fields now jointly specify a method in a 29-entry list. The public deployment list includes all four field variants and 25 direct programs. The [dyadic calculation](compact-price.md) still prices complete paths exactly. All eight methods of the older format must agree on individual bit and byte counts.

The first original cost 388 bytes each for the field, eight tied updates, two full layers and three half-skip layers. Their minimum indices needed 990, 992, 985 and 988 bits, respectively. All four round up to 124 bytes, in addition to 252 bytes of regions and the 12-byte header. The adaptive sign path has stayed fixed here. This checks the cost of the same observations. It leaves open how well different readers use them.

## Next equal-cap comparison

Use the previously examined **416 B** rate from the [exact price diagnostic](compact-price.md). The 448 B compact format already fits all the original measurements on development for both the original field and a single update. The 416 B rate lacks that ceiling. This is a follow-up on the same seen sources.

Give every policy all paid regions and the longest representable whole-byte prefix of its measured sign path. The path is determined without prompts or reference words at read time. Restore the packet and apply the same hard direction, contextual lift and lexical check. The [writer](feed_fit.py) records loss against the original contextual states and selects the smallest squared loss in each family, before grading. Each selection pays for the chosen mode. Report the cost of all attempts. The preselection step is shared across the same comparisons and priced once per complete policy. Do not select among positions or families using the grader.

[Read all packets](feed_run.py) · [Reader](feed_questions.py) · [Paired method](feed_results.py). Use both the literal binding and the unchanged neural questions. Only a response with its correct location and all four support words can count. Compare the restarted extracted field to the previous two direct restart rules, to all fixed direct modes and to direct selection plus fixed modes. Compare field selection against direct selection plus fixed modes too. Preserve all 11 outcomes of the [earlier study](scope-registered.md#read-and-test), with limits over 44 exploratory contrasts. Use 10,000 paired source draws at seed 691871. The 25 direct programs share the angular record. A win here would still require an independent sample, direct state codecs and generalization evidence.

## How much does one source matter?

[Exact resampling and omissions](feed-sensitivity.json) · [Code](feed_robust.py) · [Tests](test_feed_robust.py)

All $5^5=3,125$ ordered bootstrap samples can be checked directly. The earlier comparison favored the field on all 3,125 draws. Reselecting within the expanded 25-program direct set favored it on none. The full empirical percentile intervals are [0.41, 2.50] and [−3.77, −0.20] bits. This removes simulation variability from resampling the observed sources. It does not resolve sampling bias. Even five positive differences out of five give a two-sided sign probability of $2/2^5=0.0625$ under independent equiprobable signs for a fixed pair. The models here were explored adaptively.

One more check selects a single direct method on four source quartets and evaluates on the fifth. Repeat five times. With 16 competitors, each split chooses the same tied predictor as before. With 25, four folds choose three half-skip layers and one chooses two full layers. The latter loses to the field by 5.80 bits on the omitted source. The average field margin changes from −1.14 to **−0.12** bits. This use of an omitted source is exploratory. The architecture set was already informed by this development sample. A comparison of document-specific selection has a different question and must price the selected program.

## Isolated verification of 580 variable-length packets

**The restarted field uses 399.90 bytes on average. The best single direct program uses 399.80, and selection uses 399.40.** The 0.30-byte lead against the two earlier restart rules becomes a 0.50-byte deficit when both sides select on the same material. Neither selection method fits more than 16 of 20 complete observation paths in 416 B. The winner on ideal probabilities differs from the winner on actual record size.

[All written costs](feed-writes.json) · [Isolated worker](feed_reader.py) · [Read receipts](feed-reads/) · [All programs](feed-prices.csv) · [Per record](feed-details.csv) · [Paired limits](feed-comparisons.csv) · [Audit](feed-audit.json)

Every read reproduced the SHA-256 of the entire expanded measurement record. The isolated reader regenerated the contextual states and returned the state digest to the grader. **578 of 580** were bit-identical to the original target. The two exceptions were the local prior on the third source with the left words exchanged and with both changes. It reconstructed all 1,584 paid signs on each of those two versions but still missed the target state. A complete stream can leave uncertainty under a different posterior.

| Program | Necessary index bits, mean | Bytes, mean | Maximum B | Within 416 B | Exact states |
|---|---:|---:|---:|---:|---:|
| Restart, extract field | 1,072.70 | 399.90 | 444 | 16 | 20 |
| Eight direct tied steps, restart and extract | 1,073.85 | 400.20 | 444 | 16 | 20 |
| Three half-skip layers | 1,071.05 | 399.95 | 444 | 16 | 20 |
| Eight direct layers with skip μ | 1,070.90 | 399.80 | 443 | 16 | 20 |
| Direct selection | 1,067.95 | 399.40 | 443 | 16 | 20 |
| Local prior | 1,449.70 | 447.20 | 476 | 0 | 18 |

These are lengths for the same observations under each deployed probability model, without a common cap at this step. The 12-byte header includes the method. Over 20 versions, each policy pays 240 header bytes and 5,070 region bytes. The field uses 21,504 interval bits and direct selection 21,424. Both transport 36,240 expanded signs. Forcing all four field variants to compete at write time chose the same restarted field every time. Direct selection used eight different programs. Ties in length favor fewer exact index bits.

Use 10,000 paired source draws at seed 782253 and Bonferroni limits over 24 contrasts. A positive margin saves bytes for the field. Against the older two predictors the field saved 0.30 [0.05, 0.45] B, simultaneously [0, 0.55]. Against the 25 fixed direct methods, reselected per draw, the margin is −0.10 [−0.35, 0.05] B, simultaneously [−0.45, 0.05]. With both sides allowed to select per version it is −0.50 [−0.65, −0.35] B, simultaneously [−0.70, −0.30]. The discrete header and whole-byte rounding are included. These estimates concern the five seen source groups only.

Given the common expanded measurements, the restarted field used 12.95 s to write and 16.09 s to reconstruct all 20 versions. Eight direct layers took 12.07 and 15.84 s. Field selection took 50.95 and 16.09 s, direct selection 225.83 and 11.33 s. No questions were asked. Peak RSS was 768,655,360 B for the writer and 1,081,868,288 for the reader, with 267,452,416 B for accounting. These timings omit generating the common measurement path. [Shared assets](scope-registered.md) are unchanged. Proceed to the equal-cap comparison above.
