# Same years, different assignments

**The measured directions already distinguish every changed year in the development set.** On seven paired collections, six independent first-stage rules each recover 62/62 transposed positions in both versions at 768 and 896 bytes. The local frequency rule has no interactions. At both rates all 124 individual year sites have a single sign-compatible public direction and it is the correct one. A perfect result on these edits therefore cannot demonstrate that evolution supplied the missing assignment. This is a measurement of the initial choices before lifting and asking the question.

[Sources and split](counter-data.md) · [Raw measurements](counter-screen.json) · [Counts](counter-screen.csv) · [Sign attribution](counter-screen-signs.csv) · [Paired uncertainty](counter-screen-tests.csv) · [Runner](counter_screen.py)

## One transaction

In the first collection position 4 changes from 1966 to 1975 and position 108 from 1975 to 1966. At 768 B both years occupy paid region 498. The first changed site receives six signs in each order. The region cannot distinguish these two years, but the measured signs of continuous projections can. The reverse change at 108 receives seven then five signs. Across the 62 transposed positions 40 are in the same region before and after the edit, and none receives identical region, signed measurements and thresholds.

Given one record, try every public direction in each paid region. Retain all candidates whose tabulated projections agree with every paid half-space. A unique match is the only candidate consistent with the idealized noiseless direction model. This alone does not ensure the real state has that label. The [grader](counter_summary.py) separately compares those nominal matches to the actual changed positions. Their observed correctness is an empirical finding.

| Rate per version | First-stage metric | Evolving | Strongest direct | Paired difference, 95% |
|---|---|---:|---:|---:|
| 768 B | Both orders at the changed positions | 62/62 | 62/62 | 0 [0, 0] |
| 768 B | All positions | 7,180/7,288 | 7,189/7,288 | −0.123 [−0.442, −0.082] pp |
| 896 B | Both orders at the changed positions | 62/62 | 62/62 | 0 [0, 0] |
| 896 B | All positions | 7,288/7,288 | 7,288/7,288 | 0 [0, 0] |

The 768 B all-position simultaneous limits across four checks are [−0.557, −0.055]. The paired draws resample the seven whole collections 10,000 times and reselect the best competing method in each draw. Zero spread at saturation applies only to this sample. Four direct updates are best overall at 768 B. No whole pair of collections is exact at this rate.

Use the earlier [angular projection](angular.md), with 90% continuous correction, temperatures two and one for the mixture and region vote, rotation one, gain 12, slope 24, active prior and shifts up to 0.375. Update the schedule after the ceiling of the length divided by 128 sites. Across the 14 independent records each rate needs 448 header bytes and 5,612 region bytes. The profiles supply 37,536 and 51,872 signs, of which 796 and 1,046 fall on the changed positions, respectively. Their positions are determined from the prefix without access to the other version. Independent agreement across both versions does not use a shared assignment. The initial screening run took 34.0 seconds. The field step alone totaled 1.43 and 1.44 seconds. The four-step direct updates took 0.39 seconds at each rate.

## A ceiling unrelated to compression

A deterministic single-record reader must give the same answer and location on the same question string. Group repeated prompts within each collection. For a prompt with counts $n_j$ over different required pairs of locations, at most $\max_j n_j$ rows can be correct in both versions. The argument follows by choosing one pair of outputs. Each retained reference here has a single required location in each version. The bound assumes no occurrence index, external context, question identifier or order-dependent tie breaking. It does not impose a limitation on a reader that receives a different, more specific question.

[Measured reference conflicts](counter-prompt-ceiling.json) account for at least 3 of 59 development rows and 11 of 263 reserved rows. Even with perfect states, the maximum pair counts are **56/59** and **252/263**. The conflicts are retained. The bound uses annotations alone. All reserved model outcomes are still unobserved here.

The [continuous comparison test](margin.md) evaluates how often the fixed local choice is protected at every depth. Next test full states, answer locations, both versions and literal zoom. The loss of surrounding words could still reverse a correct decision at a year.
