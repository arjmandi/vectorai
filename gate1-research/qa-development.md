# Development findings for full-passage reconstruction

The [earlier attempt](qa-pilot.md) spent ten bits per vector region and gave almost every row the same number of sign measurements. It lost many distinctions among the remaining alternatives in each region. There were 116 conflicting local signatures across 15 passages. If entropy coding alone fixes this, spending the saved bits uniformly should work. If the difficulty depends on the alternatives still plausible in a row, selecting which projection and which site gets measured next should help further.

## Allocation, 15 passages in 12 development groups

[Same 9,775 target states](qa-active.json), 2,048 bytes per passage. All methods use entropy coding for the vector regions and send the observed signs. Active schedules give each sign to a region and plane with high posterior variance. The second version starts from a flatter frequency prior. A direct step here means one evaluation of the candidate-specific attention rule from [the pilot](qa-pilot.md). All figures precede the final training and selection. There is no estimate of an independent test gain from choosing this procedure on development data.

| Sign schedule | Local words correct | One direct step | Local relative error | One-step relative error |
|---|---:|---:|---:|---:|
| Uniform | 8,594 | 9,174 | 28.09% | 18.49% |
| Active | 9,675 | 9,754 | 5.54% | 2.37% |
| Active with flatter prior | 9,679 | 9,753 | 5.48% | 2.42% |

On the first 831-row passage the new region stream used 688 bytes. Together with 32 header bytes, this left 10,624 sign bits. Giving each row 12 or 13 signs yielded 767/831 after one direct update. The adaptive version gave each row 6 to 26 signs and yielded all 831. These schedules require no side map. The receiver follows the same integer updates on the received prefix.

[With the same active wire](qa-compare.json), 2,048-byte local signatures produced two conflicting groups that force two errors on a position-independent local readout. The five alternatives available at each site included the target identity on 9,771/9,775 rows. The preliminary ODE yielded 9,751/9,775 and 2.456% error. Four direct updates gave 9,755 and 2.352%. At 1,536 bytes the preselection covered 9,761, local signatures forced 18 errors, and the ODE yielded 9,673 versus 9,678 for four direct updates. Errors were 6.800% and 6.718% respectively. These preliminary tests use the original soft readout and fixed pilot coefficients.

## What the apparent zero means

The readout $F$ is shared with every conditional direct control. A hard lift picks one public candidate per site from the decoded scores, then applies the same deterministic, question-free three blocks used to create the target. For a window in which the choice equals the original public input vector at every site, equality of $F$'s inputs gives equality of the contextual states. This implication does not have a converse. A single mistaken choice can change many more states than words in that window. No such input is read from the original passage at decoding time.

This explains the striking [first deployment trial](qa-dev/000-2048.json). Both the calibrated ODE and the one-update direct reader reproduced all 831 states exactly, up to the measured arithmetic. Both verified only 1 of 7 fresh questions. Even an exact trajectory cannot fix that QA head. The [soft-only check](qa-smoke.json) was less exact. In this example the zero is explained by the lexical code, the discrete lift and the public encoder.

| Deployment trial | Bytes | ODE error | Lowest direct error | Verified ODE / strongest direct |
|---|---:|---:|---:|---:|
| [Passage 0](qa-dev/000-2048.json) | 2,048 | 0% | 0% | 1/7 and 1/7 |
| [Passage 14](qa-dev/014-1536.json) | 1,536 | 3.608% | 3.823% | 1/5 and 1/5 |
| [Passage 5](qa-dev/005-1280.json) | 1,280 | 30.639% | 30.599% | 2/11 and 2/11 |

All three passages are seen, at different budgets, with no meaningful within-passage bootstrap. The middle example has a real state improvement of 0.215 percentage points, yet the direct stack predicts **one more** correct wordpiece than the ODE. Both verified one answer. A stronger state metric does not guarantee a recovered relationship.

## Numerical evidence

The [directional check](qa-audit.json) perturbed an initial score contrast at one uncertain site. It removed that site's own response, centered each other site's five alternative scores and normalized the result as the reciprocal direction. At perturbation 0.001 in passage 0 the forward off-row norm was 1.568318 and the reciprocal derivative −0.000757. Outside the 128-row window the change was zero. This finite-difference witness tests actual asymmetric interaction, independently of any score. The four-step flow changed zero decisions relative to the 16-step double reference on the three development inputs. A single RK4 step was badly unstable. That observation does not exclude cheap direct predictors.

The [frozen experiment](qa-registered.md) measures the trained decoders with both hard and soft lifts, the same profile selector and distinct control fits on other passages. Its outcomes are separate from every table here.
