# A changed date can survive while the answer fails

In one previously seen development collection, the question asks when the Cowboys started playing on Thanksgiving Day. The original source has **1966** at position 4. In the artificial version **1975** occupies that position, and 1966 moves to position 108. The field and a single direct update both returned 1966 and then 1975 with the right location. Both records were independently fitted. The direct sign check [already distinguished these years](counter-screen.md).

For the NBA question, the original target is **2002**, and the edited target is **2001**. Even with the exact source states the answer head returned “2001 -- 2002 season” and “2002 -- 2001 season”. In each case it included both candidates and the word *season*. Its interval [325, 329) failed the annotated [327, 328). This artificial reversal illustrates why a synthetic target does not establish a true historical claim.

[Questions and locations](counter-pilot-examples.json) · [768-byte reads](counter-pilot-768.json) · [896-byte reads](counter-pilot-896.json) · [Reader test](counter_pilot.py)

## One fixed writer and six readouts

The four paragraphs have 522 positions per version and seven questions, including repeated prompts. There is a feasible pair of output locations for all seven rows in this collection. The test reuses the already paid, independently generated observations for each version, fixes the hard lift and reserializes the reader choice in the header. Each isolated read reconstructs the contextual states and then answers all questions. The full comparison must also allow each method to select its own observations.

| Per version | Outcome | Coupled | Strongest direct | Uncompressed |
|---|---|---:|---:|---:|
| 768 B | Centered relative error | 20.308% | 14.443% single or frozen | 0% |
| 768 B | Correct pieces | 1,019/1,044 | 1,030/1,044 | 1,044/1,044 |
| 768 B | Both orders verified | 6/7 | 6/7 | 6/7 |
| 768 B | Both literal 48, 112, 224 | 1, 0, 0 | 4, 0, 0 | 6, 6, 6 |
| 896 B | Centered relative error | 0% | 0% | 0% |
| 896 B | Both orders verified | 6/7 | 6/7 | 6/7 |
| 896 B | Both literal 48, 112, 224 | 6, 6, 6 | 6, 6, 6 | 6, 6, 6 |

The 768-byte field changed a closing parenthesis to a period at position 72 in both versions. All six methods were exact at 896 bytes. Seven questions on one collection cannot give a meaningful source interval. The results are descriptive. No rate change can repair that final answer by making an already exact state more faithful.

Each record spent 32 bytes on the header and 404 on ordered regions. There were 2,656 and 3,680 signs respectively. The [screen](counter-screen.json) records the costs of writing the common observations. Reading both field records including the round trips took 3.30 seconds at 768 and 2.57 at 896. The two full pilot runs across all six methods, excluding original observation fitting and public model loading, took 27.37 and 19.60 seconds. Peak process RSS was 1,614,774,272 bytes for the parent and 1,862,664,192 for the worker. MLX peaks overlap with those process measurements on unified memory.

Next test both rates on all 34 reserved pairs with the reader choice fixed before questions and matched selection opportunities. The [repeated-prompt conflicts](counter-prompt-ceiling.json) stay in the denominator.
