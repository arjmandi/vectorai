# Can a reader adjust attention after the original vectors are gone?

**Yes, for a specific numerical question.** A compact record returned the same highest-scoring chapter as all original vectors in 949 of 949 comparisons. Its bounds established a unique winner in **937**. That is 98.74%, three decisions short of the 99% goal. The full model identified the chapter the person actually described just **45.18%** of the time at the requested settings.

[Design](../ORIENT.md) · [Original attention](VOICE.md) · [Derivation](../THEORY.md#749-what-a-finite-set-of-directions-says-about-a-continuum-of-requests) · [Rebuild](../REPRODUCE.md#ii-query-a-continuous-change-of-attention)

## What is in this equation?

Each chapter has 384-dimensional source vectors $u_i$ with word counts $c_i$. A fitted network supplies a log weight $\ell_i$ for each. The requested setting $t$ changes the importance of the passages. The reader scores the cosine between a new description and the direction of
$$
 f(t)=\sum_i c_i e^{t\ell_i}u_i,\qquad 0\le t\le 4.
$$
This operation uses an initial book representation. It cannot create a missing episode. At zero every word has the same initial weight. One gives the fitted attention. Higher values concentrate attention on passages with higher fitted weights.

After rescaling the weights to the interval $[-1,1]$ and centering the setting at two, a sequence of vector moments satisfies $V'_0=V_1$ and $V'_k=(V_{k-1}+V_{k+1})/2$. The initial conditions now carry chapter-specific information. A [finite expansion](../src/orient.py) recovers the first direction with a bound on the omitted terms. The writer projects 24 moments onto six directions learned from this chapter's trajectory. It saves inner products of the missing components as well. This gives bounds for a query it has never seen. A chapter drops out once its best possible score falls below another chapter's guaranteed minimum.

This is a numerical field made from an AI estimate. The evaluation uses no picture of arrows. The original source vectors were kept separately for the verifier. **No source vectors are requested by the compact reader for the certified decisions.** To handle the 12 unresolved decisions with an exact fallback, one would have to retain the original record and evaluate another 4,936 source units on the remaining candidates.

## What changes as the reader pays for more precision?

| Directions available | Projections if always read | Actually spent | Matching winners | Certified |
|---:|---:|---:|---:|---:|
| 1 | 50,580 | 50,580 | 632 | 4 |
| 2 | 101,160 | 92,963 | 832 | 85 |
| 3 | 151,740 | 107,389 | 915 | 413 |
| 4 | 202,320 | 109,771 | 941 | 764 |
| 5 | 252,900 | 110,208 | 949 | 903 |
| 6 | 303,480 | 110,300 | 949 | 937 |

The final fraction of projections was 36.35% [34.61, 39.20] and the certification rate was 98.74% [97.70, 99.48]. None of the certifications was false. On the other 19 validation books, 1,307 of 1,312 were certified, at 37.27% of fixed work. All request counts use each description once at its assigned setting. Paired intervals resample books 10,000 times. The real-arithmetic bounds have a numerical allowance in code, checked empirically. They are not a formal verification of machine arithmetic.

[Prefixes](../results/orient_test_frontier.csv) · [Depth](../results/orient_test_depth.csv) · [Limits](../results/orient_test_limits.csv) · [Validation](../results/orient_val_summary.csv)

## Was a differential equation necessary?

| Record | Total bytes, 467 chapters | Same winner out of 949 | Certified |
|---|---:|---:|---:|
| Full original calculation | 66,534,368 | 949 | Reference |
| One fixed vector at the trained setting | 1,434,624 | 559 | No interval |
| Seven samples of unnormalized values | 10,046,104 | 658 | 1 |
| Eight samples of unit directions | 11,476,992 | 946 | No interval |
| Seven unprojected moments | 10,046,104 | 854 | 504 |
| Six directions with residual lengths | 9,239,128 | 949 | 525 |
| **Six with residual inner products** | **10,270,264** | **949** | **937** |
| Twelve directions, more terms | 20,626,456 | 949 | 949 |

A unit-direction interpolation already produced a very good approximation. It missed three winners. For all 949 we could obtain certificates by increasing the budget beyond the original eight-vector storage limit. The less expensive compact record used **21,992 bytes per chapter**, 6.48 times smaller on aggregate than the full numerical record. Text, vocabulary, the source address directory and model weights are separate. If the setting is fixed in advance, keep its one vector. A small fixed record is much cheaper than the adjustable one.

[All methods](../results/orient_test_summary.csv) · [Records](../results/orient_test_records.csv) · [Projection bounds](../THEORY.md#750-how-much-can-an-unseen-direction-change-the-winning-chapter)

## Which setting actually helped?

| Setting | Chapter identified | Reply differs from zero, raw count |
|---:|---:|---:|
| 0 | 50.87% | 0 |
| 0.125 | 51.16% | 110 |
| 0.25 | 52.10% | 186 |
| 0.5 | 51.87% | 305 |
| 1 | **54.04%** | 444 |
| 2 | 40.87% | 582 |
| 3 | 33.66% | 663 |
| 4 | 29.55% | 698 |

The best of these eight settings on this panel gained 3.17 points [−11.16, 15.69] over simple word weighting. Changing from one to two lost 13.16 points [−18.30, −8.15]. These estimates first average descriptions per chapter, then chapters per book, then books equally. Unlike the independent MiniLM identification test, both the chapter and the description here use BGE. The reading preference is distinct from the numerical precision in the earlier table.

## The time that mattered

Across five CPU rounds over the complete panel the median scoring times were **102.89 ms** for the original formula, **36.30 ms** for all six directions, **22.15 ms** adaptive, **29.81 ms** interpolating eight unit samples and **0.36 ms** for the single learned vector. These native times include the small matrix and scalar work. Adaptive was 1.64 times faster than six fixed directions and 4.65 times faster than the original calculation. The writer spent another 0.320 seconds compiling these records, beyond the [original encoding](VOICE.md).

Encoding the 949 different descriptions cost **49.79 seconds** and setup another 3.70 seconds, measured while other long-story work was in progress. For someone changing the setting on an already encoded question, eliminating most projections is useful. For someone asking a new question, a faster query encoder would have much more effect.

[Five rounds](../results/orient_test_clock.csv) · [Questions](../results/orient_test_questions.csv) · [Settings](../results/orient_test_settings.csv) · [Native implementation](../native/orient.cpp)
