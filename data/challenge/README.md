# Visual reading experiment

The assistant conducting this session generated the tests and knew the families, sampling scheme, palette, coefficient sets and code. Each key was drawn by the operating system random source. The assistant saw the resulting pictures and committed a JSON list of answers before requesting the scores or inspecting the key. This is an exploratory within-session exercise. It is not an independent blinded evaluation of any deployed AI product. The held-out keys and guesses are frozen here. Replaying a score checks the arithmetic, without resampling the assistant.

For an input array [family, a, b, c], use a times the first term plus b times the second term plus c.

| Family | First term | Second term |
|---|---|---|
| A | x | y |
| B | xy | x |
| C | x² | y |
| D | x | y² |
| E | x² | y² |
| F | xy | y |

- **Dense.** [Panels 1–6](fields-1.png) and [7–12](fields-2.png) show 81 rightward arrows each. There are two examples of each family. Coefficients a and b are ±0.5, ±1 or ±2, and c is −1, 0 or 1. The geometric reader chooses the smallest mean absolute angular discrepancy among all 648 formulas.
- **Sparse.** [Twelve follow-up panels](sparse.png) each have 25 shorter arrows. Families are sampled with replacement. Coefficient magnitudes are 0.2 to 2.0 in tenths, with either sign. The intercept ranges from −1.0 to 1.0 in tenths. Geometry uses an angular least-squares fit for each family, rounds to the allowed grid and ranks by mean squared angular residual.

The hybrid runs the same fit restricted to the proposed family. Angles are arctan(slope) on an independent 16 × 16 grid between plotted positions. The dense test produced 12/12 exact formulas by all three methods. On the follow-up, vision proposed all 12 correct families and 10 exact formulas. Numerical fitting with or without the suggested family scored 12/12. The small comparison gives no evidence that vision improves accuracy over geometry on these charts. A broader test would include unknown families, non-unit axes, occlusion and independent readers.

| Key | SHA-256 recorded before scoring |
|---|---|
| key.json | `c89e7102bcea0929251d4dedf155e8b458096fb11fd4e4460903ac24f306bb5a` |
| sparse-key.json | `4188757ca024056b93b79714d48b19c4e66e264a68008f4ebd8103eb83a6b560` |

From the project root, run `python -m scripts.challenge score` or `python -m scripts.sparse score`. The outputs are [dense](../../results/challenge.csv) and [sparse](../../results/sparse.csv). The optional draw action regenerates the charts using the saved keys. The generate action refuses to overwrite an existing key.
