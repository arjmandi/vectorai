# Can every ranker see the same evidence?

[Specification](../KAPOK-INPUTS.md) · [Frozen proposals](KAPOK-BANK.md) · [Features](../src/kapok_features.py) · [Blocks](../src/kapok_inputs.py)

The fitting and selection blocks were each generated twice. Every 32-bit feature and every wider-guard closure matched, in addition to original addresses and witness sets. Question order and source-token digests matched the sealed proposal inventory. The procedure did not request any annotations.

| Input | Questions | Distinct proposals | Admitting window and proposal pairs | Columns | Compressed private bytes |
|---|---:|---:|---:|---:|---:|
| [Fitting](../results/kapok_fit_features.csv) | 2,615 | 437,313 | 519,242 | 213 | 106,281,652 |
| [Selection](../results/kapok_val_features.csv) | 887 | 145,553 | 172,653 | 213 | 35,405,807 |

Each row refers to one complete physical address. Each reader scores it in every window where it could appear. For two readers the role scores can represent a list. For the other four readers an average component margin applies to lists. An average of these four sets of observations is available to every learner. The context features include out-of-fold estimates on fitting pages. Repeated wording preserves separate scores at each address. These features require the preceding reader work. The private byte counts cannot establish a representation or service saving.

[Scalar checks](../tests/test_kapok_features.py) used overlapping windows, an empty slot, a word with no WordPieces and a protected sentence. Every list score matched the independently recomputed role score. Every single-reader average margin matched the direct scalar calculation. All 16 combinations of objective and starting scores trained for three rounds on 42,511 actual candidates with synthetic targets. These targets were discarded. They did not select a configuration. [Training specification](../KAPOK-LEARN.md).
