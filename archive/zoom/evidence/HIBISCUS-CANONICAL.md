# Can small numerical differences change the selected negation reader?

[Original result](HIBISCUS.md) · [Frozen sensitivity check](../HIBISCUS.md) · [Input correction](EDELWEISS-DEVICE.md) · [Validation selections](../results/hibiscus_canonical_dev_picks.csv) · [Paired comparisons](../results/hibiscus_canonical_paired.csv)

**Refitting changed two of the three group totals by one. All seven selection rules retained the same model choices.** The selected conditional reader remained behind every width's strongest control. Keep the original result and the corrected sensitivity check separate.

The ordinary and joint scores on each input now come from a length-specific batch shape, rerun with new neighbors. We replaced those two sets of predictors, refit all 261 rules in the same five passage folds, repeated selection on the 328 development groups, and scored the original 2,057 evaluation groups. The larger reader, labels, display policy and baselines remained the same. One development choice, the simultaneous comparison, gained a group at 48 words. Its selected policy did not change.

| Words | Earlier fit | Refit | Selected direct refit | Best of 938 | Refit minus best, percentage points [95%] |
|---:|---:|---:|---:|---:|---:|
| 48 | 533 | 533 | 537 | 561 | −1.36 [−2.82, −0.78] |
| 112 | 585 | 586 | 595 | 609 | −1.12 [−2.76, −0.58] |
| 224 | 581 | 582 | 586 | 608 | −1.26 [−2.92, −0.58] |

The across-width difference was −1.25 [−2.49, −0.94]. Each of the 10,000 paired draws resamples the 700 original passages, preserving all variants, and reselects the leading control at each width. The mean is over the three widths. As in the original comparison, simultaneous intervals also stay below zero.

On [1,107 scope changes](../results/hibiscus_canonical_direction.csv), the 224-word answer got both sides right in 286 pairs, against 280 for the selected direct refit. The difference of +0.54 points [−0.18, +1.32] remains uncertain. Even stable relative preferences can put both answers on the same side of a threshold. A [new training experiment](../LOBELIA-FIT.md) intervenes on the representations of the edited words themselves.

These are the controls frozen for this sensitivity check. Later [abstention experiments](BEGONIA.md) raised the descriptive direct counts on this panel to 564, 615 and 614. Do not treat 561, 609 and 608 as the current targets or combine the two experiments’ confidence limits.
