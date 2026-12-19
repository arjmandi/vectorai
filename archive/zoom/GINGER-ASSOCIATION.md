# Preserve both the independent answer and the screen's own pointer

[Transferred choices](GINGER-DECIDE.md) · [Display rules](src/fennel.py)

The primary independent answer uses `field_half`. The primary display uses `three_average_half_mixed_joint`. The latter pins a proposal from `average_half` when the original rule calls for it. Preserve this distinction. Neither post-process the placement to force the former answer into view nor replace the independent decision with the display's proposal. On the primary screen give the supported answer score for **both**. For comparisons also use the screen's own rule on every display and let the independent answer rule be applied to every display. Report the wider comparison as a diagnostic where a different answer can be combined with a screen. The human answer visibility test has no dependence on that choice.

Do not remove duplicate methods. Each displayed score uses one reader’s observations. Neither decisions from a different reader nor human passage indices can be used to adjust it. Retain the reader split when comparing the matched direct policies. No target annotation has been scored.
