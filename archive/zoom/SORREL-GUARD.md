# Correct a comparison between different guards

[Diagnostic contract](SORREL-LIMITS.md)

The original selection replay stopped at an invariant before producing a table. Its union over all 136 choices included placements using the narrow cue rule. Requiring that every one of those placements be achievable with the wider guard was incorrect. Keep the union over **all** choices as promised. Add the separate union over choices required to use the wide guard. Check the latter against the wide-guard ceiling, and the former against the narrow-guard ceiling. Keep the original display and all three word budgets. Report the discrepancy as a guard effect, not a discovery by a new prediction method.
