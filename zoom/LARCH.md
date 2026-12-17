# Can another model learn which observations change the displayed words?

[Decision from a model of hypothetical replies](CEDAR.md) · [Earlier optimal stopping on short answers](SNELL.md) · [Source of observed replies](POOL-VIEWS.md)

## Data collection

The existing one-pass 12-layer service provides a full record of what would happen after each of 0 through 32 neural observations. We want a second model of **the change in complete quotations** that follows another read. A score that merely predicts that the current excerpt is weak can waste work on cases where the missing evidence is inaccessible. A model fitted to predictions on its own training data can underestimate the difficulty of locating and displaying an unfamiliar passage.

Use only the original 24 training books for fitting and split them into four groups by zero-based index modulo four in their original order. Train the six existing location and extent heads on 18 books at a time, leaving a complete group out. Prepare initial scores, all possible paid scores, token counts, all 33 prefixes of graded displays and all three widths for each held-out book. Retain the same one-pass Bekko memory and prior ordering. Include a second record with all 24 books used to fit the earlier heads. This is a control for the effect of predicting the same books on which the heads were fitted. Retain all 720 training questions even if the answer cannot be recovered. Check that the marks match the fixed training receipts. Recover and compare model outputs before and after serializing each new set of fitted trees. Save only numerical aggregates, costs and hashes for publication.

Neither the models nor their data may use validation or test marks at this stage. All final schedules will act on the earlier models fitted to all 24 training books. The 16 validation books are for model choice, the 60 repeatedly studied books for the subsequent comparison. Decide the loss, decision rules and evaluation plan before fitting the policy. Require a separate callback replay verifying that no unpaid value can change an action. This data collection provides no live time measurements.
