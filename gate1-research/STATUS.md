# Gate 1 research status

## 2026-12-19 18:55 UTC · Location repair and open questions

**Gate 1 remains open.** In an [exploratory replay](reserve-results.md) on the same 24 collections, reserving space for locations recovered all 42 missed edited pairs. A direct lookup tied the evolving reader on all 4,608 pairs. The evolving reader won [none of nine primary comparisons](reserve-comparisons.csv).

On one [development passage](qa-development.md), both readers reconstructed all 831 states exactly and verified only one of seven answers. In the separate [ferry office example](PIER.md), both verified all six changed answer pairs. A single direct update had lower reconstruction error.

The [registered study](qa-registered.md) began at 18:39 UTC after the [protocol freeze](qa-lock.json) `d402bda`. At 18:55, [25 of 374 textbook receipts](qa-test/) were complete at 2,048 bytes. Scores await the full panel. The remaining panels cover the same textbooks at 1,280 bytes and 202 film passages at each rate.

All 81 tests passed. Both offline kits were checked, including a [new ferry office question](pier-kit.json). Try the [original reader](DEMO.md) or the [ferry office reader](PIER-DEMO.md).

## 2026-12-19 18:09 UTC · Baseline

**Gate 1 remains open.** At the same storage budget, the evolving reader needs to reconstruct states more accurately and answer more questions with correct supporting evidence. It passed none of the [nine primary comparisons](window-comparisons.csv) on [24 fresh collections](window.md) at 2,048 bytes each.

The evolving reader had 50.616% reconstruction error and verified 22,887 of 23,040 answers. The strongest direct reader for each measure achieved 50.161% error and [22,891 verified answers](window-scores.csv). On [edited pairs](window-changes.csv), the scores were 4,566 and 4,567 out of 4,608.

The evolving reader solved [ten questions and one edited pair](window-discordance.json) that the leading direct reader for each task missed. The [deep direct reader](discordance/) also solved all eleven. In a separate [location check](window-alias.json), each tested method produced identical bytes for six different locations. A reader given those bytes and the same question cannot distinguish all six versions. The next test should check whether reserving space for the location preserves that distinction within the same budget.

See the [full results](README.md), [theoretical limits](THEORY.md), [packet checks](verification.json) and [offline reader instructions](DEMO.md).
