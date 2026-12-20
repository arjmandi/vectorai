# How far from the answer was the damaging error?

The [completed 2,048-byte relation study](relation-held-2048.md) lost 21 answers that were verified under the uncompressed states. Of these, **19 could be fixed with a single change** to the decoded wording, but only six by repairing the annotated answer pieces alone. On nine losses a piece farther than eight positions away could both break a clean answer and restore a damaged one. The question head can be sensitive to material beyond the answer.

[Full intervention log](relation-held-2048-repairs.json) · [Procedure](relation_repairs.py) · [Tests](test_relation_repairs.py)

## Every lost reference hit

These are post-scoring interventions with access to the true words. No deployable reader gets these corrections. Keep the original packets, denominator of 2,362 question records and prespecified scores unchanged. The comparison has 52 collections. No inferential test is based on the much smaller, outcome-selected loss sets.

For every loss, replay the frozen head after replacing one erroneous piece at a time with the source piece. Conversely, put one erroneous piece into the complete correct sequence. Also restore the full reference answer and neighborhoods of 8 or 48 positions on both sides. Verification includes the annotated interval. All original failures replayed at their recorded span, and the clean wording recovered all target answers. Repeated questions remain separate. Deduplicate identical reads within an intervention.

| Observation | Field | Four direct updates | Direct selector |
|---|---:|---:|---:|
| Lost reference hits | 21 | 17 | 16 |
| Wrong positions checked across these questions | 238 | 201 | 154 |
| Restoring answer only sufficed | 6 | 6 | 6 |
| Restoring answer ±8 sufficed | 7 | 7 | 6 |
| Restoring answer ±48 sufficed | 17 | 13 | 11 |
| Some single restoration sufficed | 19 | 13 | 9 |
| Some single substitution broke clean wording | 18 | 16 | 16 |
| Same position worked in both directions | 16 | 12 | 9 |
| Such a position lay outside the answer | 10 | 6 | 5 |
| Such a position was over 8 pieces away | 9 | 5 | 5 |

For the field, the eight-piece window misses 14 of the 21 failures even with access to the source. Of these 21 failures, two have no successful single restoration anywhere in the collection. Larger neighborhoods and single-change tests need not rank examples alike. A change can help alone and become irrelevant in combination.

## The boundary case has two individually sufficient causes

In collection 2, question 39, the field returned “Greenwood Village, Colorado” instead of “Greenwood Village”. The answer at positions 899–900 was already intact. At position 911 the recovered word was “Black” in place of “Lake”. At 920 “EStreamFrame” replaced the newline. Introducing either error alone into the clean collection broke verification. Correcting either one alone on the damaged collection failed to recover verification. Restoring both in the ±48 intervention recovered it. This establishes that two changes suffice here and no one change suffices. It does not show that no other pair would work.

The experiment ran 1,324 distinct prompt evaluations within the local replay groups in 314.42 s, with peak process RSS 1,875,132,416 B and peak MLX allocation 1,410,040,620 B. It tests sensitivity of the question head. No parameters or fitting decisions for the other registered rate changed.
