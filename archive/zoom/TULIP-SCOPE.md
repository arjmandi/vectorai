# Audit statements outside the protected dictionary

[Decision plan](TULIP-DECISION.md) · [Guard](src/azalea_scope.py)

The current guard includes the broader words monitored on the papers. To avoid a circular safety test, independently flag further possible signs of restriction or reversal. Use case-insensitive whole words in this fixed list in addition to the deployment check, with no change to the forecast or display.

> only, excepted, despite, although, however, notwithstanding, unless, otherwise, instead, rather, until, least, scarcely, hardly, rarely, little, few, neither, nor, free, devoid, omit, omitted, exclude, excluded, unable, unlikely, unlikelihood, impossible, prevent, prevented, avoid, avoided, doubt, doubtful, failed, failure, uncertain, whereas, apart, save

Count only words not already recognized as protected cues. For each touched sentence count extra cues in it, incomplete access to a sentence containing an extra cue, withheld extra cue occurrences and the number of views with a withheld occurrence. Inspect the same sentence boundaries as the guard for comparability. Merged words from disjoint exposures count once. These additional words include benign usages, for example “free” or “save”. This is a sensitivity test. A withheld word is neither an annotated reversal nor necessarily a mistake. The alternative with all touched sentences included must have zero omissions.
