# Correct two vocabulary boundaries before reading any new grades

A [synthetic test](tests/test_follow.py) exposed one missing canonical relation name. The [first compiler](history/follow_query.py.txt) accepted “award” but rejected “award received.” Inspection of the other invented tests also showed that an incomplete “when” request could be accepted as a person query. Allow the full canonical relation. Restrict explicit “when” and “where” to time and place requests and education as appropriate. All 34 canonical terms and the operator and provenance tests now pass.

The first version had executed the clean flow, identifying 18 one-edge candidates. It had started the second panel. No new grades had been computed and no policy had been chosen from edited-case results. Finish the initial reader pass, retain the prediction digests and repeat all arms with the corrected compiler. Report any difference in the prediction files. The [original comparison](FOLLOW.md) stands.
