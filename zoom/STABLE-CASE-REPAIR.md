# Correct the outer split before replaying the forced boundaries

The first diagnostic run on 16 December completed the first six comparisons of the [planned sequence](STABLE-LIVE.md). Their changed-output indicators relative to the designated reference were 0, 1, 0, 0, 0 and 0, with common prefixes of 42, 7, 42, 56, 56 and 56 generated choices. It stopped before reporting the forced-boundary case. There was no complete diagnostic or timing comparison. The first six are not pooled with the rerun.

The outer generation loop requested a 512-token chunk. The planned first block ended at 428, followed by 780, 1,292 and 1,542. The dispatcher correctly rejected a cut at 512 that was absent from the specified schedule. Use the outer generator's default splitting only when its cuts are precisely the requested ones. Otherwise the existing internal dispatcher supplies the planned chunks. Visibility and physical prefill calls remain determined by the original schedule. A regression test compares an automatic mask under interior cuts to direct dispatch without generation.

The previous SHA-256 values were `5d54dc3c13f15bb986c475be4302aa33b0e5e1ba2ba71cf77255f67d49009958` for `src/stable_read.py` and `ccc37a92fb7d7e77371e1057df1accc672d307216f608c2d7e079303c23f15a6` for `tests/test_stable_read.py`. Replacing the branch starting at `# Let the outer generator split` through the `block` assignment with `block = CAP if r.rule in ("historical", "auto") else r.tokens` reconstructs the failed selection of an outer block width.

The test roster, prompt tokens, order, thresholds, mask rules, model and question-level measurements are unchanged. The full diagnostic will start again from the first comparison. No timing run of the separate 18-session sample preceded the repair.
