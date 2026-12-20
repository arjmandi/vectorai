# Interrupted writes on 19–20 December 2026

At about 23:56 UTC the local data volume ran out of free space. Two jobs received an operating-system write failure while saving a temporary JSON file. The [textbook runner](qa_run.py) had 158 completed 1,280-byte cases and stopped on index 158. The [DROP runner](turn_run.py) had 15 completed 16-bit cases and stopped on index 15. Both use zero-based indices. A simultaneous development diagnostic exited before producing a result and was rerun from the start. The separate relation study continued.

No scoring or selection rule changed. Each runner restarted from the beginning of its original list and checked the completed prefix against the source identity, frozen protocol, length and packet hashes. A failed temporary report is never treated as a completed source. Both jobs have passed their respective interrupted indices. Count each verified source once. Per-source times exclude lost work, unsuccessful process startup, waiting for storage, and the extra restart. CPU and accelerator timings include contention from concurrent experiments.

| Protocol | SHA-256 before and after restart |
|---|---|
| [Textbook and film](qa-lock.json) | `d402bda1aed1813ab5cdac7b837a871595973e260179550c84fad0973c54f105` |
| [DROP](turn-lock.json) | `b1ca798934e34b30f0c051ea44f065693aad021e2dc15c8340e972af406559d3` |

Around 00:14 UTC on 20 December, the volume filled again during the write of the textbook `iter16` packet at index 181. The first 181 completed reports were verified again. The interrupted source had no completed report and all its methods were rerun. The write of case 182 then succeeded. No quality result from the interrupted attempts entered the comparison.

## Disk use and reproducibility

The [optional macOS launcher](qa_copy_on_write.py) substitutes APFS copy-on-write for the host's copying primitive on eight verified public assets totaling 159,315,812 bytes. It checks every copy against the original digest and rejects symlinks, identical inodes and existing destinations. The isolated subprocess's Python code, working files, prompt interface and permitted inputs are identical. Its program still starts under `-I`. [Tests](test_qa_copy_on_write.py) include mutating a test clone and checking the original. Ordinary copying via [replay.sh](replay.sh) remains the portable default. Storage charged to the representation and reported shared model sizes are unaffected.

The publisher also replaced identical files in its private scratch checkout with verified independent clones. Separately, we packed 11,648 already evaluated scratch packets from the two lower DROP rates and the higher textbook rate in lossless archives, matching all SHA-256 digests before and after packing. The archives preserve the original packets for verification and do not enter the writer or reader. The Git evidence consists of the same raw results, packet digests, code and shared kits as before. Evaluation byte counts always refer to the unarchived individual records.

At 01:06 UTC, with 156 MiB free, the project released 34,600,304 bytes of its own temporary DROP development matrices. Each of the 20 files was checked against the existing SHA-256, shape, expected arrays and path. These were derived projections only. No scored or serialized record or shared model file was removed. The [original preparation](drop_ceiling.py) in a fresh cased development replay regenerates them. The original [receipt](drop-ceiling.json) remains intact.

At 01:09 UTC the volume refused more writes. The textbook run had completed 247 cases and the DROP run 200. Both failed again on the same unfinished cases on their first restart. A post-scoring diagnostic for the 2,048-byte relation study and the 17th of 20 development versions in the contrast test also stopped. The registered relation comparison had already completed with all 988 packets verified.

An independent replay workspace still used full copies of the shared assets. Byte comparisons preceded and followed conversion of those copies to independent copy-on-write clones. No prior result or source file was altered. After reducing concurrency, both registered runners revalidated their completed prefixes, recomputed the interrupted cases and continued. The relation diagnostic replayed all eight answer traces. The contrast runner validated the 16 earlier versions and finished the last four. Its reporting code originally looked for the uncompressed control among the physical methods. Correcting its location in the report input required no additional reads or score changes. All 320 physical contrast packets then passed verification.

After the final DROP comparison, 3,393 additional completed 16-bit packets were verified, packed and verified again. Their 1,905,748 serialized bytes occupy 641,584 archive bytes. This brings the number of packed scratch records to 15,041. The archive is a storage precaution after grading. Every representation comparison uses the original individual prices.
