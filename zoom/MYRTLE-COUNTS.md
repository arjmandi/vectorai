# Account for every out-of-vocabulary training answer

[Fit](MYRTLE-FIT.md) · [Unchanged schedule](src/myrtle.py)

A preflight equality in the fitting script assumed that every group contained at least one usable answer. It failed before the first full optimizer step. Of the 5,832 training examples, 108 lie outside the three-choice vocabulary. In 23 entire groups (92 examples) none of the four versions have a usable label. The original scheduler omits those zero-gradient groups. Another 16 out-of-vocabulary answers occur alongside eligible versions. They are present with their loss masked. All 5,724 supported training labels occur once in each epoch and twice per nonempty width over the six epochs.

Update the fitting audit to require those counts, confirm no supported example is skipped and record both the original and the processed counts. The schedule, losses, evaluation splits and their denominators stay fixed. All evaluation answers outside the vocabulary continue to count as failures. The previous preflight script had digest `eed14922aec02b528c05008f5aac8b7eede6c69eeac4793ccb95efb5551b970f`.
