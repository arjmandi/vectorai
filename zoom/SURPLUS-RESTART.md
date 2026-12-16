# Reopen the checksum list for each work

The first search fit stopped after work 24. The saved training arrays were intact. The verifier had exhausted its CSV iterator when it checked work 24 and found no checksum for work 25. The initial fit script had SHA-256 `73b65a7399227911a764d9ec0dc1b35ab06571f6bc8dd304131dca709457287d`. It wrote no predictions, performance measures or selected policies. Retain the list of checksum rows for every verification and restart the entire fitting step. Preserve data, features, held-out assignments, choices, estimator settings and evaluation rules.
