# Can we rebuild every competitor and audit what it actually returns?

[Timing rules](../MACADAMIA-TIME.md) · [Verification rules](../MACADAMIA-TIME-GRADE.md) · [Warmup](../results/macadamia_pilot_time_warm.csv) · [Recorded runs](../results/macadamia_pilot_time_runs.csv) · [Delivery checks](../results/macadamia_pilot_time_audit.csv) · [Repeat differences](../results/macadamia_pilot_time_drift.csv)

**All 31 services reproduced their outputs.** This is a technical rehearsal with 17 familiar requests under concurrent accelerator load. It cannot provide a comparative time result.

Each of the 31 services rebuilt the collection from 2,020 source paragraphs in warmup, then again in each of two orders. The 62 recorded services include 20 earlier implementations, 34 fixed or query-independent alternatives, and 8 runs of the adaptive variants. No service loads a previous collection's intermediate predictions. The largest stored index was 311,120,677 bytes, versus 5,696,855 bytes for the smallest.

The independent audit verified all 1,054 returned replies across the two orders, totaling 17,554 characters. They required 1,414 expensive reads with 222,500 active and 337,584 padded tokens, plus the charged proposals. Between orders, there were no differences in source, addresses, text or work counts. Replaying all 62 checks and 31 paired differences gave the same rows.

A larger comparison must still time all policies on the same queue with the device free from competing experiments. That test concerns 2,048 requests. The [10,000-request rule](../GOALS-UPDATE.md) remains separate.
