# Corrected fit inventory before training the edit estimator

The [calibration protocol](EDITS.md) proposed an extra 2024 ICML fit group. The inventory check found **zero** usable records out of 2,610 on that shard with all required fields. The initial data script stopped before encoding or training. The earlier digest of `experiments/edit_data.py` was `1d10eaaa5e49a8ad6d731ea1f61298c443339fbf4d08f4b346408a76cc971b9f`. The original protocol is unchanged. Record the revised fit script with this amendment.

Keep the 576 NeurIPS and the 303 available ICLR papers from 2024. For the third fit group take up to 384 ICLR 2023 papers from shard 7 in the same hash order, with the same screens. We also checked availability for NeurIPS 2023 on shard 2 and ICLR 2024 on shard 3. ICLR 2023 had the largest eligible inventory. The separate EMNLP 2023 evaluation measures transfer across venues, without a claim about a new year. No new test labels informed this correction.
