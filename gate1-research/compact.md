# Which bits prevented an exact reconstruction?

**The original header exceeded the remaining margin.** On the third development excerpt the field and the single direct update carried 1,320 of 1,592 binary measurements at 448 bytes. Both had 40.43% relative contextual error. Changing the header freed 160 bits, enough for both to carry all 1,592 measurements and exactly reconstruct all contextual vectors. Six direct programs and the field achieved zero error. The independent prior still lost 304 observations. The improvement belongs to the format.

[First read](compact-pilot.json) · [Reproduction](compact_pilot.py) · [Wire format](compact_wire.py) · [Tests](test_compact_wire.py) · [Equation](sign-refresh.md)

## One price for the equation and the controls

The prior format was a general 32-byte structure. Here the geometry is finite. Restrict records to 2–1,024 positions, at most 512 bytes and at most 511 expanded measurement bytes. Use big-endian unsigned fields in the following order.

| Field | Bits | Interpretation |
|---|---:|---|
| Version | 5 | 21 |
| Scheme | 3 | Feedback program or one of five prefix layouts |
| Program | 3 | One of eight predictors within that scheme |
| Rotation | 3 | Public orthogonal transform |
| Region model | 4 | Index of a public order model |
| Length | 10 | Number of positions minus one |
| Cap | 9 | Packet bytes minus one |
| Measurement policy | 8 | Gain, slope, schedule, shift and batching |
| Region bytes | 10 | Ordered code length minus one |
| Expanded bytes | 9 | Measurement count divided by eight |
| Checksum | 32 | Check the single restored measurement stream and header and payload |

The first ten fields occupy exactly 64 bits. The checksum costs another four bytes. Compute the checksum over expanded sign bytes, the eight packed bytes and the payload, in that order. On reading, no checksum bit enters an interval split or prediction. Reject a mismatch. The same 48 settings are representable for all records. No separate pointer, endpoints, external metadata or leftover padding is used.

The pilot used 281 region bytes and a 1,240-bit interval in addition to the 12-byte header. Every bit is charged even when the code does not fill the interval. The field had about 15.69 bits of unused precision after coding. The one-update method had 24.83. One source was selected because it was difficult, and only the eight feedback programs were run here. This is a within-process state check on real bytes, with no uncertainty estimate or question score. It cannot establish a representation advantage.

The common checked measurement fit took 2.40 s. Field coding took 0.618 s and reconstruction through the contextual lift 0.940 s. The single update took 0.306 and 0.542 s. Peak RSS was 866,091,008 bytes. No weights changed. Test isolated reads on the complete development set before taking the format to other data. Keep all earlier 32-byte results under their own protocol.
