# Padded-prefix replay correction

The first development attempt completed the initial two rate diagnostics on passage 0, then failed at 2,048 bytes with an invalid packet. The 258-position input had exhausted all 48 directions per row and left unused bytes. The base format calculates its checksum over the header and used bytes. The two wrappers rebuilt that checksum over the whole padded allocation. A valid padded input therefore failed the original parser.

[The repair](selective_wire.py) preserves the two outer checks over every byte and restores the original prefix rule, which independently rejects nonzero padding. The [regression test](test_pool.py) covers both wrappers at a large cap and checks for corruption. The ferry records had no padding. The development run was restarted from passage 0. No held score was consulted or changed.
