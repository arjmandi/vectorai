# Read a packet in isolation

Unzip the reader kit into a fresh directory. It needs Python 3.11 or later and NumPy 2.x. Run these commands from the kit directory. All positions are zero-based. The prefix is a statement count. Each command reads one 2,048-byte packet. The kit has shared training weights, code and input packets. It includes no source documents, original wordpiece identifiers, test labels or gold evidence files.

```sh
python ask.py packets/original-factor-ode.bin "Is Sandra in the hallway?" --prefix 45 --row 41
python ask.py packets/edited-factor-ode.bin "Is Sandra in the hallway?" --prefix 45 --row 41
python ask.py packets/shuffled-local-ode.bin "Is Sandra in the hallway?" --prefix 720 --row 716
python ask.py packets/shuffled-period.bin "Is Sandra in the hallway?" --prefix 720 --row 716
python ask.py packets/shuffled-factor-ode.bin "Is Sandra in the hallway?" --prefix 720 --row 716
python ask.py packets/shuffled-factor-linear.bin "Is Sandra in the hallway?" --prefix 720 --row 716
```

Try an ownership request on the interleaved chains. Omitting the prefix uses the end of the document. The `broken` records have a deliberate unrecorded change to ownership. The `patched` records pay for exceptions.

```sh
python ask.py packets/chains-ode.bin "Who gave the apple?"
python ask.py packets/chains-scan.bin "Who gave the apple?"
python ask.py packets/broken-ode.bin "Who gave the apple?" --prefix 19
python ask.py packets/patched-ode.bin "Who gave the apple?" --prefix 19
```

Try a 12-statement contextual window model. Compare a coupled reader and a four-layer direct stack. These are independently selected packets for the first fresh collection.

```sh
python ask.py packets/context-ode.bin "Where is the milk?" --prefix 16
python ask.py packets/context-edit-ode.bin "Where is the milk?" --prefix 16
python ask.py packets/context-stack.bin "Where is the milk?" --prefix 16
python ask.py packets/context-edit-stack.bin "Where is the milk?" --prefix 16
python ask.py packets/context-ode.bin "Who gave the apple?" --prefix 1311
python ask.py packets/context-edit-ode.bin "Who gave the apple?" --prefix 1311
python ask.py packets/context-ode.bin "Is John in the kitchen?" --prefix 3105
python ask.py packets/context-edit-ode.bin "Is John in the kitchen?" --prefix 3105
```

Try the six-way location test. Within a method all six original allocations have one digest. The revised records spend bits differently. Check both the returned answer and the room in the supporting fact. Replace `ode` with `stack` to run the same test with the direct reader.

```sh
shasum -a 256 packets/alias-*-ode.bin
python ask.py packets/alias-0-ode.bin "Is Daniel in the garden?" --prefix 3934 --row 3933
for packet in packets/reserve-*-ode.bin
do
  python ask.py "$packet" "Is Daniel in the garden?" --prefix 3934 --row 3933
done
```

The interpreter recognizes the study's restricted English forms such as “Who gave the apple?”, “Is Mary in the kitchen?” and “Where is the football?”. An unsupported question may produce no answer or raise a format error. Querying the wrong type of corpus can give a misleading answer. This is a demonstration of reconstruction. Predictions are guesses, including the displayed wording. The output has no access to the source with which to certify them. The 1,536-channel contextual decoder uses the full paid window, even if a question asks about an earlier prefix. This is an offline memory study.

Verify the kit's file hashes with `shasum -a 256 -c SHA256SUMS`. These hashes detect changes to the files relative to the manifest. They do not authenticate the publisher.
