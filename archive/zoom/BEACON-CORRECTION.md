# Correct a document count in the capture report

The first 128-question interface run completed and saved three numerical arrays, then tried to take the length of the memory-mapped page accessor. That object is iterable and does not implement a length. No CSV was written. We changed `documents=len(reader.pages)` to `documents=len(data.docs)`. The loader already checks equality of the source list and every item in the page view before capture.

- The original SHA-256 of `experiments/beacon_capture.py` was `b123c641e0bae2865e4bb34338fadc547556f8ed57df2a26ab2722c4dc68874f`.
- The [updated inventory](BEACON-CAPTURE-CODE.sha256) identifies the change. Replacing the document count expression with its original version gives the preceding hash.
- The repeated pilot matched the three saved archives byte for byte. It agreed with all 128 existing answers in all five columns and all eight candidate positions and locator orders. [Capture](results/beacon_pilot.csv) · [Grading](results/beacon_pilot_grades.csv).

The correction preceded capture on the three evaluation panels. No model, route, price, grade or numerical operation in the reader changed.
