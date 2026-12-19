"""Load the ZIP filename codec before locking down reader opens.

The first execution stopped inside zipfile's codec loader, before any result
or evaluation was produced. This is the only change to the sealed runner.
"""

import separate
from partition_score import score

if __name__ == "__main__":
    separate.RUNNER = "import encodings.cp437\n" + separate.RUNNER
    score()
