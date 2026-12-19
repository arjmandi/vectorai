"""Create a separate, empty results tree for a fresh run, without changing any receipts."""

import shutil
import tempfile
from pathlib import Path


def create():
    here = Path(__file__).resolve().parent
    jobs = here / "tmp" / "replays"
    jobs.mkdir(exist_ok=True, parents=True)
    job = Path(tempfile.mkdtemp(dir=jobs, prefix="experiment-"))
    stage = job / "gate1"
    (stage / "results").mkdir(parents=True)
    (stage / "tmp").mkdir()
    # Frozen resources and downloaded inputs are shared. Artifacts of this experiment are not.
    for folder in ("bookfield", "zoom"):
        (job / folder).symlink_to(here.parent / folder, target_is_directory=True)
    for folder in (".", "tests", "machine"):
        (stage / folder).mkdir(exist_ok=True)
        for mask in ("*.py", "*.md", "*.json", "*.txt", "*.html"):
            for f in (here / folder).glob(mask):
                shutil.copyfile(f, stage / folder / f.name)
    return stage


if __name__ == "__main__":
    print(create())
