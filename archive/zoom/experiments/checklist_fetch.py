"""Download fixed public source data. Never execute archive code."""

from src.checklists import HOME, RELEASES, verified

from .fetch import download

if __name__ == "__main__":
    for name, (url, digest) in RELEASES.items():
        download(url, HOME / name)
        print(digest, verified(name))
