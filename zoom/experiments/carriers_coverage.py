"""How often had the original shared table seen a token type during development?"""

import numpy as np

from src.bearings_bank import Bank, read_doc
from src.compass_study import TITLE, calibration
from src.rays_data import VOLUMES
from src.tangent_data import BOOKS

from .common import write


def coverage():
    counts = np.bincount(np.concatenate([calibration(t)[0] for t in TITLE]), minlength=30522)
    result = []
    for b in BOOKS + VOLUMES:
        ids = read_doc(b, "ids")
        data = Bank.load(b)
        w = data.where.idf
        code = data.ask["ids"]
        absent = ~np.isin(code, ids)
        novel = counts[code] == 0
        result.append(
            dict(
                book=b,
                words=len(np.unique(ids)),
                n=len(ids),
                seen=int((counts[ids] > 0).sum()),
                proportion=(counts[ids] > 0).mean(),
                questions=len(data.where.ask) - 1,
                asked=len(code),
                weight=w.sum(),
                unseen=int(novel.sum()),
                missing_mass=w[novel].sum() / w.sum(),
                unseen_in_book_mass=w[novel & ~absent].sum() / w.sum(),
                absent_mass=w[absent].sum() / w.sum(),
                below_ten=w[counts[code] < 10].sum() / w.sum(),
            )
        )
    return result


if __name__ == "__main__":
    write("carriers_coverage", coverage())
