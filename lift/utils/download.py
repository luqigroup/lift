"""The public files that the experiments read, downloaded on first use."""
from __future__ import annotations

import os
import urllib.request

URLS = {
    "uci.tar.gz": "https://zenodo.org/records/1161203/files/data.tar.gz",
    "all_train.csv.gz": "https://archive.ics.uci.edu/ml/machine-learning-databases/00347/all_train.csv.gz",
    "all_test.csv.gz": "https://archive.ics.uci.edu/ml/machine-learning-databases/00347/all_test.csv.gz",
    "darcy_kl_50k.h5": "https://www.dropbox.com/scl/fi/un9jaamucwj9x6i4d7b46/darcy_kl_50k.h5"
                       "?rlkey=oqx70u88tfmr900owfx2lsfdw&dl=1",
    "icnn_primal_dual.zip": "https://zenodo.org/api/records/17426033/files/"
                            "hsw43/icnn_primal_dual-icnn_primal_dual.zip/content",
}


def fetch(name: str, folder: str) -> str:
    """The path of ``name`` in ``folder``, downloaded when it is not there."""
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        print(f"Downloading {name}")
        urllib.request.urlretrieve(URLS[name], path + ".part")
        os.replace(path + ".part", path)
    return path
