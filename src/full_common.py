import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("S04_DATA_DIR", ROOT / "data")).expanduser().resolve()
OUT = Path(os.environ.get("S04_RUN", ROOT / "runs" / "full")).expanduser().resolve()
C = OUT / "cache"
R = OUT / "result"


def ensure_run_dirs():
    C.mkdir(exist_ok=True, parents=True)
    (R / "all_baselines").mkdir(exist_ok=True, parents=True)


BASE = np.datetime64("2015-12-01T00:00", "m")
DT = np.timedelta64(15, "m")
H = 2880


def slot(date):
    return int((np.datetime64(date, "m") - BASE) // DT)


START, VAL, TEST, END = map(slot, ("2016", "2023", "2024", "2026"))


def load(name):
    return np.load(C / (name + ".npy"), mmap_mode="r")


def create(name, shape, dtype):
    return np.lib.format.open_memmap(
        C / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
    )
