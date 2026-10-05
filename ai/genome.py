"""Genome persistence. A genome is just a flat weight vector plus the layout it belongs to."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_genome(path: str | Path, genome: np.ndarray, layout_sizes: list[int], meta: dict | None = None) -> None:
    np.savez(path, genome=genome, sizes=np.array(layout_sizes), meta=json.dumps(meta or {}))


def load_genome(path: str | Path) -> tuple[np.ndarray, list[int], dict]:
    d = np.load(path, allow_pickle=False)
    return d["genome"], d["sizes"].tolist(), json.loads(str(d["meta"]))
