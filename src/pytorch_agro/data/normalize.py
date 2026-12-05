"""Scalers and category vocabularies, fitted on the train split only (ARCH.md §4)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNK = "<unk>"


@dataclass
class Normalizer:
    static_mean: np.ndarray
    static_std: np.ndarray
    daily_mean: np.ndarray
    daily_std: np.ndarray
    sample_mean: np.ndarray
    sample_std: np.ndarray
    vocab: dict[str, list[str]] = field(default_factory=dict)  # column -> categories; index 0 is UNK
    fitted_on: dict = field(default_factory=dict)  # provenance: split, row counts, latest record date

    @staticmethod
    def _stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        return mean.astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)

    @staticmethod
    def vocabulary(categories: dict[str, np.ndarray]) -> dict[str, list[str]]:
        return {c: [UNK] + sorted(set(map(str, v))) for c, v in categories.items()}

    def encode(self, column: str, values) -> np.ndarray:
        index = {v: i for i, v in enumerate(self.vocab[column])}
        return np.array([index.get(str(v), 0) for v in np.atleast_1d(values)], dtype=np.int64)

    def save(self, path: Path) -> None:
        payload = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}
        Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Normalizer:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        arrays = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items() if k.endswith(("_mean", "_std"))}
        return cls(**arrays, vocab=raw["vocab"], fitted_on=raw["fitted_on"])
