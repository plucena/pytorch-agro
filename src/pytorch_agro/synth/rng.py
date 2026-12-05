"""Named random streams.

Each generator component draws from its own stream, so changing one part of the simulator
(for example the maturity GDD of a variety) never shifts the random draws of another part
(for example the sampling schedule). The tests rely on this.
"""

from __future__ import annotations

import zlib

import numpy as np


def stream(seed: int, *names: str) -> np.random.Generator:
    keys = [seed] + [zlib.crc32(name.encode("utf-8")) for name in names]
    return np.random.default_rng(np.random.SeedSequence(keys))
