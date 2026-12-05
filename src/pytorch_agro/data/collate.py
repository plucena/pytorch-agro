"""Batch issue-date items into padded tensors."""

from __future__ import annotations

import numpy as np
import torch

FIXED_FLOAT = ("static", "daily", "fruits_per_ha_obs", "j_star", "b3_theta", "b3_params", "b3_cov")
FIXED_BOOL = ("static_mask",)
FIXED_LONG = ("cats", "tau_day", "window_start", "t_star_day", "oracle_status")
META = ("ps_id", "issue_idx", "scenario")


def _pad(arrays: list[np.ndarray], fill, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack variable-length (K_i, ...) arrays into (B, K_max, ...) plus a (B, K_max) validity mask."""
    k_max = max(1, max(len(a) for a in arrays))
    tail = arrays[0].shape[1:]
    out = np.full((len(arrays), k_max, *tail), fill, dtype=dtype)
    valid = np.zeros((len(arrays), k_max), dtype=bool)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
        valid[i, : len(a)] = True
    return torch.from_numpy(out), torch.from_numpy(valid)


def collate_issues(batch: list[dict]) -> dict:
    out: dict = {}
    for k in FIXED_FLOAT:
        if k in batch[0]:
            out[k] = torch.as_tensor(np.stack([np.asarray(b[k], dtype=np.float32) for b in batch]))
    for k in FIXED_BOOL:
        out[k] = torch.as_tensor(np.stack([b[k] for b in batch]))
    for k in FIXED_LONG:
        if k in batch[0]:
            out[k] = torch.as_tensor(np.stack([np.asarray(b[k], dtype=np.int64) for b in batch]))

    out["sample_x"], out["sample_valid"] = _pad([b["sample_x"] for b in batch], 0.0, np.float32)
    out["sample_mask"], _ = _pad([b["sample_mask"] for b in batch], False, bool)
    out["target_days"], out["target_valid"] = _pad([np.asarray(b["target_days"]) for b in batch], 0, np.int64)
    out["target_values"], _ = _pad([b["target_values"] for b in batch], 0.0, np.float32)
    out["target_mask"], _ = _pad([b["target_mask"] for b in batch], False, bool)
    for k in META:
        if k in batch[0]:
            out[k] = [b[k] for b in batch]
    return out
