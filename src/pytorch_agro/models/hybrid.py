"""MaturationNet as a correction to B3 (milestone 7b).

B3 gives, for each issue date, its variety curve parameters and its MAP plot parameters θ_B3
fitted on the samples available at τ. The network, using the same backbone as MaturationNet,
predicts:
- a bounded correction Δθ (at most ±2 B3 prior standard deviations per parameter), and
- small bounded daily residuals on weight (±2%), juice (±0.01), Brix (±0.2) and acidity (±3%).

A penalty (`lambda_correction`) keeps Δθ and the residuals near zero unless the data supports them.

The B3 curve forms are evaluated in torch on the scenario GDD the network sees, so the model
trains end to end through them. Both heads start at zero: before training the model reproduces
B3, and training moves it away from B3 only where the data supports it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from pytorch_agro.config import ModelConfig
from pytorch_agro.data.schema import NORMALIZED_DAILY
from pytorch_agro.models.curve_baseline import CurveBaseline, VarietyCurves
from pytorch_agro.models.maturation_net import MaturationNet

N_PARAMS = 20  # weight 3, juice 6, brix 4, acid 3, retention 4
CUM_GDD = NORMALIZED_DAILY.index("cum_gdd")


def b3_param_vector(vc: VarietyCurves) -> np.ndarray:
    return np.concatenate([vc.w, vc.j, vc.b, vc.a, vc.r]).astype(np.float32)


class B3Augment(Dataset):
    """Adds B3's variety parameters and its θ estimate at τ to each item. θ depends only on
    static features and samples available at τ (not on the weather scenario), so it is cached."""

    def __init__(self, base: Dataset, b3: CurveBaseline, tables, cache: dict | None = None):
        self.base = base
        self.b3 = b3
        self.tables = tables
        self.cache = cache if cache is not None else {}

    def __len__(self) -> int:
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base, "set_epoch"):
            self.base.set_epoch(epoch)

    def b3_fields(self, ps_id: str, tau: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """θ_B3, the variety curve parameters, and the Laplace covariance of θ at τ."""
        key = (str(self.tables.root), ps_id, tau)  # θ depends on the dataset's samples, not on weather
        if key not in self.cache:
            raw = self.tables.item(ps_id, tau, "climatology")
            post = self.b3.posterior(raw, self.tables.season_days)
            self.cache[key] = (
                post["theta"].astype(np.float32),
                b3_param_vector(post["curves"]),
                post["cov"].astype(np.float32),
            )
        return self.cache[key]

    def __getitem__(self, i: int) -> dict:
        item = self.base[i]
        item["b3_theta"], item["b3_params"], item["b3_cov"] = self.b3_fields(item["ps_id"], item["tau_day"])
        return item


def b3_curves_torch(params: torch.Tensor, theta: torch.Tensor, G: torch.Tensor) -> dict[str, torch.Tensor]:
    """Torch version of VarietyCurves.quality/retention. params (B, 20), theta (B, 6), G (B, D)."""
    p = params.unsqueeze(-1)  # (B, 20, 1)
    w, j, b, a, r = p[:, 0:3], p[:, 3:9], p[:, 9:13], p[:, 13:16], p[:, 16:20]
    tw, tt, tj, tb, ta, tr = (theta[:, k : k + 1] for k in range(6))
    g = G * torch.exp(-tt)
    weight = w[:, 0] * torch.sigmoid((g - w[:, 1]) / w[:, 2]) * torch.exp(tw)
    juice = j[:, 0] + (j[:, 1] - j[:, 0]) * torch.sigmoid((g - j[:, 2]) / j[:, 3]) - j[:, 4] * F.relu(g - j[:, 5]) / 1000 + tj
    brix = b[:, 0] + (b[:, 1] - b[:, 0]) * torch.sigmoid((g - b[:, 2]) / b[:, 3]) + tb
    acid = (a[:, 0] + (a[:, 1] - a[:, 0]) * torch.exp(-a[:, 2] * g / 1000)) * torch.exp(ta)
    rate = r[:, 0] + r[:, 1] * torch.sigmoid((g - r[:, 2]) / r[:, 3])
    H = torch.cumsum(rate, dim=1) - rate[:, :1]
    return {"weight_g": weight, "juice_frac": juice, "brix": brix, "acid": acid, "retention": torch.exp(-H * torch.exp(tr))}


class HybridNet(MaturationNet):
    RESIDUAL_SCALE = (0.02, 0.01, 0.2, 0.03)  # log weight, juice, Brix, log acid

    def __init__(self, *args, prior_sd: np.ndarray, cum_gdd_mean: float, cum_gdd_std: float, **kwargs):
        super().__init__(*args, n_out=8, **kwargs)  # 4 residuals + 4 log-variances per day
        H = self.cfg.hidden
        self.theta_head = nn.Linear(2 * H, 6)
        for layer in (self.theta_head, self.decoder[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("prior_sd", torch.as_tensor(prior_sd, dtype=torch.float32))
        self.cum_gdd_mean = float(cum_gdd_mean)
        self.cum_gdd_std = float(cum_gdd_std)

    def components(self, batch: dict) -> dict[str, torch.Tensor]:
        """Network outputs before the curves are built: Δθ, daily residuals, variances, scenario GDD."""
        out, ctx = self.backbone(batch)
        z = torch.tanh(self.theta_head(ctx))
        return {
            "z": z,
            "delta": 2.0 * self.prior_sd * z,
            "r": torch.tanh(out[..., :4]),
            "logvar": out[..., 4:8].clamp(-8.0, 4.0),
            "G": batch["daily"][..., CUM_GDD] * self.cum_gdd_std + self.cum_gdd_mean,
        }

    def assemble(self, params: torch.Tensor, theta: torch.Tensor, G: torch.Tensor, r: torch.Tensor):
        """Curves from B3 forms at plot parameters θ, plus the bounded daily residuals."""
        c = b3_curves_torch(params, theta, G)
        s = self.RESIDUAL_SCALE
        return {
            "weight_g": c["weight_g"] * torch.exp(s[0] * r[..., 0]),
            "juice_frac": (c["juice_frac"] + s[1] * r[..., 1]).clamp(0.05, 0.9),
            "brix": (c["brix"] + s[2] * r[..., 2]).clamp(min=0.5),
            "acid": (c["acid"] * torch.exp(s[3] * r[..., 3])).clamp(min=1e-3),
            "retention": c["retention"].clamp(max=1.0),
        }

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        comp = self.components(batch)
        curves = self.assemble(batch["b3_params"], batch["b3_theta"] + comp["delta"], comp["G"], comp["r"])
        return {
            **curves,
            "logvar": comp["logvar"],
            "delta_theta": comp["delta"],
            "correction_penalty": (comp["z"] ** 2).mean() + (comp["r"] ** 2).mean(),
        }
