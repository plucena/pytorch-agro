"""MaturationNet (ARCH.md §5.1-5.2).

static features ─► embeddings + MLP ──────────────┐
samples available at τ ─► DeepSets encoder ───────┴─► context c ─► FiLM
daily channels (observed to τ, then scenario) ─► causal TCN ─► per-day features ─┘
per-day features + time embedding + c ─► decoder ─► curves for every day since bloom

Curve shapes are built in:
- weight = cumulative growth (can only rise) × dehydration (starts at 1, can only fall)
- retention = survival from non-negative daily hazards (starts at 1, can only fall)
- acidity in log space; juice and Brix bounded to physical ranges
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from pytorch_agro.config import ModelConfig, ProcessorConfig

QUALITY = ("weight_g", "juice_frac", "brix", "acid")  # first four TARGET_VALUES / SAMPLE_VALUES
COUNT_INDEX = 4  # fruit_count_mean in TARGET_VALUES


class CausalBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(channels)  # per day: normalizing over time would break causality
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, D)
        y = self.conv(F.pad(x, (self.pad, 0)))
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.gelu(y))


def _mlp(i: int, h: int, o: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, o))


class MaturationNet(nn.Module):
    def __init__(
        self,
        n_static: int,
        vocab_sizes: list[int],
        n_daily: int,
        n_sample_features: int,
        season_days: int,
        cfg: ModelConfig,
        n_out: int = 10,
    ):
        super().__init__()
        H = cfg.hidden
        self.season_days = season_days
        self.cfg = cfg
        self.embeddings = nn.ModuleList(nn.Embedding(v, cfg.embedding_dim) for v in vocab_sizes)
        self.static_mlp = _mlp(2 * n_static + len(vocab_sizes) * cfg.embedding_dim, H, H, cfg.dropout)

        n_mask = n_sample_features - 1
        self.sample_mlp = _mlp(n_sample_features + n_mask, H, H, cfg.dropout)
        self.sample_out = nn.Linear(2 * H + 1, H)

        self.context = _mlp(2 * H, H, 2 * H, cfg.dropout)  # -> FiLM gamma, beta
        self.daily_in = nn.Conv1d(n_daily, H, 1)
        self.tcn = nn.ModuleList(CausalBlock(H, cfg.tcn_kernel, d, cfg.dropout) for d in cfg.tcn_dilations)

        n_time = 2 * cfg.time_frequencies
        self.register_buffer("freqs", (2.0 ** torch.arange(cfg.time_frequencies)) * math.pi, persistent=False)
        self.decoder = _mlp(H + n_time + H, cfg.decoder_hidden, n_out, cfg.dropout)
        if n_out == 10:
            # start the free outputs near typical values (juice ~0.45, Brix ~9, acid ~1.2)
            with torch.no_grad():
                self.decoder[-1].bias.copy_(torch.tensor([0.0, -6.0, -4.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0]))
        self.log_sigma_count = nn.Parameter(torch.tensor(-2.0))

    # ------------------------------------------------------------------ forward

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        out, _ = self.backbone(batch)
        return self._curves(out)

    def backbone(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-day decoder outputs (B, D, n_out) and the season context (B, 2H) = [static, samples]."""
        static = batch["static"]
        emb = [e(batch["cats"][:, i]) for i, e in enumerate(self.embeddings)]
        h_static = self.static_mlp(torch.cat([static, batch["static_mask"].float(), *emb], dim=-1))

        sx = batch["sample_x"]
        valid = batch["sample_valid"].unsqueeze(-1).float()
        h = self.sample_mlp(torch.cat([sx, batch["sample_mask"].float()], dim=-1)) * valid
        n = valid.sum(1)
        mean = h.sum(1) / n.clamp(min=1.0)
        mx = (h + (valid - 1.0) * 1e4).amax(1) * (n > 0).float()
        h_obs = self.sample_out(torch.cat([mean, mx, torch.log1p(n)], dim=-1))

        gamma, beta = self.context(torch.cat([h_static, h_obs], dim=-1)).chunk(2, dim=-1)
        x = self.daily_in(batch["daily"].transpose(1, 2))
        for block in self.tcn:
            x = block(x)
        e = x.transpose(1, 2) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)  # (B, D, H)

        B, D, _ = e.shape
        t = torch.arange(D, device=e.device, dtype=e.dtype) / self.season_days
        ang = t[:, None] * self.freqs[None, :]
        time = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).expand(B, D, -1)
        ctx = h_obs.unsqueeze(1).expand(B, D, -1)
        out = self.decoder(torch.cat([e, time, ctx], dim=-1))  # (B, D, n_out)
        return out, torch.cat([h_static, h_obs], dim=-1)

    @staticmethod
    def _cum_exclusive(x: torch.Tensor) -> torch.Tensor:
        c = torch.cumsum(x, dim=1)
        return c - x[:, :1]

    def _curves(self, out: torch.Tensor) -> dict[str, torch.Tensor]:
        growth = torch.cumsum(F.softplus(out[..., 0]) * 0.5, dim=1)
        dehydration = torch.exp(-self._cum_exclusive(F.softplus(out[..., 1]) * 0.01))
        hazard = F.softplus(out[..., 2]) * 0.01
        return {
            "weight_g": growth * dehydration,
            "retention": torch.exp(-self._cum_exclusive(hazard)),
            "juice_frac": 0.1 + 0.7 * torch.sigmoid(out[..., 3]),
            "brix": 3.0 + 13.0 * torch.sigmoid(out[..., 4]),
            "acid": torch.exp(out[..., 5].clamp(-4.0, 2.5)),
            "logvar": out[..., 6:10].clamp(-8.0, 4.0),  # per quality target, standardized units
        }


# ---------------------------------------------------------------------- losses


def _gather(curve: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
    return torch.gather(curve, 1, days.clamp(0, curve.shape[1] - 1))


def soft_decision(
    curves: dict[str, torch.Tensor],
    window_start: torch.Tensor,
    processor: ProcessorConfig,
    cfg: ModelConfig,
) -> torch.Tensor:
    """Differentiable version of the harvest rule: expected day under softmax(log J + log feasibility)."""
    D = curves["juice_frac"].shape[1]
    days = torch.arange(D, device=window_start.device)
    log_j = torch.log(curves["retention"] + 1e-6) + torch.log(curves["weight_g"] + 1e-3) + torch.log(curves["juice_frac"])
    if processor.objective == "solids":
        log_j = log_j + torch.log(curves["brix"])
    ratio = curves["brix"] / curves["acid"]
    log_f = (
        F.logsigmoid((ratio - processor.ratio_min) / cfg.soft_ratio_scale)
        + F.logsigmoid((processor.ratio_max - ratio) / cfg.soft_ratio_scale)
        + F.logsigmoid((curves["juice_frac"] - processor.juice_min) / cfg.soft_juice_scale)
        + F.logsigmoid((curves["brix"] - processor.brix_min) / cfg.soft_brix_scale)
    )
    in_window = (days[None, :] >= window_start[:, None]) & (days[None, :] <= processor.season_end_days)
    score = torch.where(in_window, (log_j + log_f) / cfg.soft_rule_temperature, torch.full_like(log_j, -1e9))
    p = torch.softmax(score, dim=1)
    return (p * days[None, :].to(p.dtype)).sum(1)


def compute_loss(
    curves: dict[str, torch.Tensor],
    batch: dict,
    target_std: torch.Tensor,
    processor: ProcessorConfig,
    cfg: ModelConfig,
    log_sigma_count: torch.Tensor,
) -> dict[str, torch.Tensor]:
    days = batch["target_days"]
    valid = batch["target_valid"]
    y = batch["target_values"]
    m = batch["target_mask"] & valid.unsqueeze(-1)

    # Gaussian NLL on quality samples, in standardized units
    nll = []
    for i, k in enumerate(QUALITY):
        mu = _gather(curves[k], days)
        lv = _gather(curves["logvar"][..., i], days)
        z = (y[..., i] - mu) / target_std[i]
        term = 0.5 * (lv + z**2 * torch.exp(-lv))
        mi = m[..., i].float()
        nll.append((term * mi).sum() / mi.sum().clamp(min=1.0))
    loss_quality = torch.stack(nll).sum()

    # fruit counts: log(count_k / first count) against log(retention_k / retention_first)
    cm = m[..., COUNT_INDEX] & (y[..., COUNT_INDEX] > 0)
    first = torch.argmax(cm.int(), dim=1, keepdim=True)
    log_c = torch.log(y[..., COUNT_INDEX].clamp(min=1e-3))
    log_r = torch.log(_gather(curves["retention"], days) + 1e-6)
    obs = log_c - torch.gather(log_c, 1, first)
    pred = log_r - torch.gather(log_r, 1, first)
    use = cm & (torch.arange(cm.shape[1], device=cm.device)[None, :] != first)
    sig2 = torch.exp(2 * log_sigma_count)
    term = 0.5 * (2 * log_sigma_count + (obs - pred) ** 2 / sig2)
    loss_count = (term * use.float()).sum() / use.float().sum().clamp(min=1.0)

    # soft harvest rule against the oracle (feasible issue dates only)
    feasible = batch["oracle_status"] == 0
    t_soft = soft_decision(curves, batch["window_start"], processor, cfg)
    err = (t_soft - batch["t_star_day"].to(t_soft.dtype)) / cfg.date_huber_days
    huber = F.huber_loss(err, torch.zeros_like(err), reduction="none", delta=1.0)
    loss_date = (huber * feasible.float()).sum() / feasible.float().sum().clamp(min=1.0)

    # smoothness of the free curves
    smooth = sum(
        (torch.diff(c, n=2, dim=1) ** 2).mean()
        for c in (curves["juice_frac"] * 10, curves["brix"], torch.log(curves["acid"]) * 5)
    )

    total = loss_quality + cfg.lambda_count * loss_count + cfg.lambda_date * loss_date + cfg.lambda_smooth * smooth
    if "correction_penalty" in curves:  # hybrid: stay close to B3 unless the data says otherwise
        total = total + cfg.lambda_correction * curves["correction_penalty"]
    return {
        "total": total,
        "quality": loss_quality.detach(),
        "count": loss_count.detach(),
        "date": loss_date.detach(),
        "smooth": smooth.detach(),
        "date_mae": ((t_soft - batch["t_star_day"]).abs() * feasible).sum().detach() / feasible.sum().clamp(min=1),
    }
