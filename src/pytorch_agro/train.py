"""Train MaturationNet and use it as a forecaster (ARCH.md §5.1-5.2, milestone 7)."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from pytorch_agro.config import ModelConfig, ProcessorConfig
from pytorch_agro.data.collate import collate_issues
from pytorch_agro.data.dataset import STATUS_CODE, IssueDataset, SyntheticTables, fit_normalizer
from pytorch_agro.data.normalize import Normalizer
from pytorch_agro.data.schema import DAILY_CHANNELS, SAMPLE_FEATURES, STATIC_CATEGORICAL
from pytorch_agro.decision.rule import CURVE_KEYS
from pytorch_agro.evaluate import tune_margin
from pytorch_agro.models.base import CurvePrediction
from pytorch_agro.models.curve_baseline import CurveBaseline
from pytorch_agro.models.hybrid import CUM_GDD, B3Augment, HybridNet
from pytorch_agro.models.maturation_net import MaturationNet, compute_loss

TENSOR_KEYS = (
    "static", "static_mask", "cats", "daily", "sample_x", "sample_mask", "sample_valid", "target_days",
    "target_values", "target_mask", "target_valid", "tau_day", "window_start", "t_star_day", "oracle_status",
    "fruits_per_ha_obs",
)  # fmt: skip


class IssueFrameDataset(Dataset):
    """Items for an arbitrary frame of issue dates (ps_id, tau_day[, oracle columns])."""

    def __init__(self, tables: SyntheticTables, issues: pd.DataFrame, normalizer: Normalizer, scenario="climatology"):
        self.tables = tables
        self.issues = issues.reset_index(drop=True)
        self.normalizer = normalizer
        self.scenario = scenario

    def __len__(self) -> int:
        return len(self.issues)

    def __getitem__(self, i: int) -> dict:
        row = self.issues.iloc[i]
        item = self.tables.item(row["ps_id"], int(row["tau_day"]), self.scenario, self.normalizer)
        item["t_star_day"] = int(row.get("t_star_day", -1))
        item["oracle_status"] = STATUS_CODE.get(row.get("oracle_status"), 2)
        item["j_star"] = float(row.get("j_star", np.nan))
        return item


def _to(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


class MaturationNetForecaster:
    """kind="net": MaturationNet on its own. kind="hybrid": the network corrects B3 (milestone 7b)."""

    def __init__(
        self,
        cfg: ModelConfig,
        processor: ProcessorConfig,
        log: Callable[[str], None] = print,
        val_max_plot_seasons: int | None = 300,
        kind: str = "net",
    ):
        if kind not in ("net", "hybrid"):
            raise ValueError(kind)
        self.kind = kind
        self.name = "maturation_net" if kind == "net" else "hybrid_net"
        self.b3 = None
        self._b3_cache: dict = {}
        self.cfg = cfg
        self.processor = processor
        self.log = log
        self.val_max_plot_seasons = val_max_plot_seasons
        self.model: MaturationNet | None = None
        self.normalizer: Normalizer | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ setup

    def _build(self, tables: SyntheticTables) -> None:
        norm_path = Path(tables.root) / "normalizer.json"
        self.normalizer = Normalizer.load(norm_path) if norm_path.exists() else fit_normalizer(tables)
        self.season_days = tables.season_days
        if self.kind == "hybrid" and self.b3 is None:
            t0 = time.time()
            self.b3 = CurveBaseline().fit(tables)
            self.log(f"fitted B3 on train in {time.time() - t0:.0f} s")
        self.model = self._new_model()
        train = tables.plots[tables.plots["split"] == "train"]
        self.default_fruits_ = float((train["trees_per_ha"] * train["crop_load_fruits_per_tree"]).median())

    def _new_model(self) -> MaturationNet:
        n = self.normalizer
        args = dict(
            n_static=len(n.static_mean),
            vocab_sizes=[len(n.vocab[c]) for c in STATIC_CATEGORICAL],
            n_daily=len(DAILY_CHANNELS),
            n_sample_features=len(SAMPLE_FEATURES),
            season_days=self.season_days,
            cfg=self.cfg,
        )
        if self.kind == "net":
            return MaturationNet(**args)
        return HybridNet(**args, prior_sd=self.b3.prior_sd_, cum_gdd_mean=float(n.daily_mean[CUM_GDD]),
                         cum_gdd_std=float(n.daily_std[CUM_GDD]))  # fmt: skip

    def _wrap(self, dataset, tables):
        return B3Augment(dataset, self.b3, tables, self._b3_cache) if self.kind == "hybrid" else dataset

    @property
    def device(self) -> torch.device:
        return torch.device(self.cfg.device)

    # ------------------------------------------------------------------ training

    def fit(self, tables: SyntheticTables) -> MaturationNetForecaster:
        if self.model is not None and getattr(self, "fitted_", False):
            return self  # loaded from a checkpoint
        torch.manual_seed(self.cfg.seed)
        self._build(tables)
        model = self.model.to(self.device)
        target_std = torch.tensor(self.normalizer.sample_std[:4], dtype=torch.float32, device=self.device)

        train_ds = self._wrap(IssueDataset(tables, "train", self.normalizer, mode="random_issue",
                                           scenario="random", seed=self.cfg.seed), tables)  # fmt: skip
        loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, collate_fn=collate_issues,
                            generator=torch.Generator().manual_seed(self.cfg.seed))  # fmt: skip
        opt = torch.optim.AdamW(model.parameters(), lr=self.cfg.learning_rate, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.max_epochs)
        val_issues = self._val_issues(tables)

        best = (np.inf, None, 0.0)
        bad = 0
        if self.kind == "hybrid":  # the untrained hybrid is exactly B3: never return anything worse on val
            regret, margin = self._val_regret(tables, val_issues)
            best = (regret, copy.deepcopy(model.state_dict()), margin)
            self.history.append({"epoch": 0, "val_regret": regret, "val_margin": margin})
            self.log(f"epoch=0 (B3) val_regret={regret:.4f} val_margin={margin}")
        for epoch in range(self.cfg.max_epochs):
            t0 = time.time()
            train_ds.set_epoch(epoch)
            model.train()
            sums: dict[str, float] = {}
            for batch in loader:
                batch = _to(batch, self.device)
                curves = model(batch)
                losses = compute_loss(curves, batch, target_std, self.processor, self.cfg, model.log_sigma_count)
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                opt.step()
                for k, v in losses.items():
                    sums[k] = sums.get(k, 0.0) + float(v.detach())
            sched.step()
            row = {"epoch": epoch + 1, **{k: v / len(loader) for k, v in sums.items()}, "seconds": time.time() - t0}

            if (epoch + 1) % self.cfg.eval_every == 0 or epoch + 1 == self.cfg.max_epochs:
                regret, margin = self._val_regret(tables, val_issues)
                row.update({"val_regret": regret, "val_margin": margin})
                if regret < best[0] - 1e-4:
                    best = (regret, copy.deepcopy(model.state_dict()), margin)
                    bad = 0
                else:
                    bad += 1
            self.history.append(row)
            self.log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
            if bad >= self.cfg.patience:
                self.log(f"early stop after epoch {epoch + 1}")
                break

        if best[1] is not None:
            model.load_state_dict(best[1])
        self.best_val_regret_, self.val_margin_ = best[0], best[2]
        self.fitted_ = True
        return self

    def _val_issues(self, tables: SyntheticTables) -> pd.DataFrame:
        val = tables.issues[tables.issues["split"] == "val"]
        if self.val_max_plot_seasons:
            ps = val["ps_id"].drop_duplicates()
            keep = ps.sample(min(len(ps), self.val_max_plot_seasons), random_state=self.cfg.seed)
            val = val[val["ps_id"].isin(keep)]
        return val.reset_index(drop=True)

    def _val_regret(self, tables: SyntheticTables, issues: pd.DataFrame) -> tuple[float, float]:
        pred = self.predict(tables, issues)
        margin, grid = tune_margin(tables, issues, pred, self.processor)
        return float(grid.loc[grid["margin"] == margin, "regret_mean"].iloc[0]), margin

    # ------------------------------------------------------------------ prediction

    @torch.no_grad()
    def predict(self, tables: SyntheticTables, issues: pd.DataFrame, scenario="climatology") -> CurvePrediction:
        if self.model is None:
            raise RuntimeError("fit or load the model first")
        model = self.model.to(self.device).eval()
        days = tables.curves.days if tables.curves is not None else np.arange(100, tables.season_days + 1)
        n = len(issues)
        out = {k: np.empty((n, len(days)), dtype=np.float32) for k in CURVE_KEYS}
        fruits = np.empty(n)
        dataset = self._wrap(IssueFrameDataset(tables, issues, self.normalizer, scenario), tables)
        loader = DataLoader(dataset, batch_size=256, collate_fn=collate_issues)
        pos = 0
        for batch in loader:
            b = len(batch["ps_id"])
            curves = model(_to(batch, self.device))
            for k in CURVE_KEYS:
                out[k][pos : pos + b] = curves[k][:, days].cpu().numpy()
            f = batch["fruits_per_ha_obs"].numpy()
            fruits[pos : pos + b] = np.where(np.isnan(f), self.default_fruits_, f)
            pos += b
        return CurvePrediction(days=days, curves=out, fruits_per_ha=fruits)

    # ------------------------------------------------------------------ persistence

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "model_config": self.cfg.model_dump(mode="json"),
                "normalizer": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.normalizer.__dict__.items()},
                "season_days": self.season_days,
                "kind": self.kind,
                "b3": self.b3,
                "default_fruits": self.default_fruits_,
                "best_val_regret": getattr(self, "best_val_regret_", None),
                "val_margin": getattr(self, "val_margin_", None),
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, processor: ProcessorConfig, log: Callable[[str], None] = print) -> MaturationNetForecaster:
        """Load an export folder (pickle-free, see export.py) or a training checkpoint `model.pt` (a pickle)."""
        if Path(path).is_dir():
            from pytorch_agro.export import load_model

            return load_model(Path(path), processor, log=log)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ModelConfig.model_validate(ckpt["model_config"])
        self = cls(cfg, processor, log=log, kind=ckpt.get("kind", "net"))
        self.b3 = ckpt.get("b3")
        raw = ckpt["normalizer"]
        arrays = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items() if k.endswith(("_mean", "_std"))}
        self.normalizer = Normalizer(**arrays, vocab=raw["vocab"], fitted_on=raw["fitted_on"])
        self.season_days = ckpt["season_days"]
        self.model = self._new_model()
        self.model.load_state_dict(ckpt["state_dict"])
        self.default_fruits_ = ckpt["default_fruits"]
        self.best_val_regret_ = ckpt["best_val_regret"]
        self.val_margin_ = ckpt["val_margin"]
        self.history = ckpt["history"]
        self.fitted_ = True
        return self


def history_frame(forecaster: MaturationNetForecaster) -> pd.DataFrame:
    return pd.DataFrame(forecaster.history)

