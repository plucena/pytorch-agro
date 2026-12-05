"""What the home page shows about the model and the data, read from files only.

Nothing here loads the network or the full dataset: the model card comes from the JSON files in
the exported model folder, and the data summary reads two columns of plots.parquet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

MODEL_FILES = ("weights.pt", "model_config.json", "normalizer.json", "b3.json", "decision.json")


@dataclass
class ModelCard:
    name: str
    path: Path
    ok: bool
    error: str | None = None
    kind: str | None = None
    files: list[dict] = field(default_factory=list)
    best_val_regret: float | None = None
    safety_margin: float | None = None
    expected_value: dict | None = None
    git_commit: str | None = None
    source_checkpoint: str | None = None
    training_data: dict | None = None
    processor: dict | None = None
    architecture: dict | None = None

    @property
    def best_val_regret_pct(self) -> str:
        return "—" if self.best_val_regret is None else f"{100 * self.best_val_regret:.2f}%"


def load_model_card(model_dir: Path) -> ModelCard:
    model_dir = Path(model_dir)
    card = ModelCard(name=model_dir.name, path=model_dir, ok=False)
    missing = [f for f in MODEL_FILES if not (model_dir / f).exists()]
    if missing:
        card.error = f"model folder {model_dir} is missing: {', '.join(missing)}"
        return card
    try:
        config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
        decision = json.loads((model_dir / "decision.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        card.error = f"could not read the model files: {exc}"
        return card

    prov = decision.get("provenance", {})
    model = config.get("model", {})
    card.ok = True
    card.kind = config.get("kind")
    card.files = [{"name": f, "kb": (model_dir / f).stat().st_size / 1024} for f in MODEL_FILES]
    card.best_val_regret = prov.get("best_val_regret")
    card.safety_margin = decision.get("safety_margin")
    card.expected_value = decision.get("expected_value")
    card.git_commit = prov.get("git_commit")
    card.source_checkpoint = prov.get("checkpoint")
    card.training_data = prov.get("training_data")
    card.processor = prov.get("processor")
    card.architecture = {
        "hidden": model.get("hidden"),
        "tcn_dilations": model.get("tcn_dilations"),
        "decoder_hidden": model.get("decoder_hidden"),
        "season_days": config.get("season_days"),
    }
    return card


@dataclass
class DataSummary:
    path: Path
    ok: bool
    error: str | None = None
    plot_seasons: dict[str, int] = field(default_factory=dict)
    farms: int = 0
    crop_years: list[int] = field(default_factory=list)


def load_data_summary(data_dir: Path, splits: tuple[str, ...]) -> DataSummary:
    data_dir = Path(data_dir)
    summary = DataSummary(path=data_dir, ok=False)
    plots = data_dir / "plots.parquet"
    if not plots.exists():
        summary.error = f"{plots} not found: generate the data with `agro synth` and `agro prepare`"
        return summary
    table = pq.read_table(plots, columns=["split", "farm_id", "crop_year"]).to_pandas()
    rows = table[table["split"].isin(splits)]
    summary.ok = True
    summary.plot_seasons = {s: int((rows["split"] == s).sum()) for s in splits}
    summary.farms = int(rows["farm_id"].nunique())
    summary.crop_years = sorted(int(y) for y in rows["crop_year"].unique())
    return summary
