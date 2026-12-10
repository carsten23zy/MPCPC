"""A trained model on disk: model/runs/<name>/ with the thermal model, normalisation, wall-power
model and the training report. The controller and the simulator load it from here."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .data import Norm, Signals, load_signals
from .power import WallModel
from .thermal import ThermalModel

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "model" / "runs"


def new_model(sig: Signals, residual: bool, norm: Norm | None = None, substeps: int = 5,
              bounded: bool = False) -> ThermalModel:
    return ThermalModel(tuple(sig.fans[n].rpm_max for n in ("chassis", "cpu", "gpu")), sig.sensor_tau_s,
                        residual=residual, period_s=sig.period_s, substeps=substeps, norm=norm, bounded=bounded)


def clone_model(bundle: "Bundle", substeps: int | None = None) -> ThermalModel:
    """A fresh model of the same structure as the bundle's (weights not copied)."""
    m = bundle.model
    return new_model(bundle.sig, m.res is not None, bundle.norm, substeps=substeps or m.substeps,
                     bounded=m.rc.bounded)


@dataclass
class Bundle:
    model: ThermalModel
    norm: Norm
    wall: WallModel
    sig: Signals
    meta: dict
    path: Path

    def save(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.path / "thermal.pt")
        (self.path / "norm.json").write_text(json.dumps(self.norm.to_dict(), indent=2), encoding="utf-8")
        self.wall.save(self.path / "wall.json")
        (self.path / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")


def load_bundle(path: str | Path, sig: Signals | None = None) -> Bundle:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = RUNS / p
    sig = sig or load_signals()
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    if meta.get("amb_columns"):            # the ambient reference the model was fitted with
        sig.columns["t_amb"] = list(meta["amb_columns"])
    norm = Norm.from_dict(json.loads((p / "norm.json").read_text(encoding="utf-8")))
    m = new_model(sig, bool(meta.get("residual")), norm, int(meta.get("substeps", 5)), bool(meta.get("bounded")))
    m.load_state_dict(torch.load(p / "thermal.pt", weights_only=True))
    m.eval()
    return Bundle(m, norm, WallModel.load(p / "wall.json"), sig, meta, p)
