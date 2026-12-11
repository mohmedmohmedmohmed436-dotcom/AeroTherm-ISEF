"""Saving and loading the trained model together with its 'model card' (what it is, how it was tested)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai.features import FeatureSpec

MODEL_FILE = "temperature_model.joblib"
CARD_FILE = "model_card.json"
STATUS_FILE = "training_status.json"
REPORT_FILE = "training_report.md"


def json_safe(obj):
    """json.dump default= hook for numpy values."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not serialisable: {type(obj)}")


def dump_json(path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, default=json_safe, allow_nan=False, ensure_ascii=False),
                          encoding="utf-8")


def _clean_nan(o):
    """json forbids NaN: replace by None recursively."""
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_model(model, card: dict, out_dir) -> None:
    import joblib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / MODEL_FILE)
    dump_json(out_dir / CARD_FILE, _clean_nan(card))


@dataclass
class ModelBundle:
    model: object
    card: dict
    spec: FeatureSpec
    directory: Path

    @property
    def status(self) -> str:                      # READY | EXPLORATORY | NOT_READY
        return str(self.card.get("status", "NOT_READY"))

    @property
    def data_source(self) -> str:                 # arduino | virtual
        return str(self.card.get("data_source", "arduino"))

    @property
    def description(self) -> str:
        if self.data_source == "virtual":
            return "VIRTUAL TEST MODEL - trained on fake data, not scientific evidence"
        if self.status == "READY":
            return "validated on held-out test data"
        return "EXPLORATORY - not validated, do not rely on it"

    def predict(self, features) -> float:
        x = np.asarray(features, float).reshape(1, -1)
        return float(self.model.predict(x)[0])


def load_bundle(model_dir) -> ModelBundle | None:
    """The saved model, or None if no model has been trained yet."""
    import joblib
    model_dir = Path(model_dir)
    mpath, cpath = model_dir / MODEL_FILE, model_dir / CARD_FILE
    if not (mpath.exists() and cpath.exists()):
        return None
    card = json.loads(cpath.read_text(encoding="utf-8"))
    return ModelBundle(joblib.load(mpath), card, FeatureSpec.from_dict(card.get("feature_spec", {})), model_dir)
