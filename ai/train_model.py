"""
Train the T1 forecaster: predict the combustion-chamber temperature 30 s ahead.

    python aerotherm.py train

Honest by design:
  * trains ONLY on real Arduino data (the virtual test data needs --virtual and is marked as such);
  * chronological split (oldest 60 % train / next 20 % validation / newest 20 % test), overlapping
    windows removed, nothing shuffled;
  * if there is too little data it says "NOT READY" and saves NO model (unless you force an
    exploratory run, which is marked EXPLORATORY);
  * a model only counts as READY if it beats the trivial guess "T1 will stay the same" on the test set.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402

import config                                                   # noqa: E402
from ai.features import (FeatureSpec, TARGET, build_windows, check_no_overlap,   # noqa: E402
                         split_chronological)
from ai.metrics import regression_metrics                       # noqa: E402
from ai.model_io import REPORT_FILE, STATUS_FILE, dump_json, save_model          # noqa: E402


@dataclass
class TrainResult:
    status: str                                   # READY | NOT_READY | EXPLORATORY
    reasons: list = field(default_factory=list)
    card: dict | None = None
    model: object = None
    saved: bool = False
    report: str = ""
    figure_path: str = ""


def _versions() -> dict:
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__}


def _data_summary(df: pd.DataFrame, windows: pd.DataFrame, spec: FeatureSpec) -> dict:
    return {
        "rows": int(len(df)), "sessions_in_file": int(df["session_id"].nunique()) if len(df) else 0,
        "labels": sorted(map(str, df["label"].unique())) if len(df) else [],
        "windows": int(len(windows)),
        "sessions_with_windows": sorted(map(str, windows["session_id"].unique())) if len(windows) else [],
        "rows_with_sensor_fault": int(((df["sensor1_status"] != "OK") | (df["sensor2_status"] != "OK")).sum()) if len(df) else 0,
        "horizon_s": spec.horizon_s,
    }


def _fingerprint(windows: pd.DataFrame, spec: FeatureSpec) -> str:
    cols = list(spec.feature_names) + [TARGET]
    h = pd.util.hash_pandas_object(windows[cols].round(4), index=False).to_numpy().tobytes()
    return hashlib.sha256(h).hexdigest()[:16]


def _write_status(out_dir: Path, result: TrainResult, extra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(out_dir / STATUS_FILE, {"status": result.status, "reasons": result.reasons,
                                      "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                      **extra})
    (out_dir / REPORT_FILE).write_text(result.report, encoding="utf-8")


def _fmt(m: dict) -> str:
    return f"MAE {m['MAE']:.2f}, RMSE {m['RMSE']:.2f}, R2 {m['R2']:.3f}, n={m['n']}"


def _render_report(status, reasons, info, card) -> str:
    lines = [f"# AeroTherm - T1 forecast training report\n", f"**Status: {status}**\n"]
    if info.get("data_source") == "virtual":
        lines.append("> VIRTUAL TEST DATA - the numbers below only prove the software works. They are not evidence.\n")
    if reasons:
        lines.append("## Why this status\n" + "\n".join(f"* {r}" for r in reasons) + "\n")
    lines.append("## Data\n" + "\n".join(f"* {k}: {v}" for k, v in info.items()) + "\n")
    if card:
        spec = card["feature_spec"]
        lines.append(f"## Model\nLinear regression predicting T1 at t+{spec['horizon_s']} s (degC).\n")
        lines.append("Input order and units (identical in training, live prediction and the Arduino export):\n")
        for i, (n, u) in enumerate(zip(card["feature_order"], card["feature_units"])):
            lines.append(f"{i}. `{n}` ({u})   coefficient = {card['coefficients'][i]:.6g}")
        lines.append(f"\nintercept = {card['intercept']:.6g}\n")
        lines.append("## Results (degC) - lower MAE/RMSE is better, R2 closer to 1 is better\n")
        lines.append("| set | model | baseline: T1 stays the same | baseline: straight-line extrapolation |\n|---|---|---|---|")
        for s in ("val", "test"):
            b = card["baselines"]
            lines.append(f"| {s} | {_fmt(card['metrics'][s])} | {_fmt(b['persistence'][s])} | {_fmt(b['linear_extrapolation'][s])} |")
        lines.append(f"| train | {_fmt(card['metrics']['train'])} | | |")
        t = card["baselines"]["decision_tree"]
        if t.get("max_depth"):
            lines.append(f"\nSmall decision tree (depth {t['max_depth']}) for comparison, test: {_fmt(t['test'])}.  "
                         f"A tree can follow curves a straight line cannot, but it needs far more memory than the "
                         f"5 numbers of the linear model, so only the linear model can be exported to an Arduino Uno.")
        lines.append(f"\nSkill versus 'T1 stays the same' on the test set: {card['skill_vs_persistence_test']:.1%} "
                     f"(needs >= {config.MIN_SKILL_VS_PERSISTENCE:.0%}).")
        if card["warnings"]:
            lines.append("\n## Warnings\n" + "\n".join(f"* {w}" for w in card["warnings"]))
    lines.append("\n## Reminder\nA prediction is only evidence once it has been compared with the temperature that "
                 "really followed.  See results/predictions_log.csv after a live run.\n")
    return "\n".join(lines)


def train_from_frame(df: pd.DataFrame, *, out_dir, graphs_dir=None, data_source: str = "arduino",
                     spec: FeatureSpec | None = None, force: bool = False, save: bool = True) -> TrainResult:
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor

    spec = spec or FeatureSpec()
    out_dir = Path(out_dir)
    windows = build_windows(df, spec)
    info = {"data_source": data_source, **_data_summary(df, windows, spec)}

    def finish(res: TrainResult, extra=None) -> TrainResult:
        res.report = _render_report(res.status, res.reasons, info, res.card)
        if save:
            _write_status(out_dir, res, {"data": info, **(extra or {})})
        return res

    if len(windows) < 3:
        return finish(TrainResult("NOT_READY", [
            f"Not enough consecutive, fault-free data to build even a few windows (need {spec.rate_samples + spec.horizon_samples + 1} "
            f"consecutive valid seconds in one recording)."]))

    split = split_chronological(windows)
    leak = check_no_overlap(split)
    if leak:
        raise RuntimeError("data leakage detected: " + "; ".join(leak))
    n_tr, n_va, n_te = len(split.train), len(split.val), len(split.test)
    info.update({"windows_train": n_tr, "windows_val": n_va, "windows_test": n_te})

    sessions_used = windows["session_id"].nunique()
    data_gate = []
    if sessions_used < config.MIN_SESSIONS:
        data_gate.append(f"only {sessions_used} recording session(s) with usable data; need at least {config.MIN_SESSIONS}")
    if n_tr < config.MIN_TRAIN_WINDOWS:
        data_gate.append(f"only {n_tr} training windows; need at least {config.MIN_TRAIN_WINDOWS}")
    if n_va < config.MIN_VAL_WINDOWS:
        data_gate.append(f"only {n_va} validation windows; need at least {config.MIN_VAL_WINDOWS}")
    if n_te < config.MIN_TEST_WINDOWS:
        data_gate.append(f"only {n_te} test windows; need at least {config.MIN_TEST_WINDOWS}")
    if n_tr and float(split.train[TARGET].std()) < config.MIN_TARGET_STD_C:
        data_gate.append(f"T1 hardly changes in the training data (std < {config.MIN_TARGET_STD_C} degC) - nothing to learn")
    if data_gate and not force:
        return finish(TrainResult("NOT_READY", ["Dataset not sufficient for reliable training: " + "; ".join(data_gate),
                                                "No model was trained or saved.  Collect more runs and try again."]))
    if min(n_tr, n_va, n_te) < 2:
        return finish(TrainResult("NOT_READY", ["Too few windows to train and test even an exploratory model."] + data_gate))

    names = list(spec.feature_names)
    xtr, ytr = split.train[names].to_numpy(), split.train[TARGET].to_numpy()
    xva, yva = split.val[names].to_numpy(), split.val[TARGET].to_numpy()
    xte, yte = split.test[names].to_numpy(), split.test[TARGET].to_numpy()

    lr = LinearRegression().fit(xtr, ytr)
    metrics = {"train": regression_metrics(ytr, lr.predict(xtr)), "val": regression_metrics(yva, lr.predict(xva)),
               "test": regression_metrics(yte, lr.predict(xte))}

    def persistence(x):
        return x[:, 0]

    def extrapolation(x):
        return x[:, 0] + spec.horizon_s * x[:, 2]

    baselines = {
        "persistence": {s: regression_metrics(y, persistence(x)) for s, x, y in (("val", xva, yva), ("test", xte, yte))},
        "linear_extrapolation": {s: regression_metrics(y, extrapolation(x)) for s, x, y in (("val", xva, yva), ("test", xte, yte))},
    }
    best_depth, best_val, tree = None, np.inf, None
    for depth in (2, 3, 4, 5, 6):
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20, random_state=0).fit(xtr, ytr)
        mae = regression_metrics(yva, t.predict(xva))["MAE"]
        if mae < best_val:
            best_depth, best_val, tree = depth, mae, t
    baselines["decision_tree"] = {"max_depth": best_depth, "val": regression_metrics(yva, tree.predict(xva)),
                                  "test": regression_metrics(yte, tree.predict(xte))}

    mae_p = baselines["persistence"]["test"]["MAE"]
    skill = 1.0 - metrics["test"]["MAE"] / mae_p if mae_p > 0 else float("nan")
    model_gate = []
    if not np.isfinite(skill) or skill < config.MIN_SKILL_VS_PERSISTENCE:
        model_gate.append(f"the model does not beat the trivial guess 'T1 stays the same' by {config.MIN_SKILL_VS_PERSISTENCE:.0%} "
                          f"on unseen data (skill = {skill:.1%})")

    warnings = []
    if split.train["cooling_state"].nunique() < 2:
        warnings.append("cooling_state never changes in the training data, so the model cannot learn what cooling does.")
    if split.test["session_id"].nunique() < 2:
        warnings.append("the test set comes from a single recording session; collect more runs for a stronger test.")
    if data_source == "virtual":
        warnings.append("trained on VIRTUAL test data - only proves the software works.")

    if not data_gate and not model_gate:
        status = "READY"
    else:
        status = "EXPLORATORY" if force else "NOT_READY"
    reasons = (["Dataset not sufficient: " + "; ".join(data_gate)] if data_gate else []) + \
              (["Model not good enough: " + "; ".join(model_gate)] if model_gate else [])

    card = {
        "schema": 1, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "status": status, "data_source": data_source, "model_type": "LinearRegression",
        "target": f"T1 at t+{spec.horizon_s} s (degC)",
        "feature_spec": spec.to_dict(), "feature_order": names, "feature_units": list(spec.feature_units),
        "coefficients": [float(c) for c in lr.coef_], "intercept": float(lr.intercept_),
        "split": {"method": "chronological, overlapping windows purged", "train_frac": config.TRAIN_FRAC,
                  "val_frac": config.VAL_FRAC, "train_cut": list(split.train_cut), "val_cut": list(split.val_cut),
                  "n_train": n_tr, "n_val": n_va, "n_test": n_te},
        "metrics": metrics, "baselines": baselines, "skill_vs_persistence_test": skill,
        "readiness": {"data_gate": data_gate, "model_gate": model_gate},
        "warnings": warnings, "data_summary": info, "data_fingerprint": _fingerprint(windows, spec),
        "library_versions": _versions(),
    }
    result = TrainResult(status, reasons, card, lr)

    if graphs_dir is not None:
        from analysis import plotting as P
        gd = Path(graphs_dir)
        gd.mkdir(parents=True, exist_ok=True)
        fig = P.fig_prediction_diagnostics(
            yte, lr.predict(xte), horizon_s=spec.horizon_s, y_baseline=persistence(xte),
            title=f"T1 forecast, {spec.horizon_s} s ahead - unseen test data"
                  + ("   [VIRTUAL TEST DATA]" if data_source == "virtual" else ""))
        result.figure_path = P.save_fig(fig, gd / "model_test_diagnostics.png")

    if status in ("READY", "EXPLORATORY") and save:
        save_model(lr, card, out_dir)
        result.saved = True
    return finish(result, {"skill_vs_persistence_test": skill})


def main(*, virtual: bool = False, force: bool = False) -> int:
    from analysis.data_io import NoDataError, load_measurements
    paths = config.paths_for(virtual)
    try:
        df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
    except NoDataError as exc:
        print(f"Cannot train: {exc}")
        return 2
    res = train_from_frame(df, out_dir=paths.models_dir, graphs_dir=paths.graphs_dir,
                           data_source=paths.source, force=force)
    print(res.report)
    print(f"\nSTATUS: {res.status}" + ("   (model saved)" if res.saved else "   (no model saved)"))
    if res.figure_path:
        print("figure:", res.figure_path)
    return 0 if res.status == "READY" else 3


if __name__ == "__main__":
    raise SystemExit(main())
