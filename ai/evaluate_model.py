"""
Re-evaluate a saved model on data it has never seen.

The model card stores where the chronological cut points were.  Everything AFTER the validation cut
is test data - so rows recorded after training (new runs) count as fresh, unseen data.

    python aerotherm.py evaluate
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                              # noqa: E402

import config                                                   # noqa: E402
from ai.features import TARGET, build_windows, split_by_cuts    # noqa: E402
from ai.metrics import regression_metrics                       # noqa: E402
from ai.model_io import ModelBundle, load_bundle                # noqa: E402


def evaluate(df, bundle: ModelBundle, *, graphs_dir=None) -> dict:
    spec = bundle.spec
    windows = build_windows(df, spec)
    cuts = bundle.card["split"]
    split = split_by_cuts(windows, tuple(cuts["train_cut"]), tuple(cuts["val_cut"]))
    test = split.test
    if len(test) < 2:
        return {"ok": False, "message": "No unseen data after the validation cut yet - record more runs."}
    names = list(spec.feature_names)
    x, y = test[names].to_numpy(), test[TARGET].to_numpy()
    pred = bundle.model.predict(x)
    m = regression_metrics(y, pred)
    base = regression_metrics(y, x[:, 0])
    skill = 1.0 - m["MAE"] / base["MAE"] if base["MAE"] > 0 else float("nan")
    out = {"ok": True, "n_test_windows": int(len(test)), "sessions": sorted(map(str, test["session_id"].unique())),
           "model": m, "baseline_persistence": base, "skill_vs_persistence": skill,
           "status": bundle.status, "description": bundle.description, "figure": ""}
    if graphs_dir is not None:
        from analysis import plotting as P
        gd = Path(graphs_dir)
        gd.mkdir(parents=True, exist_ok=True)
        fig = P.fig_prediction_diagnostics(y, pred, horizon_s=spec.horizon_s, y_baseline=x[:, 0],
                                           title=f"Re-evaluation on unseen data ({len(test)} windows)"
                                                 + ("   [VIRTUAL TEST DATA]" if bundle.data_source == "virtual" else ""))
        out["figure"] = P.save_fig(fig, gd / "model_evaluation.png")
    return out


def main(*, virtual: bool = False) -> int:
    from analysis.data_io import NoDataError, load_measurements
    paths = config.paths_for(virtual)
    bundle = load_bundle(paths.models_dir)
    if bundle is None:
        print(f"No trained model in {paths.models_dir}.  Run:  python aerotherm.py train")
        return 2
    try:
        df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
    except NoDataError as exc:
        print(exc)
        return 2
    r = evaluate(df, bundle, graphs_dir=paths.graphs_dir)
    if not r["ok"]:
        print(r["message"])
        return 3
    print(f"Model: {bundle.description}")
    print(f"Unseen test windows: {r['n_test_windows']} from sessions {', '.join(r['sessions'])}")
    m, b = r["model"], r["baseline_persistence"]
    print(f"  model                   MAE {m['MAE']:.2f}  RMSE {m['RMSE']:.2f}  R2 {m['R2']:.3f}  (degC)")
    print(f"  'T1 stays the same'     MAE {b['MAE']:.2f}  RMSE {b['RMSE']:.2f}  R2 {b['R2']:.3f}")
    print(f"  skill vs that baseline: {r['skill_vs_persistence']:.1%}")
    if r["figure"]:
        print("figure:", r["figure"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
