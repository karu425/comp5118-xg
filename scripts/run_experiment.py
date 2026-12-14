"""Run the feature comparison and calibrate on an independent set of matches."""

import argparse
from importlib.metadata import version
import json
from itertools import combinations
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from xg_project.calibration import calibrate_model
from xg_project.dataset import CORE_FEATURES, FREEZE_FRAME_FEATURES, GOALPOST_FEATURES, PASSING_FEATURES
from xg_project.logistic_model import build_logistic_model
from xg_project.preprocessing import build_preprocessor


SEED = 42
FEATURE_SETS = {
    "core": (False, False),
    "core_passing": (True, False),
    "core_freeze": (False, True),
    "core_freeze_passing": (True, True),
}
GRIDS = {
    "logistic": {"classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "xgboost": {
        "classifier__max_depth": [2, 3],
        "classifier__n_estimators": [100, 200],
    },
}
SPLITS = ("train", "calibration", "internal_test", "external_test")


def load_partitions(data_dir):
    manifest = json.loads((data_dir / "split_manifest.json").read_text())
    frames = {name: pd.read_csv(data_dir / f"{name}.csv") for name in SPLITS}
    for name, frame in frames.items():
        if frame[["shot_id", "match_id", "goal"]].isna().any().any():
            raise ValueError(f"{name}: missing shot ID, match ID, or label")
        if not frame["shot_id"].is_unique or set(frame["goal"]) != {0, 1}:
            raise ValueError(f"{name}: expected unique shots and both outcome classes")
        if set(frame["match_id"]) != set(manifest["partitions"][name]):
            raise ValueError(f"{name}: match IDs do not agree with the split manifest")
    for (a, first), (b, second) in combinations(frames.items(), 2):
        for key in ("shot_id", "match_id"):
            if not set(first[key]).isdisjoint(second[key]):
                raise ValueError(f"{a} and {b} share {key} values")
    return frames, manifest


def tune(family, use_passing, use_freeze, train, features, spatial_features=FREEZE_FRAME_FEATURES):
    if family == "logistic":
        model = build_logistic_model(
            use_passing=use_passing, use_freeze_frame=use_freeze, spatial_features=spatial_features,
        )
    else:
        from xgboost import XGBClassifier

        preprocessor = build_preprocessor(use_passing, use_freeze, spatial_features)
        # Keep numeric zeros explicit for the tree model.
        preprocessor.set_params(sparse_threshold=0)
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(
                random_state=SEED, n_jobs=2, learning_rate=0.05,
                tree_method="hist", eval_metric="logloss",
            )),
        ])
    search = GridSearchCV(
        model, GRIDS[family], scoring="neg_log_loss",
        cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED),
        error_score="raise", return_train_score=True,
    )
    search.fit(train[features], train["goal"], groups=train["match_id"])
    scores = search.cv_results_
    return search.best_estimator_, {
        "parameters": search.best_params_,
        "training_cv_log_loss": -search.best_score_,
        "cv_fit_fold_log_loss": -scores["mean_train_score"][search.best_index_],
        "cv_validation_fold_std": scores["std_test_score"][search.best_index_],
        "cv_grid_scores": [
            {
                "parameters": params,
                "fit_fold_log_loss": -fit,
                "validation_fold_log_loss": -validation,
            }
            for params, fit, validation in zip(
                scores["params"], scores["mean_train_score"], scores["mean_test_score"],
            )
        ],
    }


def evaluate(split, model, frame, probabilities):
    if len(probabilities) != len(frame):
        raise ValueError(f"{split}/{model}: probabilities do not match the shot count")
    if not (np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()):
        raise ValueError(f"{split}/{model}: probabilities must be finite and in [0, 1]")
    goals = frame["goal"]
    metrics = {
        "split": split, "model": model, "shots": len(frame), "goals": int(goals.sum()),
        "brier": brier_score_loss(goals, probabilities),
        "log_loss": log_loss(goals, probabilities, labels=[0, 1]),
        "roc_auc": roc_auc_score(goals, probabilities) if goals.nunique() == 2 else None,
    }
    subgroups = []
    for name, mask in {
        "cross": frame["pass_cross"].eq(True),
        "header": frame["body_part"].eq("Head"),
        "cutback": frame["pass_cutback"].eq(True),
    }.items():
        if mask.any():
            observed = goals[mask].mean()
            expected = probabilities[mask].mean()
            subgroups.append({
                "split": split, "model": model, "subgroup": name,
                "shots": int(mask.sum()), "goals": int(goals[mask].sum()),
                "mean_xg": expected, "goal_rate": observed, "gap": expected - observed,
            })
    bins = pd.DataFrame({
        "bin": np.minimum((10 * probabilities).astype(int), 9),
        "goal": goals, "xg": probabilities,
    }).groupby("bin").agg(shots=("goal", "size"), mean_xg=("xg", "mean"), goal_rate=("goal", "mean"))
    return metrics, subgroups, bins.assign(split=split, model=model).reset_index()


def paired_intervals(frame, first, second):
    """Estimate second minus first, resampling whole matches with replacement."""
    goals = frame["goal"].to_numpy()

    def shot_log_loss(p):
        p = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
        return -np.where(goals, np.log(p), np.log1p(-p))

    totals = pd.DataFrame({
        "match_id": frame["match_id"],
        "shots": 1,
        "brier": (second - goals) ** 2 - (first - goals) ** 2,
        "log_loss": shot_log_loss(second) - shot_log_loss(first),
    }).groupby("match_id").sum()
    draw = np.random.default_rng(SEED).integers(len(totals), size=(2000, len(totals)))
    counts = totals["shots"].to_numpy()[draw].sum(axis=1)
    for metric in ("brier", "log_loss"):
        delta = totals[metric].to_numpy()
        low, high = np.quantile(delta[draw].sum(axis=1) / counts, [0.025, 0.975])
        yield {"metric": metric, "delta": delta.sum() / len(frame), "low": low, "high": high}


def save_reliability_curves(bins, out, families):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for split in SPLITS[2:]:
        fig, axes = plt.subplots(
            1, len(families), figsize=(5 * len(families), 5),
            layout="constrained", sharey=True, squeeze=False,
        )
        for ax, family in zip(axes[0], families):
            ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
            for key, label in {
                f"{family}/core_freeze/platt": "Core + freeze frame, Platt",
                f"{family}/core_freeze_passing/raw": "Full, raw",
                f"{family}/core_freeze_passing/platt": "Full, Platt",
                "statsbomb": "StatsBomb",
            }.items():
                sample = bins[(bins["split"] == split) & (bins["model"] == key)]
                ax.plot(sample["mean_xg"], sample["goal_rate"], "o-", markersize=4, label=label)
            ax.set(xlim=(0, 1), ylim=(0, 1), title=family, xlabel="Mean predicted xG")
            ax.legend(fontsize=8)
        axes[0, 0].set_ylabel("Observed goal rate")
        fig.suptitle(split.replace("_", " ").title())
        fig.savefig(out / f"reliability_{split}.png", dpi=160)
        plt.close(fig)


def run(data_dir, out, families, spatial_features=FREEZE_FRAME_FEATURES):
    frames, manifest = load_partitions(data_dir)
    out.mkdir(parents=True, exist_ok=False)
    train, cal = frames["train"], frames["calibration"]
    predictions = {
        name: frames[name][["shot_id", "match_id", "goal", "statsbomb_xg"]].copy()
        for name in SPLITS[2:]
    }
    tuning = {}
    for family in families:
        for name, (use_passing, use_freeze) in FEATURE_SETS.items():
            key = f"{family}/{name}"
            features = CORE_FEATURES + (PASSING_FEATURES if use_passing else []) + (
                spatial_features if use_freeze else []
            )
            started = perf_counter()
            model, tuning[key] = tune(family, use_passing, use_freeze, train, features, spatial_features)
            tuning[key]["training_cv_and_refit_seconds"] = perf_counter() - started
            started = perf_counter()
            calibrated = calibrate_model(model, cal[features], cal["goal"])
            tuning[key]["calibration_seconds"] = perf_counter() - started
            tuning[key]["calibration_fit_sample_log_loss"] = {
                "raw": log_loss(cal["goal"], model.predict_proba(cal[features])[:, 1]),
                "platt": log_loss(cal["goal"], calibrated.predict_proba(cal[features])[:, 1]),
            }
            tuning[key]["features"] = features
            tuning[key]["classifier_settings"] = {
                param: "NaN" if isinstance(value, float) and np.isnan(value) else value
                for param, value in model.named_steps["classifier"].get_params().items()
            }
            inference = tuning[key]["test_inference_seconds"] = {}
            for split, output in predictions.items():
                test = frames[split][features]
                started = perf_counter()
                raw = model.predict_proba(test)[:, 1]
                raw_seconds = perf_counter() - started
                started = perf_counter()
                platt = calibrated.predict_proba(test)[:, 1]
                inference[split] = {"raw": raw_seconds, "platt": perf_counter() - started}
                output[f"{key}/raw"] = raw
                output[f"{key}/platt"] = platt
            joblib.dump(calibrated, out / f"{family}_{name}_platt.joblib")
            print(key, tuning[key]["parameters"], flush=True)

    metrics, subgroups, bins, intervals = [], [], [], []
    for split, output in predictions.items():
        frame = frames[split]
        output.to_csv(out / f"predictions_{split}.csv", index=False)
        methods = {
            f"{key}/{method}": output[f"{key}/{method}"].to_numpy()
            for key in tuning for method in ("raw", "platt")
        }
        provider = output["statsbomb_xg"].notna()
        if provider.any():
            methods["statsbomb"] = output.loc[provider, "statsbomb_xg"].to_numpy()
        for key, p in methods.items():
            rows = frame.loc[provider] if key == "statsbomb" else frame
            overall, subgroup, reliability = evaluate(split, key, rows, p)
            metrics.append(overall)
            subgroups.extend(subgroup)
            bins.append(reliability)
            if key != "statsbomb" and 0 < provider.sum() < len(frame):
                same_shots, _, _ = evaluate(split, key + "/provider_subset", frame.loc[provider], p[provider])
                metrics.append(same_shots)
        for family in families:
            full = f"{family}/core_freeze_passing"
            for label, a, b in (
                ("passing_after_freeze_raw", f"{family}/core_freeze/raw", f"{full}/raw"),
                ("passing_after_freeze_platt", f"{family}/core_freeze/platt", f"{full}/platt"),
                ("platt_on_full", f"{full}/raw", f"{full}/platt"),
            ):
                intervals.extend(
                    dict(result, split=split, family=family, comparison=label)
                    for result in paired_intervals(frame, methods[a], methods[b])
                )
    reliability = pd.concat(bins, ignore_index=True)
    for name, table in {
        "metrics": pd.DataFrame(metrics), "subgroups": pd.DataFrame(subgroups),
        "reliability": reliability, "paired_intervals": pd.DataFrame(intervals),
    }.items():
        table.to_csv(out / f"{name}.csv", index=False)
    save_reliability_curves(reliability, out, families)
    dependencies = ["joblib", "pandas", "numpy", "matplotlib", "scikit-learn"]
    if "xgboost" in families:
        dependencies.append("xgboost")
    (out / "metadata.json").write_text(json.dumps({
        "dataset": manifest,
        "counts": {name: {"shots": len(f), "goals": int(f["goal"].sum())} for name, f in frames.items()},
        "seed": SEED, "cv_folds": 5, "bootstrap_repetitions": 2000,
        "grids": {family: GRIDS[family] for family in families},
        "calibration": "Platt/sigmoid on the calibration partition", "spatial_features": spatial_features,
        "versions": {pkg: version(pkg) for pkg in dependencies},
        "python": platform.python_version(), "platform": platform.platform(), "models": tuning,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--families", nargs="+", choices=tuple(GRIDS), default=tuple(GRIDS))
    parser.add_argument("--goalpost-geometry", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.families,
        GOALPOST_FEATURES if args.goalpost_geometry else FREEZE_FRAME_FEATURES)
