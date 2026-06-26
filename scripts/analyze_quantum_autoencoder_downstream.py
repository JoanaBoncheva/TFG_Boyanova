"""Downstream classifiers for quantum autoencoder features.

The script consumes outputs from ``train_grouped_quantum_autoencoder.py`` and
fits small classical classifiers on latent embeddings plus reconstruction-error
features. It is deliberately validation-first: hyperparameters and thresholds are
selected on val only; test is evaluated only with ``--allow-test``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_quantum_autoencoder_downstream"
SPLITS = ("train", "val", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ae-run",
        action="append",
        default=[],
        help="AE run as label:path. Can be passed multiple times, e.g. base:/path class0:/path.",
    )
    parser.add_argument("--densenet-predictions", type=Path, default=None, help="Optional frozen DenseNet predictions CSV.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--max-embedding-components", type=int, default=32)
    parser.add_argument("--threshold-grid", default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90")
    parser.add_argument("--selection-model", choices=("any", "logreg", "svm_linear", "svm_rbf", "mlp"), default="any", help="Restrict validation selection to one downstream family; default keeps previous behavior.")
    parser.add_argument("--selection-order", default="val_f1,val_mcc,val_pr_auc", help="Comma-separated validation metrics for model/threshold ranking, e.g. val_roc_auc,val_f1,val_mcc.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(float(value)) else float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def safe_tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_")


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = safe_tag(args.tag) if args.tag else "qae_downstream"
    return args.output_root / f"{stamp}_{tag}"


@dataclass
class AERun:
    label: str
    path: Path
    errors: pd.DataFrame
    embeddings: dict[str, np.ndarray]
    metadata: dict[str, pd.DataFrame]


def parse_ae_run(value: str) -> tuple[str, Path]:
    if ":" not in value:
        path = Path(value)
        return path.name, path
    label, raw_path = value.split(":", 1)
    return safe_tag(label), Path(raw_path)


def load_ae_run(value: str, allow_test: bool) -> AERun:
    label, run_path = parse_ae_run(value)
    if not run_path.exists():
        raise FileNotFoundError(f"AE run not found: {run_path}")
    errors_path = run_path / "reconstruction_errors_all_splits.csv"
    if not errors_path.exists():
        raise FileNotFoundError(f"Missing reconstruction errors: {errors_path}")
    errors = pd.read_csv(errors_path)
    if not allow_test:
        errors = errors[errors["split"].astype(str).str.lower() != "test"].copy()
    required = {"row_id", "split", "label", "mse", "mae", "rmse"}
    missing = sorted(required.difference(errors.columns))
    if missing:
        raise ValueError(f"{errors_path} missing columns: {missing}")
    embeddings: dict[str, np.ndarray] = {}
    metadata: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        if split == "test" and not allow_test:
            continue
        npz = run_path / f"embeddings_{split}.npz"
        meta = run_path / f"embeddings_{split}_metadata.csv"
        if not npz.exists() or not meta.exists():
            continue
        arr = np.load(npz)["embeddings"].astype(np.float32)
        df = pd.read_csv(meta)
        if len(df) != arr.shape[0]:
            raise ValueError(f"Embedding metadata length mismatch for {label}/{split}: {len(df)} vs {arr.shape[0]}")
        embeddings[split] = arr
        metadata[split] = df
    return AERun(label, run_path, errors.reset_index(drop=True), embeddings, metadata)


def base_index_from_runs(runs: list[AERun], allow_test: bool) -> pd.DataFrame:
    first = runs[0].errors.copy()
    cols = ["row_id", "split", "label", "group_id", "ref", "filename", "quantum_path"]
    available = [c for c in cols if c in first.columns]
    base = first[available].drop_duplicates("row_id").copy()
    if not allow_test:
        base = base[base["split"].astype(str).str.lower() != "test"].copy()
    for run in runs[1:]:
        ids = set(run.errors["row_id"].astype(str))
        missing = sorted(set(base["row_id"].astype(str)).difference(ids))
        if missing:
            raise ValueError(f"AE run {run.label} missing {len(missing)} row_ids. Examples: {missing[:5]}")
    return base.reset_index(drop=True)


def errors_for_run(run: AERun, base: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in run.errors.columns if c in {"row_id", "mse", "mae", "rmse"} or c.startswith("mse_ch") or c.startswith("mae_ch")]
    tmp = run.errors[cols].drop_duplicates("row_id").copy()
    tmp = base[["row_id"]].merge(tmp, on="row_id", how="left", validate="one_to_one")
    if tmp.isna().any().any():
        missing = tmp[tmp.isna().any(axis=1)]["row_id"].head().tolist()
        raise ValueError(f"Missing AE errors for {run.label}: {missing}")
    renamed = {c: f"{run.label}__{c}" for c in tmp.columns if c != "row_id"}
    return tmp.rename(columns=renamed)


def embeddings_for_run(run: AERun, base: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    by_id: dict[str, np.ndarray] = {}
    for split, arr in run.embeddings.items():
        meta = run.metadata[split]
        for idx, row in meta.iterrows():
            by_id[str(row["row_id"])] = arr[idx]
    missing = [rid for rid in base["row_id"].astype(str) if rid not in by_id]
    if missing:
        raise ValueError(f"Missing embeddings for {run.label}: {missing[:5]}")
    matrix = np.stack([by_id[str(rid)] for rid in base["row_id"]], axis=0).astype(np.float32)
    names = [f"{run.label}__emb_{i}" for i in range(matrix.shape[1])]
    return matrix, names


def load_densenet_features(path: Path | None, base: pd.DataFrame, allow_test: bool) -> pd.DataFrame | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path).copy()
    if not allow_test:
        split_col = "split" if "split" in df.columns else "split_eval"
        df = df[df[split_col].astype(str).str.lower() != "test"].copy()
    # Best-effort row_id reconstruction. Prefer exact row_id if present.
    if "row_id" not in df.columns:
        if "quantum_path" in df.columns:
            df["row_id"] = df.apply(lambda r: f"{r.get('split', r.get('split_eval', ''))}|{r.get('ref', r.get('filename', ''))}|{Path(str(r.get('quantum_path'))).name}", axis=1)
        elif "ref" in df.columns:
            df["row_id"] = df.apply(lambda r: f"{r.get('split', r.get('split_eval', ''))}|{r.get('ref')}|", axis=1)
        else:
            return None
    prob_cols = [c for c in df.columns if c in {"probability", "prob", "y_prob", "prob_positive", "logit", "logit_positive"}]
    if not prob_cols:
        return None
    keep = ["row_id"] + prob_cols
    tmp = df[keep].drop_duplicates("row_id").copy()
    tmp = base[["row_id"]].merge(tmp, on="row_id", how="left")
    if tmp[prob_cols].isna().all(axis=None):
        return None
    renamed = {c: f"densenet__{c}" for c in prob_cols}
    return tmp.rename(columns=renamed)


def build_feature_matrix(runs: list[AERun], base: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    feature_frames = [base.copy()]
    matrices = []
    names: list[str] = []
    train_mask = base["split"].astype(str).str.lower().eq("train").to_numpy()

    for run in runs:
        err = errors_for_run(run, base)
        feature_frames.append(err.drop(columns=["row_id"]))
        err_cols = [c for c in err.columns if c != "row_id"]
        matrices.append(err[err_cols].to_numpy(dtype=np.float32))
        names.extend(err_cols)

        emb, emb_names = embeddings_for_run(run, base)
        n_components = min(args.max_embedding_components, emb.shape[1], max(int(train_mask.sum()) - 1, 1))
        if n_components >= 1:
            scaler = StandardScaler()
            pca = PCA(n_components=n_components, random_state=args.seed)
            train_scaled = scaler.fit_transform(emb[train_mask])
            pca.fit(train_scaled)
            emb_pca = pca.transform(scaler.transform(emb)).astype(np.float32)
            pca_cols = [f"{run.label}__pca_{i+1:02d}" for i in range(n_components)]
            feature_frames.append(pd.DataFrame(emb_pca, columns=pca_cols))
            matrices.append(emb_pca)
            names.extend(pca_cols)

    dense = load_densenet_features(args.densenet_predictions, base, args.allow_test)
    if dense is not None:
        dense_cols = [c for c in dense.columns if c != "row_id"]
        feature_frames.append(dense[dense_cols])
        matrices.append(dense[dense_cols].fillna(0.0).to_numpy(dtype=np.float32))
        names.extend(dense_cols)

    table = pd.concat(feature_frames, axis=1)
    X = np.concatenate(matrices, axis=1).astype(np.float32) if matrices else np.empty((len(base), 0), dtype=np.float32)
    if X.shape[1] == 0:
        raise ValueError("No downstream features were built.")
    return table, X, names


def metric_dict(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=labels).ravel()
    out = {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(set(y_true.tolist())) > 1 else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
    except ValueError:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    except ValueError:
        out["pr_auc"] = float("nan")
    return out


def selection_metric_names(raw: str) -> list[str]:
    allowed = {"accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc"}
    metrics: list[str] = []
    for part in raw.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name.startswith("val_"):
            name = name[4:]
        if name not in allowed:
            raise ValueError(f"Unsupported selection metric '{part}'. Allowed: {sorted('val_' + item for item in allowed)}")
        metrics.append(name)
    if not metrics:
        raise ValueError("--selection-order must contain at least one metric.")
    return metrics


def rank_tuple(metrics: dict[str, Any], order: list[str]) -> tuple[float, ...]:
    values: list[float] = []
    for metric in order:
        value = metrics.get(metric, -float("inf"))
        try:
            score = float(value)
        except (TypeError, ValueError):
            score = -float("inf")
        if not np.isfinite(score):
            score = -float("inf")
        values.append(score)
    return tuple(values)


def params_json(params: dict[str, Any]) -> str:
    return json.dumps(params, default=json_default, sort_keys=True)


def model_grid(seed: int) -> list[tuple[str, Any, dict[str, Any]]]:
    grid: list[tuple[str, Any, dict[str, Any]]] = []
    for C in [0.01, 0.1, 1.0, 10.0]:
        grid.append(("logreg", make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed)), {"C": C}))
        grid.append(("svm_linear", make_pipeline(StandardScaler(), SVC(C=C, kernel="linear", probability=True, class_weight="balanced", random_state=seed)), {"C": C, "kernel": "linear"}))
    for C in [0.1, 1.0, 10.0]:
        for gamma in ["scale", "auto"]:
            grid.append(("svm_rbf", make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma=gamma, probability=True, class_weight="balanced", random_state=seed)), {"C": C, "gamma": gamma, "kernel": "rbf"}))
    for hidden in [(16,), (32,), (32, 16)]:
        grid.append(("mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, max_iter=1000, random_state=seed, early_stopping=True)), {"hidden": hidden, "alpha": 1e-3}))
    return grid


def predict_prob(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1].astype(float)
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X).astype(float)
        return 1.0 / (1.0 + np.exp(-raw))
    pred = model.predict(X).astype(float)
    return pred


def threshold_values(raw: str) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    return sorted(set(values))


def run_selection(X: np.ndarray, y: np.ndarray, splits: np.ndarray, args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray]]:
    train_mask = splits == "train"
    val_mask = splits == "val"
    if len(np.unique(y[train_mask])) < 2:
        raise ValueError("Downstream training requires both labels in train. Increase smoke limits or use the full grouped train split.")
    if len(np.unique(y[val_mask])) < 2:
        raise ValueError("Downstream validation requires both labels in val. Increase smoke limits or use the full grouped val split.")
    thresholds = threshold_values(args.threshold_grid)
    selection_order = selection_metric_names(args.selection_order)
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_model = None
    best_probs: dict[str, np.ndarray] = {}

    for model_name, model, params in model_grid(args.seed):
        model.fit(X[train_mask], y[train_mask])
        val_prob = predict_prob(model, X[val_mask])
        eligible = args.selection_model == "any" or model_name == args.selection_model
        for threshold in thresholds:
            val_metrics = metric_dict(y[val_mask], val_prob, threshold)
            row = {
                "model_name": model_name,
                "params": params_json(params),
                "threshold": threshold,
                "selection_eligible": bool(eligible),
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            rows.append(row)
            if not eligible:
                continue
            candidate_rank = rank_tuple(val_metrics, selection_order)
            if best is None or candidate_rank > best["rank"]:
                best = {
                    "model_name": model_name,
                    "params": params,
                    "threshold": threshold,
                    "rank": candidate_rank,
                    "val_metrics": val_metrics,
                    "selection_order": [f"val_{metric}" for metric in selection_order],
                    "selection_model_constraint": args.selection_model,
                }
                best_model = model
    if best is None or best_model is None:
        raise RuntimeError(f"No downstream model was selected. selection_model={args.selection_model}")

    for split in SPLITS:
        mask = splits == split
        if split == "test" and not args.allow_test:
            continue
        best_probs[split] = predict_prob(best_model, X[mask])
    best["model"] = best_model
    return rows, best, best_probs


def bootstrap_ci(y_true: np.ndarray, prob: np.ndarray, threshold: float, n_bootstrap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    point = metric_dict(y_true, prob, threshold)
    metrics = ["accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc"]
    values = {metric: [] for metric in metrics}
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        row = metric_dict(y_true[idx], prob[idx], threshold)
        for metric in metrics:
            values[metric].append(row.get(metric, np.nan))
    rows = []
    for metric in metrics:
        arr = np.asarray(values[metric], dtype=float)
        arr = arr[np.isfinite(arr)]
        rows.append({
            "metric": metric,
            "point": point.get(metric, np.nan),
            "mean_bootstrap": float(np.mean(arr)) if arr.size else np.nan,
            "ci95_low": float(np.quantile(arr, 0.025)) if arr.size else np.nan,
            "ci95_high": float(np.quantile(arr, 0.975)) if arr.size else np.nan,
            "n_bootstrap_effective": int(arr.size),
        })
    return pd.DataFrame(rows)


def make_figures(
    output_dir: Path,
    base: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    splits: np.ndarray,
    best: dict[str, Any],
    probs: dict[str, np.ndarray],
    selection_rows: list[dict[str, Any]],
) -> list[Path]:
    import matplotlib.pyplot as plt

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    grid = pd.DataFrame(selection_rows)
    if not grid.empty:
        metric_cols = ["val_f1", "val_mcc", "val_roc_auc", "val_pr_auc"]
        summary_rows = []
        for model_name, group in grid.groupby("model_name"):
            row = {"model_name": model_name}
            for metric in metric_cols:
                row[metric] = float(group[metric].max()) if metric in group else np.nan
            summary_rows.append(row)
        summary = pd.DataFrame(summary_rows).sort_values("model_name")
        if not summary.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            x = np.arange(len(summary))
            width = 0.18
            for idx, metric in enumerate(metric_cols):
                ax.bar(x + (idx - 1.5) * width, summary[metric], width=width, label=metric.replace("val_", ""))
            ax.set_xticks(x)
            ax.set_xticklabels(summary["model_name"], rotation=20, ha="right")
            ax.set_ylim(-0.1, 1.0)
            ax.set_ylabel("Best validation score")
            ax.set_title("QAE downstream validation best score by model family")
            ax.grid(axis="y", alpha=0.2)
            ax.legend(ncol=2)
            path = fig_dir / "qae_downstream_validation_best_by_model.png"
            fig.savefig(path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)

        selected_params = params_json(best["params"])
        selected_grid = grid[(grid["model_name"] == best["model_name"]) & (grid["params"] == selected_params)].sort_values("threshold")
        if not selected_grid.empty:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for metric in ["val_f1", "val_mcc", "val_sensitivity", "val_specificity"]:
                if metric in selected_grid:
                    ax.plot(selected_grid["threshold"], selected_grid[metric], marker="o", label=metric.replace("val_", ""))
            ax.axvline(float(best["threshold"]), color="k", linestyle="--", label="selected threshold")
            ax.set_xlabel("Threshold")
            ax.set_ylabel("Validation score")
            ax.set_ylim(-0.1, 1.05)
            ax.set_title(f"Validation threshold sweep: {best['model_name']}")
            ax.grid(alpha=0.2)
            ax.legend(ncol=2)
            path = fig_dir / "qae_downstream_selected_validation_threshold_sweep.png"
            fig.savefig(path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)

    train_mask = splits == "train"
    n_components = min(2, X.shape[1], max(int(train_mask.sum()) - 1, 1))
    if n_components >= 2:
        scaler = StandardScaler()
        pca = PCA(n_components=2, random_state=42)
        pca.fit(scaler.fit_transform(X[train_mask]))
        coords = pca.transform(scaler.transform(X))
        fig, ax = plt.subplots(figsize=(7, 5))
        for split in SPLITS:
            mask = splits == split
            if split == "test" and split not in probs:
                continue
            ax.scatter(coords[mask, 0], coords[mask, 1], c=y[mask], cmap="coolwarm", label=split, alpha=0.75, edgecolor="k", linewidth=0.2)
        ax.set_title("QAE downstream features PCA train-fit")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()
        path = fig_dir / "qae_downstream_features_pca2.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split, prob in probs.items():
        mask = splits == split
        try:
            fpr, tpr, _ = roc_curve(y[mask], prob)
            axes[0].plot(fpr, tpr, label=f"{split} AUC={roc_auc_score(y[mask], prob):.3f}")
        except ValueError:
            pass
        try:
            precision, recall, _ = precision_recall_curve(y[mask], prob)
            axes[1].plot(recall, precision, label=f"{split} AP={average_precision_score(y[mask], prob):.3f}")
        except ValueError:
            pass
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[1].set_title("PR")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle(f"Selected {best['model_name']} threshold={best['threshold']:.2f}")
    path = fig_dir / "qae_downstream_selected_roc_pr.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, len(probs), figsize=(5 * len(probs), 4), squeeze=False)
    for ax, (split, prob) in zip(axes.ravel(), probs.items()):
        mask = splits == split
        for label in [0, 1]:
            vals = prob[y[mask] == label]
            ax.hist(vals, bins=15, alpha=0.55, label=f"y={label}")
        ax.axvline(best["threshold"], color="k", linestyle="--")
        ax.set_title(split)
        ax.set_xlabel("P(label=1)")
        ax.legend()
    path = fig_dir / "qae_downstream_probability_histograms.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    estimator = best.get("model")
    if hasattr(estimator, "named_steps"):
        final_estimator = list(estimator.named_steps.values())[-1]
    else:
        final_estimator = estimator
    loss_curve = getattr(final_estimator, "loss_curve_", None)
    if loss_curve is not None and len(loss_curve):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(np.arange(1, len(loss_curve) + 1), loss_curve, marker="o", linewidth=1)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Training loss")
        ax.set_title(f"MLP downstream loss curve: {best['model_name']}")
        ax.grid(alpha=0.2)
        path = fig_dir / "qae_downstream_mlp_loss_curve.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def write_manifest_outputs(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "manifest_outputs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_artifact_index(output_dir: Path) -> Path:
    path = output_dir / "artifact_index.txt"
    files = sorted(p for p in output_dir.rglob("*") if p.is_file())
    path.write_text("\n".join(str(p.relative_to(output_dir)) for p in files) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.ae_run:
        raise SystemExit("At least one --ae-run label:path is required.")
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=False)
    runs = [load_ae_run(value, allow_test=args.allow_test) for value in args.ae_run]
    base = base_index_from_runs(runs, allow_test=args.allow_test)
    feature_table, X, feature_names = build_feature_matrix(runs, base, args)
    y = base["label"].astype(int).to_numpy()
    splits = base["split"].astype(str).str.lower().to_numpy()
    if args.dry_run:
        write_json(output_dir / "dry_run_summary.json", {"runs": [r.label for r in runs], "n_rows": len(base), "n_features": int(X.shape[1]), "allow_test": args.allow_test})
        print(f"Dry run saved in: {output_dir}")
        return 0

    selection_rows, best, probs = run_selection(X, y, splits, args)
    pd.DataFrame(selection_rows).to_csv(output_dir / "validation_grid.csv", index=False)
    feature_table.to_csv(output_dir / "qae_downstream_feature_table.csv", index=False)
    pd.DataFrame({"feature": feature_names}).to_csv(output_dir / "feature_columns.csv", index=False)

    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    for split, prob in probs.items():
        mask = splits == split
        metrics = metric_dict(y[mask], prob, float(best["threshold"]))
        metric_rows.append({"split": split, "selected_model": best["model_name"], "selected_params": json.dumps(best["params"], default=json_default), **metrics})
        tmp = base.loc[mask].copy()
        tmp["probability"] = prob
        tmp["prediction"] = (prob >= float(best["threshold"])).astype(int)
        tmp["selected_model"] = best["model_name"]
        tmp["selected_threshold"] = float(best["threshold"])
        prediction_rows.append(tmp)
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_train_val_test.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(output_dir / "predictions_all_splits.csv", index=False)

    selected = {
        "selected_model": best["model_name"],
        "selected_params": best["params"],
        "selected_threshold": float(best["threshold"]),
        "selection_order": " -> ".join(best.get("selection_order", [])),
        "selection_model_constraint": best.get("selection_model_constraint", "any"),
        "val_metrics": best["val_metrics"],
        "ae_runs": [{"label": r.label, "path": r.path} for r in runs],
        "allow_test": bool(args.allow_test),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
    }
    write_json(output_dir / "selected_model.json", selected)

    figure_paths = make_figures(output_dir, base, X, y, splits, best, probs, selection_rows)
    if args.allow_test and "test" in probs and args.n_bootstrap > 0:
        test_mask = splits == "test"
        boot = bootstrap_ci(y[test_mask], probs["test"], float(best["threshold"]), args.n_bootstrap, args.seed)
        boot.to_csv(output_dir / "bootstrap_metric_ci.csv", index=False)

    write_json(output_dir / "analysis_config.json", {"args": vars(args), "anti_leakage": {"test_usage": "test evaluated only if --allow-test after validation-selected downstream model and threshold", "selection": "train fit, validation model/threshold selection", "selection_model_constraint": args.selection_model, "selection_order": args.selection_order}})
    write_json(output_dir / "analysis_summary.json", {"selected": selected, "metrics": metric_rows, "figures": [str(p) for p in figure_paths]})
    manifest_rows = [
        {"artifact": "analysis_config.json", "description": "downstream config and guardrails", "selection_role": "audit"},
        {"artifact": "validation_grid.csv", "description": "all validation-selected downstream candidates", "selection_role": "validation_only"},
        {"artifact": "selected_model.json", "description": "selected model and threshold", "selection_role": "validation_only"},
        {"artifact": "metrics_train_val_test.csv", "description": "downstream metrics", "selection_role": "final_report"},
        {"artifact": "predictions_all_splits.csv", "description": "downstream predictions", "selection_role": "final_report"},
        {"artifact": "qae_downstream_feature_table.csv", "description": "joined QAE features", "selection_role": "audit"},
        {"artifact": "feature_columns.csv", "description": "feature column names", "selection_role": "audit"},
    ]
    for path in figure_paths:
        manifest_rows.append({"artifact": str(path.relative_to(output_dir)), "description": "downstream figure", "selection_role": "posthoc_report"})
    if (output_dir / "bootstrap_metric_ci.csv").exists():
        manifest_rows.append({"artifact": "bootstrap_metric_ci.csv", "description": "test bootstrap CI for selected downstream model", "selection_role": "posthoc_report"})
    write_manifest_outputs(output_dir, manifest_rows)
    write_artifact_index(output_dir)
    print(f"QAE downstream analysis saved in: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
