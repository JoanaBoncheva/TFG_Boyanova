"""Analyze final grouped DenseNet CLAHE augmentation suite outputs.

This script is analysis-only. It reads completed final branch runs, compares
train/val/test metrics, generates post-hoc figures, extracts embeddings, trains
SVM heads on train only with validation selection, and evaluates test only after
that validation selection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest  # noqa: E402
import scripts.diagnose_post_grouped_split as grouped_diag  # noqa: E402
from scripts.diagnose_post_grouped_split import (  # noqa: E402
    GradCAM,
    OKABE_ITO,
    DenseNet121OptunaNoDownload,
    binary_metrics,
    make_activation_maps,
    make_gradcam_figures,
    make_gradcam_sanity,
    overlay_cam,
    select_gradcam_cases,
    setup_style,
)
from scripts.optuna_grouped_densenet_clahe_aug import _load_image_from_path_clahe  # noqa: E402
from scripts.train_grouped_densenet_clahe_aug_final import DEFAULT_MANIFEST, DEFAULT_OUTPUT_ROOT, STRATEGIES  # noqa: E402


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def save_fig(fig: plt.Figure, out_dir: Path, name: str, *, pdf: bool = True) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    png_path = out_dir / f"{name}.png"
    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    paths.append(_display_path(png_path))
    if pdf:
        pdf_path = out_dir / f"{name}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        paths.append(_display_path(pdf_path))
    plt.close(fig)
    return paths


grouped_diag.save_fig = save_fig


DEFAULT_ANALYSIS_ROOT = DEFAULT_OUTPUT_ROOT
TARGET_LAYER = "densenet.features.denseblock4"
GRADCAM_CLASS_POLICY = "predicted_class"

SPLIT_LABEL_ES = {
    "train": "Entrenamiento",
    "val": "Validacion",
    "validation": "Validacion",
    "test": "Test",
}
METRIC_LABEL_ES = {
    "mcc": "MCC",
    "f1": "F1",
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "sensitivity": "Sensibilidad",
    "specificity": "Especificidad",
}


def _split_label(split: str) -> str:
    return SPLIT_LABEL_ES.get(split, split)


def _metric_label(metric: str) -> str:
    return METRIC_LABEL_ES.get(metric, metric)


@dataclass(frozen=True)
class RunSpec:
    key: str
    label: str
    run_dir: Path
    apply_clahe: bool = False


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_clahe_arrays_from_manifest(
    manifest_df: pd.DataFrame,
    target_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if manifest_df.empty:
        raise ValueError("Cannot load arrays from an empty manifest.")
    images = [
        _load_image_from_path_clahe(path, target_size=target_size)
        for path in manifest_df["img_path"].astype(str)
    ]
    X = np.stack(images).astype(np.float32)
    y = manifest_df["label"].astype(int).to_numpy()
    metadata = manifest_df.reset_index(drop=True).copy()
    metadata["apply_clahe"] = True
    return X, y, metadata


def _safe_label(strategy: str) -> str:
    return {
        "no_aug": "Sin augmentacion",
        "online_aug": "Augmentacion online",
        "offline_classic_aug": "Augmentacion offline clasica",
        "offline_minority_balance_aug": "Balanceo minoritario offline",
    }.get(strategy, strategy)


def _discover_runs_from_suite(suite_dir: Path) -> list[RunSpec]:
    manifest_path = suite_dir / "suite_manifest.json"
    runs: list[RunSpec] = []
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        for row in manifest.get("branches", []):
            if row.get("status") != "completed" or not row.get("output_dir"):
                continue
            run_dir = Path(row["output_dir"])
            config_path = run_dir / "config.json"
            if not config_path.exists():
                continue
            config = _read_json(config_path)
            strategy = config.get("strategy", row.get("strategy", run_dir.name))
            runs.append(RunSpec(key=strategy, label=_safe_label(strategy), run_dir=run_dir, apply_clahe=True))
    else:
        for config_path in sorted(suite_dir.glob("runs/*/config.json")):
            config = _read_json(config_path)
            strategy = config.get("strategy", config_path.parent.name)
            runs.append(RunSpec(key=strategy, label=_safe_label(strategy), run_dir=config_path.parent, apply_clahe=True))
    return runs


def _discover_runs(args: argparse.Namespace) -> list[RunSpec]:
    if args.run_dir:
        runs = []
        for value in args.run_dir:
            run_dir = Path(value)
            config = _read_json(run_dir / "config.json")
            strategy = config.get("strategy", run_dir.name)
            runs.append(RunSpec(key=strategy, label=_safe_label(strategy), run_dir=run_dir, apply_clahe=True))
        return runs
    if args.suite_dir:
        return _discover_runs_from_suite(Path(args.suite_dir))
    runs_root = Path(args.runs_root)
    return _discover_runs_from_suite(runs_root)


def _load_predictions(run: RunSpec) -> pd.DataFrame:
    all_path = run.run_dir / "predictions_all_splits.csv"
    if all_path.exists():
        df = pd.read_csv(all_path)
    else:
        frames = []
        for split in ["train", "val", "test"]:
            path = run.run_dir / f"predictions_{split}.csv"
            if path.exists():
                frame = pd.read_csv(path)
                frame["split_eval"] = split
                frames.append(frame)
        if not frames:
            raise FileNotFoundError(f"No predictions found for {run.run_dir}")
        df = pd.concat(frames, ignore_index=True, sort=False)
    if "split_eval" not in df.columns:
        df["split_eval"] = df["split"].astype(str)
    df["model_key"] = run.key
    df["model_label"] = run.label
    if "error_type" not in df.columns:
        df["error_type"] = np.select(
            [
                (df["label"].astype(int) == 0) & (df["pred"].astype(int) == 0),
                (df["label"].astype(int) == 1) & (df["pred"].astype(int) == 1),
                (df["label"].astype(int) == 0) & (df["pred"].astype(int) == 1),
                (df["label"].astype(int) == 1) & (df["pred"].astype(int) == 0),
            ],
            ["TN", "TP", "FP", "FN"],
            default="UNK",
        )
    return df


def _load_model(run: RunSpec, device: torch.device) -> DenseNet121OptunaNoDownload:
    config = _read_json(run.run_dir / "config.json")
    model_config = config.get("model_config", {})
    params = config.get("params_effective", {})
    dropout = float(model_config.get("dropout_rate", params.get("dropout_rate")))
    model = DenseNet121OptunaNoDownload(
        num_classes=2,
        dropout_rate=dropout,
        unfreeze_blocks=int(model_config.get("unfreeze_blocks", 0)),
    )
    state = torch.load(run.run_dir / "model_state.pt", map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _split_metric_table(predictions_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_key, df in predictions_by_model.items():
        label = df["model_label"].iloc[0] if "model_label" in df else model_key
        for split in ["train", "val", "test"]:
            part = df[df["split_eval"].astype(str).eq(split)].copy()
            if part.empty:
                continue
            metrics = binary_metrics(
                part["label"].astype(int).to_numpy(),
                part["pred"].astype(int).to_numpy(),
                part["prob_class_1"].astype(float).to_numpy(),
            )
            rows.append({"model_key": model_key, "model_label": label, "split": split, **metrics})
    return pd.DataFrame(rows)


def _plot_metric_bars(metrics_df: pd.DataFrame, figures_out: Path) -> list[str]:
    figures: list[str] = []
    long_rows = []
    for _, row in metrics_df.iterrows():
        for metric in ["mcc", "f1", "pr_auc", "roc_auc", "sensitivity", "specificity"]:
            if metric in row and pd.notna(row[metric]):
                long_rows.append(
                    {
                        "model_label": row["model_label"],
                        "split": row["split"],
                        "metric": _metric_label(metric),
                        "value": float(row[metric]),
                    }
                )
    plot_df = pd.DataFrame(long_rows)
    for split in ["val", "test"]:
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        sns.barplot(
            data=plot_df[plot_df["split"].eq(split)],
            x="metric",
            y="value",
            hue="model_label",
            ax=ax,
        )
        ax.set_title(f"{_split_label(split)}: metricas finales por estrategia")
        ax.set_xlabel("Metrica")
        ax.set_ylabel("Valor")
        ax.set_ylim(-0.05, 1.02)
        ax.legend(title="Estrategia", frameon=True, loc="best")
        fig.tight_layout()
        figures += save_fig(fig, figures_out, f"comparison_metrics_{split}")
    return figures


def _plot_roc_pr(predictions_by_model: dict[str, pd.DataFrame], figures_out: Path) -> list[str]:
    figures: list[str] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    colors = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["purple"]]
    for idx, (model_key, df) in enumerate(predictions_by_model.items()):
        test = df[df["split_eval"].astype(str).eq("test")].copy()
        if test.empty or len(test["label"].unique()) < 2:
            continue
        label = test["model_label"].iloc[0]
        y_true = test["label"].astype(int).to_numpy()
        prob = test["prob_class_1"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        roc_auc = roc_auc_score(y_true, prob)
        pr_auc = average_precision_score(y_true, prob)
        color = colors[idx % len(colors)]
        axes[0].plot(fpr, tpr, lw=1.7, color=color, label=f"{label} AUC={roc_auc:.3f}")
        axes[1].plot(recall, precision, lw=1.7, color=color, label=f"{label} AP={pr_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#777777", lw=1.0, ls="--", label="azar")
    axes[0].set_title("ROC en test")
    axes[0].set_xlabel("Tasa de falsos positivos")
    axes[0].set_ylabel("Tasa de verdaderos positivos")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=True, loc="lower right")
    first = next(iter(predictions_by_model.values()))
    test_first = first[first["split_eval"].astype(str).eq("test")]
    if not test_first.empty:
        axes[1].axhline(test_first["label"].mean(), color="#777777", lw=1.0, ls="--", label="prevalencia test")
    axes[1].set_title("Precision-recall en test")
    axes[1].set_xlabel("Recall / sensibilidad")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=True, loc="best")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "comparison_roc_pr_test_strategies")
    return figures


def _plot_confusion_matrices(predictions_by_model: dict[str, pd.DataFrame], figures_out: Path) -> list[str]:
    figures: list[str] = []
    n = len(predictions_by_model)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 3.8))
    axes = np.array(axes).reshape(1, n).ravel()
    for ax, (model_key, df) in zip(axes, predictions_by_model.items()):
        test = df[df["split_eval"].astype(str).eq("test")].copy()
        cm = confusion_matrix(test["label"].astype(int), test["pred"].astype(int), labels=[0, 1])
        row_sum = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
        annot = np.empty_like(cm).astype(object)
        for r in range(2):
            for c in range(2):
                annot[r, c] = f"{cm[r, c]}\n{pct[r, c] * 100:.1f}%"
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=sns.color_palette("Blues", as_cmap=True),
            cbar=False,
            square=True,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Real 0", "Real 1"],
            linewidths=0.6,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(df["model_label"].iloc[0])
        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Clase real")
    fig.suptitle("Matrices de confusion en test", y=1.02)
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "confusion_matrices_test_strategies")
    return figures


def _plot_probability_histograms(predictions_by_model: dict[str, pd.DataFrame], figures_out: Path) -> list[str]:
    figures: list[str] = []
    fig, axes = plt.subplots(len(predictions_by_model), 1, figsize=(7.2, 3.0 * len(predictions_by_model)), sharex=True)
    axes = np.array(axes).reshape(len(predictions_by_model))
    for ax, (_, df) in zip(axes, predictions_by_model.items()):
        test = df[df["split_eval"].astype(str).eq("test")].copy()
        test["true_class"] = np.where(test["label"].astype(int) == 1, "Clase 1", "Clase 0")
        sns.histplot(
            data=test,
            x="prob_class_1",
            hue="true_class",
            bins=np.linspace(0, 1, 16),
            multiple="layer",
            common_norm=False,
            palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
            ax=ax,
        )
        ax.axvline(0.5, color=OKABE_ITO["red"], lw=1.0, ls="--")
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title("Clase real")
        ax.set_title(f"{test['model_label'].iloc[0]}: Test P(clase 1)")
        ax.set_xlabel("P(clase 1)")
        ax.set_ylabel("Imagenes")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "probability_histograms_test_strategies")
    return figures


def _plot_histories(runs: list[RunSpec], figures_out: Path) -> list[str]:
    figures: list[str] = []
    fig, axes = plt.subplots(len(runs), 3, figsize=(14.0, 3.6 * len(runs)), sharex=False)
    axes = np.array(axes).reshape(len(runs), 3)
    for i, run in enumerate(runs):
        history = pd.read_csv(run.run_dir / "history.csv")
        config = _read_json(run.run_dir / "config.json")
        best_epoch = int(config["best_epoch"])
        axes[i, 0].plot(history["epoch"], history["train_loss"], label="perdida entrenamiento", lw=1.4)
        axes[i, 0].plot(history["epoch"], history["val_loss"], label="perdida validacion", lw=1.4)
        axes[i, 0].axvline(best_epoch, color=OKABE_ITO["red"], lw=1.0, ls="--")
        axes[i, 0].set_title(f"{run.label}: perdida")
        axes[i, 0].set_xlabel("Epoca")
        axes[i, 0].set_ylabel("Perdida")
        axes[i, 0].legend(frameon=True)

        for col, label in [("val_mcc", "validacion MCC"), ("val_f1", "validacion F1"), ("val_pr_auc", "validacion PR-AUC")]:
            if col in history:
                axes[i, 1].plot(history["epoch"], history[col], label=label, lw=1.3)
        axes[i, 1].axvline(best_epoch, color=OKABE_ITO["red"], lw=1.0, ls="--")
        axes[i, 1].set_ylim(-0.05, 1.02)
        axes[i, 1].set_title(f"{run.label}: validacion")
        axes[i, 1].set_xlabel("Epoca")
        axes[i, 1].set_ylabel("Valor")
        axes[i, 1].legend(frameon=True)

        axes[i, 2].plot(history["epoch"], history["lr"], label="LR", color=OKABE_ITO["blue"], lw=1.3)
        axes[i, 2].axvline(best_epoch, color=OKABE_ITO["red"], lw=1.0, ls="--")
        axes[i, 2].set_yscale("log")
        axes[i, 2].set_title(f"{run.label}: LR")
        axes[i, 2].set_xlabel("Epoca")
        axes[i, 2].set_ylabel("LR")
        axes[i, 2].legend(frameon=True)
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "history_loss_metrics_lr_strategies")
    return figures


@torch.no_grad()
def _extract_representations(
    model: DenseNet121OptunaNoDownload,
    X: np.ndarray,
    splits: np.ndarray,
    batch_size: int,
    device: torch.device,
    max_hist_values: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    embeddings: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    hist_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))
        batch = torch.tensor(X[start:stop], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        emb, logit, features = model.embeddings_and_logits(batch)
        embeddings.append(emb.detach().cpu().numpy())
        logits.append(logit.detach().cpu().numpy())
        probs.append(torch.softmax(logit, dim=1).detach().cpu().numpy())
        feature_np = features.detach().cpu().numpy()
        for local_idx, split in enumerate(splits[start:stop]):
            values = feature_np[local_idx].ravel()
            if len(values) > max_hist_values:
                values = rng.choice(values, size=max_hist_values, replace=False)
            hist_rows.append(
                {
                    "split": split,
                    "activation_mean": float(values.mean()),
                    "activation_std": float(values.std()),
                    "activation_min": float(values.min()),
                    "activation_max": float(values.max()),
                }
            )
    return np.vstack(embeddings), np.vstack(logits), np.vstack(probs), pd.DataFrame(hist_rows)


def _run_svm_on_embeddings(
    run: RunSpec,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    diagnostics_out: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = metadata["label"].astype(int).to_numpy()
    split_values = metadata["split"].astype(str).to_numpy()
    train_mask = split_values == "train"
    val_mask = split_values == "val"
    test_mask = split_values == "test"
    n_components = int(min(32, embeddings[train_mask].shape[0] - 1, embeddings.shape[1]))
    scaler = StandardScaler().fit(embeddings[train_mask])
    pca = PCA(n_components=n_components, random_state=42).fit(scaler.transform(embeddings[train_mask]))
    emb_pca = pca.transform(scaler.transform(embeddings))

    grid_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    search = {
        "linear": [{"kernel": "linear", "C": c, "gamma": "scale"} for c in [0.01, 0.1, 1.0, 10.0, 100.0]],
        "rbf": [
            {"kernel": "rbf", "C": c, "gamma": gamma}
            for c in [0.01, 0.1, 1.0, 10.0, 100.0]
            for gamma in ["scale", 0.001, 0.01, 0.1, 1.0]
        ],
    }
    for family, params_list in search.items():
        best: dict[str, Any] | None = None
        for params in params_list:
            clf = SVC(
                kernel=params["kernel"],
                C=float(params["C"]),
                gamma=params["gamma"],
                class_weight="balanced",
                probability=True,
                random_state=42,
            )
            clf.fit(emb_pca[train_mask], labels[train_mask])
            val_prob = clf.predict_proba(emb_pca[val_mask])[:, 1]
            val_pred = (val_prob >= 0.5).astype(int)
            val_metrics = binary_metrics(labels[val_mask], val_pred, val_prob)
            row = {
                "model_key": run.key,
                "svm_family": family,
                "C": params["C"],
                "gamma": params["gamma"],
                "pca_components": n_components,
                "pca_train_explained_variance": float(pca.explained_variance_ratio_.sum()),
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            grid_rows.append(row)
            rank = (
                float(val_metrics["f1"]),
                float(val_metrics["mcc"]),
                float(val_metrics.get("pr_auc", 0.0)),
            )
            if best is None or rank > best["rank"]:
                best = {"rank": rank, "clf": clf, "params": params, "val_metrics": val_metrics}
        assert best is not None
        clf = best["clf"]
        test_prob = clf.predict_proba(emb_pca[test_mask])[:, 1]
        test_pred = (test_prob >= 0.5).astype(int)
        test_metrics = binary_metrics(labels[test_mask], test_pred, test_prob)
        selected_rows.append(
            {
                "model_key": run.key,
                "classifier": f"svm_{family}",
                "selected_by": "val_f1_then_mcc_then_pr_auc",
                "C": best["params"]["C"],
                "gamma": best["params"]["gamma"],
                "pca_components": n_components,
                "pca_train_explained_variance": float(pca.explained_variance_ratio_.sum()),
                **{f"val_{key}": value for key, value in best["val_metrics"].items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        pred_meta = metadata.loc[test_mask].reset_index(drop=True).copy()
        pred_meta["model_key"] = run.key
        pred_meta["classifier"] = f"svm_{family}"
        pred_meta["pred"] = test_pred
        pred_meta["prob_class_1"] = test_prob
        pred_meta["prob_class_0"] = 1.0 - test_prob
        pred_meta["correct"] = pred_meta["label"].astype(int).to_numpy() == test_pred
        pred_meta.to_csv(diagnostics_out / f"{run.key}_svm_{family}_test_predictions.csv", index=False)
    return pd.DataFrame(grid_rows), pd.DataFrame(selected_rows)


def _plot_embedding_projections(
    run: RunSpec,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    diagnostics_out: Path,
    figures_out: Path,
    *,
    run_umap: bool,
) -> list[str]:
    figures: list[str] = []
    labels = metadata["label"].astype(int).to_numpy()
    split_values = metadata["split"].astype(str).to_numpy()
    train_mask = split_values == "train"
    scaler = StandardScaler().fit(embeddings[train_mask])
    pca = PCA(n_components=3, random_state=42).fit(scaler.transform(embeddings[train_mask]))
    coords = pca.transform(scaler.transform(embeddings))
    proj_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
            "clase": np.where(labels == 1, "Clase 1", "Clase 0"),
            "split": split_values,
            "conjunto": [_split_label(str(split)) for split in split_values],
        }
    )
    proj_df.to_csv(diagnostics_out / f"{run.key}_embedding_pca3_trainfit.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.scatterplot(
        data=proj_df,
        x="x",
        y="y",
        hue="clase",
        style="conjunto",
        palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
        s=36,
        edgecolor="white",
        linewidth=0.3,
        ax=ax,
    )
    ax.set_title(f"{run.label}: embeddings PCA ajustados en train")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var train)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var train)")
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, f"{run.key}_embedding_pca2_trainfit")

    fig = plt.figure(figsize=(6.0, 5.2))
    ax3d = fig.add_subplot(111, projection="3d")
    color_map = {"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]}
    marker_map = {"train": "o", "val": "s", "test": "^"}
    for split in ["train", "val", "test"]:
        for label in ["Clase 0", "Clase 1"]:
            part = proj_df[proj_df["split"].eq(split) & proj_df["clase"].eq(label)]
            ax3d.scatter(part["x"], part["y"], part["z"], s=22, marker=marker_map[split], color=color_map[label], alpha=0.75)
    ax3d.set_title(f"{run.label}: proyeccion PCA 3D (no CNN 3D)")
    ax3d.set_xlabel("PC1")
    ax3d.set_ylabel("PC2")
    ax3d.set_zlabel("PC3")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, f"{run.key}_embedding_pca3_trainfit")

    tsne_perplexity = min(30, max(5, (len(coords) - 1) // 4))
    tsne = TSNE(n_components=2, perplexity=tsne_perplexity, random_state=42, init="pca", learning_rate="auto")
    tsne_xy = tsne.fit_transform(coords)
    tsne_df = proj_df.copy()
    tsne_df["x"] = tsne_xy[:, 0]
    tsne_df["y"] = tsne_xy[:, 1]
    tsne_df.to_csv(diagnostics_out / f"{run.key}_embedding_tsne2_from_pca.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.scatterplot(
        data=tsne_df,
        x="x",
        y="y",
        hue="clase",
        style="conjunto",
        palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
        s=36,
        edgecolor="white",
        linewidth=0.3,
        ax=ax,
    )
    ax.set_title(f"{run.label}: t-SNE exploratorio sobre PCA")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, f"{run.key}_embedding_tsne2_exploratory")

    if run_umap:
        try:
            import umap  # type: ignore
        except ImportError:
            _write_json(
                diagnostics_out / "umap_status.json",
                {
                    "available": False,
                    "reason": "umap-learn is not installed; PCA and t-SNE were generated.",
                },
            )
        else:
            reducer = umap.UMAP(n_components=2, random_state=42)
            umap_xy = reducer.fit_transform(coords)
            umap_df = proj_df.copy()
            umap_df["x"] = umap_xy[:, 0]
            umap_df["y"] = umap_xy[:, 1]
            umap_df.to_csv(diagnostics_out / f"{run.key}_embedding_umap2_from_pca.csv", index=False)
            fig, ax = plt.subplots(figsize=(6.0, 5.0))
            sns.scatterplot(
                data=umap_df,
                x="x",
                y="y",
                hue="clase",
                style="conjunto",
                palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
                s=36,
                edgecolor="white",
                linewidth=0.3,
                ax=ax,
            )
            ax.set_title(f"{run.label}: UMAP exploratorio sobre PCA")
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            ax.legend(frameon=True, loc="best")
            fig.tight_layout()
            figures += save_fig(fig, figures_out, f"{run.key}_embedding_umap2_exploratory")
    return figures


def _collect_weight_values(model: DenseNet121OptunaNoDownload, max_values: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    chunks = []
    for name, param in model.named_parameters():
        if param.ndim < 2:
            continue
        values = param.detach().cpu().numpy().ravel()
        if len(values) > max_values:
            values = rng.choice(values, size=max_values, replace=False)
        chunks.append(values.astype(np.float32))
    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks)


def _plot_tensorboard_like_histograms(
    histogram_rows: list[dict[str, Any]],
    figures_out: Path,
    diagnostics_out: Path,
) -> list[str]:
    figures: list[str] = []
    hist_df = pd.DataFrame(histogram_rows)
    hist_df.to_csv(diagnostics_out / "tensorboard_like_histogram_summary.csv", index=False)
    weight_df = hist_df[hist_df["kind"].eq("weights")].copy()
    if not weight_df.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        for label, part in weight_df.groupby("model_label"):
            values = np.concatenate([np.asarray(v, dtype=np.float32) for v in part["values"]])
            sns.kdeplot(x=values, label=label, ax=ax, lw=1.3)
        ax.set_title("Distribucion de pesos por estrategia")
        ax.set_xlabel("Valor del peso")
        ax.legend(title="Estrategia", frameon=True)
        fig.tight_layout()
        figures += save_fig(fig, figures_out, "histogram_weights_by_strategy")

    logits_df = hist_df[hist_df["kind"].eq("logits")].copy()
    if not logits_df.empty:
        plot_rows = []
        for _, row in logits_df.iterrows():
            for value in row["values"]:
                plot_rows.append({"model_label": row["model_label"], "split": row["split"], "logit_class_1": value})
        plot_df = pd.DataFrame(plot_rows)
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        sns.histplot(
            data=plot_df[plot_df["split"].eq("test")],
            x="logit_class_1",
            hue="model_label",
            bins=30,
            element="step",
            stat="density",
            common_norm=False,
            ax=ax,
        )
        ax.set_title("Distribucion del logit de clase 1 en test")
        ax.set_xlabel("logit clase 1")
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title("Estrategia")
        fig.tight_layout()
        figures += save_fig(fig, figures_out, "histogram_logits_test_by_strategy")

    activation_df = hist_df[hist_df["kind"].eq("activation_summary")].copy()
    if not activation_df.empty:
        activation_df["conjunto"] = activation_df["split"].astype(str).map(_split_label)
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        sns.boxplot(data=activation_df, x="model_label", y="activation_mean", hue="conjunto", ax=ax)
        ax.set_title("Resumen de media de activacion en denseblock4")
        ax.set_xlabel("Estrategia")
        ax.set_ylabel("Activacion media")
        ax.tick_params(axis="x", rotation=18)
        ax.legend(title="Conjunto", frameon=True)
        fig.tight_layout()
        figures += save_fig(fig, figures_out, "histogram_activation_summary_denseblock4")
    return figures


def _make_gradcam_strategy_comparison(
    runs: list[RunSpec],
    models: dict[str, DenseNet121OptunaNoDownload],
    predictions_by_model: dict[str, pd.DataFrame],
    X_by_ref: dict[str, np.ndarray],
    figures_out: Path,
    device: torch.device,
    max_refs: int,
) -> list[str]:
    base_df = next(iter(predictions_by_model.values()))
    selected = select_gradcam_cases(base_df).head(max_refs)
    if selected.empty:
        return []
    gradcams = {run.key: GradCAM(models[run.key], models[run.key].densenet.features.denseblock4) for run in runs if run.key in models}
    rows = len(selected)
    cols = 1 + len(gradcams)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows))
    axes = np.array(axes).reshape(rows, cols)
    for i, (_, row) in enumerate(selected.iterrows()):
        ref = str(row["ref"])
        image = X_by_ref[ref]
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"ROI\n{ref[:22]}", fontsize=8)
        axes[i, 0].axis("off")
        for j, run in enumerate([r for r in runs if r.key in gradcams], start=1):
            df = predictions_by_model[run.key]
            match = df[df["ref"].astype(str).eq(ref) & df["split_eval"].astype(str).eq("test")]
            if match.empty:
                axes[i, j].axis("off")
                continue
            pred_row = match.iloc[0]
            tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            cam, _ = gradcams[run.key](tensor, class_idx=int(pred_row["pred"]))
            axes[i, j].imshow(overlay_cam(image, cam))
            axes[i, j].set_title(
                f"{run.label}\n{pred_row['error_type']} y={int(pred_row['label'])} p={int(pred_row['pred'])} P1={float(pred_row['prob_class_1']):.2f}",
                fontsize=8,
            )
            axes[i, j].axis("off")
    for gradcam in gradcams.values():
        gradcam.close()
    fig.suptitle("Comparativa Grad-CAM: denseblock4 fijo, clase predicha", y=1.002, fontsize=12)
    fig.tight_layout()
    return save_fig(fig, figures_out, "gradcam_strategy_comparison_fixed_config")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", default=None)
    parser.add_argument("--runs-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-dir", action="append", default=None)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-root", default=str(DEFAULT_ANALYSIS_ROOT))
    parser.add_argument("--analysis-name", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-gradcam", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-svm", action="store_true")
    parser.add_argument("--skip-umap", action="store_true")
    parser.add_argument("--max-gradcam-comparison-refs", type=int, default=8)
    parser.add_argument("--hist-max-values", type=int, default=4096)
    args = parser.parse_args(argv)
    args.manifest = str(Path(args.manifest))
    args.output_root = str(Path(args.output_root))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_style()
    runs = _discover_runs(args)
    if not runs:
        raise RuntimeError("No completed final branch runs were found.")
    order = {strategy: idx for idx, strategy in enumerate(STRATEGIES)}
    runs = sorted(runs, key=lambda run: order.get(run.key, 99))

    analysis_name = args.analysis_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_clahe_aug_final_analysis"
    output_dir = Path(args.output_root) / analysis_name
    diagnostics_out = output_dir / "diagnostics"
    figures_out = output_dir / "figures"
    diagnostics_out.mkdir(parents=True, exist_ok=False)
    figures_out.mkdir(parents=True, exist_ok=False)

    config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "output_dir": str(output_dir),
        "manifest": args.manifest,
        "runs": [{"key": run.key, "label": run.label, "run_dir": str(run.run_dir)} for run in runs],
        "guardrails": {
            "split_recreated": False,
            "test_selection": False,
            "test_usage": "final reporting only; SVM test after train-fit and validation selection",
            "gradcam_target_layer": TARGET_LAYER,
            "gradcam_class_policy": GRADCAM_CLASS_POLICY,
            "apply_clahe": True,
            "input_preprocessing": "RGB contrast 1.5 -> replicate square padding -> Lanczos4 resize -> LAB-L CLAHE; same pixel order as old clahe_densenet0 benchmark",
            "densenet_is_2d_cnn": True,
            "3d_plots_are_projections": True,
        },
    }
    _write_json(output_dir / "analysis_config.json", config)

    predictions_by_model = {run.key: _load_predictions(run) for run in runs}
    metrics_df = _split_metric_table(predictions_by_model)
    metrics_df.to_csv(diagnostics_out / "metrics_train_val_test_comparison.csv", index=False)
    all_predictions = pd.concat(predictions_by_model.values(), ignore_index=True, sort=False)
    all_predictions.to_csv(diagnostics_out / "predictions_all_runs_all_splits.csv", index=False)

    figures: list[str] = []
    figures += _plot_metric_bars(metrics_df, figures_out)
    figures += _plot_roc_pr(predictions_by_model, figures_out)
    figures += _plot_confusion_matrices(predictions_by_model, figures_out)
    figures += _plot_probability_histograms(predictions_by_model, figures_out)
    figures += _plot_histories(runs, figures_out)

    manifest_df = load_grouped_manifest(args.manifest)
    X_all, y_all, metadata_all = _load_clahe_arrays_from_manifest(manifest_df, target_size=128)
    X_by_ref = {
        str(row["ref"]): X_all[idx]
        for idx, row in metadata_all.reset_index(drop=True).iterrows()
        if "ref" in metadata_all.columns
    }

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models: dict[str, DenseNet121OptunaNoDownload] = {}
    histogram_rows: list[dict[str, Any]] = []
    embedding_summary_rows: list[dict[str, Any]] = []
    svm_grid_frames: list[pd.DataFrame] = []
    svm_selected_frames: list[pd.DataFrame] = []
    gradcam_frames: list[pd.DataFrame] = []
    sanity_frames: list[pd.DataFrame] = []

    if not args.skip_embeddings or not args.skip_gradcam:
        for run in runs:
            print(f"Loading model for {run.key} on {device}...")
            model = _load_model(run, device)
            models[run.key] = model
            weight_values = _collect_weight_values(model, args.hist_max_values)
            if len(weight_values):
                histogram_rows.append(
                    {
                        "model_key": run.key,
                        "model_label": run.label,
                        "kind": "weights",
                        "split": "all",
                        "values": weight_values.astype(float).tolist(),
                    }
                )

            if not args.skip_embeddings:
                embeddings, logits, probs, activation_summary = _extract_representations(
                    model,
                    X_all,
                    metadata_all["split"].astype(str).to_numpy(),
                    args.batch_size,
                    device,
                    args.hist_max_values,
                )
                np.savez_compressed(
                    diagnostics_out / f"{run.key}_embeddings_logits_all_splits.npz",
                    embeddings=embeddings.astype(np.float32),
                    logits=logits.astype(np.float32),
                    probs=probs.astype(np.float32),
                    labels=metadata_all["label"].astype(int).to_numpy().astype(np.int64),
                    split=metadata_all["split"].astype(str).to_numpy(),
                )
                for split in ["train", "val", "test"]:
                    mask = metadata_all["split"].astype(str).to_numpy() == split
                    histogram_rows.append(
                        {
                            "model_key": run.key,
                            "model_label": run.label,
                            "kind": "logits",
                            "split": split,
                            "values": logits[mask, 1].astype(float).tolist(),
                        }
                    )
                activation_summary["model_key"] = run.key
                activation_summary["model_label"] = run.label
                activation_summary["kind"] = "activation_summary"
                for _, row in activation_summary.iterrows():
                    histogram_rows.append(row.to_dict())
                embedding_summary_rows.append(
                    {
                        "model_key": run.key,
                        "embedding_dim": int(embeddings.shape[1]),
                        "n_images": int(embeddings.shape[0]),
                        "logit_class_1_mean": float(logits[:, 1].mean()),
                        "logit_class_1_std": float(logits[:, 1].std()),
                    }
                )
                figures += _plot_embedding_projections(
                    run,
                    embeddings,
                    metadata_all,
                    diagnostics_out,
                    figures_out,
                    run_umap=not args.skip_umap,
                )
                if not args.skip_svm:
                    grid_df, selected_df = _run_svm_on_embeddings(run, embeddings, metadata_all, diagnostics_out)
                    svm_grid_frames.append(grid_df)
                    svm_selected_frames.append(selected_df)

            if not args.skip_gradcam:
                pred_df = predictions_by_model[run.key]
                grad_df, grad_figs = make_gradcam_figures(
                    run,
                    model,
                    pred_df,
                    X_by_ref,
                    figures_out,
                    diagnostics_out,
                    device,
                )
                gradcam_frames.append(grad_df)
                figures += grad_figs
                sanity_df, sanity_figs = make_gradcam_sanity(
                    run,
                    model,
                    pred_df,
                    X_by_ref,
                    figures_out,
                    diagnostics_out,
                    device,
                )
                sanity_frames.append(sanity_df)
                figures += sanity_figs
                figures += make_activation_maps(run, model, pred_df, X_by_ref, figures_out, device)

    if not args.skip_gradcam and models:
        figures += _make_gradcam_strategy_comparison(
            runs,
            models,
            predictions_by_model,
            X_by_ref,
            figures_out,
            device,
            args.max_gradcam_comparison_refs,
        )
    if not args.skip_embeddings:
        pd.DataFrame(embedding_summary_rows).to_csv(diagnostics_out / "embedding_extraction_summary.csv", index=False)
        if svm_grid_frames:
            pd.concat(svm_grid_frames, ignore_index=True).to_csv(diagnostics_out / "embedding_svm_validation_grid.csv", index=False)
        if svm_selected_frames:
            pd.concat(svm_selected_frames, ignore_index=True).to_csv(diagnostics_out / "embedding_svm_selected_test_results.csv", index=False)
    if gradcam_frames:
        pd.concat(gradcam_frames, ignore_index=True).to_csv(diagnostics_out / "gradcam_quantitative_summary.csv", index=False)
    if sanity_frames:
        pd.concat(sanity_frames, ignore_index=True).to_csv(diagnostics_out / "gradcam_sanity_summary.csv", index=False)
    if histogram_rows:
        figures += _plot_tensorboard_like_histograms(histogram_rows, figures_out, diagnostics_out)

    manifest_rows = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            manifest_rows.append(
                {
                    "artifact": str(path.relative_to(output_dir)),
                    "size_bytes": path.stat().st_size,
                    "description": "generated analysis artifact",
                }
            )
    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest_outputs.csv", index=False)
    _write_json(
        output_dir / "analysis_summary.json",
        {
            "runs_analyzed": [run.key for run in runs],
            "figures": figures,
            "metrics_table": str((diagnostics_out / "metrics_train_val_test_comparison.csv").relative_to(output_dir)),
            "gradcam_target_layer": TARGET_LAYER,
            "svm_policy": "train on train, select by validation, evaluate test after selection",
            "output_dir": str(output_dir),
        },
    )
    print(f"Analysis outputs saved in: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
