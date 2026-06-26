"""Post-grouped-split diagnostics for DenseNet benchmark runs.

This script is intentionally analysis-only:

- it does not recreate the grouped split;
- it does not run training or Optuna;
- it reads existing full_cpu checkpoints and predictions;
- it writes new diagnostic artefacts under docs/auditoria/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance
from sklearn.decomposition import PCA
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.manifold import TSNE
from torchvision.models import densenet121


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_grouped_densenet_candidates import _apply_clahe_batch  # noqa: E402
from parteclasica.grouped_manifest_loader import (  # noqa: E402
    load_arrays_from_manifest,
    load_grouped_manifest,
    split_arrays_by_manifest,
)


OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}
RANDOM_SANITY_SEED = 42


@dataclass(frozen=True)
class RunSpec:
    key: str
    label: str
    run_dir: Path
    apply_clahe: bool


RUNS = [
    RunSpec(
        key="densenet0",
        label="DenseNet0",
        run_dir=REPO_ROOT / "results_grouped_split" / "20260524_135032_densenet0_full_cpu",
        apply_clahe=False,
    ),
    RunSpec(
        key="clahe_densenet0",
        label="CLAHE DenseNet0",
        run_dir=REPO_ROOT / "results_grouped_split" / "20260524_140041_clahe_densenet0_full_cpu",
        apply_clahe=True,
    ),
]


def setup_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "figure.dpi": 140,
            "savefig.dpi": 320,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.title_fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
        },
    )


def save_fig(fig: plt.Figure, out_dir: Path, name: str, *, pdf: bool = True) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    png_path = out_dir / f"{name}.png"
    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    paths.append(str(png_path.relative_to(REPO_ROOT)))
    if pdf:
        pdf_path = out_dir / f"{name}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        paths.append(str(pdf_path.relative_to(REPO_ROOT)))
    plt.close(fig)
    return paths


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, prob: np.ndarray | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if prob is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    return out


def summarize_history(run: RunSpec) -> dict[str, Any]:
    history = pd.read_csv(run.run_dir / "history.csv")
    config = read_json(run.run_dir / "config.json")
    best_epoch = int(config["best_epoch"])
    best_row = history.loc[history["epoch"] == best_epoch].iloc[0]
    best_loss_row = history.loc[history["val_loss"].idxmin()]
    last_row = history.iloc[-1]
    last30 = history.tail(30)

    def row_summary(row: pd.Series) -> dict[str, float]:
        return {
            "epoch": int(row["epoch"]),
            "train_loss": float(row["train_loss"]),
            "val_loss": float(row["val_loss"]),
            "loss_gap_val_minus_train": float(row["val_loss"] - row["train_loss"]),
            "val_f1": float(row["val_f1"]),
            "val_mcc": float(row["val_mcc"]),
            "val_sensitivity": float(row["val_sensitivity"]),
            "val_specificity": float(row["val_specificity"]),
        }

    summary: dict[str, Any] = {
        "model_key": run.key,
        "model_label": run.label,
        "run_dir": str(run.run_dir.relative_to(REPO_ROOT)),
        "epochs": int(len(history)),
        "selected_best_epoch": row_summary(best_row),
        "best_val_loss_epoch": row_summary(best_loss_row),
        "last_epoch": row_summary(last_row),
        "last30_mean": {
            "train_loss": float(last30["train_loss"].mean()),
            "val_loss": float(last30["val_loss"].mean()),
            "loss_gap_val_minus_train": float((last30["val_loss"] - last30["train_loss"]).mean()),
            "val_f1": float(last30["val_f1"].mean()),
            "val_mcc": float(last30["val_mcc"].mean()),
            "val_sensitivity": float(last30["val_sensitivity"].mean()),
            "val_specificity": float(last30["val_specificity"].mean()),
        },
        "last30_std": {
            "train_loss": float(last30["train_loss"].std(ddof=0)),
            "val_loss": float(last30["val_loss"].std(ddof=0)),
            "val_f1": float(last30["val_f1"].std(ddof=0)),
            "val_mcc": float(last30["val_mcc"].std(ddof=0)),
            "val_sensitivity": float(last30["val_sensitivity"].std(ddof=0)),
            "val_specificity": float(last30["val_specificity"].std(ddof=0)),
        },
        "last30_minmax": {
            "val_f1_min": float(last30["val_f1"].min()),
            "val_f1_max": float(last30["val_f1"].max()),
            "val_mcc_min": float(last30["val_mcc"].min()),
            "val_mcc_max": float(last30["val_mcc"].max()),
            "val_loss_min": float(last30["val_loss"].min()),
            "val_loss_max": float(last30["val_loss"].max()),
        },
    }
    return summary


def load_all_split_predictions(run: RunSpec, diagnostics_dir: Path) -> pd.DataFrame:
    path = diagnostics_dir / f"{run.key}_predictions_all_splits.csv"
    if path.exists():
        return pd.read_csv(path)

    test = pd.read_csv(run.run_dir / "predictions_test.csv")
    test = test.copy()
    test["model_key"] = run.key
    test["split_eval"] = "test"
    test["confidence"] = test[["prob_class_0", "prob_class_1"]].max(axis=1)
    test["margin_from_0_5"] = (test["prob_class_1"] - 0.5).abs()
    test["error_type"] = np.select(
        [
            (test["label"] == 0) & (test["pred"] == 0),
            (test["label"] == 1) & (test["pred"] == 1),
            (test["label"] == 0) & (test["pred"] == 1),
            (test["label"] == 1) & (test["pred"] == 0),
        ],
        ["TN", "TP", "FP", "FN"],
        default="UNK",
    )
    return test


def split_metric_table(predictions_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model_key, df in predictions_by_model.items():
        for split in ["train", "val", "test"]:
            split_df = df[df["split_eval"].eq(split) | df["split"].eq(split)].copy()
            if split_df.empty:
                continue
            metrics = binary_metrics(
                split_df["label"].astype(int).to_numpy(),
                split_df["pred"].astype(int).to_numpy(),
                split_df["prob_class_1"].astype(float).to_numpy(),
            )
            metrics["model_key"] = model_key
            metrics["split"] = split
            rows.append(metrics)
    return pd.DataFrame(rows)


class DenseNet121OptunaNoDownload(nn.Module):
    """DenseNet121Optuna architecture without network/cache dependency."""

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.4979, unfreeze_blocks: int = 0):
        super().__init__()
        self.densenet = densenet121(weights=None)
        for param in self.densenet.features.parameters():
            param.requires_grad = False

        blocks_to_unfreeze: list[str] = []
        if unfreeze_blocks >= 1:
            blocks_to_unfreeze.extend(["denseblock4", "norm5"])
        if unfreeze_blocks >= 2:
            blocks_to_unfreeze.extend(["denseblock3", "transition3"])
        if unfreeze_blocks >= 3:
            blocks_to_unfreeze.extend(["denseblock2", "transition2"])
        if unfreeze_blocks >= 4:
            blocks_to_unfreeze.extend(["denseblock1", "transition1", "conv0", "norm0", "relu0", "pool0"])

        for name, module in self.densenet.features.named_children():
            if name in blocks_to_unfreeze:
                for param in module.parameters():
                    param.requires_grad = True

        num_features = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.densenet(x)

    def embeddings_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.densenet.features(x)
        pooled = F.adaptive_avg_pool2d(F.relu(features, inplace=False), (1, 1)).flatten(1)
        logits = self.densenet.classifier(pooled)
        return pooled, logits, features


def load_model(run: RunSpec, device: torch.device, *, random_weights: bool = False) -> DenseNet121OptunaNoDownload:
    config = read_json(run.run_dir / "config.json")
    model_config = config["model_config"]
    if random_weights:
        torch.manual_seed(RANDOM_SANITY_SEED)
    model = DenseNet121OptunaNoDownload(
        num_classes=2,
        dropout_rate=float(model_config["dropout_rate"]),
        unfreeze_blocks=int(model_config["unfreeze_blocks"]),
    )
    if not random_weights:
        state = torch.load(run.run_dir / "model_state.pt", map_location="cpu")
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def prepare_arrays(manifest_path: Path, target_size: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, object]]:
    manifest = load_grouped_manifest(manifest_path)
    X, y, metadata = load_arrays_from_manifest(manifest, target_size=target_size)
    splits = split_arrays_by_manifest(X, y, metadata)
    return X, y, metadata, splits


@torch.no_grad()
def extract_embeddings(
    model: DenseNet121OptunaNoDownload,
    X: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    embeddings: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        batch = torch.tensor(X[start : start + batch_size], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        emb, logits, _ = model.embeddings_and_logits(batch)
        embeddings.append(emb.detach().cpu().numpy())
        probs.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
    return np.vstack(embeddings), np.vstack(probs)


def run_embedding_svm(
    run: RunSpec,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    pred_df: pd.DataFrame,
    diagnostics_out: Path,
    figures_out: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    labels = metadata["label"].astype(int).to_numpy()
    splits = metadata["split"].astype(str).to_numpy()
    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"

    n_components = int(min(32, embeddings[train_mask].shape[0] - 1, embeddings.shape[1]))
    scaler = StandardScaler().fit(embeddings[train_mask])
    train_scaled = scaler.transform(embeddings[train_mask])
    pca = PCA(n_components=n_components, random_state=42).fit(train_scaled)

    emb_pca = pca.transform(scaler.transform(embeddings))
    np.savez_compressed(
        diagnostics_out / f"{run.key}_embeddings_all_splits.npz",
        embeddings=embeddings.astype(np.float32),
        embeddings_pca_trainfit=emb_pca.astype(np.float32),
        labels=labels.astype(np.int64),
        split=splits,
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
    )

    grid_rows: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    search = {
        "linear": [{"C": c, "kernel": "linear", "gamma": "scale"} for c in [0.01, 0.1, 1.0, 10.0, 100.0]],
        "rbf": [
            {"C": c, "kernel": "rbf", "gamma": gamma}
            for c in [0.01, 0.1, 1.0, 10.0, 100.0]
            for gamma in ["scale", 0.001, 0.01, 0.1, 1.0]
        ],
    }
    svm_predictions: dict[str, dict[str, Any]] = {}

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
            metrics = binary_metrics(labels[val_mask], val_pred, val_prob)
            row = {
                "model_key": run.key,
                "svm_family": family,
                "C": params["C"],
                "gamma": params["gamma"],
                "pca_components": n_components,
                "pca_train_explained_variance": float(pca.explained_variance_ratio_.sum()),
                **{f"val_{k}": v for k, v in metrics.items() if k not in {"tn", "fp", "fn", "tp"}},
                "val_tn": metrics["tn"],
                "val_fp": metrics["fp"],
                "val_fn": metrics["fn"],
                "val_tp": metrics["tp"],
            }
            grid_rows.append(row)
            if best is None:
                best = {"params": params, "clf": clf, "metrics": metrics, "row": row}
            else:
                old = best["metrics"]
                if (metrics["mcc"], metrics["f1"], metrics["pr_auc"]) > (old["mcc"], old["f1"], old["pr_auc"]):
                    best = {"params": params, "clf": clf, "metrics": metrics, "row": row}

        assert best is not None
        clf = best["clf"]
        test_prob = clf.predict_proba(emb_pca[test_mask])[:, 1]
        test_pred = (test_prob >= 0.5).astype(int)
        test_metrics = binary_metrics(labels[test_mask], test_pred, test_prob)

        selected_row = {
            "model_key": run.key,
            "classifier": f"svm_{family}",
            "selected_by": "val_mcc_then_f1_then_pr_auc",
            "C": best["params"]["C"],
            "gamma": best["params"]["gamma"],
            "pca_components": n_components,
            "pca_train_explained_variance": float(pca.explained_variance_ratio_.sum()),
            **{f"val_{k}": v for k, v in best["metrics"].items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        selected.append(selected_row)

        test_meta = metadata.loc[test_mask].reset_index(drop=True).copy()
        test_meta["model_key"] = run.key
        test_meta["classifier"] = f"svm_{family}"
        test_meta["pred"] = test_pred
        test_meta["prob_class_1"] = test_prob
        test_meta["prob_class_0"] = 1.0 - test_prob
        test_meta["correct"] = test_meta["label"].astype(int).to_numpy() == test_pred
        test_meta.to_csv(diagnostics_out / f"{run.key}_svm_{family}_test_predictions.csv", index=False)
        svm_predictions[family] = {"prob": test_prob, "pred": test_pred, "meta": test_meta}

    dense_test = pred_df[pred_df["split_eval"].eq("test") | pred_df["split"].eq("test")].copy()
    dense_metrics = binary_metrics(
        dense_test["label"].astype(int).to_numpy(),
        dense_test["pred"].astype(int).to_numpy(),
        dense_test["prob_class_1"].astype(float).to_numpy(),
    )
    selected.append(
        {
            "model_key": run.key,
            "classifier": "original_head",
            "selected_by": "checkpoint_val_f1",
            **{f"test_{k}": v for k, v in dense_metrics.items()},
        }
    )

    figures = []
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    plot_df = pd.DataFrame(
        {
            "PC1": emb_pca[:, 0],
            "PC2": emb_pca[:, 1],
            "label": np.where(labels == 1, "Clase 1", "Clase 0"),
            "split": splits,
        }
    )
    markers = {"train": "o", "val": "s", "test": "^"}
    for split, marker in markers.items():
        sdf = plot_df[plot_df["split"] == split]
        sns.scatterplot(
            data=sdf,
            x="PC1",
            y="PC2",
            hue="label",
            style="split",
            markers={split: marker},
            palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
            ax=ax,
            s=38,
            edgecolor="white",
            linewidth=0.3,
            legend=False,
        )
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="label",
        style="split",
        markers=markers,
        palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
        ax=ax,
        s=38,
        edgecolor="white",
        linewidth=0.3,
    )
    ev = pca.explained_variance_ratio_
    ax.set_title(f"{run.label}: PCA de embeddings (PCA ajustado solo en train)")
    ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% var train)")
    ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}% var train)")
    ax.legend(frameon=True, loc="best")
    figures += save_fig(fig, figures_out, f"{run.key}_embedding_pca_trainfit")

    tsne_perplexity = min(30, max(5, (len(emb_pca) - 1) // 4))
    tsne = TSNE(n_components=2, perplexity=tsne_perplexity, random_state=42, init="pca", learning_rate="auto")
    tsne_xy = tsne.fit_transform(emb_pca)
    tsne_df = pd.DataFrame(
        {
            "TSNE1": tsne_xy[:, 0],
            "TSNE2": tsne_xy[:, 1],
            "label": np.where(labels == 1, "Clase 1", "Clase 0"),
            "split": splits,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.scatterplot(
        data=tsne_df,
        x="TSNE1",
        y="TSNE2",
        hue="label",
        style="split",
        markers=markers,
        palette={"Clase 0": OKABE_ITO["blue"], "Clase 1": OKABE_ITO["orange"]},
        ax=ax,
        s=38,
        edgecolor="white",
        linewidth=0.3,
    )
    ax.set_title(f"{run.label}: t-SNE exploratorio sobre PCA train-fit")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(frameon=True, loc="best")
    figures += save_fig(fig, figures_out, f"{run.key}_embedding_tsne_exploratory")

    return pd.DataFrame(grid_rows), pd.DataFrame(selected), figures


def plot_history(runs: list[RunSpec], figures_out: Path) -> list[str]:
    figures = []
    fig, axes = plt.subplots(len(runs), 2, figsize=(12, 4.2 * len(runs)), sharex=False)
    if len(runs) == 1:
        axes = np.array([axes])

    for i, run in enumerate(runs):
        history = pd.read_csv(run.run_dir / "history.csv")
        config = read_json(run.run_dir / "config.json")
        best_epoch = int(config["best_epoch"])
        row = history[history["epoch"] == best_epoch].iloc[0]

        ax = axes[i, 0]
        ax.plot(history["epoch"], history["train_loss"], label="train loss", color=OKABE_ITO["blue"], lw=1.6)
        ax.plot(history["epoch"], history["val_loss"], label="val loss", color=OKABE_ITO["orange"], lw=1.6)
        ax.axvline(best_epoch, color=OKABE_ITO["red"], lw=1.2, ls="--", label=f"best val F1: {best_epoch}")
        ax.scatter([best_epoch], [row["val_loss"]], color=OKABE_ITO["red"], s=26, zorder=4)
        ax.set_title(f"{run.label}: loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Focal loss")
        ax.legend(frameon=True, loc="best")

        ax = axes[i, 1]
        ax.plot(history["epoch"], history["val_f1"], label="val F1", color=OKABE_ITO["green"], lw=1.6)
        ax.plot(history["epoch"], history["val_mcc"], label="val MCC", color=OKABE_ITO["purple"], lw=1.6)
        ax.axvline(best_epoch, color=OKABE_ITO["red"], lw=1.2, ls="--", label=f"best val F1: {best_epoch}")
        ax.scatter([best_epoch], [row["val_f1"]], color=OKABE_ITO["red"], s=26, zorder=4)
        ax.set_title(f"{run.label}: metricas de validacion")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Valor")
        ax.set_ylim(-0.05, 1.02)
        ax.legend(frameon=True, loc="best")

    fig.suptitle("Curvas full_cpu con checkpoint seleccionado por val F1", y=1.01, fontsize=13)
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "history_full_cpu_loss_val_metrics")
    return figures


def plot_confusion_matrices(predictions_by_model: dict[str, pd.DataFrame], figures_out: Path) -> list[str]:
    figures = []
    for model_key, df in predictions_by_model.items():
        test = df[df["split_eval"].eq("test") | df["split"].eq("test")].copy()
        y_true = test["label"].astype(int).to_numpy()
        y_pred = test["pred"].astype(int).to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        annot = np.empty_like(cm).astype(object)
        for r in range(2):
            for c in range(2):
                annot[r, c] = f"{cm[r, c]}\n{row_pct[r, c] * 100:.1f}% fila"

        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=sns.color_palette("Blues", as_cmap=True),
            cbar=False,
            square=True,
            linewidths=0.7,
            linecolor="white",
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=ax,
        )
        ax.set_title(f"{model_key}: matriz de confusion test")
        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Clase real")
        figures += save_fig(fig, figures_out, f"{model_key}_confusion_matrix_test_counts_pct")
    return figures


def plot_roc_pr(predictions_by_name: dict[str, pd.DataFrame], figures_out: Path) -> list[str]:
    figures = []
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    colors = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["purple"], OKABE_ITO["red"]]
    for idx, (name, df) in enumerate(predictions_by_name.items()):
        test = df[df.get("split_eval", df.get("split", pd.Series(index=df.index, dtype=str))).eq("test") | df["split"].eq("test")].copy()
        y_true = test["label"].astype(int).to_numpy()
        prob = test["prob_class_1"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        roc_auc = roc_auc_score(y_true, prob)
        pr_auc = average_precision_score(y_true, prob)
        color = colors[idx % len(colors)]
        axes[0].plot(fpr, tpr, lw=1.8, color=color, label=f"{name} (AUC={roc_auc:.3f})")
        axes[1].plot(recall, precision, lw=1.8, color=color, label=f"{name} (AP={pr_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#777777", lw=1.0, ls="--", label="azar")
    axes[0].set_title("ROC test")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=True, loc="lower right")

    base_rate = next(iter(predictions_by_name.values()))
    test_base = base_rate[base_rate["split"].eq("test")]
    axes[1].axhline(test_base["label"].mean(), color="#777777", lw=1.0, ls="--", label="prevalencia test")
    axes[1].set_title("Precision-recall test")
    axes[1].set_xlabel("Recall / sensitivity")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=True, loc="best")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "comparison_roc_pr_test_models")
    return figures


def plot_probability_histograms(predictions_by_model: dict[str, pd.DataFrame], figures_out: Path) -> list[str]:
    figures = []
    fig, axes = plt.subplots(len(predictions_by_model), 2, figsize=(11.5, 4.0 * len(predictions_by_model)), sharex=True, sharey=False)
    if len(predictions_by_model) == 1:
        axes = np.array([axes])
    for i, (model_key, df) in enumerate(predictions_by_model.items()):
        test = df[df["split"].eq("test") | df["split_eval"].eq("test")].copy()
        test["real"] = np.where(test["label"].astype(int) == 1, "Real clase 1", "Real clase 0")
        test["predicha"] = np.where(test["pred"].astype(int) == 1, "Pred clase 1", "Pred clase 0")
        sns.histplot(
            data=test,
            x="prob_class_1",
            hue="real",
            bins=np.linspace(0, 1, 16),
            multiple="layer",
            stat="count",
            common_norm=False,
            palette={"Real clase 0": OKABE_ITO["blue"], "Real clase 1": OKABE_ITO["orange"]},
            ax=axes[i, 0],
        )
        axes[i, 0].axvline(0.5, color=OKABE_ITO["red"], ls="--", lw=1.0)
        axes[i, 0].set_title(f"{model_key}: probabilidad clase 1 por clase real")
        axes[i, 0].set_xlabel("P(clase 1)")
        axes[i, 0].set_ylabel("Imagenes")

        sns.histplot(
            data=test,
            x="prob_class_1",
            hue="predicha",
            bins=np.linspace(0, 1, 16),
            multiple="layer",
            stat="count",
            common_norm=False,
            palette={"Pred clase 0": OKABE_ITO["sky"], "Pred clase 1": OKABE_ITO["green"]},
            ax=axes[i, 1],
        )
        axes[i, 1].axvline(0.5, color=OKABE_ITO["red"], ls="--", lw=1.0)
        axes[i, 1].set_title(f"{model_key}: probabilidad clase 1 por prediccion")
        axes[i, 1].set_xlabel("P(clase 1)")
        axes[i, 1].set_ylabel("Imagenes")
    fig.tight_layout()
    figures += save_fig(fig, figures_out, "probability_histograms_test")
    return figures


def load_display_image(path: str | Path, size: int = 180) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    left = (size - img.width) // 2
    top = (size - img.height) // 2
    canvas.paste(img, (left, top))
    return canvas


def make_error_gallery(pred_df: pd.DataFrame, figures_out: Path, model_key: str) -> list[str]:
    test = pred_df[pred_df["split"].eq("test") | pred_df["split_eval"].eq("test")].copy()
    test["confidence"] = test[["prob_class_0", "prob_class_1"]].max(axis=1)
    test["margin_from_0_5"] = (test["prob_class_1"] - 0.5).abs()
    test["error_type"] = np.select(
        [
            (test["label"] == 0) & (test["pred"] == 0),
            (test["label"] == 1) & (test["pred"] == 1),
            (test["label"] == 0) & (test["pred"] == 1),
            (test["label"] == 1) & (test["pred"] == 0),
        ],
        ["TN", "TP", "FP", "FN"],
        default="UNK",
    )

    selected_parts = []
    for kind in ["TN", "TP", "FP", "FN"]:
        subset = test[test["error_type"].eq(kind)].sort_values("confidence", ascending=False).head(3)
        selected_parts.append(subset)
    selected_parts.append(test[~test["correct"].astype(bool)].sort_values("confidence", ascending=False).head(4))
    selected_parts.append(test.sort_values("margin_from_0_5", ascending=True).head(4))
    selected = pd.concat(selected_parts, ignore_index=True).drop_duplicates("ref").head(20)
    selected.to_csv(figures_out.parent / "diagnostics_post_grouped_split" / f"{model_key}_gallery_selected_cases.csv", index=False)

    cols = 5
    rows = int(math.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.35, rows * 2.9))
    axes = np.array(axes).reshape(rows, cols)
    for ax in axes.ravel():
        ax.axis("off")

    for idx, (_, row) in enumerate(selected.iterrows()):
        ax = axes[idx // cols, idx % cols]
        img = load_display_image(row["img_path"], size=220)
        ax.imshow(img)
        ax.axis("off")
        title = (
            f"{row['error_type']} | y={int(row['label'])} p={int(row['pred'])}\n"
            f"P1={float(row['prob_class_1']):.3f} conf={float(row['confidence']):.3f}\n"
            f"{str(row['ref'])[:28]}"
        )
        ax.set_title(title, fontsize=7.5, pad=3)

    fig.suptitle(f"{model_key}: galeria de aciertos, errores e incertidumbre en test", y=1.01, fontsize=12)
    fig.tight_layout()
    return save_fig(fig, figures_out, f"{model_key}_error_uncertainty_gallery")


class GradCAM:
    def __init__(self, model: DenseNet121OptunaNoDownload, target_module: nn.Module):
        self.model = model
        self.target_module = target_module
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.handles = [
            target_module.register_forward_hook(self._forward_hook),
            target_module.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor, ...],
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        acts = self.activations[0]
        grads = self.gradients[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)
        cam = F.relu(cam)
        cam_np = cam.detach().cpu().numpy()
        if np.nanmax(cam_np) > np.nanmin(cam_np):
            cam_np = (cam_np - np.nanmin(cam_np)) / (np.nanmax(cam_np) - np.nanmin(cam_np))
        else:
            cam_np = np.zeros_like(cam_np)
        cam_np = cv2.resize(cam_np, (input_tensor.shape[-1], input_tensor.shape[-2]), interpolation=cv2.INTER_CUBIC)
        cam_np = np.clip(cam_np, 0.0, 1.0)
        probs = torch.softmax(logits.detach(), dim=1).cpu().numpy()[0]
        return cam_np.astype(np.float32), probs


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    heat = heatmap_rgb(cam).astype(np.float32) / 255.0
    out = (1 - alpha) * np.clip(image, 0, 1) + alpha * heat
    return np.clip(out, 0, 1)


def select_gradcam_cases(pred_df: pd.DataFrame) -> pd.DataFrame:
    test = pred_df[pred_df["split"].eq("test") | pred_df["split_eval"].eq("test")].copy()
    test["confidence"] = test[["prob_class_0", "prob_class_1"]].max(axis=1)
    test["margin_from_0_5"] = (test["prob_class_1"] - 0.5).abs()
    test["error_type"] = np.select(
        [
            (test["label"] == 0) & (test["pred"] == 0),
            (test["label"] == 1) & (test["pred"] == 1),
            (test["label"] == 0) & (test["pred"] == 1),
            (test["label"] == 1) & (test["pred"] == 0),
        ],
        ["TN", "TP", "FP", "FN"],
        default="UNK",
    )
    pieces = []
    for kind in ["TN", "TP", "FP", "FN"]:
        pieces.append(test[test["error_type"].eq(kind)].sort_values("confidence", ascending=False).head(2))
    pieces.append(test[~test["correct"].astype(bool)].sort_values("confidence", ascending=False).head(2))
    pieces.append(test.sort_values("margin_from_0_5", ascending=True).head(2))
    selected = pd.concat(pieces, ignore_index=True).drop_duplicates("ref").head(12)
    return selected.reset_index(drop=True)


def make_gradcam_figures(
    run: RunSpec,
    model: DenseNet121OptunaNoDownload,
    pred_df: pd.DataFrame,
    X_by_ref: dict[str, np.ndarray],
    figures_out: Path,
    diagnostics_out: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, list[str]]:
    selected = select_gradcam_cases(pred_df)
    selected.to_csv(diagnostics_out / f"{run.key}_gradcam_selected_cases.csv", index=False)
    gradcam = GradCAM(model, model.densenet.features.denseblock4)
    rows = []
    n = len(selected)
    fig, axes = plt.subplots(n, 4, figsize=(10.5, 2.5 * n))
    if n == 1:
        axes = np.array([axes])
    for i, (_, row) in enumerate(selected.iterrows()):
        ref = str(row["ref"])
        image = X_by_ref[ref]
        tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        pred_class = int(row["pred"])
        cam, probs = gradcam(tensor, class_idx=pred_class)
        mean_cam = float(cam.mean())
        max_cam = float(cam.max())
        center = float(cam[32:96, 32:96].mean())
        border = float(np.concatenate([cam[:16].ravel(), cam[-16:].ravel(), cam[:, :16].ravel(), cam[:, -16:].ravel()]).mean())
        rows.append(
            {
                "model_key": run.key,
                "ref": ref,
                "error_type": row["error_type"],
                "label": int(row["label"]),
                "pred": pred_class,
                "prob_class_1_csv": float(row["prob_class_1"]),
                "prob_class_1_recomputed": float(probs[1]),
                "gradcam_class": pred_class,
                "cam_mean": mean_cam,
                "cam_max": max_cam,
                "cam_center_mean_32_96": center,
                "cam_border_mean_16px": border,
                "center_minus_border": center - border,
            }
        )
        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original", fontsize=8)
        axes[i, 1].imshow(cam, cmap="viridis", vmin=0, vmax=1)
        axes[i, 1].set_title("Heatmap", fontsize=8)
        axes[i, 2].imshow(overlay_cam(image, cam))
        axes[i, 2].set_title("Overlay", fontsize=8)
        pred_text = (
            f"{row['error_type']} | y={int(row['label'])} pred={pred_class}\n"
            f"P1={float(row['prob_class_1']):.3f} | ref={ref[:22]}"
        )
        axes[i, 3].imshow(image)
        axes[i, 3].text(
            0.02,
            0.98,
            pred_text,
            transform=axes[i, 3].transAxes,
            va="top",
            ha="left",
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.65, "boxstyle": "round,pad=0.3"},
        )
        axes[i, 3].set_title("Prediccion", fontsize=8)
        for j in range(4):
            axes[i, j].axis("off")
    gradcam.close()
    fig.suptitle(f"{run.label}: Grad-CAM clase predicha en test", y=1.002, fontsize=13)
    fig.tight_layout()
    figures = save_fig(fig, figures_out, f"{run.key}_gradcam_predicted_class_gallery")
    return pd.DataFrame(rows), figures


def make_gradcam_comparison(
    selected_refs: list[str],
    runs: list[RunSpec],
    models: dict[str, DenseNet121OptunaNoDownload],
    predictions_by_model: dict[str, pd.DataFrame],
    X_by_model_ref: dict[str, dict[str, np.ndarray]],
    figures_out: Path,
    device: torch.device,
) -> list[str]:
    rows = []
    for ref in selected_refs[:8]:
        for run in runs:
            df = predictions_by_model[run.key]
            row = df[(df["ref"].astype(str) == ref) & (df["split"].eq("test") | df["split_eval"].eq("test"))]
            if row.empty:
                continue
            rows.append((ref, run, row.iloc[0]))
    if not rows:
        return []

    fig, axes = plt.subplots(len(selected_refs[:8]), 1 + len(runs), figsize=(3.2 * (1 + len(runs)), 2.8 * len(selected_refs[:8])))
    axes = np.array(axes).reshape(len(selected_refs[:8]), 1 + len(runs))
    gradcams = {run.key: GradCAM(models[run.key], models[run.key].densenet.features.denseblock4) for run in runs}
    for i, ref in enumerate(selected_refs[:8]):
        base_image = X_by_model_ref["densenet0"][ref]
        axes[i, 0].imshow(base_image)
        axes[i, 0].set_title(f"Original\n{ref[:24]}", fontsize=8)
        axes[i, 0].axis("off")
        for j, run in enumerate(runs, start=1):
            df = predictions_by_model[run.key]
            row = df[(df["ref"].astype(str) == ref) & (df["split"].eq("test") | df["split_eval"].eq("test"))].iloc[0]
            image = X_by_model_ref[run.key][ref]
            tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            cam, _ = gradcams[run.key](tensor, class_idx=int(row["pred"]))
            axes[i, j].imshow(overlay_cam(image, cam))
            axes[i, j].set_title(
                f"{run.label}\n{row['error_type']} y={int(row['label'])} p={int(row['pred'])} P1={float(row['prob_class_1']):.2f}",
                fontsize=8,
            )
            axes[i, j].axis("off")
    for gradcam in gradcams.values():
        gradcam.close()
    fig.suptitle("Comparativa Grad-CAM: DenseNet0 vs CLAHE DenseNet0", y=1.002, fontsize=13)
    fig.tight_layout()
    return save_fig(fig, figures_out, "gradcam_densenet0_vs_clahe_comparison")


def make_gradcam_sanity(
    run: RunSpec,
    trained_model: DenseNet121OptunaNoDownload,
    pred_df: pd.DataFrame,
    X_by_ref: dict[str, np.ndarray],
    figures_out: Path,
    diagnostics_out: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, list[str]]:
    random_model = load_model(run, device, random_weights=True)
    trained_cam = GradCAM(trained_model, trained_model.densenet.features.denseblock4)
    random_cam = GradCAM(random_model, random_model.densenet.features.denseblock4)
    selected = select_gradcam_cases(pred_df).head(6)
    rows = []
    fig, axes = plt.subplots(len(selected), 4, figsize=(10.0, 2.5 * len(selected)))
    axes = np.array(axes).reshape(len(selected), 4)
    for i, (_, row) in enumerate(selected.iterrows()):
        ref = str(row["ref"])
        image = X_by_ref[ref]
        tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        pred_class = int(row["pred"])
        cam_trained, _ = trained_cam(tensor, class_idx=pred_class)
        cam_random, _ = random_cam(tensor, class_idx=pred_class)
        corr = np.corrcoef(cam_trained.ravel(), cam_random.ravel())[0, 1]
        if not np.isfinite(corr):
            corr = np.nan
        rows.append(
            {
                "model_key": run.key,
                "ref": ref,
                "error_type": row["error_type"],
                "label": int(row["label"]),
                "pred": pred_class,
                "trained_random_cam_corr": float(corr) if np.isfinite(corr) else None,
                "mean_abs_diff": float(np.mean(np.abs(cam_trained - cam_random))),
            }
        )
        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original", fontsize=8)
        axes[i, 1].imshow(overlay_cam(image, cam_trained))
        axes[i, 1].set_title("Modelo entrenado", fontsize=8)
        axes[i, 2].imshow(overlay_cam(image, cam_random))
        axes[i, 2].set_title("Pesos aleatorios", fontsize=8)
        axes[i, 3].imshow(np.abs(cam_trained - cam_random), cmap="magma", vmin=0, vmax=1)
        axes[i, 3].set_title(f"|diff| corr={corr:.2f}", fontsize=8)
        for j in range(4):
            axes[i, j].axis("off")
    trained_cam.close()
    random_cam.close()
    summary = pd.DataFrame(rows)
    summary.to_csv(diagnostics_out / f"{run.key}_gradcam_randomization_sanity.csv", index=False)
    fig.suptitle(f"{run.label}: sanity check Grad-CAM con pesos aleatorizados", y=1.002, fontsize=13)
    fig.tight_layout()
    return summary, save_fig(fig, figures_out, f"{run.key}_gradcam_randomization_sanity")


def make_activation_maps(
    run: RunSpec,
    model: DenseNet121OptunaNoDownload,
    pred_df: pd.DataFrame,
    X_by_ref: dict[str, np.ndarray],
    figures_out: Path,
    device: torch.device,
) -> list[str]:
    selected = select_gradcam_cases(pred_df).head(4)
    fig, axes = plt.subplots(len(selected), 5, figsize=(12.0, 2.7 * len(selected)))
    axes = np.array(axes).reshape(len(selected), 5)
    for i, (_, row) in enumerate(selected.iterrows()):
        ref = str(row["ref"])
        image = X_by_ref[ref]
        tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        with torch.no_grad():
            _, _, features = model.embeddings_and_logits(tensor)
        fmap = features[0].detach().cpu().numpy()
        mean_map = fmap.mean(axis=0)
        mean_map = (mean_map - mean_map.min()) / (mean_map.max() - mean_map.min() + 1e-8)
        variances = fmap.reshape(fmap.shape[0], -1).var(axis=1)
        top_channels = np.argsort(variances)[-3:][::-1]
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"{row['error_type']} | y={int(row['label'])} p={int(row['pred'])}\n{ref[:22]}", fontsize=8)
        axes[i, 1].imshow(cv2.resize(mean_map, (128, 128), interpolation=cv2.INTER_CUBIC), cmap="viridis", vmin=0, vmax=1)
        axes[i, 1].set_title("Media canales", fontsize=8)
        for j, channel in enumerate(top_channels, start=2):
            ch = fmap[channel]
            ch = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
            axes[i, j].imshow(cv2.resize(ch, (128, 128), interpolation=cv2.INTER_CUBIC), cmap="viridis", vmin=0, vmax=1)
            axes[i, j].set_title(f"Canal {channel}", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"{run.label}: mapas de activacion denseblock4", y=1.002, fontsize=13)
    fig.tight_layout()
    return save_fig(fig, figures_out, f"{run.key}_activation_maps_denseblock4")


def image_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def audit_external_dataset(manifest_df: pd.DataFrame, diagnostics_out: Path, figures_out: Path) -> tuple[dict[str, Any], list[str]]:
    ext_dir = REPO_ROOT / "data_aug" / "malignant_lesions_foraug"
    schema = pd.DataFrame(
        columns=[
            "path",
            "filename",
            "sha256",
            "width",
            "height",
            "file_size_bytes",
            "class_label",
            "stage",
            "origin",
            "known_license_or_source",
            "notes",
        ]
    )
    schema.to_csv(diagnostics_out / "external_dataset_manifest_schema.csv", index=False)

    if not ext_dir.exists():
        summary = {
            "external_dir": str(ext_dir.relative_to(REPO_ROOT)),
            "available": False,
            "message": "Directory data_aug/malignant_lesions_foraug is not available in this workspace.",
            "recommendation": "Do not mix external data. Keep as pending audit until files, provenance and ROI policy are present.",
        }
        (diagnostics_out / "external_dataset_audit_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return summary, []

    files = sorted(
        p for p in ext_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    rows = []
    for path in files:
        try:
            data = path.read_bytes()
            img = Image.open(path).convert("RGB")
            rows.append(
                {
                    "path": str(path.relative_to(REPO_ROOT)),
                    "filename": path.name,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "width": int(img.width),
                    "height": int(img.height),
                    "aspect_ratio": float(img.width / img.height),
                    "file_size_bytes": int(path.stat().st_size),
                    "class_label": 1,
                    "stage": 2,
                    "origin": "unknown_external_malignant_lesions_foraug",
                    "known_license_or_source": "unknown",
                    "dhash": image_dhash(img),
                    "mean_r": float(np.asarray(img)[:, :, 0].mean()),
                    "mean_g": float(np.asarray(img)[:, :, 1].mean()),
                    "mean_b": float(np.asarray(img)[:, :, 2].mean()),
                    "notes": "requires provenance/ROI review before use",
                }
            )
        except Exception as exc:  # pragma: no cover - diagnostic robustness
            rows.append({"path": str(path.relative_to(REPO_ROOT)), "filename": path.name, "error": str(exc)})
    ext_manifest = pd.DataFrame(rows)
    ext_manifest.to_csv(diagnostics_out / "external_dataset_manifest_observed.csv", index=False)

    roi_hashes = []
    for path in manifest_df["img_path"].astype(str).unique():
        p = Path(path)
        try:
            data = p.read_bytes()
            img = Image.open(p).convert("RGB")
            roi_hashes.append({"path": str(p), "sha256": hashlib.sha256(data).hexdigest(), "dhash": image_dhash(img)})
        except Exception:
            continue
    roi_hash_df = pd.DataFrame(roi_hashes)
    duplicate_rows = []
    if not ext_manifest.empty and "sha256" in ext_manifest.columns:
        exact = ext_manifest.merge(roi_hash_df, on="sha256", how="inner", suffixes=("_external", "_roi"))
        exact["duplicate_type"] = "exact_sha256"
        duplicate_rows.append(exact)
    if not ext_manifest.empty and "dhash" in ext_manifest.columns and not roi_hash_df.empty:
        for _, ext in ext_manifest.dropna(subset=["dhash"]).iterrows():
            distances = roi_hash_df["dhash"].apply(lambda h: hamming_hex(str(ext["dhash"]), str(h)))
            close = roi_hash_df[distances <= 5].copy()
            if not close.empty:
                close["path_external"] = ext["path"]
                close["filename_external"] = ext["filename"]
                close["dhash_external"] = ext["dhash"]
                close["hamming_dhash"] = distances.loc[close.index].astype(int)
                close["duplicate_type"] = "perceptual_dhash_le_5"
                duplicate_rows.append(close)
    dup_df = pd.concat(duplicate_rows, ignore_index=True) if duplicate_rows else pd.DataFrame()
    dup_df.to_csv(diagnostics_out / "external_dataset_duplicate_candidates.csv", index=False)

    figures = []
    if len(ext_manifest) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
        sns.histplot(ext_manifest["width"].dropna(), ax=axes[0], color=OKABE_ITO["blue"], bins=20)
        axes[0].set_title("Dataset externo: anchura")
        axes[0].set_xlabel("pixeles")
        sns.histplot(ext_manifest["height"].dropna(), ax=axes[1], color=OKABE_ITO["orange"], bins=20)
        axes[1].set_title("Dataset externo: altura")
        axes[1].set_xlabel("pixeles")
        sns.histplot(ext_manifest["aspect_ratio"].dropna(), ax=axes[2], color=OKABE_ITO["green"], bins=20)
        axes[2].set_title("Dataset externo: ratio W/H")
        axes[2].set_xlabel("ratio")
        fig.tight_layout()
        figures += save_fig(fig, figures_out, "external_dataset_resolution_audit")

        sample = ext_manifest.head(20)
        cols = 5
        rows_n = int(math.ceil(len(sample) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.25, rows_n * 2.55))
        axes = np.array(axes).reshape(rows_n, cols)
        for ax in axes.ravel():
            ax.axis("off")
        for idx, (_, row) in enumerate(sample.iterrows()):
            ax = axes[idx // cols, idx % cols]
            img = load_display_image(REPO_ROOT / row["path"], size=210)
            ax.imshow(img)
            ax.set_title(f"{row['filename'][:22]}\n{int(row['width'])}x{int(row['height'])}", fontsize=7.5)
            ax.axis("off")
        fig.suptitle("Dataset externo: muestra visual para auditoria de dominio", y=1.01, fontsize=12)
        fig.tight_layout()
        figures += save_fig(fig, figures_out, "external_dataset_visual_sample")

    summary = {
        "external_dir": str(ext_dir.relative_to(REPO_ROOT)),
        "available": True,
        "n_images": int(len(ext_manifest)),
        "n_exact_or_perceptual_duplicate_candidates": int(len(dup_df)),
        "resolution_width_min": float(ext_manifest["width"].min()) if "width" in ext_manifest else None,
        "resolution_width_max": float(ext_manifest["width"].max()) if "width" in ext_manifest else None,
        "resolution_height_min": float(ext_manifest["height"].min()) if "height" in ext_manifest else None,
        "resolution_height_max": float(ext_manifest["height"].max()) if "height" in ext_manifest else None,
        "recommendation": "Do not mix yet; requires provenance, ROI/domain review and controlled split by origin.",
    }
    (diagnostics_out / "external_dataset_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary, figures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"))
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-gradcam", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    setup_style()
    diagnostics_existing = REPO_ROOT / "docs" / "auditoria" / "diagnostics_grouped_split"
    diagnostics_out = REPO_ROOT / "docs" / "auditoria" / "diagnostics_post_grouped_split"
    figures_out = REPO_ROOT / "docs" / "auditoria" / "figures_post_grouped_split_interpretabilidad"
    diagnostics_out.mkdir(parents=True, exist_ok=True)
    figures_out.mkdir(parents=True, exist_ok=True)

    artefact_manifest: list[dict[str, Any]] = []
    figures: list[str] = []

    histories = [summarize_history(run) for run in RUNS]
    (diagnostics_out / "history_overfit_summary.json").write_text(
        json.dumps(histories, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.json_normalize(histories).to_csv(diagnostics_out / "history_overfit_summary.csv", index=False)
    figures += plot_history(RUNS, figures_out)

    predictions_by_model = {run.key: load_all_split_predictions(run, diagnostics_existing) for run in RUNS}
    metric_table = split_metric_table(predictions_by_model)
    metric_table.to_csv(diagnostics_out / "metrics_train_val_test_from_predictions.csv", index=False)
    figures += plot_confusion_matrices(predictions_by_model, figures_out)
    figures += plot_probability_histograms(predictions_by_model, figures_out)
    figures += plot_roc_pr({run.label: predictions_by_model[run.key] for run in RUNS}, figures_out)
    figures += make_error_gallery(predictions_by_model["densenet0"], figures_out, "densenet0")

    manifest_path = Path(args.manifest)
    X_raw, y, metadata, _splits = prepare_arrays(manifest_path, args.target_size)
    X_by_model = {
        "densenet0": X_raw,
        "clahe_densenet0": _apply_clahe_batch(X_raw),
    }
    X_by_model_ref = {
        run.key: {str(ref): X_by_model[run.key][idx] for idx, ref in enumerate(metadata["ref"].astype(str))}
        for run in RUNS
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: dict[str, DenseNet121OptunaNoDownload] = {}
    embedding_grid_rows = []
    embedding_selected_rows = []
    gradcam_rows = []
    sanity_rows = []

    if not args.skip_gradcam or not args.skip_embeddings:
        for run in RUNS:
            models[run.key] = load_model(run, device)

    if not args.skip_embeddings:
        for run in RUNS:
            embeddings, probs = extract_embeddings(models[run.key], X_by_model[run.key], args.batch_size, device)
            grid_df, selected_df, emb_figures = run_embedding_svm(
                run,
                embeddings,
                metadata,
                predictions_by_model[run.key],
                diagnostics_out,
                figures_out,
            )
            embedding_grid_rows.append(grid_df)
            embedding_selected_rows.append(selected_df)
            figures += emb_figures

        svm_grid = pd.concat(embedding_grid_rows, ignore_index=True)
        svm_selected = pd.concat(embedding_selected_rows, ignore_index=True)
        svm_grid.to_csv(diagnostics_out / "embedding_svm_validation_grid.csv", index=False)
        svm_selected.to_csv(diagnostics_out / "embedding_svm_selected_test_results.csv", index=False)

        svm_prediction_dfs = {}
        for path in sorted(diagnostics_out.glob("*_svm_*_test_predictions.csv")):
            label = path.stem.replace("_test_predictions", "")
            df = pd.read_csv(path)
            df["split_eval"] = "test"
            svm_prediction_dfs[label] = df
        comparison_inputs = {run.label: predictions_by_model[run.key] for run in RUNS}
        comparison_inputs.update(svm_prediction_dfs)
        figures += plot_roc_pr(comparison_inputs, figures_out)

    if not args.skip_gradcam:
        for run in RUNS:
            grad_df, grad_figs = make_gradcam_figures(
                run,
                models[run.key],
                predictions_by_model[run.key],
                X_by_model_ref[run.key],
                figures_out,
                diagnostics_out,
                device,
            )
            gradcam_rows.append(grad_df)
            figures += grad_figs
            figures += make_activation_maps(
                run,
                models[run.key],
                predictions_by_model[run.key],
                X_by_model_ref[run.key],
                figures_out,
                device,
            )

        sanity_df, sanity_figs = make_gradcam_sanity(
            RUNS[0],
            models[RUNS[0].key],
            predictions_by_model[RUNS[0].key],
            X_by_model_ref[RUNS[0].key],
            figures_out,
            diagnostics_out,
            device,
        )
        sanity_rows.append(sanity_df)
        figures += sanity_figs

        selected_refs = pd.read_csv(diagnostics_out / "densenet0_gradcam_selected_cases.csv")["ref"].astype(str).tolist()
        figures += make_gradcam_comparison(
            selected_refs,
            RUNS,
            models,
            predictions_by_model,
            X_by_model_ref,
            figures_out,
            device,
        )

        pd.concat(gradcam_rows, ignore_index=True).to_csv(diagnostics_out / "gradcam_quantitative_summary.csv", index=False)
        pd.concat(sanity_rows, ignore_index=True).to_csv(diagnostics_out / "gradcam_sanity_summary.csv", index=False)

    external_summary, external_figures = audit_external_dataset(metadata, diagnostics_out, figures_out)
    figures += external_figures

    for rel in sorted(set(figures)):
        p = REPO_ROOT / rel
        artefact_manifest.append(
            {
                "path": rel,
                "kind": p.suffix.lower().lstrip("."),
                "size_bytes": int(p.stat().st_size) if p.exists() else None,
            }
        )
    for p in sorted(diagnostics_out.glob("*")):
        if p.is_file():
            artefact_manifest.append(
                {
                    "path": str(p.relative_to(REPO_ROOT)),
                    "kind": p.suffix.lower().lstrip("."),
                    "size_bytes": int(p.stat().st_size),
                }
            )
    pd.DataFrame(artefact_manifest).drop_duplicates("path").to_csv(
        diagnostics_out / "manifest_post_grouped_split_diagnostics.csv",
        index=False,
    )

    summary = {
        "device": str(device),
        "runs": [run.key for run in RUNS],
        "manifest": str(manifest_path.relative_to(REPO_ROOT)),
        "n_images": int(len(metadata)),
        "figures_written": len(set(figures)),
        "external_dataset": external_summary,
        "notes": [
            "No split was recreated.",
            "No training or Optuna was executed.",
            "PCA for SVM was fitted on train embeddings only.",
            f"Grad-CAM randomization sanity seed: {RANDOM_SANITY_SEED}.",
            "UMAP was not executed because umap-learn is not installed in gandalf.",
        ],
    }
    (diagnostics_out / "diagnostic_run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
