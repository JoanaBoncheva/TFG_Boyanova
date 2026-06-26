"""Post-hoc diagnostics for grouped quantum DenseNet channel runs.

This script is reporting-only. It reads completed quantum DenseNet runs, extracts
embeddings, trains auxiliary SVM heads with train-fit/validation selection,
optionally evaluates them on test only when test predictions are already present
or --allow-test-analysis is passed, generates exploratory Grad-CAM overlays on
quantum feature maps, and writes bootstrap intervals from saved test predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_grouped_quantum_densenet_channels as qdc  # noqa: E402

METRICS = ("accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc")


@dataclass(frozen=True)
class RunSpec:
    key: str
    label: str
    path: Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, default=[])
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quantum-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-gradcam-cases", type=int, default=10)
    parser.add_argument("--gradcam-split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-test-analysis", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-gradcam", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--run-umap", action="store_true")
    return parser.parse_args(argv)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "run"


def discover_runs(args: argparse.Namespace) -> list[RunSpec]:
    paths = list(args.run_dir)
    if args.runs_root is not None:
        paths.extend(sorted(path for path in args.runs_root.iterdir() if (path / "config.json").exists()))
    unique: list[Path] = []
    for path in paths:
        path = path.resolve()
        if path not in unique:
            unique.append(path)
    runs = []
    for idx, path in enumerate(unique, start=1):
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"Missing config.json in run dir: {path}")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        key = safe_name(str(config.get("model_key") or path.name))
        if any(run.key == key for run in runs):
            key = f"{key}_{idx}"
        runs.append(RunSpec(key=key, label=str(config.get("model_key") or path.name), path=path))
    if not runs:
        raise SystemExit("Pass --run-dir or --runs-root.")
    return runs


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    accuracy = float((tp + tn) / len(y_true)) if len(y_true) else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    f1 = float((2 * precision * sensitivity) / (precision + sensitivity)) if (precision + sensitivity) else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = float("nan")
    return {
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def config_namespace(config: dict[str, Any]) -> argparse.Namespace:
    defaults = qdc.parse_args([])
    values = vars(defaults)
    for key, value in config.items():
        if key in values:
            values[key] = value
    return argparse.Namespace(**values)


def load_manifest(config: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    manifest_path = Path(config.get("quantum_manifest", ""))
    if args.quantum_root is not None:
        manifest_path = args.quantum_root / "quantum_manifest.csv"
    manifest = qdc.read_quantum_manifest(manifest_path, check_paths=False)
    quantum_root = args.quantum_root
    if quantum_root is not None:
        manifest = manifest.copy()
        manifest["quantum_path"] = [str(quantum_root / split / Path(path).name) for split, path in zip(manifest["split"], manifest["quantum_path"])]
    missing = manifest["quantum_path"].map(lambda value: not Path(value).exists())
    if bool(missing.any()):
        examples = manifest.loc[missing, "quantum_path"].head(3).tolist()
        raise FileNotFoundError(f"Missing quantum maps. Pass --quantum-root if paths moved. Examples: {examples}")
    return manifest.reset_index(drop=True)


def load_run_model(run: RunSpec, args: argparse.Namespace):
    import torch

    config = json.loads((run.path / "config.json").read_text(encoding="utf-8"))
    ns = config_namespace(config)
    device = qdc.resolve_device(args.device)
    selected_channels = [int(value) for value in config["selected_channels"]]
    model = qdc.create_model(ns, input_channels=len(selected_channels), device=device)
    checkpoint = torch.load(run.path / "checkpoint_best_val.pt", map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return config, ns, selected_channels, model, device


def build_loaders(run: RunSpec, config: dict[str, Any], ns: argparse.Namespace, selected_channels: list[int], args: argparse.Namespace):
    manifest = load_manifest(config, args)
    rows_by_split = qdc.split_rows(manifest, ns)
    stats_path = run.path / "channel_stats_train.csv"
    channel_stats = pd.read_csv(stats_path) if stats_path.exists() else qdc.compute_channel_stats(rows_by_split["train"])
    datasets, loaders = qdc.make_datasets_and_loaders(rows_by_split, selected_channels, channel_stats, ns)
    return rows_by_split, datasets, loaders


def extract_dense_features(model: Any, x: Any) -> tuple[Any, Any, Any]:
    import torch
    import torch.nn.functional as F

    features = model.features(x)
    out = F.relu(features, inplace=False)
    pooled = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
    logits = model.classifier(pooled)
    return pooled, logits, features


def extract_representations(run: RunSpec, model: Any, loaders: dict[str, Any], rows_by_split: dict[str, pd.DataFrame], device: Any, batch_size: int, diagnostics_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    import torch

    embeddings: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []
    meta_frames: list[pd.DataFrame] = []
    activation_rows: list[dict[str, Any]] = []
    for split in ["train", "val", "test"]:
        loader = loaders[split]
        meta = rows_by_split[split].reset_index(drop=True).copy()
        split_embeddings: list[np.ndarray] = []
        split_logits: list[np.ndarray] = []
        split_probs: list[np.ndarray] = []
        cursor = 0
        with torch.no_grad():
            for x, _y in loader:
                x = x.to(device)
                emb, logits, features = extract_dense_features(model, x)
                prob = torch.softmax(logits, dim=1)
                emb_np = emb.detach().cpu().numpy()
                logits_np = logits.detach().cpu().numpy()
                prob_np = prob.detach().cpu().numpy()
                split_embeddings.append(emb_np)
                split_logits.append(logits_np)
                split_probs.append(prob_np)
                fmap = features.detach().cpu().numpy()
                for local_idx in range(fmap.shape[0]):
                    values = fmap[local_idx].ravel()
                    activation_rows.append(
                        {
                            "model_key": run.key,
                            "split": split,
                            "row_index": cursor + local_idx,
                            "activation_mean": float(values.mean()),
                            "activation_std": float(values.std()),
                            "activation_min": float(values.min()),
                            "activation_max": float(values.max()),
                        }
                    )
                cursor += len(x)
        emb_split = np.vstack(split_embeddings)
        logits_split = np.vstack(split_logits)
        probs_split = np.vstack(split_probs)
        meta["split"] = split
        meta_frames.append(meta)
        embeddings.append(emb_split)
        logits_all.append(logits_split)
        probs_all.append(probs_split)
    metadata = pd.concat(meta_frames, ignore_index=True, sort=False)
    emb = np.vstack(embeddings).astype(np.float32)
    logits = np.vstack(logits_all).astype(np.float32)
    probs = np.vstack(probs_all).astype(np.float32)
    np.savez_compressed(diagnostics_dir / f"{run.key}_embeddings_logits_all_splits.npz", embeddings=emb, logits=logits, probs=probs)
    metadata.to_csv(diagnostics_dir / f"{run.key}_embedding_metadata_all_splits.csv", index=False)
    pd.DataFrame(activation_rows).to_csv(diagnostics_dir / f"{run.key}_denseblock4_activation_summary.csv", index=False)
    return emb, metadata


def run_svm(run: RunSpec, embeddings: np.ndarray, metadata: pd.DataFrame, diagnostics_dir: Path, allow_test: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = metadata["label"].astype(int).to_numpy()
    split_values = metadata["split"].astype(str).to_numpy()
    train_mask = split_values == "train"
    val_mask = split_values == "val"
    test_mask = split_values == "test"
    n_components = int(min(32, embeddings[train_mask].shape[0] - 1, embeddings.shape[1]))
    scaler = StandardScaler().fit(embeddings[train_mask])
    pca = PCA(n_components=n_components, random_state=42).fit(scaler.transform(embeddings[train_mask]))
    emb_pca = pca.transform(scaler.transform(embeddings))

    search = {
        "linear": [{"kernel": "linear", "C": c, "gamma": "scale"} for c in [0.01, 0.1, 1.0, 10.0, 100.0]],
        "rbf": [
            {"kernel": "rbf", "C": c, "gamma": gamma}
            for c in [0.01, 0.1, 1.0, 10.0, 100.0]
            for gamma in ["scale", 0.001, 0.01, 0.1, 1.0]
        ],
    }
    grid_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for family, param_grid in search.items():
        best: dict[str, Any] | None = None
        for params in param_grid:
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
            rank = (float(val_metrics["f1"]), float(val_metrics["mcc"]), float(val_metrics.get("pr_auc", 0.0)))
            if best is None or rank > best["rank"]:
                best = {"rank": rank, "clf": clf, "params": params, "val_metrics": val_metrics}
        assert best is not None
        selected = {
            "model_key": run.key,
            "classifier": f"svm_{family}",
            "selected_by": "val_f1_then_mcc_then_pr_auc",
            "C": best["params"]["C"],
            "gamma": best["params"]["gamma"],
            "pca_components": n_components,
            "pca_train_explained_variance": float(pca.explained_variance_ratio_.sum()),
            **{f"val_{key}": value for key, value in best["val_metrics"].items()},
        }
        if allow_test:
            clf = best["clf"]
            test_prob = clf.predict_proba(emb_pca[test_mask])[:, 1]
            test_pred = (test_prob >= 0.5).astype(int)
            test_metrics = binary_metrics(labels[test_mask], test_pred, test_prob)
            selected.update({f"test_{key}": value for key, value in test_metrics.items()})
            pred_meta = metadata.loc[test_mask].reset_index(drop=True).copy()
            pred_meta["model_key"] = run.key
            pred_meta["classifier"] = f"svm_{family}"
            pred_meta["pred"] = test_pred
            pred_meta["prob_class_1"] = test_prob
            pred_meta["prob_class_0"] = 1.0 - test_prob
            pred_meta["correct"] = pred_meta["label"].astype(int).to_numpy() == test_pred
            pred_meta.to_csv(diagnostics_dir / f"{run.key}_svm_{family}_test_predictions.csv", index=False)
        selected_rows.append(selected)
    return pd.DataFrame(grid_rows), pd.DataFrame(selected_rows)


def plot_embeddings(run: RunSpec, embeddings: np.ndarray, metadata: pd.DataFrame, diagnostics_dir: Path, figures_dir: Path, run_umap: bool) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = metadata["label"].astype(int).to_numpy()
    splits = metadata["split"].astype(str).to_numpy()
    train_mask = splits == "train"
    scaler = StandardScaler().fit(embeddings[train_mask])
    pca = PCA(n_components=3, random_state=42).fit(scaler.transform(embeddings[train_mask]))
    coords = pca.transform(scaler.transform(embeddings))
    frame = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
            "label": labels,
            "split": splits,
        }
    )
    frame.to_csv(diagnostics_dir / f"{run.key}_embedding_pca3_trainfit.csv", index=False)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []
    colors = {0: "#0072B2", 1: "#E69F00"}
    markers = {"train": "o", "val": "s", "test": "^"}
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for split in ["train", "val", "test"]:
        for label in [0, 1]:
            part = frame[(frame["split"] == split) & (frame["label"] == label)]
            ax.scatter(part["x"], part["y"], s=34, marker=markers[split], color=colors[label], alpha=0.78, label=f"{split} y={label}")
    ax.set_title(f"{run.label}: PCA embeddings train-fit")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.legend(frameon=True, fontsize=7, ncol=2)
    fig.tight_layout()
    path = figures_dir / f"{run.key}_embedding_pca2_trainfit.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    perplexity = min(30, max(5, (len(coords) - 1) // 4))
    tsne_xy = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca", learning_rate="auto").fit_transform(coords)
    tsne_df = frame.copy()
    tsne_df["x"] = tsne_xy[:, 0]
    tsne_df["y"] = tsne_xy[:, 1]
    tsne_df.to_csv(diagnostics_dir / f"{run.key}_embedding_tsne2_from_pca.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for split in ["train", "val", "test"]:
        for label in [0, 1]:
            part = tsne_df[(tsne_df["split"] == split) & (tsne_df["label"] == label)]
            ax.scatter(part["x"], part["y"], s=34, marker=markers[split], color=colors[label], alpha=0.78, label=f"{split} y={label}")
    ax.set_title(f"{run.label}: t-SNE exploratorio")
    ax.legend(frameon=True, fontsize=7, ncol=2)
    fig.tight_layout()
    path = figures_dir / f"{run.key}_embedding_tsne2_exploratory.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    if run_umap:
        try:
            import umap  # type: ignore
        except ImportError:
            write_json(diagnostics_dir / "umap_status.json", {"available": False, "reason": "umap-learn not installed"})
        else:
            umap_xy = umap.UMAP(n_components=2, random_state=42).fit_transform(coords)
            umap_df = frame.copy()
            umap_df["x"] = umap_xy[:, 0]
            umap_df["y"] = umap_xy[:, 1]
            umap_df.to_csv(diagnostics_dir / f"{run.key}_embedding_umap2_from_pca.csv", index=False)
            fig, ax = plt.subplots(figsize=(6.2, 5.0))
            for split in ["train", "val", "test"]:
                for label in [0, 1]:
                    part = umap_df[(umap_df["split"] == split) & (umap_df["label"] == label)]
                    ax.scatter(part["x"], part["y"], s=34, marker=markers[split], color=colors[label], alpha=0.78, label=f"{split} y={label}")
            ax.set_title(f"{run.label}: UMAP exploratorio")
            ax.legend(frameon=True, fontsize=7, ncol=2)
            fig.tight_layout()
            path = figures_dir / f"{run.key}_embedding_umap2_exploratory.png"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            figures.append(path)
    return figures


class GradCAM:
    def __init__(self, model: Any, target_layer: Any) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module: Any, _grad_input: tuple[Any, ...], grad_output: tuple[Any, ...]) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, tensor: Any, class_idx: int) -> tuple[np.ndarray, np.ndarray]:
        import torch
        import torch.nn.functional as F

        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        score = logits[:, class_idx].sum()
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        cam_np = cam_np - cam_np.min()
        denom = cam_np.max() if cam_np.max() > 0 else 1.0
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        return (cam_np / denom).astype(np.float32), probs

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def select_gradcam_cases(predictions: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    parts = []
    for error_type in ["TP", "TN", "FP", "FN"]:
        subset = predictions[predictions["error_type"].eq(error_type)].copy()
        if not subset.empty:
            parts.append(subset.sort_values("confidence", ascending=False).head(1))
    errors = predictions[~predictions["correct"].astype(bool)].sort_values("confidence", ascending=False).head(3)
    uncertain = predictions.sort_values("margin_from_0_5", ascending=True).head(3)
    parts.extend([errors, uncertain])
    if not parts:
        return predictions.head(max_cases)
    selected = pd.concat(parts, ignore_index=True, sort=False).drop_duplicates(subset=["quantum_path"], keep="first")
    return selected.head(max_cases).reset_index(drop=True)


def normalize_map(array: np.ndarray) -> np.ndarray:
    arr = array.astype(float)
    arr = arr - np.nanmin(arr)
    denom = np.nanmax(arr)
    return arr / denom if denom > 0 else arr


def make_gradcam(run: RunSpec, model: Any, rows_by_split: dict[str, pd.DataFrame], selected_channels: list[int], device: Any, args: argparse.Namespace, diagnostics_dir: Path, figures_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    pred_path = run.path / "predictions_all_splits.csv"
    if not pred_path.exists():
        return pd.DataFrame(), []
    predictions = pd.read_csv(pred_path)
    split_col = "split_eval" if "split_eval" in predictions.columns else "split"
    split = args.gradcam_split
    if split == "test" and not args.allow_test_analysis:
        split = "val"
    split_preds = predictions[predictions[split_col].astype(str).eq(split)].copy()
    if split_preds.empty:
        split = "val"
        split_preds = predictions[predictions[split_col].astype(str).eq(split)].copy()
    if "error_type" not in split_preds.columns:
        split_preds["error_type"] = np.select(
            [
                (split_preds["label"].astype(int) == 0) & (split_preds["pred"].astype(int) == 0),
                (split_preds["label"].astype(int) == 1) & (split_preds["pred"].astype(int) == 1),
                (split_preds["label"].astype(int) == 0) & (split_preds["pred"].astype(int) == 1),
                (split_preds["label"].astype(int) == 1) & (split_preds["pred"].astype(int) == 0),
            ],
            ["TN", "TP", "FP", "FN"],
            default="UNK",
        )
    if "confidence" not in split_preds.columns:
        split_preds["confidence"] = split_preds[["prob_class_0", "prob_class_1"]].max(axis=1)
    if "margin_from_0_5" not in split_preds.columns:
        split_preds["margin_from_0_5"] = (split_preds["prob_class_1"].astype(float) - 0.5).abs()
    selected = select_gradcam_cases(split_preds, args.max_gradcam_cases)
    gradcam = GradCAM(model, model.features.denseblock4)
    fig_rows: list[dict[str, Any]] = []
    figure_paths: list[Path] = []
    out_dir = figures_dir / "gradcam" / run.key
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for idx, row in selected.iterrows():
            qpath = Path(str(row.get("quantum_path", "")))
            if not qpath.exists() and args.quantum_root is not None and qpath.name:
                qpath = args.quantum_root / split / qpath.name
            if not qpath.exists():
                candidates = rows_by_split[split]
                match = pd.DataFrame()
                for col in ["ref", "filename"]:
                    if col in row and col in candidates.columns:
                        match = candidates[candidates[col].astype(str).eq(str(row[col]))]
                        if not match.empty:
                            break
                if not match.empty:
                    qpath = Path(match.iloc[0]["quantum_path"])
            if not qpath.exists():
                raise FileNotFoundError(f"Could not resolve quantum_path for Grad-CAM case: {row.to_dict()}")
            arr = qdc.load_feature(qpath)
            selected_arr = arr[:, :, selected_channels]
            stats = pd.read_csv(run.path / "channel_stats_train.csv").set_index("channel").loc[selected_channels]
            mean = stats["mean_train"].to_numpy(dtype=np.float32)
            std = np.maximum(stats["std_train"].to_numpy(dtype=np.float32), 1e-6)
            tensor_np = ((selected_arr - mean) / std).astype(np.float32).transpose(2, 0, 1)[None]
            tensor = torch.from_numpy(tensor_np).to(device)
            class_idx = int(row["pred"])
            cam, probs = gradcam(tensor, class_idx=class_idx)
            base = normalize_map(selected_arr.mean(axis=2))
            fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
            axes[0].imshow(base, cmap="gray")
            axes[0].set_title("Media canales top-k")
            axes[1].imshow(cam, cmap="magma")
            axes[1].set_title("Grad-CAM denseblock4")
            axes[2].imshow(base, cmap="gray")
            axes[2].imshow(cam, cmap="magma", alpha=0.45)
            axes[2].set_title(f"Overlay pred={class_idx} p1={probs[1]:.3f}")
            for ax in axes:
                ax.axis("off")
            ref = str(row.get("ref", row.get("filename", qpath.stem)))
            stem = f"{run.key}_{idx:02d}_{safe_name(ref)}_quantum_gradcam"
            path = out_dir / f"{stem}.png"
            fig.tight_layout()
            fig.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            figure_paths.append(path)
            fig_rows.append(
                {
                    "model_key": run.key,
                    "split": split,
                    "ref": ref,
                    "label": int(row["label"]),
                    "pred": int(row["pred"]),
                    "prob_class_1": float(row["prob_class_1"]),
                    "error_type": row.get("error_type"),
                    "gradcam_class": class_idx,
                    "target_layer": "features.denseblock4",
                    "figure_path": str(path),
                    "quantum_path": str(qpath),
                }
            )
    finally:
        gradcam.close()
    return pd.DataFrame(fig_rows), figure_paths


def ci(values: np.ndarray) -> tuple[float, float, int]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan"), float("nan"), 0
    return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975)), int(len(finite))


def bootstrap_predictions(runs: list[RunSpec], output_dir: Path, n_bootstrap: int, seed: int) -> None:
    items = []
    for run in runs:
        path = run.path / "predictions_test.csv"
        if not path.exists():
            all_path = run.path / "predictions_all_splits.csv"
            if all_path.exists():
                df_all = pd.read_csv(all_path)
                split_col = "split_eval" if "split_eval" in df_all.columns else "split"
                df = df_all[df_all[split_col].astype(str).eq("test")].copy()
            else:
                df = pd.DataFrame()
        else:
            df = pd.read_csv(path)
        if df.empty:
            continue
        key_col = "ref" if "ref" in df.columns else "filename" if "filename" in df.columns else "quantum_path"
        df[key_col] = df[key_col].astype(str)
        df = df.sort_values(key_col).reset_index(drop=True)
        items.append((run, key_col, df))
    output_dir.mkdir(parents=True, exist_ok=True)
    if not items:
        write_json(output_dir / "bootstrap_summary.json", {"status": "skipped", "reason": "no saved test predictions"})
        return
    base_key_col = items[0][1]
    base = items[0][2][[base_key_col, "label"]].rename(columns={base_key_col: "case_key"}).reset_index(drop=True)
    for run, key_col, df in items[1:]:
        current = df[[key_col, "label"]].rename(columns={key_col: "case_key"}).reset_index(drop=True)
        if not base.equals(current):
            raise ValueError(f"Test predictions are not paired for {run.key}")
    n = len(base)
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, n, size=(n_bootstrap, n))
    distributions: dict[str, dict[str, np.ndarray]] = {}
    ci_rows = []
    for run, _key_col, df in items:
        y_true = df["label"].to_numpy(dtype=int)
        y_pred = df["pred"].to_numpy(dtype=int)
        y_prob = df["prob_class_1"].to_numpy(dtype=float)
        point = binary_metrics(y_true, y_pred, y_prob)
        distributions[run.key] = {metric: np.empty(n_bootstrap, dtype=float) for metric in METRICS}
        for b, idx in enumerate(sample_idx):
            boot = binary_metrics(y_true[idx], y_pred[idx], y_prob[idx])
            for metric in METRICS:
                distributions[run.key][metric][b] = boot[metric]
        for metric in METRICS:
            low, high, valid = ci(distributions[run.key][metric])
            ci_rows.append(
                {
                    "model_key": run.key,
                    "metric": metric,
                    "point_estimate": point[metric],
                    "bootstrap_mean": float(np.nanmean(distributions[run.key][metric])),
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_bootstrap": int(n_bootstrap),
                    "n_bootstrap_valid": valid,
                }
            )
    pd.DataFrame(ci_rows).to_csv(output_dir / "bootstrap_metric_ci.csv", index=False)
    delta_rows = []
    for (run_a, _ka, _dfa), (run_b, _kb, _dfb) in combinations(items, 2):
        for metric in METRICS:
            delta = distributions[run_a.key][metric] - distributions[run_b.key][metric]
            low, high, valid = ci(delta)
            finite = delta[np.isfinite(delta)]
            delta_rows.append(
                {
                    "model_a": run_a.key,
                    "model_b": run_b.key,
                    "metric": metric,
                    "bootstrap_mean_delta_a_minus_b": float(np.nanmean(delta)),
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_delta_gt_0": float((finite > 0).mean()) if len(finite) else float("nan"),
                    "n_bootstrap_valid": valid,
                }
            )
    pd.DataFrame(delta_rows).to_csv(output_dir / "bootstrap_pairwise_deltas.csv", index=False)
    write_json(output_dir / "bootstrap_summary.json", {"n_cases": n, "n_models": len(items), "n_bootstrap": n_bootstrap})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runs = discover_runs(args)
    diagnostics_dir = args.output_dir / "diagnostics"
    figures_dir = args.output_dir / "figures"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "analysis_config.json",
        {
            "runs": [{"key": run.key, "path": run.path} for run in runs],
            "allow_test_analysis": args.allow_test_analysis,
            "gradcam_split": args.gradcam_split,
            "posthoc_only": True,
        },
    )

    embedding_summary = []
    svm_grids = []
    svm_selected = []
    gradcam_frames = []
    figure_rows = []
    for run in runs:
        config, ns, selected_channels, model, device = load_run_model(run, args)
        rows_by_split, _datasets, loaders = build_loaders(run, config, ns, selected_channels, args)
        if not args.skip_embeddings:
            emb, metadata = extract_representations(run, model, loaders, rows_by_split, device, args.batch_size, diagnostics_dir)
            embedding_summary.append({"model_key": run.key, "embedding_dim": int(emb.shape[1]), "n_images": int(emb.shape[0])})
            grid, selected = run_svm(run, emb, metadata, diagnostics_dir, allow_test=args.allow_test_analysis)
            svm_grids.append(grid)
            svm_selected.append(selected)
            for path in plot_embeddings(run, emb, metadata, diagnostics_dir, figures_dir, args.run_umap):
                figure_rows.append({"model_key": run.key, "figure_path": str(path), "kind": "embedding"})
        if not args.skip_gradcam:
            grad_df, grad_figs = make_gradcam(run, model, rows_by_split, selected_channels, device, args, diagnostics_dir, figures_dir)
            if not grad_df.empty:
                gradcam_frames.append(grad_df)
                for path in grad_figs:
                    figure_rows.append({"model_key": run.key, "figure_path": str(path), "kind": "gradcam"})
    if embedding_summary:
        pd.DataFrame(embedding_summary).to_csv(diagnostics_dir / "embedding_extraction_summary.csv", index=False)
    if svm_grids:
        pd.concat(svm_grids, ignore_index=True, sort=False).to_csv(diagnostics_dir / "embedding_svm_validation_grid.csv", index=False)
    if svm_selected:
        pd.concat(svm_selected, ignore_index=True, sort=False).to_csv(diagnostics_dir / "embedding_svm_selected_results.csv", index=False)
    if gradcam_frames:
        pd.concat(gradcam_frames, ignore_index=True, sort=False).to_csv(diagnostics_dir / "gradcam_exploratory_manifest.csv", index=False)
    if figure_rows:
        pd.DataFrame(figure_rows).to_csv(diagnostics_dir / "figures_manifest.csv", index=False)
    if not args.skip_bootstrap:
        bootstrap_predictions(runs, diagnostics_dir / "bootstrap", args.n_bootstrap, args.seed)
    write_json(
        args.output_dir / "analysis_summary.json",
        {
            "runs": [run.key for run in runs],
            "embedding_runs": len(embedding_summary),
            "gradcam_rows": int(sum(len(frame) for frame in gradcam_frames)) if gradcam_frames else 0,
            "bootstrap_requested": not args.skip_bootstrap,
            "test_analysis_allowed": bool(args.allow_test_analysis),
        },
    )
    print(f"Quantum post-hoc analysis written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
