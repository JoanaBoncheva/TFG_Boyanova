"""Train a grouped-split CNN on closed-circuit quantum feature maps.

This runner is the first executable modelling step for the quantum phase. It
expects a ``quantum_manifest.csv`` produced by
``scripts/preprocess_grouped_quantum_closed.py`` and keeps the same anti-leakage
rules as the classical grouped pipeline:

- channel statistics and channel selection are fitted on train only;
- checkpoint and early stopping use a validation-only ranking;
- scheduler monitors validation loss only;
- test is evaluated only when ``--eval-test-final`` is passed;
- historical quantum scripts and outputs are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_QUANTUM_ROOT = REPO_ROOT / "cuantica" / "quantum_closed_grouped_128_str2"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_quantum_cnn"
SPLITS = ("train", "val", "test")
N_QUANTUM_CHANNELS = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantum-root", type=Path, default=DEFAULT_QUANTUM_ROOT)
    parser.add_argument("--quantum-manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-key", default="qcnn_full12")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--loss", choices=("focal", "cross_entropy"), default="focal")
    parser.add_argument("--focal-alpha", type=float, default=0.6)
    parser.add_argument("--focal-gamma", type=float, default=3.5)
    parser.add_argument("--selection-mode", choices=("val_f1_rank", "val_mcc_rank", "val_loss"), default="val_f1_rank")
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--lr-patience", type=int, default=6)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--channel-mode", choices=("all", "topk", "list"), default="all")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument(
        "--channels",
        default="",
        help="Comma-separated channel indices for --channel-mode list, e.g. 0,3,5.",
    )
    parser.add_argument(
        "--normalization",
        choices=("train_standardize", "none"),
        default="train_standardize",
    )
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-limit-per-split", type=int, default=4)
    parser.add_argument(
        "--allow-training",
        action="store_true",
        help="Required for non-smoke training to avoid accidental long runs.",
    )
    parser.add_argument(
        "--eval-test-final",
        action="store_true",
        help="Evaluate test once after loading the best validation checkpoint.",
    )
    return parser.parse_args(argv)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _clean_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _clean_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_clean_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating) and not math.isfinite(float(value)):
        return None
    return value


def _safe_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_")


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = _safe_tag(args.tag) if args.tag else "run"
    return args.output_root / f"{stamp}_{args.model_key}_{tag}"


def set_seed(seed: int, seed_cuda: bool = True) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if seed_cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def resolve_quantum_manifest(args: argparse.Namespace) -> Path:
    if args.quantum_manifest is not None:
        return args.quantum_manifest
    return args.quantum_root / "quantum_manifest.csv"


def read_quantum_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Quantum manifest not found: {path}")
    df = pd.read_csv(path)
    required = {"split", "label", "group_id", "quantum_path"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Quantum manifest is missing columns: {missing}")
    df = df.copy()
    df["split"] = df["split"].astype(str).str.lower()
    df["label"] = df["label"].astype(int)
    df["group_id"] = df["group_id"].astype(str)
    df["quantum_path"] = df["quantum_path"].astype(str)
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() != "error"].copy()
    exists = df["quantum_path"].map(lambda value: Path(value).exists())
    missing_paths = int((~exists).sum())
    if missing_paths:
        examples = df.loc[~exists, "quantum_path"].head(3).tolist()
        raise FileNotFoundError(
            f"Quantum manifest has {missing_paths} missing feature maps. Examples: {examples}"
        )
    bad_labels = sorted(set(df["label"].tolist()).difference({0, 1}))
    if bad_labels:
        raise ValueError(f"Expected labels 0/1, found {bad_labels}")
    return df.reset_index(drop=True)


def maybe_limit(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit and limit > 0:
        return frame.head(limit).copy()
    return frame.copy()


def split_rows(df: pd.DataFrame, args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    limits = {"train": args.limit_train, "val": args.limit_val, "test": args.limit_test}
    if args.smoke:
        limits = {split: args.smoke_limit_per_split for split in SPLITS}
    out: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        frame = df[df["split"] == split].reset_index(drop=True)
        out[split] = maybe_limit(frame, limits[split]).reset_index(drop=True)
    if out["train"].empty or out["val"].empty:
        raise ValueError("Train and val quantum splits must not be empty.")
    return out


def load_feature(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as handle:
        feature = pickle.load(handle)
    array = np.asarray(feature, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"Expected quantum feature map (H, W, C), got {array.shape} from {path}")
    if array.shape[2] != N_QUANTUM_CHANNELS:
        raise ValueError(
            f"Expected {N_QUANTUM_CHANNELS} quantum channels, got {array.shape[2]} from {path}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {path}")
    return array


def compute_channel_stats(train_rows: pd.DataFrame) -> pd.DataFrame:
    total_count = 0
    channel_sum = np.zeros(N_QUANTUM_CHANNELS, dtype=np.float64)
    channel_sumsq = np.zeros(N_QUANTUM_CHANNELS, dtype=np.float64)
    channel_min = np.full(N_QUANTUM_CHANNELS, np.inf, dtype=np.float64)
    channel_max = np.full(N_QUANTUM_CHANNELS, -np.inf, dtype=np.float64)

    for path in train_rows["quantum_path"]:
        array = load_feature(path)
        flat = array.reshape(-1, N_QUANTUM_CHANNELS).astype(np.float64)
        total_count += flat.shape[0]
        channel_sum += flat.sum(axis=0)
        channel_sumsq += np.square(flat).sum(axis=0)
        channel_min = np.minimum(channel_min, flat.min(axis=0))
        channel_max = np.maximum(channel_max, flat.max(axis=0))

    mean = channel_sum / max(total_count, 1)
    variance = np.maximum(channel_sumsq / max(total_count, 1) - np.square(mean), 0.0)
    std = np.sqrt(variance)
    return pd.DataFrame(
        {
            "channel": np.arange(N_QUANTUM_CHANNELS, dtype=int),
            "mean_train": mean,
            "std_train": std,
            "variance_train": variance,
            "min_train": channel_min,
            "max_train": channel_max,
            "pixel_count_train": total_count,
        }
    )


def parse_channel_list(value: str) -> list[int]:
    channels = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not channels:
        raise ValueError("--channels must contain at least one channel index for --channel-mode list.")
    validate_channels(channels)
    return channels


def validate_channels(channels: list[int]) -> None:
    if len(set(channels)) != len(channels):
        raise ValueError(f"Duplicate channel indices are not allowed: {channels}")
    bad = [channel for channel in channels if channel < 0 or channel >= N_QUANTUM_CHANNELS]
    if bad:
        raise ValueError(f"Channel indices out of range 0-{N_QUANTUM_CHANNELS - 1}: {bad}")


def select_channels(args: argparse.Namespace, channel_stats: pd.DataFrame) -> list[int]:
    if args.channel_mode == "all":
        return list(range(N_QUANTUM_CHANNELS))
    if args.channel_mode == "list":
        return parse_channel_list(args.channels)
    if args.top_k < 1 or args.top_k > N_QUANTUM_CHANNELS:
        raise ValueError(f"--top-k must be between 1 and {N_QUANTUM_CHANNELS}.")
    ranked = channel_stats.sort_values("variance_train", ascending=False)
    return [int(value) for value in ranked["channel"].head(args.top_k).tolist()]


def class_counts(rows_by_split: dict[str, pd.DataFrame]) -> dict[str, dict[str, int]]:
    return {
        split: {str(key): int(value) for key, value in Counter(frame["label"].astype(int)).items()}
        for split, frame in rows_by_split.items()
    }


def validate_no_group_leakage(rows_by_split: dict[str, pd.DataFrame]) -> dict[str, Any]:
    groups_by_split = {
        split: set(frame["group_id"].astype(str).tolist()) for split, frame in rows_by_split.items()
    }
    crossed: dict[str, list[str]] = {}
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlap = sorted(groups_by_split[left].intersection(groups_by_split[right]))
            if overlap:
                crossed[f"{left}_{right}"] = overlap[:20]
    return {
        "has_group_leakage": bool(crossed),
        "crossed_group_examples": crossed,
        "group_counts": {split: len(groups) for split, groups in groups_by_split.items()},
    }


class QuantumFeatureDataset:
    def __init__(
        self,
        frame: pd.DataFrame,
        selected_channels: list[int],
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        normalization: str,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.selected_channels = list(selected_channels)
        self.channel_mean = channel_mean.astype(np.float32)
        self.channel_std = channel_std.astype(np.float32)
        self.normalization = normalization

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        import torch

        row = self.frame.iloc[index]
        array = load_feature(row["quantum_path"])[:, :, self.selected_channels]
        if self.normalization == "train_standardize":
            mean = self.channel_mean[self.selected_channels].reshape(1, 1, -1)
            std = self.channel_std[self.selected_channels].reshape(1, 1, -1)
            array = (array - mean) / np.maximum(std, 1e-6)
        tensor = torch.from_numpy(np.transpose(array, (2, 0, 1)).astype(np.float32))
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return tensor, label


def make_loader(dataset: QuantumFeatureDataset, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )


class LightQuantumCNNFactory:
    @staticmethod
    def create(input_channels: int, dropout: float):
        import torch.nn as nn

        class LightQuantumCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(input_channels, 32, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, ceil_mode=True),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(8, 64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, ceil_mode=True),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(8, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout2d(dropout),
                )
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(128, 64),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                    nn.Linear(64, 2),
                )
                self._initialize_weights()

            def forward(self, x):
                x = self.features(x)
                x = self.pool(x)
                return self.classifier(x)

            def _initialize_weights(self) -> None:
                for module in self.modules():
                    if isinstance(module, nn.Conv2d):
                        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    elif isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, 0.0, 0.01)
                        nn.init.constant_(module.bias, 0.0)

        return LightQuantumCNN()


def resolve_device(value: str):
    import torch

    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob_class_1: np.ndarray,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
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
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, prob_class_1))
        out["pr_auc"] = float(average_precision_score(y_true, prob_class_1))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def evaluate_model(model, loader, criterion, device, threshold: float) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model.eval()
    losses: list[float] = []
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            losses.append(float(loss.item()))
            logits_all.append(logits.detach().cpu().numpy())
            labels_all.append(labels.detach().cpu().numpy())
    logits_np = np.concatenate(logits_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0).astype(int)
    probs = F.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    pred = (probs[:, 1] >= threshold).astype(int)
    metrics = compute_binary_metrics(labels_np, pred, probs[:, 1])
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    metrics["y_true"] = labels_np
    metrics["y_pred"] = pred
    metrics["probs"] = probs
    metrics["logits"] = logits_np
    return metrics


def train_one_epoch(model, loader, criterion, optimizer, device, amp: bool) -> float:
    import torch

    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")
    losses: list[float] = []
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = model(inputs)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def create_criterion(args: argparse.Namespace):
    import torch.nn as nn
    from parteclasica.models import FocalLoss

    if args.loss == "cross_entropy":
        return nn.CrossEntropyLoss()
    return FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)


def _rank_value(value: Any, *, negate: bool = False) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = -math.inf
    if not math.isfinite(out):
        out = -math.inf
    return -out if negate and out != -math.inf else out


def validation_rank(row: dict[str, Any], selection_mode: str) -> tuple[float, ...]:
    if selection_mode == "val_loss":
        return (_rank_value(row.get("val_loss"), negate=True),)
    if selection_mode == "val_mcc_rank":
        return (
            _rank_value(row.get("val_mcc")),
            _rank_value(row.get("val_f1")),
            _rank_value(row.get("val_pr_auc")),
            _rank_value(row.get("val_roc_auc")),
            _rank_value(row.get("val_loss"), negate=True),
        )
    return (
        _rank_value(row.get("val_f1")),
        _rank_value(row.get("val_mcc")),
        _rank_value(row.get("val_pr_auc")),
        _rank_value(row.get("val_roc_auc")),
        _rank_value(row.get("val_loss"), negate=True),
    )


def selection_label(selection_mode: str) -> str:
    labels = {
        "val_f1_rank": "val_f1 -> val_mcc -> val_pr_auc -> val_roc_auc -> -val_loss",
        "val_mcc_rank": "val_mcc -> val_f1 -> val_pr_auc -> val_roc_auc -> -val_loss",
        "val_loss": "-val_loss",
    }
    return labels[selection_mode]


def history_row(epoch: int, lr: float, train_metrics: dict[str, Any], val_metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"epoch": int(epoch), "lr": float(lr)}
    for prefix, metrics in [("train", train_metrics), ("val", val_metrics)]:
        for key in ["loss", "accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc"]:
            value = metrics.get(key)
            row[f"{prefix}_{key}"] = "" if value is None else value
    return row


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_score: float,
    config_path: Path,
    best_rank: tuple[float, ...] | None = None,
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": int(epoch),
            "best_score": float(best_score),
            "best_rank": None if best_rank is None else [float(value) for value in best_rank],
            "config_path": str(config_path),
        },
        path,
    )


def write_history(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(path, index=False)
    _write_json(path.with_suffix(".json"), history)


def predictions_frame(frame: pd.DataFrame, split: str, metrics: dict[str, Any], model_key: str, threshold: float) -> pd.DataFrame:
    out = frame.reset_index(drop=True).copy()
    probs = metrics["probs"]
    logits = metrics["logits"]
    pred = metrics["y_pred"].astype(int)
    out["model_key"] = model_key
    out["split_eval"] = split
    out["pred"] = pred
    out["prob_class_0"] = probs[:, 0]
    out["prob_class_1"] = probs[:, 1]
    out["logit_class_0"] = logits[:, 0]
    out["logit_class_1"] = logits[:, 1]
    out["correct"] = out["label"].astype(int).to_numpy() == pred
    out["confidence"] = np.max(probs, axis=1)
    out["margin_from_threshold"] = np.abs(probs[:, 1] - threshold)
    out["error_type"] = np.select(
        [
            (out["label"].astype(int) == 0) & (out["pred"] == 0),
            (out["label"].astype(int) == 1) & (out["pred"] == 1),
            (out["label"].astype(int) == 0) & (out["pred"] == 1),
            (out["label"].astype(int) == 1) & (out["pred"] == 0),
        ],
        ["TN", "TP", "FP", "FN"],
        default="unknown",
    )
    return out


def metric_table(metrics_by_split: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split, metrics in metrics_by_split.items():
        row = {"split": split}
        for key in [
            "n",
            "loss",
            "accuracy",
            "precision",
            "sensitivity",
            "specificity",
            "f1",
            "mcc",
            "roc_auc",
            "pr_auc",
            "tn",
            "fp",
            "fn",
            "tp",
        ]:
            row[key] = metrics.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def write_confusion_matrix(path: Path, metrics: dict[str, Any]) -> None:
    frame = pd.DataFrame(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"],
    )
    frame.to_csv(path)


def maybe_plot_outputs(output_dir: Path, history: list[dict[str, Any]], predictions_by_split: dict[str, pd.DataFrame]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return []

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    history_df = pd.DataFrame(history)
    if not history_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        axes[0].plot(history_df["epoch"], history_df["train_loss"], label="train")
        axes[0].plot(history_df["epoch"], history_df["val_loss"], label="val")
        axes[0].set_title("Loss")
        axes[0].legend()
        for column, label in [("val_mcc", "val MCC"), ("val_f1", "val F1"), ("val_pr_auc", "val PR-AUC")]:
            if column in history_df:
                axes[1].plot(history_df["epoch"], history_df[column], label=label)
        axes[1].set_title("Validation metrics")
        axes[1].legend()
        axes[2].plot(history_df["epoch"], history_df["lr"], label="LR")
        axes[2].set_title("Learning rate")
        axes[2].set_yscale("log")
        fig.tight_layout()
        path = figures_dir / "history_loss_metrics_lr.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for split, frame in predictions_by_split.items():
        y_true = frame["label"].astype(int).to_numpy()
        prob = frame["prob_class_1"].astype(float).to_numpy()
        if len(np.unique(y_true)) <= 1:
            continue
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        axes[0].plot(fpr, tpr, label=f"{split} AUC={roc_auc_score(y_true, prob):.3f}")
        axes[1].plot(recall, precision, label=f"{split} AP={average_precision_score(y_true, prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[1].set_title("Precision-Recall")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = figures_dir / "roc_pr_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path))

    fig, axes = plt.subplots(len(predictions_by_split), 1, figsize=(6.5, 2.8 * len(predictions_by_split)), sharex=True)
    axes = np.array(axes).reshape(-1)
    for ax, (split, frame) in zip(axes, predictions_by_split.items()):
        for label in [0, 1]:
            values = frame.loc[frame["label"].astype(int) == label, "prob_class_1"].astype(float)
            ax.hist(values, bins=15, alpha=0.55, label=f"label {label}")
        ax.set_title(f"Probabilidad clase 1 - {split}")
        ax.legend()
    axes[-1].set_xlabel("prob_class_1")
    fig.tight_layout()
    path = figures_dir / "probability_histograms.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path))
    return paths


def write_outputs(
    output_dir: Path,
    config: dict[str, Any],
    history: list[dict[str, Any]],
    metrics_by_split: dict[str, dict[str, Any]],
    predictions_by_split: dict[str, pd.DataFrame],
    rows_by_split: dict[str, pd.DataFrame],
) -> None:
    write_history(output_dir / "history.csv", history)
    metric_table(metrics_by_split).to_csv(output_dir / "metrics_train_val_test.csv", index=False)
    all_predictions: list[pd.DataFrame] = []
    for split, frame in predictions_by_split.items():
        frame.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        write_confusion_matrix(output_dir / f"confusion_matrix_{split}.csv", metrics_by_split[split])
        all_predictions.append(frame)
    pd.concat(all_predictions, ignore_index=True, sort=False).to_csv(
        output_dir / "predictions_all_splits.csv",
        index=False,
    )
    pd.concat(
        [frame.assign(split_eval=split) for split, frame in rows_by_split.items()],
        ignore_index=True,
        sort=False,
    ).to_csv(output_dir / "manifest_used_quantum.csv", index=False)
    figure_paths = maybe_plot_outputs(output_dir, history, predictions_by_split)

    manifest_rows = [
        ("config.json", "run configuration and anti-leakage contract", "all", "fixed_before_training"),
        ("channel_stats_train.csv", "train-only channel means/std/variance", "train", "train_only"),
        ("selected_channels.json", "selected quantum channels and selection rule", "train", "train_only"),
        ("manifest_used_quantum.csv", "quantum rows used by this run", "all", "traceability"),
        ("history.csv", "epoch train/val history", "train_val", "validation_only"),
        ("checkpoint_best_val.pt", "checkpoint selected by validation-only ranking", "train_val", "validation_only"),
        ("metrics_train_val_test.csv", "metrics; test only if --eval-test-final", "all", "final_test_once_if_enabled"),
        ("predictions_all_splits.csv", "predictions from best validation checkpoint", "all", "final_test_once_if_enabled"),
    ]
    for split in predictions_by_split:
        role = "final_test_once" if split == "test" else "validation_report"
        manifest_rows.append((f"predictions_{split}.csv", f"{split} predictions", split, role))
        manifest_rows.append((f"confusion_matrix_{split}.csv", f"{split} confusion matrix", split, role))
    for path in figure_paths:
        manifest_rows.append((str(Path(path).relative_to(output_dir)), "diagnostic figure", "all", "post_hoc"))

    with (output_dir / "outputs_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "description", "split", "selection_role"])
        writer.writerows(manifest_rows)

    summary = {
        "model_key": config["model_key"],
        "best_epoch": config.get("best_epoch"),
        "epochs_ran": len(history),
        "test_evaluated": "test" in predictions_by_split,
        "metrics": _clean_json_value(metric_table(metrics_by_split).to_dict(orient="records")),
        "figure_paths": figure_paths,
        "anti_leakage_notes": [
            "Channel statistics and selection were fitted on train only.",
            "Checkpoint and early stopping used validation-only ranking.",
            "Scheduler monitored validation loss only.",
            "Test was evaluated only if --eval-test-final was passed.",
        ],
    }
    _write_json(output_dir / "run_summary.json", summary)


def build_config(
    args: argparse.Namespace,
    output_dir: Path,
    quantum_manifest: Path,
    rows_by_split: dict[str, pd.DataFrame],
    channel_stats: pd.DataFrame,
    selected_channels: list[int],
    leakage_validation: dict[str, Any],
) -> dict[str, Any]:
    train_std = channel_stats.set_index("channel")["std_train"].to_dict()
    return {
        "script": Path(__file__).name,
        "model_key": args.model_key,
        "quantum_root": args.quantum_root,
        "quantum_manifest": quantum_manifest,
        "output_dir": output_dir,
        "input_representation": "closed_quantum_feature_maps",
        "expected_channels_from_preprocessing": N_QUANTUM_CHANNELS,
        "selected_channels": selected_channels,
        "channel_mode": args.channel_mode,
        "top_k": args.top_k if args.channel_mode == "topk" else None,
        "normalization": args.normalization,
        "zero_std_channels_train": [int(channel) for channel, std in train_std.items() if float(std) <= 1e-8],
        "epochs": args.smoke_epochs if args.smoke else args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "loss": args.loss,
        "focal_alpha": args.focal_alpha if args.loss == "focal" else None,
        "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
        "selection_mode": args.selection_mode,
        "selection_order": selection_label(args.selection_mode),
        "patience": args.patience,
        "lr_patience": args.lr_patience,
        "lr_factor": args.lr_factor,
        "min_lr": args.min_lr,
        "threshold": args.threshold,
        "seed": args.seed,
        "device": args.device,
        "amp": args.amp,
        "smoke": args.smoke,
        "eval_test_final": args.eval_test_final,
        "split_counts": {split: int(len(frame)) for split, frame in rows_by_split.items()},
        "class_counts": class_counts(rows_by_split),
        "group_validation": leakage_validation,
        "selection_contract": {
            "channel_stats": "train_only",
            "channel_selection": "train_only" if args.channel_mode != "all" else "none",
            "checkpoint": selection_label(args.selection_mode),
            "scheduler": "validation loss",
            "early_stopping": selection_label(args.selection_mode),
            "test": "reserved unless --eval-test-final",
        },
    }


def run_training(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    import torch

    device = resolve_device(args.device)
    set_seed(args.seed, seed_cuda=device.type == "cuda")
    quantum_manifest = resolve_quantum_manifest(args)
    manifest_df = read_quantum_manifest(quantum_manifest)
    rows_by_split = split_rows(manifest_df, args)
    leakage_validation = validate_no_group_leakage(rows_by_split)
    if leakage_validation["has_group_leakage"]:
        raise RuntimeError(f"Group leakage detected in quantum manifest: {leakage_validation}")

    channel_stats = compute_channel_stats(rows_by_split["train"])
    selected_channels = select_channels(args, channel_stats)
    validate_channels(selected_channels)
    channel_stats.to_csv(output_dir / "channel_stats_train.csv", index=False)
    channel_mean = channel_stats.sort_values("channel")["mean_train"].to_numpy(dtype=np.float32)
    channel_std = channel_stats.sort_values("channel")["std_train"].to_numpy(dtype=np.float32)

    config = build_config(
        args,
        output_dir,
        quantum_manifest,
        rows_by_split,
        channel_stats,
        selected_channels,
        leakage_validation,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    _write_json(config_path, config)
    _write_json(
        output_dir / "selected_channels.json",
        {
            "channel_mode": args.channel_mode,
            "selected_channels": selected_channels,
            "ranking_by_variance_train": channel_stats.sort_values("variance_train", ascending=False)[
                ["channel", "variance_train", "mean_train", "std_train"]
            ].to_dict(orient="records"),
            "fit_split": "train",
        },
    )

    if args.dry_run:
        print("Dry run: validated quantum manifest and train-only channel stats; no model was trained.")
        return {"output_dir": str(output_dir), "dry_run": True}
    if not args.smoke and not args.allow_training:
        raise SystemExit("Pass --allow-training for non-smoke quantum CNN training.")

    datasets = {
        split: QuantumFeatureDataset(
            frame,
            selected_channels=selected_channels,
            channel_mean=channel_mean,
            channel_std=channel_std,
            normalization=args.normalization,
        )
        for split, frame in rows_by_split.items()
    }
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val": make_loader(datasets["val"], args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test": make_loader(datasets["test"], args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    model = LightQuantumCNNFactory.create(input_channels=len(selected_channels), dropout=args.dropout).to(device)
    criterion = create_criterion(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_lr,
    )

    epochs = args.smoke_epochs if args.smoke else args.epochs
    history: list[dict[str, Any]] = []
    best_rank: tuple[float, ...] | None = None
    best_score = -math.inf
    best_epoch = 0
    patience_counter = 0
    for epoch in range(1, epochs + 1):
        train_loss_optim = train_one_epoch(model, loaders["train"], criterion, optimizer, device, args.amp)
        train_metrics = evaluate_model(model, loaders["train"], criterion, device, args.threshold)
        val_metrics = evaluate_model(model, loaders["val"], criterion, device, args.threshold)
        row = history_row(epoch, optimizer.param_groups[0]["lr"], train_metrics, val_metrics)
        row["train_loss_optim"] = train_loss_optim
        history.append(row)
        write_history(output_dir / "history.csv", history)
        scheduler.step(val_metrics["loss"])
        save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, scheduler, epoch, best_score, config_path, best_rank)

        rank = validation_rank(row, args.selection_mode)
        improved = best_rank is None or rank > best_rank
        if improved:
            best_rank = rank
            best_score = float(rank[0])
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(output_dir / "checkpoint_best_val.pt", model, optimizer, scheduler, epoch, best_score, config_path, best_rank)
        else:
            patience_counter += 1

        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_mcc={val_metrics['mcc']:.4f} best_epoch={best_epoch}",
            flush=True,
        )
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}", flush=True)
            break

    if not (output_dir / "checkpoint_best_val.pt").exists():
        raise RuntimeError("Training finished without a validation-selected checkpoint.")

    best_checkpoint = torch.load(output_dir / "checkpoint_best_val.pt", map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    config["best_epoch"] = int(best_checkpoint["epoch"])
    config["best_score"] = float(best_checkpoint["best_score"])
    config["best_rank"] = best_checkpoint.get("best_rank")
    _write_json(config_path, config)

    eval_splits = ["train", "val"]
    if args.eval_test_final:
        eval_splits.append("test")
    metrics_by_split = {
        split: evaluate_model(model, loaders[split], criterion, device, args.threshold)
        for split in eval_splits
    }
    predictions_by_split = {
        split: predictions_frame(rows_by_split[split], split, metrics_by_split[split], args.model_key, args.threshold)
        for split in eval_splits
    }
    write_outputs(output_dir, config, history, metrics_by_split, predictions_by_split, rows_by_split)
    return {
        "output_dir": str(output_dir),
        "best_epoch": int(config["best_epoch"]),
        "eval_splits": eval_splits,
        "metrics": _clean_json_value(metric_table(metrics_by_split).to_dict(orient="records")),
    }


def print_contract(args: argparse.Namespace, quantum_manifest: Path, output_dir: Path) -> None:
    print("Quantum CNN training contract")
    print(f"  Quantum manifest: {quantum_manifest}")
    print(f"  Output dir: {output_dir}")
    print(f"  Channel mode: {args.channel_mode}")
    print(f"  Normalization: {args.normalization} (fit on train only)")
    print(f"  Loss: {args.loss}")
    print(f"  Checkpoint/early stopping: {selection_label(args.selection_mode)}")
    print("  Scheduler: validation loss")
    print(f"  Test evaluation: {'enabled once' if args.eval_test_final else 'reserved'}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1.")
    if args.threshold <= 0 or args.threshold >= 1:
        raise SystemExit("--threshold must be between 0 and 1.")
    if args.num_workers < 0:
        raise SystemExit("--num-workers must be >= 0.")

    quantum_manifest = resolve_quantum_manifest(args)
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    print_contract(args, quantum_manifest, output_dir)
    result = run_training(args, output_dir)
    print(f"Run result: {json.dumps(_clean_json_value(result), indent=2, default=_json_default)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
