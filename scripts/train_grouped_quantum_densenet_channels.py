"""Train DenseNet121 on k-channel closed-circuit quantum feature maps.

This runner supersedes the older pseudo-RGB DenseNet3 ablation for the main
quantum DenseNet route. It keeps the quantum channels as channels, replaces the
first DenseNet convolution to accept k inputs, and records that the new conv0 is
reinitialized because quantum channels are not RGB.

Anti-leakage contract:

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
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_QUANTUM_ROOT = REPO_ROOT / "cuantica" / "quantum_closed_grouped_128_str2"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_quantum_densenet_channels"
SPLITS = ("train", "val", "test")
N_QUANTUM_CHANNELS = 12


PARAM_KEY_MAP = {
    "batch_size": "batch_size",
    "dropout_rate": "dropout_rate",
    "learning_rate": "learning_rate",
    "weight_decay": "weight_decay",
    "loss": "loss",
    "focal_alpha": "focal_alpha",
    "focal_gamma": "focal_gamma",
    "normalization": "normalization",
    "top_k": "top_k",
    "channel_mode": "channel_mode",
    "channels": "channels",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantum-root", type=Path, default=DEFAULT_QUANTUM_ROOT)
    parser.add_argument("--quantum-manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-key", default="quantum_densenet_topk4")
    parser.add_argument("--params-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout-rate", type=float, default=0.5)
    parser.add_argument("--loss", choices=("focal", "cross_entropy"), default="focal")
    parser.add_argument("--focal-alpha", type=float, default=0.6)
    parser.add_argument("--focal-gamma", type=float, default=3.5)
    parser.add_argument("--selection-mode", choices=("val_f1_rank", "val_mcc_rank", "val_loss"), default="val_f1_rank")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr-patience", type=int, default=7)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260611)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--channel-mode", choices=("all", "topk", "list"), default="topk")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--channels",
        default="",
        help="Comma-separated channel indices for --channel-mode list, e.g. 11,5,8,2.",
    )
    parser.add_argument(
        "--normalization",
        choices=("train_standardize", "minmax_train", "none"),
        default="train_standardize",
    )
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--unfreeze-blocks", type=int, default=0, choices=(0, 1, 2, 3, 4))
    parser.add_argument("--train-conv0", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reinit-conv0", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-limit-per-split", type=int, default=4)
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--eval-test-final", action="store_true")
    parser.add_argument(
        "--tensorboard-log",
        type=Path,
        default=None,
        help="TensorBoard log directory. Defaults to <output_dir>/tensorboard.",
    )
    parser.add_argument(
        "--histogram-every",
        type=int,
        default=1,
        help="Write TensorBoard histograms every N epochs; 0 disables histograms.",
    )
    parser.add_argument(
        "--activation-histogram-batches",
        type=int,
        default=1,
        help="Number of batches per split for denseblock4 activation histograms.",
    )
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


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def safe_tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_")


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = safe_tag(args.tag) if args.tag else "run"
    return args.output_root / f"{stamp}_{args.model_key}_{tag}"


def set_seed(seed: int, cuda: bool) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def resolve_device(value: str):
    import torch

    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def resolve_manifest(args: argparse.Namespace) -> Path:
    return args.quantum_manifest if args.quantum_manifest is not None else args.quantum_root / "quantum_manifest.csv"


def read_quantum_manifest(path: Path, allowed_splits: set[str] | None = None, check_paths: bool = True) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Quantum manifest not found: {path}")
    df = pd.read_csv(path)
    required = {"split", "label", "group_id", "quantum_path"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Quantum manifest is missing columns: {missing}")
    df = df.copy()
    df["split"] = df["split"].astype(str).str.lower()
    if allowed_splits is not None:
        allowed = {str(value).lower() for value in allowed_splits}
        df = df[df["split"].isin(allowed)].copy()
    df["label"] = df["label"].astype(int)
    df["group_id"] = df["group_id"].astype(str)
    df["quantum_path"] = df["quantum_path"].astype(str)
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() != "error"].copy()
    bad_labels = sorted(set(df["label"].tolist()).difference({0, 1}))
    if bad_labels:
        raise ValueError(f"Expected labels 0/1, found {bad_labels}")
    if check_paths:
        missing_paths = df["quantum_path"].map(lambda value: not Path(value).exists())
        if bool(missing_paths.any()):
            examples = df.loc[missing_paths, "quantum_path"].head(3).tolist()
            raise FileNotFoundError(f"Missing quantum maps in manifest. Examples: {examples}")
    return df.reset_index(drop=True)


def maybe_limit(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    return frame.head(limit).copy() if limit and limit > 0 else frame.copy()


def split_rows(df: pd.DataFrame, args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    limits = {"train": args.limit_train, "val": args.limit_val, "test": args.limit_test}
    if args.smoke:
        limits = {split: args.smoke_limit_per_split for split in SPLITS}
    out = {
        split: maybe_limit(df[df["split"] == split].reset_index(drop=True), limits[split]).reset_index(drop=True)
        for split in SPLITS
    }
    if out["train"].empty or out["val"].empty:
        raise ValueError("Train and val quantum splits must not be empty.")
    return out


def validate_no_group_leakage(rows_by_split: dict[str, pd.DataFrame]) -> dict[str, Any]:
    groups = {split: set(frame["group_id"].astype(str).tolist()) for split, frame in rows_by_split.items()}
    crossed: dict[str, list[str]] = {}
    split_names = list(rows_by_split)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlap = sorted(groups[left].intersection(groups[right]))
            if overlap:
                crossed[f"{left}_{right}"] = overlap[:20]
    return {
        "has_group_leakage": bool(crossed),
        "crossed_group_examples": crossed,
        "group_counts": {split: len(values) for split, values in groups.items()},
    }


def load_feature(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as handle:
        array = np.asarray(pickle.load(handle), dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != N_QUANTUM_CHANNELS:
        raise ValueError(f"Expected quantum feature map (H,W,12), got {array.shape} from {path}")
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {path}")
    return array


def compute_channel_stats(train_rows: pd.DataFrame) -> pd.DataFrame:
    total = 0
    sums = np.zeros(N_QUANTUM_CHANNELS, dtype=np.float64)
    sumsq = np.zeros(N_QUANTUM_CHANNELS, dtype=np.float64)
    mins = np.full(N_QUANTUM_CHANNELS, np.inf, dtype=np.float64)
    maxs = np.full(N_QUANTUM_CHANNELS, -np.inf, dtype=np.float64)
    for path in train_rows["quantum_path"]:
        flat = load_feature(path).reshape(-1, N_QUANTUM_CHANNELS).astype(np.float64)
        total += flat.shape[0]
        sums += flat.sum(axis=0)
        sumsq += np.square(flat).sum(axis=0)
        mins = np.minimum(mins, flat.min(axis=0))
        maxs = np.maximum(maxs, flat.max(axis=0))
    mean = sums / max(total, 1)
    variance = np.maximum(sumsq / max(total, 1) - np.square(mean), 0.0)
    return pd.DataFrame(
        {
            "channel": np.arange(N_QUANTUM_CHANNELS, dtype=int),
            "mean_train": mean,
            "std_train": np.sqrt(variance),
            "variance_train": variance,
            "min_train": mins,
            "max_train": maxs,
            "pixel_count_train": total,
        }
    )


def validate_channels(channels: list[int]) -> None:
    if not channels:
        raise ValueError("At least one quantum channel is required.")
    if len(set(channels)) != len(channels):
        raise ValueError(f"Duplicate channel indices are not allowed: {channels}")
    bad = [channel for channel in channels if channel < 0 or channel >= N_QUANTUM_CHANNELS]
    if bad:
        raise ValueError(f"Channel indices out of range 0-{N_QUANTUM_CHANNELS - 1}: {bad}")


def parse_channels(value: str) -> list[int]:
    channels = [int(part.strip()) for part in value.split(",") if part.strip()]
    validate_channels(channels)
    return channels


def select_channels(args: argparse.Namespace, channel_stats: pd.DataFrame) -> list[int]:
    if args.channel_mode == "all":
        channels = list(range(N_QUANTUM_CHANNELS))
    elif args.channel_mode == "list":
        channels = parse_channels(args.channels)
    else:
        if args.top_k < 1 or args.top_k > N_QUANTUM_CHANNELS:
            raise ValueError(f"--top-k must be between 1 and {N_QUANTUM_CHANNELS}; got {args.top_k}")
        ranked = channel_stats.sort_values("variance_train", ascending=False)
        channels = [int(value) for value in ranked["channel"].head(args.top_k).tolist()]
    validate_channels(channels)
    return channels


def selected_stats(channel_stats: pd.DataFrame, channels: list[int]) -> pd.DataFrame:
    return channel_stats.set_index("channel").loc[channels].reset_index()


class QuantumDenseNetChannelsDataset:
    def __init__(
        self,
        frame: pd.DataFrame,
        selected_channels: list[int],
        stats: pd.DataFrame,
        normalization: str,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.selected_channels = selected_channels
        self.normalization = normalization
        ordered = stats.set_index("channel").loc[selected_channels]
        self.mean = ordered["mean_train"].to_numpy(dtype=np.float32)
        self.std = ordered["std_train"].to_numpy(dtype=np.float32)
        self.min = ordered["min_train"].to_numpy(dtype=np.float32)
        self.max = ordered["max_train"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int):
        import torch

        row = self.frame.iloc[index]
        array = load_feature(row["quantum_path"])[:, :, self.selected_channels]
        if self.normalization == "train_standardize":
            denom = np.maximum(self.std, 1e-6)
            array = (array - self.mean) / denom
        elif self.normalization == "minmax_train":
            denom = np.maximum(self.max - self.min, 1e-6)
            array = np.clip((array - self.min) / denom, 0.0, 1.0)
        chw = np.transpose(array.astype(np.float32), (2, 0, 1))
        return torch.from_numpy(chw), torch.tensor(int(row["label"]), dtype=torch.long)


def make_loader(dataset: QuantumDenseNetChannelsDataset, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=False)


def _unfreeze_dense_blocks(model, unfreeze_blocks: int) -> list[str]:
    blocks_to_unfreeze: list[str] = []
    if unfreeze_blocks >= 1:
        blocks_to_unfreeze.extend(["denseblock4", "norm5"])
    if unfreeze_blocks >= 2:
        blocks_to_unfreeze.extend(["denseblock3", "transition3"])
    if unfreeze_blocks >= 3:
        blocks_to_unfreeze.extend(["denseblock2", "transition2"])
    if unfreeze_blocks >= 4:
        blocks_to_unfreeze.extend(["denseblock1", "transition1", "norm0", "relu0", "pool0"])
    for name, module in model.features.named_children():
        if name in blocks_to_unfreeze:
            for param in module.parameters():
                param.requires_grad = True
    return blocks_to_unfreeze


def create_model(args: argparse.Namespace, input_channels: int, device):
    import torch
    import torch.nn as nn
    from torchvision.models import DenseNet121_Weights, densenet121

    weights = DenseNet121_Weights.IMAGENET1K_V1 if args.weights == "imagenet" else None
    model = densenet121(weights=weights)
    old_conv = model.features.conv0
    conv0_reinitialized = bool(args.reinit_conv0 or input_channels != old_conv.in_channels)
    if input_channels != old_conv.in_channels or args.reinit_conv0:
        new_conv = nn.Conv2d(
            in_channels=input_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        if new_conv.bias is not None:
            nn.init.constant_(new_conv.bias, 0)
        model.features.conv0 = new_conv

    for param in model.features.parameters():
        param.requires_grad = False
    if args.train_conv0:
        for param in model.features.conv0.parameters():
            param.requires_grad = True
    unfrozen_blocks = _unfreeze_dense_blocks(model, args.unfreeze_blocks)

    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=args.dropout_rate),
        nn.Linear(num_features, 2),
    )
    model.quantum_input_contract = {
        "input_channels": int(input_channels),
        "weights": args.weights,
        "conv0_reinitialized": conv0_reinitialized,
        "conv0_trainable": bool(args.train_conv0),
        "unfreeze_blocks": int(args.unfreeze_blocks),
        "unfrozen_blocks": unfrozen_blocks,
    }
    return model.to(device)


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
        out = -float("inf")
    if not np.isfinite(out):
        out = -float("inf")
    return -out if negate and out != -float("inf") else out


def validation_rank(metrics: dict[str, Any], selection_mode: str) -> tuple[float, ...]:
    if selection_mode == "val_loss":
        return (_rank_value(metrics.get("loss"), negate=True),)
    if selection_mode == "val_mcc_rank":
        return (
            _rank_value(metrics.get("mcc")),
            _rank_value(metrics.get("f1")),
            _rank_value(metrics.get("pr_auc")),
            _rank_value(metrics.get("roc_auc")),
            _rank_value(metrics.get("loss"), negate=True),
        )
    return (
        _rank_value(metrics.get("f1")),
        _rank_value(metrics.get("mcc")),
        _rank_value(metrics.get("pr_auc")),
        _rank_value(metrics.get("roc_auc")),
        _rank_value(metrics.get("loss"), negate=True),
    )


def selection_label(selection_mode: str) -> str:
    labels = {
        "val_f1_rank": "val_f1 -> val_mcc -> val_pr_auc -> val_roc_auc -> -val_loss",
        "val_mcc_rank": "val_mcc -> val_f1 -> val_pr_auc -> val_roc_auc -> -val_loss",
        "val_loss": "-val_loss",
    }
    return labels[selection_mode]


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = [int(value) for value in confusion_matrix(y_true, pred, labels=[0, 1]).ravel()]
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    out["pred"] = pred
    return out


def evaluate(model, loader, criterion, device, threshold: float) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model.eval()
    losses, probs, labels_all, logits_all = [], [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
            p = F.softmax(logits, dim=1).detach().cpu().numpy()
            probs.append(p[:, 1])
            labels_all.append(y.detach().cpu().numpy())
            logits_all.append(logits.detach().cpu().numpy())
    y_true = np.concatenate(labels_all).astype(int)
    prob = np.concatenate(probs).astype(float)
    logits = np.concatenate(logits_all)
    out = compute_metrics(y_true, prob, threshold)
    out["loss"] = float(np.mean(losses))
    out["prob_class_1"] = prob
    out["prob_class_0"] = 1.0 - prob
    out["logits"] = logits
    return out


def train_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def class_counts(rows_by_split: dict[str, pd.DataFrame]) -> dict[str, dict[str, int]]:
    return {
        split: {str(key): int(value) for key, value in Counter(frame["label"].astype(int)).items()}
        for split, frame in rows_by_split.items()
    }


def predictions_frame(meta: pd.DataFrame, split: str, metrics: dict[str, Any], selected_channels: list[int]) -> pd.DataFrame:
    out = meta.copy().reset_index(drop=True)
    out["split_eval"] = split
    out["model_key"] = "quantum_densenet_channels"
    out["selected_channels"] = ",".join(str(channel) for channel in selected_channels)
    out["pred"] = metrics["pred"].astype(int)
    out["prob_class_0"] = metrics["prob_class_0"]
    out["prob_class_1"] = metrics["prob_class_1"]
    logits = metrics.get("logits")
    if logits is not None and len(logits):
        out["logit_0"] = logits[:, 0]
        out["logit_1"] = logits[:, 1]
    out["correct"] = out["label"].astype(int).to_numpy() == out["pred"].to_numpy()
    out["confidence"] = out[["prob_class_0", "prob_class_1"]].max(axis=1)
    out["margin_from_0_5"] = (out["prob_class_1"].astype(float) - 0.5).abs()
    out["error_type"] = np.select(
        [
            (out["label"].astype(int) == 0) & (out["pred"].astype(int) == 0),
            (out["label"].astype(int) == 1) & (out["pred"].astype(int) == 1),
            (out["label"].astype(int) == 0) & (out["pred"].astype(int) == 1),
            (out["label"].astype(int) == 1) & (out["pred"].astype(int) == 0),
        ],
        ["TN", "TP", "FP", "FN"],
        default="UNK",
    )
    return out


def tb_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_./-]+", "_", name).replace(".", "/")


def add_histogram(writer: Any, tag: str, values: Any, step: int) -> None:
    import torch

    if writer is None or values is None:
        return
    if isinstance(values, torch.Tensor):
        tensor = values.detach().float().cpu()
        if tensor.numel():
            writer.add_histogram(tag, tensor, step)
        return
    array = np.asarray(values)
    if array.size:
        writer.add_histogram(tag, array.astype(np.float32), step)


def denseblock4_activation_sample(model: Any, loader: Any, device: Any, max_batches: int) -> Any:
    import torch

    if max_batches <= 0:
        return None
    activations: list[torch.Tensor] = []

    def hook(_module: Any, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        activations.append(output.detach().float().cpu())

    handle = model.features.denseblock4.register_forward_hook(hook)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch_idx, (inputs, _labels) in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                _ = model(inputs.to(device))
    finally:
        handle.remove()
        if was_training:
            model.train()
    if not activations:
        return None
    return torch.cat([item.flatten() for item in activations])


def log_tensorboard_epoch(
    writer: Any,
    model: Any,
    epoch: int,
    row: dict[str, Any],
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
    train_loader: Any,
    val_loader: Any,
    device: Any,
    args: argparse.Namespace,
) -> None:
    if writer is None:
        return
    scalar_keys = [
        "lr",
        "train_loss_optim",
        "train_loss",
        "train_accuracy",
        "train_f1",
        "train_mcc",
        "train_pr_auc",
        "train_roc_auc",
        "train_sensitivity",
        "train_specificity",
        "val_loss",
        "val_accuracy",
        "val_f1",
        "val_mcc",
        "val_pr_auc",
        "val_roc_auc",
        "val_sensitivity",
        "val_specificity",
    ]
    for key in scalar_keys:
        value = row.get(key)
        if value is not None and np.isfinite(float(value)):
            writer.add_scalar(tb_tag(key), float(value), epoch)

    if args.histogram_every <= 0 or epoch % args.histogram_every != 0:
        return

    for split, metrics in [("train", train_metrics), ("validation", val_metrics)]:
        logits = metrics.get("logits")
        if logits is not None:
            add_histogram(writer, f"logits/{split}/class_0", logits[:, 0], epoch)
            add_histogram(writer, f"logits/{split}/class_1", logits[:, 1], epoch)
        add_histogram(writer, f"probabilities/{split}/class_0", metrics.get("prob_class_0"), epoch)
        add_histogram(writer, f"probabilities/{split}/class_1", metrics.get("prob_class_1"), epoch)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        tag = tb_tag(name)
        add_histogram(writer, f"weights/{tag}", param, epoch)
        if param.grad is not None:
            add_histogram(writer, f"gradients/{tag}", param.grad, epoch)

    if args.activation_histogram_batches > 0:
        train_acts = denseblock4_activation_sample(model, train_loader, device, args.activation_histogram_batches)
        val_acts = denseblock4_activation_sample(model, val_loader, device, args.activation_histogram_batches)
        add_histogram(writer, "activations/denseblock4/train", train_acts, epoch)
        add_histogram(writer, "activations/denseblock4/validation", val_acts, epoch)


def log_tensorboard_final(writer: Any, metrics_by_split: dict[str, dict[str, Any]], step: int) -> None:
    if writer is None:
        return
    for split, metrics in metrics_by_split.items():
        for key, value in metrics.items():
            if key in {"pred", "prob_class_0", "prob_class_1", "logits"}:
                continue
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value)):
                writer.add_scalar(f"final/{split}/{tb_tag(key)}", float(value), step)
        logits = metrics.get("logits")
        if logits is not None:
            add_histogram(writer, f"logits_final/{split}/class_0", logits[:, 0], step)
            add_histogram(writer, f"logits_final/{split}/class_1", logits[:, 1], step)
        add_histogram(writer, f"probabilities_final/{split}/class_0", metrics.get("prob_class_0"), step)
        add_histogram(writer, f"probabilities_final/{split}/class_1", metrics.get("prob_class_1"), step)


def cm_frame(metrics: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"],
    )


def split_label(split: str) -> str:
    return {"train": "Train", "val": "Validacion", "test": "Test"}.get(split, split)


def setup_plot_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")


def save_fig(fig: Any, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    try:
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception:  # noqa: BLE001
        pass
    return [png, pdf]


def plot_history(history: pd.DataFrame, output_dir: Path, best_epoch: int, selection_mode: str) -> list[Path]:
    import matplotlib.pyplot as plt

    if history.empty:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    axes[0].plot(history["epoch"], history["train_loss"], label="train eval", lw=1.5)
    axes[0].plot(history["epoch"], history["val_loss"], label="validacion", lw=1.5)
    axes[0].plot(history["epoch"], history["train_loss_optim"], label="train optim", lw=1.0, ls=":")
    axes[0].axvline(best_epoch, color="#D55E00", lw=1.1, ls="--", label="mejor validacion")
    axes[0].set_title("Perdida")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Perdida")
    axes[0].legend(frameon=True)

    for column, label in [
        ("val_mcc", "validacion MCC"),
        ("val_f1", "validacion F1"),
        ("val_pr_auc", "validacion PR-AUC"),
        ("train_mcc", "train MCC"),
    ]:
        if column in history:
            axes[1].plot(history["epoch"], history[column], label=label, lw=1.4)
    axes[1].axvline(best_epoch, color="#D55E00", lw=1.1, ls="--")
    axes[1].set_ylim(-0.05, 1.02)
    axes[1].set_title(f"Seleccion: {selection_mode}")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Valor")
    axes[1].legend(frameon=True)

    axes[2].plot(history["epoch"], history["lr"], label="LR", color="#0072B2", lw=1.5)
    axes[2].axvline(best_epoch, color="#D55E00", lw=1.1, ls="--")
    axes[2].set_yscale("log")
    axes[2].set_title("ReduceLROnPlateau sobre val_loss")
    axes[2].set_xlabel("Epoca")
    axes[2].set_ylabel("LR")
    axes[2].legend(frameon=True)
    fig.tight_layout()
    return save_fig(fig, output_dir, "history_loss_metrics_lr")


def plot_confusion(metrics_by_split: dict[str, dict[str, Any]], output_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    splits = list(metrics_by_split)
    fig, axes = plt.subplots(1, len(splits), figsize=(3.8 * len(splits), 3.5))
    axes = np.array(axes).reshape(-1)
    for ax, split in zip(axes, splits):
        metrics = metrics_by_split[split]
        cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)
        row_sum = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]}\n{pct[r, c] * 100:.1f}%", ha="center", va="center", color="black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Real 0", "Real 1"])
        ax.set_title(f"{split_label(split)}")
        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Clase real")
    fig.tight_layout()
    return save_fig(fig, output_dir, "confusion_matrices_train_val_test")


def plot_roc_pr(predictions_by_split: dict[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    colors = {"train": "#0072B2", "val": "#009E73", "test": "#D55E00"}
    for split, frame in predictions_by_split.items():
        y_true = frame["label"].astype(int).to_numpy()
        prob = frame["prob_class_1"].astype(float).to_numpy()
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        axes[0].plot(fpr, tpr, lw=1.6, color=colors.get(split), label=f"{split_label(split)} AUC={roc_auc_score(y_true, prob):.3f}")
        axes[1].plot(recall, precision, lw=1.6, color=colors.get(split), label=f"{split_label(split)} AP={average_precision_score(y_true, prob):.3f}")
    axes[0].plot([0, 1], [0, 1], color="#777777", lw=1.0, ls="--", label="azar")
    axes[0].set_title("ROC")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[1].set_title("Precision-recall")
    axes[1].set_xlabel("Recall / sensibilidad")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, frameon=True)
    fig.tight_layout()
    return save_fig(fig, output_dir, "roc_pr_curves_train_val_test")


def plot_probability_histograms(predictions_by_split: dict[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    splits = list(predictions_by_split)
    fig, axes = plt.subplots(len(splits), 1, figsize=(7.0, 2.8 * len(splits)), sharex=True)
    axes = np.array(axes).reshape(-1)
    bins = np.linspace(0, 1, 16)
    for ax, split in zip(axes, splits):
        frame = predictions_by_split[split]
        for label, color in [(0, "#0072B2"), (1, "#E69F00")]:
            values = frame.loc[frame["label"].astype(int) == label, "prob_class_1"].astype(float)
            ax.hist(values, bins=bins, alpha=0.58, color=color, label=f"Clase {label}")
        ax.axvline(0.5, color="#D55E00", lw=1.0, ls="--")
        ax.set_title(f"{split_label(split)}: P(clase 1)")
        ax.set_ylabel("Imagenes")
        ax.legend(frameon=True)
    axes[-1].set_xlabel("P(clase 1)")
    fig.tight_layout()
    return save_fig(fig, output_dir, "probability_histograms_train_val_test")


def write_outputs_manifest(output_dir: Path, eval_splits: list[str], figure_paths: list[Path], tensorboard_enabled: bool) -> None:
    with (output_dir / "outputs_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "description", "selection_role"])
        writer.writerow(["config.json", "run configuration and anti-leakage contract", "fixed_before_training"])
        writer.writerow(["channel_stats_train.csv", "train-only channel means/std/variance/min/max", "train_only"])
        writer.writerow(["selected_channels.json", "selected quantum channels", "train_only"])
        writer.writerow(["checkpoint_best_val.pt", "checkpoint selected by validation-only ranking", "validation_only"])
        writer.writerow(["model_state.pt", "raw model state_dict from best validation checkpoint", "validation_only"])
        writer.writerow(["history.csv", "train/val curves", "train_val"])
        writer.writerow(["metrics_train_val_test.csv", "metrics; test only if enabled", "final_test_once_if_enabled"])
        writer.writerow(["predictions_all_splits.csv", "predictions from best validation checkpoint", "final_test_once_if_enabled"])
        if tensorboard_enabled:
            writer.writerow(["tensorboard/", "TensorBoard scalars/histograms for weights, gradients, logits, probabilities and denseblock4 activations", "train_val_posthoc"])
        for split in eval_splits:
            role = "final_test_once" if split == "test" else "validation_report"
            writer.writerow([f"predictions_{split}.csv", f"{split} predictions", role])
            writer.writerow([f"confusion_matrix_{split}.csv", f"{split} confusion matrix", role])
        for path in figure_paths:
            writer.writerow([str(path.relative_to(output_dir)), "diagnostic figure", "posthoc_report"])
    legacy_manifest = output_dir / "manifest_outputs.csv"
    legacy_manifest.write_text((output_dir / "outputs_manifest.csv").read_text(encoding="utf-8"), encoding="utf-8")

def apply_params_json(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.params_json is None:
        return None
    payload = json.loads(args.params_json.read_text(encoding="utf-8"))
    params = payload.get("params", payload)
    applied: dict[str, Any] = {}
    for source_key, attr in PARAM_KEY_MAP.items():
        if source_key in params and params[source_key] is not None:
            setattr(args, attr, params[source_key])
            applied[attr] = params[source_key]
    return {"path": args.params_json, "payload": payload, "applied": applied}


def make_datasets_and_loaders(
    rows_by_split: dict[str, pd.DataFrame],
    selected_channels: list[int],
    channel_stats: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[dict[str, QuantumDenseNetChannelsDataset], dict[str, Any]]:
    datasets = {
        split: QuantumDenseNetChannelsDataset(
            frame,
            selected_channels=selected_channels,
            stats=channel_stats,
            normalization=args.normalization,
        )
        for split, frame in rows_by_split.items()
    }
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val": make_loader(datasets["val"], args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test": make_loader(datasets["test"], args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    return datasets, loaders


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    if args.histogram_every < 0:
        raise SystemExit("--histogram-every must be >= 0; use 0 to disable histograms.")
    if args.activation_histogram_batches < 0:
        raise SystemExit("--activation-histogram-batches must be >= 0.")
    params_source = apply_params_json(args)
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = resolve_manifest(args)
    manifest = read_quantum_manifest(manifest_path)
    rows_by_split = split_rows(manifest, args)
    leakage = validate_no_group_leakage(rows_by_split)
    if leakage["has_group_leakage"]:
        raise RuntimeError(f"Group leakage detected in quantum manifest: {leakage}")

    channel_stats = compute_channel_stats(rows_by_split["train"])
    selected_channels = select_channels(args, channel_stats)
    channel_stats.to_csv(output_dir / "channel_stats_train.csv", index=False)
    input_channels = len(selected_channels)

    config = vars(args).copy()
    config.update(
        {
            "script": Path(__file__).name,
            "output_dir": output_dir,
            "params_source": params_source,
            "quantum_manifest": manifest_path,
            "input_representation": "closed_quantum_feature_maps_direct_channels",
            "expected_quantum_channels": N_QUANTUM_CHANNELS,
            "expected_input_channels": input_channels,
            "selected_channels": selected_channels,
            "normalization_contract": f"{args.normalization}; statistics fitted on train only",
            "densenet_contract": {
                "architecture": "DenseNet121",
                "pretrained_backbone": args.weights,
                "conv0_in_channels": input_channels,
                "conv0_reinitialized": bool(args.reinit_conv0 or input_channels != 3),
                "conv0_trainable": bool(args.train_conv0),
                "unfreeze_blocks": int(args.unfreeze_blocks),
                "method_note": "Quantum channels are not RGB; conv0 is adapted instead of pseudo-RGB channel packing.",
            },
            "split_counts": {split: int(len(frame)) for split, frame in rows_by_split.items()},
            "class_counts": class_counts(rows_by_split),
            "group_validation": leakage,
            "selection_order": selection_label(args.selection_mode),
            "selection_contract": {
                "channel_stats": "train_only",
                "channel_selection": "train_only",
                "checkpoint": selection_label(args.selection_mode),
                "scheduler": "validation loss",
                "early_stopping": selection_label(args.selection_mode),
                "test": "reserved unless --eval-test-final",
                "posthoc_analysis": "TensorBoard, figures, embeddings/SVM, Grad-CAM and bootstrap are reporting-only and do not reopen model selection.",
            },
        }
    )
    write_json(output_dir / "config.json", config)
    write_json(
        output_dir / "selected_channels.json",
        {
            "channel_mode": args.channel_mode,
            "top_k": args.top_k if args.channel_mode == "topk" else None,
            "selected_channels": selected_channels,
            "fit_split": "train",
            "ranking_by_variance_train": channel_stats.sort_values("variance_train", ascending=False)[
                ["channel", "variance_train", "mean_train", "std_train", "min_train", "max_train"]
            ].to_dict(orient="records"),
        },
    )

    if args.dry_run:
        write_outputs_manifest(output_dir, ["train", "val"], [], False)
        print("Dry run: validated quantum manifest, train-only channel stats and k-channel DenseNet config.")
        print(f"Selected channels: {selected_channels}")
        print(f"DenseNet conv0 in_channels: {input_channels} (reinitialized={bool(args.reinit_conv0 or input_channels != 3)})")
        print(f"Run written to {output_dir}")
        return 0
    if not args.smoke and not args.allow_training:
        raise SystemExit("Pass --allow-training for non-smoke DenseNet quantum training.")

    device = resolve_device(args.device)
    set_seed(args.seed, cuda=device.type == "cuda")
    _, loaders = make_datasets_and_loaders(rows_by_split, selected_channels, channel_stats, args)
    model = create_model(args, input_channels=input_channels, device=device)
    criterion = create_criterion(args)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=args.lr_patience,
        factor=args.lr_factor,
        min_lr=args.min_lr,
    )

    writer = None
    tensorboard_dir = args.tensorboard_log or output_dir / "tensorboard"
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(tensorboard_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"TensorBoard disabled: {exc}", flush=True)

    epochs = args.smoke_epochs if args.smoke else args.epochs
    history: list[dict[str, Any]] = []
    best_rank: tuple[float, ...] | None = None
    best_loss, best_epoch, stale = float("inf"), 0, 0
    for epoch in range(1, epochs + 1):
        train_loss_optim = train_epoch(model, loaders["train"], criterion, optimizer, device)
        train_m = evaluate(model, loaders["train"], criterion, device, args.threshold)
        val_m = evaluate(model, loaders["val"], criterion, device, args.threshold)
        scheduler.step(val_m["loss"])
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss_optim": train_loss_optim}
        for prefix, metrics in [("train", train_m), ("val", val_m)]:
            for key in ["loss", "accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc"]:
                row[f"{prefix}_{key}"] = metrics.get(key)
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        log_tensorboard_epoch(writer, model, epoch, row, train_m, val_m, loaders["train"], loaders["val"], device, args)
        rank = validation_rank(val_m, args.selection_mode)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_loss, best_epoch, stale = float(val_m["loss"]), epoch, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_loss": best_loss,
                    "best_rank": [float(value) for value in best_rank],
                    "selection_mode": args.selection_mode,
                    "selection_order": selection_label(args.selection_mode),
                    "selected_channels": selected_channels,
                    "config": config,
                },
                output_dir / "checkpoint_best_val.pt",
            )
        else:
            stale += 1
        print(
            f"epoch={epoch:03d} train_loss={train_m['loss']:.4f} "
            f"val_loss={val_m['loss']:.4f} val_f1={val_m['f1']:.4f} best_epoch={best_epoch}",
            flush=True,
        )
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}", flush=True)
            break

    best = torch.load(output_dir / "checkpoint_best_val.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    torch.save(model.state_dict(), output_dir / "model_state.pt")
    eval_splits = ["train", "val"] + (["test"] if args.eval_test_final else [])
    metrics_by_split = {split: evaluate(model, loaders[split], criterion, device, args.threshold) for split in eval_splits}
    log_tensorboard_final(writer, metrics_by_split, int(best["epoch"]))
    if writer is not None:
        writer.flush()
        writer.close()
    metric_rows = []
    pred_frames = []
    predictions_by_split: dict[str, pd.DataFrame] = {}
    for split in eval_splits:
        row = {"split": split}
        row.update({k: v for k, v in metrics_by_split[split].items() if k not in {"pred", "prob_class_0", "prob_class_1", "logits"}})
        metric_rows.append(row)
        cm_frame(metrics_by_split[split]).to_csv(output_dir / f"confusion_matrix_{split}.csv")
        pred = predictions_frame(rows_by_split[split], split, metrics_by_split[split], selected_channels)
        pred.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        pred_frames.append(pred)
        predictions_by_split[split] = pred
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_train_val_test.csv", index=False)
    pd.concat(pred_frames, ignore_index=True, sort=False).to_csv(output_dir / "predictions_all_splits.csv", index=False)

    figure_paths: list[Path] = []
    try:
        setup_plot_style()
        figures_dir = output_dir / "figures"
        history_df = pd.DataFrame(history)
        figure_paths += plot_history(history_df, figures_dir, int(best["epoch"]), args.selection_mode)
        figure_paths += plot_confusion(metrics_by_split, figures_dir)
        figure_paths += plot_roc_pr(predictions_by_split, figures_dir)
        figure_paths += plot_probability_histograms(predictions_by_split, figures_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"Figure generation skipped: {exc}", flush=True)

    write_outputs_manifest(output_dir, eval_splits, figure_paths, writer is not None or tensorboard_dir.exists())
    write_json(
        output_dir / "run_summary.json",
        {
            "best_epoch": int(best["epoch"]),
            "best_val_loss": float(best["best_val_loss"]),
            "best_rank": best.get("best_rank"),
            "selection_mode": args.selection_mode,
            "selection_order": selection_label(args.selection_mode),
            "selected_channels": selected_channels,
            "input_channels": input_channels,
            "eval_splits": eval_splits,
            "metrics": metric_rows,
            "figure_paths": figure_paths,
            "tensorboard_dir": tensorboard_dir,
            "anti_leakage_notes": [
                "Channel statistics and selection were fitted on train only.",
                "DenseNet conv0 was adapted to quantum channel count; quantum channels were not packed as RGB.",
                "Checkpoint and early stopping used validation-only ranking.",
                "Scheduler monitored validation loss only.",
                "Test was evaluated only if --eval-test-final was passed.",
                "TensorBoard, figures, embeddings/SVM, Grad-CAM and bootstrap are post-hoc reporting only.",
            ],
        },
    )
    print(f"Run written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
