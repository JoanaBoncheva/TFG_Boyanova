"""Train a DenseNet121 0-block ablation on 3-channel quantum feature maps.

This is a pseudo-RGB ablation for the quantum phase. It is not equivalent to the
RGB DenseNet benchmark: the input channels are closed-circuit expectation maps,
selected with train-only statistics and rescaled to a 3-channel tensor so the
ImageNet-pretrained DenseNet input contract is preserved.

Anti-leakage contract:

- channel statistics, min/max rescaling and channel selection are fitted on train
  only;
- checkpoint and early stopping use a validation-only ranking;
- scheduler monitors validation loss only;
- test is evaluated only when ``--eval-test-final`` is passed.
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
    recall_score,
    roc_auc_score,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_QUANTUM_ROOT = REPO_ROOT / "cuantica" / "quantum_closed_grouped_128_str2"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_quantum_densenet3"
SPLITS = ("train", "val", "test")
N_QUANTUM_CHANNELS = 12
N_DENSENET_CHANNELS = 3
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantum-root", type=Path, default=DEFAULT_QUANTUM_ROOT)
    parser.add_argument("--quantum-manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-key", default="quantum_densenet_topk3")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout-rate", type=float, default=0.5)
    parser.add_argument("--loss", choices=("focal", "cross_entropy"), default="focal")
    parser.add_argument("--focal-alpha", type=float, default=0.6)
    parser.add_argument("--focal-gamma", type=float, default=3.5)
    parser.add_argument("--selection-mode", choices=("val_f1_rank", "val_mcc_rank", "val_loss"), default="val_f1_rank")
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--channel-mode", choices=("topk", "list"), default="topk")
    parser.add_argument("--top-k", type=int, default=N_DENSENET_CHANNELS)
    parser.add_argument(
        "--channels",
        default="",
        help="Comma-separated channel indices for --channel-mode list, e.g. 11,5,8.",
    )
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-limit-per-split", type=int, default=4)
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--eval-test-final", action="store_true")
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
    bad_labels = sorted(set(df["label"].tolist()).difference({0, 1}))
    if bad_labels:
        raise ValueError(f"Expected labels 0/1, found {bad_labels}")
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
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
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


def parse_channels(value: str) -> list[int]:
    channels = [int(part.strip()) for part in value.split(",") if part.strip()]
    validate_channels(channels)
    return channels


def validate_channels(channels: list[int]) -> None:
    if len(channels) != N_DENSENET_CHANNELS:
        raise ValueError(f"DenseNet pseudo-RGB requires exactly {N_DENSENET_CHANNELS} channels, got {channels}")
    if len(set(channels)) != len(channels):
        raise ValueError(f"Duplicate channel indices are not allowed: {channels}")
    bad = [channel for channel in channels if channel < 0 or channel >= N_QUANTUM_CHANNELS]
    if bad:
        raise ValueError(f"Channel indices out of range 0-{N_QUANTUM_CHANNELS - 1}: {bad}")


def select_channels(args: argparse.Namespace, channel_stats: pd.DataFrame) -> list[int]:
    if args.channel_mode == "list":
        return parse_channels(args.channels)
    if args.top_k != N_DENSENET_CHANNELS:
        raise ValueError("--top-k must be 3 for DenseNet pseudo-RGB. Use --channel-mode list for explicit 3 channels.")
    ranked = channel_stats.sort_values("variance_train", ascending=False)
    channels = [int(value) for value in ranked["channel"].head(N_DENSENET_CHANNELS).tolist()]
    validate_channels(channels)
    return channels


class QuantumDenseNetDataset:
    def __init__(
        self,
        frame: pd.DataFrame,
        selected_channels: list[int],
        channel_min: np.ndarray,
        channel_max: np.ndarray,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.selected_channels = selected_channels
        self.channel_min = channel_min.astype(np.float32)
        self.channel_max = channel_max.astype(np.float32)

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int):
        import torch

        row = self.frame.iloc[index]
        array = load_feature(row["quantum_path"])[:, :, self.selected_channels]
        denom = np.maximum(self.channel_max - self.channel_min, 1e-6)
        array = (array - self.channel_min) / denom
        array = np.clip(array, 0.0, 1.0)
        array = (array - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(array.astype(np.float32), (2, 0, 1))
        return torch.from_numpy(chw), torch.tensor(int(row["label"]), dtype=torch.long)


def make_loader(dataset: QuantumDenseNetDataset, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=False)


def create_model(args: argparse.Namespace, device):
    from parteclasica.models import DenseNet121Optuna

    model = DenseNet121Optuna(num_classes=2, dropout_rate=args.dropout_rate, unfreeze_blocks=0)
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
    return float(np.mean(losses))


def class_counts(rows_by_split: dict[str, pd.DataFrame]) -> dict[str, dict[str, int]]:
    return {
        split: {str(key): int(value) for key, value in Counter(frame["label"].astype(int)).items()}
        for split, frame in rows_by_split.items()
    }


def predictions_frame(meta: pd.DataFrame, split: str, metrics: dict[str, Any], selected_channels: list[int]) -> pd.DataFrame:
    out = meta.copy().reset_index(drop=True)
    out["split_eval"] = split
    out["model_key"] = "quantum_densenet3"
    out["selected_channels"] = ",".join(str(channel) for channel in selected_channels)
    out["pred"] = metrics["pred"].astype(int)
    out["prob_class_0"] = metrics["prob_class_0"]
    out["prob_class_1"] = metrics["prob_class_1"]
    out["correct"] = out["label"].astype(int).to_numpy() == out["pred"].to_numpy()
    out["confidence"] = out[["prob_class_0", "prob_class_1"]].max(axis=1)
    return out


def write_outputs_manifest(output_dir: Path, eval_splits: list[str]) -> None:
    with (output_dir / "outputs_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "description", "selection_role"])
        writer.writerow(["config.json", "run configuration and anti-leakage contract", "fixed_before_training"])
        writer.writerow(["channel_stats_train.csv", "train-only channel means/std/variance/min/max", "train_only"])
        writer.writerow(["selected_channels.json", "selected pseudo-RGB quantum channels", "train_only"])
        writer.writerow(["checkpoint_best_val.pt", "checkpoint selected by validation-only ranking", "validation_only"])
        writer.writerow(["history.csv", "train/val curves", "train_val"])
        writer.writerow(["metrics_train_val_test.csv", "metrics; test only if enabled", "final_test_once_if_enabled"])
        writer.writerow(["predictions_all_splits.csv", "predictions from best validation checkpoint", "final_test_once_if_enabled"])
        for split in eval_splits:
            role = "final_test_once" if split == "test" else "validation_report"
            writer.writerow([f"predictions_{split}.csv", f"{split} predictions", role])


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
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
    selected_stats = channel_stats.set_index("channel").loc[selected_channels]
    channel_min = selected_stats["min_train"].to_numpy(dtype=np.float32)
    channel_max = selected_stats["max_train"].to_numpy(dtype=np.float32)

    config = vars(args).copy()
    config.update(
        {
            "script": Path(__file__).name,
            "output_dir": output_dir,
            "quantum_manifest": manifest_path,
            "input_representation": "closed_quantum_feature_maps_pseudo_rgb",
            "expected_input_channels": 3,
            "selected_channels": selected_channels,
            "rescale_contract": "per selected channel min/max fitted on train only, clipped to [0,1], then ImageNet normalization",
            "imagenet_mean": IMAGENET_MEAN.tolist(),
            "imagenet_std": IMAGENET_STD.tolist(),
            "densenet_contract": "DenseNet121Optuna pretrained ImageNet, unfreeze_blocks=0; ablation not equivalent to RGB DenseNet benchmark",
            "split_counts": {split: int(len(frame)) for split, frame in rows_by_split.items()},
            "class_counts": class_counts(rows_by_split),
            "group_validation": leakage,
            "selection_order": selection_label(args.selection_mode),
            "selection_contract": {
                "channel_stats": "train_only",
                "channel_selection": "train_only",
                "rescale_minmax": "train_only",
                "checkpoint": selection_label(args.selection_mode),
                "scheduler": "validation loss",
                "early_stopping": selection_label(args.selection_mode),
                "test": "reserved unless --eval-test-final",
            },
        }
    )
    write_json(output_dir / "config.json", config)
    write_json(
        output_dir / "selected_channels.json",
        {
            "channel_mode": args.channel_mode,
            "selected_channels": selected_channels,
            "fit_split": "train",
            "ranking_by_variance_train": channel_stats.sort_values("variance_train", ascending=False)[
                ["channel", "variance_train", "mean_train", "std_train", "min_train", "max_train"]
            ].to_dict(orient="records"),
        },
    )

    if args.dry_run:
        write_outputs_manifest(output_dir, ["train", "val"])
        print("Dry run: validated quantum manifest, train-only channel stats and pseudo-RGB channel selection.")
        print(f"Run written to {output_dir}")
        return 0
    if not args.smoke and not args.allow_training:
        raise SystemExit("Pass --allow-training for non-smoke DenseNet quantum ablation training.")

    device = resolve_device(args.device)
    set_seed(args.seed, cuda=device.type == "cuda")
    datasets = {
        split: QuantumDenseNetDataset(
            frame,
            selected_channels=selected_channels,
            channel_min=channel_min,
            channel_max=channel_max,
        )
        for split, frame in rows_by_split.items()
    }
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val": make_loader(datasets["val"], args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test": make_loader(datasets["test"], args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    model = create_model(args, device)
    criterion = create_criterion(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=args.lr_patience,
        factor=args.lr_factor,
        min_lr=args.min_lr,
    )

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

    best = torch.load(output_dir / "checkpoint_best_val.pt", map_location=device)
    model.load_state_dict(best["model_state_dict"])
    eval_splits = ["train", "val"] + (["test"] if args.eval_test_final else [])
    metrics_by_split = {split: evaluate(model, loaders[split], criterion, device, args.threshold) for split in eval_splits}
    metric_rows = []
    pred_frames = []
    for split in eval_splits:
        row = {"split": split}
        row.update({k: v for k, v in metrics_by_split[split].items() if k not in {"pred", "prob_class_0", "prob_class_1", "logits"}})
        metric_rows.append(row)
        pred = predictions_frame(rows_by_split[split], split, metrics_by_split[split], selected_channels)
        pred.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        pred_frames.append(pred)
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_train_val_test.csv", index=False)
    pd.concat(pred_frames, ignore_index=True, sort=False).to_csv(output_dir / "predictions_all_splits.csv", index=False)
    write_outputs_manifest(output_dir, eval_splits)
    write_json(
        output_dir / "run_summary.json",
        {
            "best_epoch": int(best["epoch"]),
            "best_val_loss": float(best["best_val_loss"]),
            "best_rank": best.get("best_rank"),
            "selection_mode": args.selection_mode,
            "selection_order": selection_label(args.selection_mode),
            "selected_channels": selected_channels,
            "eval_splits": eval_splits,
            "metrics": metric_rows,
            "anti_leakage_notes": [
                "Channel statistics, selection and min/max rescaling were fitted on train only.",
                "Checkpoint and early stopping used validation-only ranking.",
                "Scheduler monitored validation loss only.",
                "Test was evaluated only if --eval-test-final was passed.",
            ],
        },
    )
    print(f"Run written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
