"""Train quantum-map autoencoders under the official grouped split.

This runner is intentionally separate from ``train_grouped_autoencoder.py``. The
older script works on RGB ROIs; this one works on closed-circuit quantum maps
(``64x64x12`` in the current frozen dataset) and exports embeddings plus
reconstruction errors for downstream classifiers.

Anti-leakage contract:

- train/val/test come from the frozen quantum manifest and grouped split;
- channel statistics are fitted on train only;
- autoencoder checkpoint, scheduler and early stopping use validation loss only;
- test embeddings/reconstruction metrics are exported only with
  ``--eval-test-final`` after the AE protocol is frozen;
- Mendeley/external data are deliberately unsupported in this compact final
  phase.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_QUANTUM_ROOT = REPO_ROOT / "cuantica" / "quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_quantum_autoencoder"
SPLITS = ("train", "val", "test")
N_QUANTUM_CHANNELS = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantum-root", type=Path, default=DEFAULT_QUANTUM_ROOT)
    parser.add_argument("--quantum-manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-key", default="qae_base_full12")
    parser.add_argument("--train-class", choices=("all", "0", "1"), default="all")
    parser.add_argument("--channel-mode", choices=("all", "list"), default="all")
    parser.add_argument("--channels", default="", help="Comma-separated channels for --channel-mode list.")
    parser.add_argument("--normalization", choices=("train_standardize", "none"), default="train_standardize")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--reconstruction-loss", choices=("mse", "mae", "huber"), default="mse")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr-patience", type=int, default=7)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--smoke-limit-per-split", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--eval-test-final", action="store_true")
    parser.add_argument("--no-export-embeddings", action="store_true")
    parser.add_argument("--tensorboard-log", type=Path, default=None)
    parser.add_argument("--histogram-every", type=int, default=1)
    parser.add_argument("--example-count", type=int, default=6)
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


def resolve_quantum_path(raw: str, split: str, quantum_root: Path) -> Path:
    path = Path(str(raw))
    if path.exists():
        return path
    candidate = quantum_root / split / path.name
    if candidate.exists():
        return candidate
    candidate = quantum_root / path.name
    if candidate.exists():
        return candidate
    return path


def read_quantum_manifest(args: argparse.Namespace, check_paths: bool = True) -> pd.DataFrame:
    path = resolve_manifest(args)
    if not path.exists():
        raise FileNotFoundError(f"Quantum manifest not found: {path}")
    df = pd.read_csv(path).copy()
    required = {"split", "label", "group_id", "quantum_path"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Quantum manifest is missing columns: {missing}")
    df["split"] = df["split"].astype(str).str.lower()
    df = df[df["split"].isin(SPLITS)].copy()
    df["label"] = df["label"].astype(int)
    df["group_id"] = df["group_id"].astype(str)
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() != "error"].copy()
    bad_labels = sorted(set(df["label"].tolist()).difference({0, 1}))
    if bad_labels:
        raise ValueError(f"Expected labels 0/1, found {bad_labels}")
    resolved = []
    for _, row in df.iterrows():
        resolved.append(str(resolve_quantum_path(str(row["quantum_path"]), str(row["split"]), args.quantum_root)))
    df["quantum_path"] = resolved
    if check_paths:
        missing_paths = df["quantum_path"].map(lambda value: not Path(value).exists())
        if bool(missing_paths.any()):
            examples = df.loc[missing_paths, "quantum_path"].head(5).tolist()
            raise FileNotFoundError(f"Missing quantum maps in manifest. Examples: {examples}")
    if "split_index" not in df.columns:
        df["split_index"] = df.groupby("split").cumcount()
    df["row_id"] = [make_row_id(row) for _, row in df.iterrows()]
    return df.reset_index(drop=True)


def make_row_id(row: pd.Series | dict[str, Any]) -> str:
    split = str(row.get("split", ""))
    ref = str(row.get("ref", ""))
    filename = str(row.get("filename", ""))
    qname = Path(str(row.get("quantum_path", ""))).name
    split_index = str(row.get("split_index", ""))
    base = ref or filename or qname or split_index
    return f"{split}|{base}|{qname}"


def maybe_limit(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    return frame.head(limit).copy() if limit and limit > 0 else frame.copy()


def split_rows(df: pd.DataFrame, args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    # Keep complete split frames for downstream export. Monoclass AE training is
    # applied later only to the optimization loader; reconstruction/embeddings
    # must still be exported for all train/val/test cases.
    frames = {
        "train": df[df["split"] == "train"].reset_index(drop=True),
        "val": df[df["split"] == "val"].reset_index(drop=True),
        "test": df[df["split"] == "test"].reset_index(drop=True),
    }
    limits = {"train": args.limit_train, "val": args.limit_val, "test": args.limit_test}
    if args.smoke:
        limits = {split: args.smoke_limit_per_split for split in SPLITS}
    out = {split: maybe_limit(frame, limits[split]).reset_index(drop=True) for split, frame in frames.items()}
    if out["train"].empty or out["val"].empty:
        raise ValueError("Train and val quantum splits must not be empty.")
    return out


def validate_group_split(rows_by_split: dict[str, pd.DataFrame]) -> dict[str, Any]:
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


def parse_channels(args: argparse.Namespace) -> list[int]:
    if args.channel_mode == "all":
        return list(range(N_QUANTUM_CHANNELS))
    channels = [int(part.strip()) for part in args.channels.split(",") if part.strip()]
    if not channels:
        raise ValueError("--channel-mode list requires --channels")
    bad = [ch for ch in channels if ch < 0 or ch >= N_QUANTUM_CHANNELS]
    if bad:
        raise ValueError(f"Invalid quantum channel indices: {bad}")
    if len(set(channels)) != len(channels):
        raise ValueError(f"Duplicate channels are not allowed: {channels}")
    return channels


def load_quantum_array(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        arr = np.asarray(pickle.load(handle), dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D quantum map, got shape {arr.shape} at {path}")
    if arr.shape[-1] == N_QUANTUM_CHANNELS:
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.shape[0] == N_QUANTUM_CHANNELS:
        pass
    else:
        raise ValueError(f"Cannot infer channel axis for shape {arr.shape} at {path}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {path}")
    return arr.astype(np.float32)


def compute_channel_stats(train_rows: pd.DataFrame, channels: list[int]) -> dict[str, Any]:
    count = 0
    sums = np.zeros(len(channels), dtype=np.float64)
    sums_sq = np.zeros(len(channels), dtype=np.float64)
    mins = np.full(len(channels), np.inf, dtype=np.float64)
    maxs = np.full(len(channels), -np.inf, dtype=np.float64)
    for _, row in train_rows.iterrows():
        arr = load_quantum_array(Path(row["quantum_path"]))[channels]
        flat = arr.reshape(len(channels), -1).astype(np.float64)
        sums += flat.sum(axis=1)
        sums_sq += np.square(flat).sum(axis=1)
        mins = np.minimum(mins, flat.min(axis=1))
        maxs = np.maximum(maxs, flat.max(axis=1))
        count += flat.shape[1]
    mean = sums / max(count, 1)
    var = np.maximum((sums_sq / max(count, 1)) - np.square(mean), 0.0)
    std = np.sqrt(var)
    std[std < 1e-6] = 1.0
    return {
        "channels": channels,
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "min": mins.astype(float).tolist(),
        "max": maxs.astype(float).tolist(),
        "pixel_count_per_channel": int(count),
    }


def write_channel_stats(path: Path, stats: dict[str, Any]) -> None:
    rows = []
    for i, ch in enumerate(stats["channels"]):
        rows.append({
            "channel": int(ch),
            "mean": stats["mean"][i],
            "std": stats["std"][i],
            "min": stats["min"][i],
            "max": stats["max"][i],
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def write_manifest_used(output_dir: Path, rows_by_split: dict[str, pd.DataFrame], eval_test: bool) -> Path:
    frames = []
    for split, frame in rows_by_split.items():
        tmp = frame.copy()
        tmp["used_for"] = "test_reserved" if split == "test" and not eval_test else split
        frames.append(tmp)
    out = pd.concat(frames, ignore_index=True)
    path = output_dir / "manifest_used_autoencoder.csv"
    out.to_csv(path, index=False)
    return path


@dataclass
class DatasetBundle:
    torch: Any
    DataLoader: Any
    QuantumAEDataset: Any
    QuantumConvAutoencoder: Any
    loss_fn: Any


def build_torch_objects(args: argparse.Namespace, channels: list[int], stats: dict[str, Any]) -> DatasetBundle:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    mean = torch.tensor(stats["mean"], dtype=torch.float32).view(-1, 1, 1)
    std = torch.tensor(stats["std"], dtype=torch.float32).view(-1, 1, 1)

    class QuantumAEDataset(Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.rows = frame.reset_index(drop=True)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            row = self.rows.iloc[idx].to_dict()
            arr = load_quantum_array(Path(row["quantum_path"]))[channels]
            tensor = torch.from_numpy(arr.astype(np.float32))
            if args.normalization == "train_standardize":
                tensor = (tensor - mean) / std
            return tensor, row

    class QuantumConvAutoencoder(nn.Module):
        def __init__(self, in_channels: int, latent_dim: int, base_channels: int, dropout: float):
            super().__init__()
            b = int(base_channels)
            self.encoder_conv = nn.Sequential(
                nn.Conv2d(in_channels, b, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
                nn.Conv2d(b, b * 2, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(b * 2),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
                nn.Conv2d(b * 2, b * 4, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(b * 4),
                nn.ReLU(inplace=True),
            )
            self.encoded_shape = (b * 4, 8, 8)
            encoded_dim = (b * 4) * 8 * 8
            self.to_latent = nn.Linear(encoded_dim, latent_dim)
            self.from_latent = nn.Linear(latent_dim, encoded_dim)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(b * 4, b * 2, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(b * 2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(b * 2, b, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(b, in_channels, kernel_size=4, stride=2, padding=1),
            )

        def encode(self, x):
            h = self.encoder_conv(x)
            return self.to_latent(h.flatten(1))

        def decode(self, z):
            h = self.from_latent(z).view(z.shape[0], *self.encoded_shape)
            return self.decoder(h)

        def forward(self, x):
            z = self.encode(x)
            return self.decode(z), z

    if args.reconstruction_loss == "mse":
        loss_fn = nn.MSELoss()
    elif args.reconstruction_loss == "mae":
        loss_fn = nn.L1Loss()
    else:
        loss_fn = nn.SmoothL1Loss()
    return DatasetBundle(torch, DataLoader, QuantumAEDataset, QuantumConvAutoencoder, loss_fn)


def collate_rows(batch: list[tuple[Any, dict[str, Any]]]):
    import torch

    tensors, rows = zip(*batch)
    return torch.stack(list(tensors), dim=0), list(rows)


def make_loader(bundle: DatasetBundle, frame: pd.DataFrame, args: argparse.Namespace, shuffle: bool):
    dataset = bundle.QuantumAEDataset(frame)
    return bundle.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=collate_rows,
    )


def batch_error_stats(x, recon) -> dict[str, np.ndarray]:
    err = recon - x
    abs_err = err.abs()
    sq_err = err.pow(2)
    dims = tuple(range(1, x.ndim))
    return {
        "mse": sq_err.mean(dim=dims).detach().cpu().numpy(),
        "mae": abs_err.mean(dim=dims).detach().cpu().numpy(),
        "rmse": sq_err.mean(dim=dims).sqrt().detach().cpu().numpy(),
        "mse_by_channel": sq_err.mean(dim=(2, 3)).detach().cpu().numpy(),
        "mae_by_channel": abs_err.mean(dim=(2, 3)).detach().cpu().numpy(),
    }


def eval_loader(model, loader, loss_fn, device) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    model.eval()
    losses = []
    rows_out: list[dict[str, Any]] = []
    embeddings = []
    import torch
    with torch.no_grad():
        for x, rows in loader:
            x = x.to(device)
            recon, z = model(x)
            loss = loss_fn(recon, x)
            losses.append(float(loss.item()) * int(x.shape[0]))
            stats = batch_error_stats(x, recon)
            z_np = z.detach().cpu().numpy().astype(np.float32)
            embeddings.append(z_np)
            for i, row in enumerate(rows):
                out = {
                    "row_id": row.get("row_id", make_row_id(row)),
                    "split": row.get("split", ""),
                    "label": int(row.get("label", -1)),
                    "group_id": row.get("group_id", ""),
                    "ref": row.get("ref", ""),
                    "filename": row.get("filename", ""),
                    "quantum_path": row.get("quantum_path", ""),
                    "mse": float(stats["mse"][i]),
                    "mae": float(stats["mae"][i]),
                    "rmse": float(stats["rmse"][i]),
                }
                for j in range(stats["mse_by_channel"].shape[1]):
                    out[f"mse_ch{j}"] = float(stats["mse_by_channel"][i, j])
                    out[f"mae_ch{j}"] = float(stats["mae_by_channel"][i, j])
                rows_out.append(out)
    n = len(rows_out)
    arr = np.concatenate(embeddings, axis=0).astype(np.float32) if embeddings else np.empty((0, 0), dtype=np.float32)
    metrics = {
        "n": int(n),
        "loss": float(sum(losses) / max(n, 1)),
        "mse": float(np.mean([r["mse"] for r in rows_out])) if rows_out else float("nan"),
        "mae": float(np.mean([r["mae"] for r in rows_out])) if rows_out else float("nan"),
        "rmse": float(np.mean([r["rmse"] for r in rows_out])) if rows_out else float("nan"),
    }
    labels = sorted({int(r["label"]) for r in rows_out if int(r["label"]) in (0, 1)})
    for label in labels:
        subset = [r for r in rows_out if int(r["label"]) == label]
        metrics[f"mse_label{label}"] = float(np.mean([r["mse"] for r in subset])) if subset else float("nan")
        metrics[f"mae_label{label}"] = float(np.mean([r["mae"] for r in subset])) if subset else float("nan")
    return metrics, rows_out, arr


def save_examples(model, dataset, output_dir: Path, args: argparse.Namespace, device) -> list[str]:
    import matplotlib.pyplot as plt
    import torch

    count = min(args.example_count, len(dataset))
    if count <= 0:
        return []
    model.eval()
    fig, axes = plt.subplots(count, 3, figsize=(9, 3 * count))
    if count == 1:
        axes = np.asarray([axes])
    paths: list[str] = []
    with torch.no_grad():
        for idx in range(count):
            x, row = dataset[idx]
            x_batch = x.unsqueeze(0).to(device)
            recon, _ = model(x_batch)
            inp = x.detach().cpu().numpy().mean(axis=0)
            rec = recon.squeeze(0).detach().cpu().numpy().mean(axis=0)
            err = np.abs(rec - inp)
            title = f"{row.get('split')} y={row.get('label')} {row.get('ref', '')}"
            for ax, image, name in zip(axes[idx], [inp, rec, err], ["input mean", "recon mean", "abs error"]):
                im = ax.imshow(image, cmap="viridis")
                ax.set_title(name if name != "input mean" else f"{name}\n{title}", fontsize=8)
                ax.axis("off")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = output_dir / "reconstruction_examples_val.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path))
    return paths


def write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def write_manifest_outputs(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "manifest_outputs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_artifact_index(output_dir: Path) -> Path:
    path = output_dir / "artifact_index.txt"
    files = sorted(p for p in output_dir.rglob("*") if p.is_file())
    path.write_text("\n".join(str(p.relative_to(output_dir)) for p in files) + "\n", encoding="utf-8")
    return path


def train(args: argparse.Namespace) -> Path:
    import torch
    from torch import optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=False)
    tensorboard_dir = args.tensorboard_log if args.tensorboard_log is not None else output_dir / "tensorboard"

    manifest = read_quantum_manifest(args, check_paths=True)
    rows_by_split = split_rows(manifest, args)
    group_validation = validate_group_split(rows_by_split)
    if group_validation["has_group_leakage"]:
        raise RuntimeError(f"Group leakage detected: {group_validation}")
    channels = parse_channels(args)
    train_fit_rows = rows_by_split["train"].copy()
    if args.train_class != "all":
        train_fit_rows = train_fit_rows[train_fit_rows["label"] == int(args.train_class)].reset_index(drop=True)
    if train_fit_rows.empty:
        raise ValueError(f"No training rows available for train_class={args.train_class}")
    stats = compute_channel_stats(train_fit_rows, channels)
    write_channel_stats(output_dir / "channel_stats_train.csv", stats)
    write_json(output_dir / "selected_channels.json", {"channels": channels, "channel_mode": args.channel_mode})
    manifest_used = write_manifest_used(output_dir, rows_by_split, args.eval_test_final)

    config = {
        "model_key": args.model_key,
        "tag": args.tag,
        "quantum_root": args.quantum_root,
        "quantum_manifest": resolve_manifest(args),
        "split_manifest": "data_splits/grouped_split_20260523_161200.csv",
        "train_class": args.train_class,
        "external_data_used": False,
        "mendeley_used": False,
        "selected_channels": channels,
        "input_channels": len(channels),
        "normalization": args.normalization,
        "latent_dim": args.latent_dim,
        "base_channels": args.base_channels,
        "dropout": args.dropout,
        "reconstruction_loss": args.reconstruction_loss,
        "selection_criterion": "val_loss_only",
        "scheduler_monitor": "val_loss",
        "early_stopping_scope": "validation_only",
        "test_usage": "single_final_evaluation_after_loading_best_validation_checkpoint_only_if_eval_test_final; not used for architecture latent_dim scheduler early_stopping threshold downstream or model_selection",
        "group_validation": group_validation,
        "counts": {split: int(len(frame)) for split, frame in rows_by_split.items()},
        "train_fit_count": int(len(train_fit_rows)),
        "train_fit_class_counts": {str(k): int(v) for k, v in train_fit_rows["label"].value_counts().sort_index().items()},
        "eval_test_final": bool(args.eval_test_final),
        "args": vars(args),
    }
    write_json(output_dir / "config.json", config)

    if args.dry_run:
        write_json(output_dir / "dry_run_summary.json", {"status": "dry_run", "config": config})
        write_manifest_outputs(output_dir, [
            {"artifact": "config.json", "description": "dry-run config", "selection_role": "audit"},
            {"artifact": "manifest_used_autoencoder.csv", "description": "manifest rows", "selection_role": "audit"},
        ])
        write_artifact_index(output_dir)
        print(f"Dry run written to: {output_dir}")
        return output_dir

    if not args.allow_training:
        raise SystemExit("Full QAE training requires --allow-training. Use --dry-run or --smoke for checks.")

    device = resolve_device(args.device)
    set_seed(args.seed, cuda=device.type == "cuda")
    bundle = build_torch_objects(args, channels, stats)
    train_loader = make_loader(bundle, train_fit_rows, args, shuffle=True)
    val_loader = make_loader(bundle, rows_by_split["val"], args, shuffle=False)
    test_loader = make_loader(bundle, rows_by_split["test"], args, shuffle=False) if args.eval_test_final else None

    sample = load_quantum_array(Path(train_fit_rows.iloc[0]["quantum_path"]))[channels]
    if sample.shape[1:] != (64, 64):
        raise ValueError(f"Current QAE expects 64x64 maps, got {sample.shape[1:]}. Regenerate or adapt architecture.")

    model = bundle.QuantumConvAutoencoder(len(channels), args.latent_dim, args.base_channels, args.dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=args.lr_patience, factor=args.lr_factor, min_lr=args.min_lr)

    writer = None
    if tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(tensorboard_dir))

    epochs = args.smoke_epochs if args.smoke else args.epochs
    best_val_loss = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    best_path = output_dir / "checkpoint_best_val.pt"
    last_path = output_dir / "checkpoint_last.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(x)
            loss = bundle.loss_fn(recon, x)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * int(x.shape[0])
            train_n += int(x.shape[0])
        train_loss = train_loss_sum / max(train_n, 1)
        val_metrics, _, _ = eval_loader(model, val_loader, bundle.loss_fn, device)
        val_loss = float(val_metrics["loss"])
        scheduler.step(val_loss)
        lr = float(optimizer.param_groups[0]["lr"])
        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            writer.add_scalar("lr", lr, epoch)
            writer.add_scalar("reconstruction/val_mse", val_metrics.get("mse", float("nan")), epoch)
            writer.add_scalar("reconstruction/val_mae", val_metrics.get("mae", float("nan")), epoch)
            if args.histogram_every and epoch % args.histogram_every == 0:
                for name, param in model.named_parameters():
                    writer.add_histogram(f"weights/{name}", param.detach().cpu(), epoch)
                    if param.grad is not None:
                        writer.add_histogram(f"gradients/{name}", param.grad.detach().cpu(), epoch)
        improved = val_loss < best_val_loss - 1e-12
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "config": config,
                "channel_stats": stats,
            }, best_path)
        else:
            stale += 1
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "config": config}, last_path)
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} best_epoch={best_epoch}")
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}")
            break

    if writer is not None:
        writer.flush()
        writer.close()
    write_history(output_dir / "history.csv", history)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    eval_loaders = {"train": make_loader(bundle, rows_by_split["train"], args, shuffle=False), "val": val_loader}
    if args.eval_test_final:
        eval_loaders["test"] = test_loader

    metric_rows = []
    error_rows_all: list[dict[str, Any]] = []
    embedding_paths: dict[str, str] = {}
    for split, loader in eval_loaders.items():
        metrics, error_rows, embeddings = eval_loader(model, loader, bundle.loss_fn, device)
        metrics_row = {"split": split, **metrics}
        metric_rows.append(metrics_row)
        error_rows_all.extend(error_rows)
        if not args.no_export_embeddings:
            npz_path = output_dir / f"embeddings_{split}.npz"
            np.savez_compressed(npz_path, embeddings=embeddings.astype(np.float32))
            meta = pd.DataFrame(error_rows)[["row_id", "split", "label", "group_id", "ref", "filename", "quantum_path"]]
            meta.to_csv(output_dir / f"embeddings_{split}_metadata.csv", index=False)
            embedding_paths[split] = str(npz_path)

    metrics_path = output_dir / "reconstruction_metrics_train_val_test.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    errors_path = output_dir / "reconstruction_errors_all_splits.csv"
    pd.DataFrame(error_rows_all).to_csv(errors_path, index=False)
    val_examples = save_examples(model, bundle.QuantumAEDataset(rows_by_split["val"]), output_dir, args, device)

    summary = {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "selected_channels": channels,
        "train_class": args.train_class,
        "metrics": metric_rows,
        "embedding_exports": embedding_paths,
        "example_figures": val_examples,
        "tensorboard_dir": str(tensorboard_dir) if tensorboard_dir else "",
        "anti_leakage_notes": [
            "Checkpoint selected by validation loss only.",
            "Test exported only if --eval-test-final was passed after freezing AE protocol.",
            "No external/Mendeley data used in this compact final phase.",
        ],
    }
    write_json(output_dir / "run_summary.json", summary)

    manifest_rows = [
        {"artifact": "config.json", "description": "frozen QAE config and guardrails", "selection_role": "audit"},
        {"artifact": "selected_channels.json", "description": "channels used by the autoencoder", "selection_role": "train_only"},
        {"artifact": "channel_stats_train.csv", "description": "train-only channel stats", "selection_role": "train_only"},
        {"artifact": "manifest_used_autoencoder.csv", "description": "train/val/test manifest usage", "selection_role": "audit"},
        {"artifact": "history.csv", "description": "train/val reconstruction loss history", "selection_role": "validation_only"},
        {"artifact": "checkpoint_best_val.pt", "description": "checkpoint selected by val_loss", "selection_role": "validation_only"},
        {"artifact": "checkpoint_last.pt", "description": "last checkpoint", "selection_role": "audit"},
        {"artifact": "reconstruction_metrics_train_val_test.csv", "description": "split reconstruction metrics", "selection_role": "final_report"},
        {"artifact": "reconstruction_errors_all_splits.csv", "description": "case-level reconstruction errors", "selection_role": "downstream_features"},
        {"artifact": "run_summary.json", "description": "QAE run summary", "selection_role": "audit"},
        {"artifact": "tensorboard/", "description": "TensorBoard logs", "selection_role": "posthoc_report"},
    ]
    for split, emb_path in embedding_paths.items():
        manifest_rows.append({"artifact": Path(emb_path).name, "description": f"{split} latent embeddings", "selection_role": "downstream_features"})
        manifest_rows.append({"artifact": f"embeddings_{split}_metadata.csv", "description": f"{split} embedding metadata", "selection_role": "audit"})
    for fig in val_examples:
        manifest_rows.append({"artifact": Path(fig).name, "description": "validation reconstruction examples", "selection_role": "posthoc_report"})
    manifest_outputs = write_manifest_outputs(output_dir, manifest_rows)
    artifact_index = write_artifact_index(output_dir)
    print(f"QAE run saved in: {output_dir}")
    print(f"Manifest outputs: {manifest_outputs}")
    print(f"Artifact index: {artifact_index}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("Grouped quantum autoencoder contract")
    print(f"Quantum root: {args.quantum_root}")
    print(f"Train class: {args.train_class}; external/Mendeley used: false")
    print(f"Selection: val_loss only; test final: {args.eval_test_final}")
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
