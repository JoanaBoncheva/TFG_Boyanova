"""Train an anti-leakage convolutional autoencoder under grouped_split.

This script is a protocol entrypoint for the next phase, not a classifier
benchmark. It uses the official grouped split for the principal ROI dataset,
keeps validation clean, and never uses test for model selection. External
Mendeley images can be added only as unlabeled train-only data after QC.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFile, ImageOps


ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest, load_image_from_path  # noqa: E402


DEFAULT_MANIFEST = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"
DEFAULT_EXTERNAL_AUTO_GOOD = (
    REPO_ROOT
    / "docs"
    / "auditoria"
    / "diagnostics_external_segmentation_colab"
    / "external_qc_candidates_best_val"
    / "auto_good_segmentation_candidates.csv"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_autoencoder"
OFFICIAL_SPLIT = "data_splits/grouped_split_20260523_161200.csv"

STRATEGIES = ("ae_base", "ae_external_unsup")
SPLITS = ("train", "val", "test")



def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="ae_base")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--external-auto-good-csv", type=Path, default=DEFAULT_EXTERNAL_AUTO_GOOD)
    parser.add_argument(
        "--external-image-root",
        type=Path,
        default=None,
        help="Optional root used to resolve external image basenames if CSV paths are not valid locally.",
    )
    parser.add_argument(
        "--external-only",
        action="store_true",
        help="For ae_external_unsup, train only on QC-passed external images. Validation still uses principal val.",
    )
    parser.add_argument(
        "--external-crop-mode",
        choices=("bbox_from_csv", "full_image"),
        default="bbox_from_csv",
        help="How to convert external full-context images into AE inputs.",
    )
    parser.add_argument("--external-crop-margin", type=float, default=0.08)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=("mse", "smooth_l1"), default="mse")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--augment-hflip", action="store_true", help="Train-only random horizontal flip.")
    parser.add_argument("--train-class", choices=("all", "0", "1"), default="all")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-external", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--max-smoke-batches", type=int, default=2)
    parser.add_argument(
        "--allow-training",
        action="store_true",
        help="Required for non-dry-run/non-smoke training to avoid accidental long runs.",
    )
    parser.add_argument(
        "--eval-test-final",
        action="store_true",
        help="Evaluate principal test once after loading the best validation checkpoint.",
    )
    parser.add_argument("--no-export-embeddings", action="store_true")
    parser.add_argument("--reconstruction-examples", type=int, default=8)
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
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _safe_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


def maybe_limit(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return rows[:limit] if limit and limit > 0 else rows


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = _safe_tag(args.tag) if args.tag else "run"
    return args.output_root / f"{stamp}_{args.strategy}_{tag}"


def load_principal_rows(manifest_path: Path, train_class: str) -> dict[str, list[dict[str, Any]]]:
    manifest = load_grouped_manifest(manifest_path)
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        split_df = manifest[manifest["split"] == split].copy()
        rows: list[dict[str, Any]] = []
        for idx, row in split_df.reset_index(drop=True).iterrows():
            item = row.to_dict()
            item.update(
                {
                    "ae_source": "principal_roi",
                    "ae_split_role": split,
                    "ae_row_id": f"principal_{split}_{idx:04d}",
                    "image_path": str(row["img_path"]),
                    "principal_label": int(row["label"]),
                    "external_auto_good_candidate": "",
                }
            )
            rows.append(item)
        rows_by_split[split] = rows

    if train_class != "all":
        wanted = int(train_class)
        rows_by_split["train"] = [row for row in rows_by_split["train"] if int(row["principal_label"]) == wanted]
    return rows_by_split


def resolve_external_image_path(raw: str, csv_path: Path, external_image_root: Path | None) -> Path | None:
    if not raw or str(raw).lower() == "nan":
        return None
    value = Path(str(raw))
    candidates: list[Path] = []
    if value.is_absolute():
        candidates.append(value)
    else:
        candidates.extend([csv_path.parent / value, REPO_ROOT / value, Path.cwd() / value])
    if external_image_root is not None:
        candidates.append(external_image_root / value.name)
        candidates.append(external_image_root / str(value))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_external_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = args.external_auto_good_csv
    if not path.exists():
        return [], {"external_csv_exists": False, "external_candidates": 0, "external_usable": 0}

    df = pd.read_csv(path)
    if "auto_good_candidate" in df.columns:
        df = df[df["auto_good_candidate"].map(_truthy)].copy()
    if "usable_for_autoencoder" in df.columns:
        usable = df["usable_for_autoencoder"].astype(str).str.strip()
        reviewed_mask = usable.ne("") & usable.str.lower().ne("nan")
        if reviewed_mask.any():
            df = df[df["usable_for_autoencoder"].map(_truthy)].copy()
    candidates = int(len(df))
    rows: list[dict[str, Any]] = []
    for idx, row in df.reset_index(drop=True).iterrows():
        image_path = resolve_external_image_path(str(row.get("image_path", "")), path, args.external_image_root)
        if image_path is None:
            continue
        item = row.to_dict()
        item.update(
            {
                "ae_source": "external_mendeley_auto_good",
                "ae_split_role": "external_train_unsup",
                "ae_row_id": f"external_auto_good_{idx:04d}",
                "image_path": str(image_path),
                "principal_label": "",
                "split": "external_train_unsup",
                "label": "",
                "group_id": str(row.get("case_id", row.get("idx", idx))),
                "external_auto_good_candidate": True,
            }
        )
        rows.append(item)

    rows = maybe_limit(rows, args.limit_external)
    stats = {
        "external_csv_exists": True,
        "external_candidates": candidates,
        "external_usable": len(rows),
        "external_unresolved_or_missing_images": candidates - len(rows) if not args.limit_external else None,
        "external_crop_mode": args.external_crop_mode,
    }
    return rows, stats


def prepare_rows(args: argparse.Namespace) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    principal = load_principal_rows(args.manifest, args.train_class)
    external_rows, external_stats = load_external_rows(args)

    train_principal = maybe_limit(principal["train"], args.limit_train)
    val = maybe_limit(principal["val"], args.limit_val)
    test = principal["test"]

    if args.strategy == "ae_base":
        train = train_principal
    elif args.external_only:
        train = external_rows
    else:
        train = train_principal + external_rows

    if not train:
        raise ValueError("No training rows are available for the requested autoencoder strategy.")
    if not val:
        raise ValueError("No validation rows are available. Validation must come from grouped_split val.")

    rows = {"train": train, "val": val, "test": test, "external_train_unsup": external_rows}
    counts = {
        "strategy": args.strategy,
        "official_manifest": str(args.manifest),
        "train_rows_effective": len(train),
        "train_principal_rows": len([row for row in train if row["ae_source"] == "principal_roi"]),
        "train_external_rows": len([row for row in train if row["ae_source"] == "external_mendeley_auto_good"]),
        "val_rows": len(val),
        "test_reserved_not_used": len(test),
        "train_class_filter": args.train_class,
        "principal_train_label_counts": dict(Counter(str(row.get("principal_label", "")) for row in train_principal)),
        "principal_val_label_counts": dict(Counter(str(row.get("principal_label", "")) for row in val)),
        "principal_test_label_counts": dict(Counter(str(row.get("principal_label", "")) for row in test)),
        **external_stats,
    }
    return rows, counts


def write_manifest(rows_by_split: dict[str, list[dict[str, Any]]], output_dir: Path) -> Path:
    selected = rows_by_split["train"] + rows_by_split["val"]
    if rows_by_split.get("test"):
        for row in rows_by_split["test"]:
            copied = row.copy()
            copied["ae_split_role"] = "test_reserved_not_used"
            selected.append(copied)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "manifest_used_autoencoder.csv"
    columns = sorted({key for row in selected for key in row.keys()})
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(selected)
    return out


def save_config(args: argparse.Namespace, output_dir: Path, counts: dict[str, Any]) -> Path:
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "strategy": args.strategy,
        "manifest": str(args.manifest),
        "official_split": OFFICIAL_SPLIT,
        "external_auto_good_csv": str(args.external_auto_good_csv),
        "external_image_root": str(args.external_image_root) if args.external_image_root else None,
        "external_only": args.external_only,
        "external_crop_mode": args.external_crop_mode,
        "external_crop_margin": args.external_crop_margin,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "latent_dim": args.latent_dim,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "loss": args.loss,
        "patience": args.patience,
        "lr_scheduler": {
            "name": "ReduceLROnPlateau",
            "monitor": "val_loss",
            "patience": args.lr_patience,
            "factor": args.lr_factor,
            "min_lr": args.min_lr,
        },
        "seed": args.seed,
        "device": args.device,
        "amp": args.amp,
        "augment_hflip_train_only": args.augment_hflip,
        "train_class": args.train_class,
        "dry_run": args.dry_run,
        "smoke": args.smoke,
        "allow_training": args.allow_training,
        "eval_test_final": args.eval_test_final,
        "counts": counts,
        "anti_leakage": {
            "split_policy": "principal train/val/test are read from grouped_split; no split is reconstructed",
            "selection": "checkpoint, LR scheduler and early stopping use validation loss only",
            "test": "test is reserved and evaluated only with --eval-test-final after checkpoint_best_val.pt",
            "external": "external Mendeley data is unlabeled train-only after QC; it is never validation or test",
            "classifier_results": "DenseNet final test results are not used to select autoencoder hyperparameters",
        },
    }
    path = output_dir / "config.json"
    _write_json(path, payload)
    return path


def pad_to_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    max_side = max(width, height)
    left = (max_side - width) // 2
    right = max_side - width - left
    top = (max_side - height) // 2
    bottom = max_side - height - top
    return ImageOps.expand(image, border=(left, top, right, bottom), fill=0)


def crop_external_from_csv(image: Image.Image, row: dict[str, Any], margin_frac: float) -> Image.Image:
    keys = ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")
    if not all(key in row and str(row[key]) not in {"", "nan", "None"} for key in keys):
        return image
    try:
        xmin, ymin, xmax, ymax = [float(row[key]) for key in keys]
    except (TypeError, ValueError):
        return image
    width, height = image.size
    if xmax <= xmin or ymax <= ymin:
        return image
    margin_x = (xmax - xmin) * margin_frac
    margin_y = (ymax - ymin) * margin_frac
    left = max(0, int(round(xmin - margin_x)))
    top = max(0, int(round(ymin - margin_y)))
    right = min(width, int(round(xmax + margin_x)))
    bottom = min(height, int(round(ymax + margin_y)))
    if right <= left or bottom <= top:
        return image
    return image.crop((left, top, right, bottom))


def preprocess_ae_rgb_like_principal(image: Image.Image, target_size: int) -> np.ndarray:
    """Apply the same resize policy used by principal grouped ROI images."""
    image = ImageEnhance.Contrast(image.convert("RGB")).enhance(1.5)
    image_np = np.array(image)

    height, width = image_np.shape[:2]
    max_side = max(width, height)
    delta_w = max_side - width
    delta_h = max_side - height
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    image_padded = cv2.copyMakeBorder(
        image_np,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_REPLICATE,
    )
    image_resized = cv2.resize(
        image_padded,
        (target_size, target_size),
        interpolation=cv2.INTER_LANCZOS4,
    )
    return (image_resized.astype(np.float32) / 255.0).astype(np.float32)


def load_autoencoder_image(row: dict[str, Any], image_size: int, args: argparse.Namespace) -> np.ndarray:
    if row["ae_source"] == "principal_roi":
        return load_image_from_path(row["image_path"], target_size=image_size).astype(np.float32)

    with Image.open(row["image_path"]) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if args.external_crop_mode == "bbox_from_csv":
            image = crop_external_from_csv(image, row, args.external_crop_margin)
        return preprocess_ae_rgb_like_principal(image, image_size)


def smoke_check(rows_by_split: dict[str, list[dict[str, Any]]], args: argparse.Namespace) -> dict[str, Any]:
    limit = max(1, args.batch_size * args.max_smoke_batches)
    metrics: dict[str, Any] = {"mode": "smoke", "loaded": {}, "pixel_mean": {}, "pixel_std": {}}
    for split_name in ("train", "val"):
        rows = rows_by_split[split_name][:limit]
        means = []
        stds = []
        for row in rows:
            image = load_autoencoder_image(row, args.image_size, args)
            means.append(float(image.mean()))
            stds.append(float(image.std()))
        metrics["loaded"][split_name] = len(rows)
        metrics["pixel_mean"][split_name] = float(np.mean(means)) if means else None
        metrics["pixel_std"][split_name] = float(np.mean(stds)) if stds else None
    return metrics


def import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    return torch, nn, F, DataLoader, Dataset


def build_training_objects(image_size: int, latent_dim: int, loss_name: str):
    torch, nn, F, DataLoader, Dataset = import_torch()
    if image_size % 8 != 0:
        raise ValueError("--image-size must be divisible by 8 for this convolutional autoencoder.")

    class AutoencoderDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]], args: argparse.Namespace, train: bool):
            self.rows = rows
            self.args = args
            self.train = train

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            image = load_autoencoder_image(self.rows[idx], self.args.image_size, self.args)
            if self.train and self.args.augment_hflip and random.random() < 0.5:
                image = np.ascontiguousarray(image[:, ::-1, :])
            x = torch.from_numpy(image).permute(2, 0, 1).float()
            return x, x

    class ConvAutoencoder(nn.Module):
        def __init__(self, size: int, latent: int):
            super().__init__()
            feature = size // 8
            flat = 128 * feature * feature
            self.feature = feature
            self.encoder_conv = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            self.to_latent = nn.Linear(flat, latent)
            self.from_latent = nn.Linear(latent, flat)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(128, 64, 2, stride=2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(64, 32, 2, stride=2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 16, 2, stride=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 3, 3, padding=1),
                nn.Sigmoid(),
            )

        def encode(self, x):
            features = self.encoder_conv(x)
            return self.to_latent(features.flatten(1))

        def forward(self, x):
            z = self.encode(x)
            features = self.from_latent(z).view(x.shape[0], 128, self.feature, self.feature)
            return self.decoder(features)

    def loss_fn(recon, target):
        if loss_name == "smooth_l1":
            return F.smooth_l1_loss(recon, target)
        return F.mse_loss(recon, target)

    return torch, DataLoader, AutoencoderDataset, ConvAutoencoder, loss_fn


def choose_device(args: argparse.Namespace):
    torch = __import__("torch")
    if args.device == "cpu":
        return torch.device("cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available.")
    return torch.device("cuda" if torch.cuda.is_available() and args.device in {"auto", "cuda"} else "cpu")


def run_epoch(model, loader, optimizer, loss_fn, device, amp: bool, train: bool) -> dict[str, float]:
    torch = __import__("torch")
    model.train(train)
    total_loss = 0.0
    total_mse = 0.0
    total_mae = 0.0
    n_batches = 0
    n_items = 0
    scaler = getattr(run_epoch, "scaler", None)
    if train and amp and device.type == "cuda" and scaler is None:
        scaler = torch.cuda.amp.GradScaler()
        setattr(run_epoch, "scaler", scaler)

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for x, target in loader:
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if amp and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    recon = model(x)
                    loss = loss_fn(recon, target)
            else:
                recon = model(x)
                loss = loss_fn(recon, target)
            if train:
                if amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            batch_size = int(x.shape[0])
            mse = torch.mean((recon.detach() - target.detach()) ** 2).cpu().item()
            mae = torch.mean(torch.abs(recon.detach() - target.detach())).cpu().item()
            total_loss += float(loss.detach().cpu().item()) * batch_size
            total_mse += float(mse) * batch_size
            total_mae += float(mae) * batch_size
            n_items += batch_size
            n_batches += 1

    denom = max(1, n_items)
    return {
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "mae": total_mae / denom,
        "batches": n_batches,
        "n": n_items,
    }


def write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_val_loss: float, config_path: Path, row: dict[str, Any]) -> None:
    torch = __import__("torch")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "config_path": str(config_path),
            "metrics": row,
        },
        path,
    )


def make_loader(DataLoader, DatasetCls, rows: list[dict[str, Any]], args: argparse.Namespace, device, train: bool):
    dataset = DatasetCls(rows, args, train=train)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )


def write_reconstruction_examples(model, DatasetCls, rows: list[dict[str, Any]], args: argparse.Namespace, device, output_dir: Path) -> Path | None:
    if args.reconstruction_examples <= 0 or not rows:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import torch
    except Exception:  # noqa: BLE001
        return None

    selected = rows[: args.reconstruction_examples]
    dataset = DatasetCls(selected, args, train=False)
    xs = []
    for idx in range(len(dataset)):
        x, _ = dataset[idx]
        xs.append(x)
    x = torch.stack(xs).to(device)
    model.eval()
    with torch.no_grad():
        recon = model(x).detach().cpu().numpy()
    x_np = x.detach().cpu().numpy()
    n = len(selected)
    fig, axes = plt.subplots(n, 2, figsize=(4, max(2, n * 1.5)))
    if n == 1:
        axes = np.asarray([axes])
    for idx in range(n):
        original = np.transpose(x_np[idx], (1, 2, 0))
        reconstructed = np.transpose(recon[idx], (1, 2, 0))
        axes[idx, 0].imshow(np.clip(original, 0, 1))
        axes[idx, 0].set_title("Original", fontsize=8)
        axes[idx, 1].imshow(np.clip(reconstructed, 0, 1))
        axes[idx, 1].set_title("Reconstruccion", fontsize=8)
        for ax in axes[idx]:
            ax.axis("off")
    fig.tight_layout()
    out = output_dir / "reconstruction_examples_val.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def export_embeddings(model, DatasetCls, rows_by_split: dict[str, list[dict[str, Any]]], args: argparse.Namespace, device, output_dir: Path) -> dict[str, str]:
    import torch

    exported: dict[str, str] = {}
    model.eval()
    splits = ["train", "val"]
    if args.eval_test_final:
        splits.append("test")
    for split in splits:
        rows = rows_by_split.get(split, [])
        if not rows:
            continue
        dataset = DatasetCls(rows, args, train=False)
        embeddings = []
        with torch.no_grad():
            for idx in range(len(dataset)):
                x, _ = dataset[idx]
                z = model.encode(x.unsqueeze(0).to(device)).detach().cpu().numpy()[0]
                embeddings.append(z)
        arr = np.stack(embeddings).astype(np.float32)
        npz_path = output_dir / f"embeddings_{split}.npz"
        np.savez_compressed(npz_path, embeddings=arr)
        csv_path = output_dir / f"embeddings_{split}_metadata.csv"
        columns = ["ae_row_id", "ae_source", "ae_split_role", "principal_label", "group_id", "ref", "filename", "image_path"]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in columns})
        exported[split] = str(npz_path)
    return exported


def export_reconstruction_by_case(model, DatasetCls, rows_by_split: dict[str, list[dict[str, Any]]], args: argparse.Namespace, device, output_dir: Path) -> dict[str, str]:
    import torch

    exported: dict[str, str] = {}
    model.eval()
    splits = ["train", "val"]
    if args.eval_test_final:
        splits.append("test")
    columns = [
        "split",
        "ae_row_id",
        "ae_source",
        "ae_split_role",
        "principal_label",
        "group_id",
        "ref",
        "filename",
        "image_path",
        "recon_mse",
        "recon_mae",
        "recon_max_abs",
    ]
    for split in splits:
        rows = rows_by_split.get(split, [])
        if not rows:
            continue
        dataset = DatasetCls(rows, args, train=False)
        out_path = output_dir / f"reconstruction_by_case_{split}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            with torch.no_grad():
                for idx, row in enumerate(rows):
                    x, _ = dataset[idx]
                    x_device = x.unsqueeze(0).to(device)
                    recon = model(x_device).detach().cpu()
                    original = x.unsqueeze(0).cpu()
                    diff = recon - original
                    payload = {
                        "split": split,
                        "ae_row_id": row.get("ae_row_id", ""),
                        "ae_source": row.get("ae_source", ""),
                        "ae_split_role": row.get("ae_split_role", ""),
                        "principal_label": row.get("principal_label", ""),
                        "group_id": row.get("group_id", ""),
                        "ref": row.get("ref", ""),
                        "filename": row.get("filename", ""),
                        "image_path": row.get("image_path", ""),
                        "recon_mse": float((diff ** 2).mean().item()),
                        "recon_mae": float(diff.abs().mean().item()),
                        "recon_max_abs": float(diff.abs().max().item()),
                    }
                    writer.writerow(payload)
        exported[split] = str(out_path)
    return exported


def train_model(rows_by_split: dict[str, list[dict[str, Any]]], args: argparse.Namespace, output_dir: Path, config_path: Path) -> dict[str, Any]:
    torch, DataLoader, DatasetCls, ModelCls, loss_fn = build_training_objects(args.image_size, args.latent_dim, args.loss)
    device = choose_device(args)
    train_rows = rows_by_split["train"]
    val_rows = rows_by_split["val"]

    train_loader = make_loader(DataLoader, DatasetCls, train_rows, args, device, train=True)
    val_loader = make_loader(DataLoader, DatasetCls, val_rows, args, device, train=False)
    model = ModelCls(args.image_size, args.latent_dim).to(device)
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
    best_val_loss = math.inf
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, loss_fn, device, args.amp, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, loss_fn, device, args.amp, train=False)
        scheduler.step(val_metrics["loss"])
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_mse": train_metrics["mse"],
            "train_mae": train_metrics["mae"],
            "val_loss": val_metrics["loss"],
            "val_mse": val_metrics["mse"],
            "val_mae": val_metrics["mae"],
            "lr": optimizer.param_groups[0]["lr"],
            "train_batches": train_metrics["batches"],
            "val_batches": val_metrics["batches"],
        }
        history.append(row)
        write_history_csv(output_dir / "history.csv", history)
        save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, scheduler, epoch, best_val_loss, config_path, row)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(output_dir / "checkpoint_best_val.pt", model, optimizer, scheduler, epoch, best_val_loss, config_path, row)
        else:
            bad_epochs += 1

        print(json.dumps({"epoch": epoch, **row, "best_epoch": best_epoch, "device": str(device)}, ensure_ascii=False))
        if not args.smoke and bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}; best_val_loss={best_val_loss:.6f}")
            break

    best_state = torch.load(output_dir / "checkpoint_best_val.pt", map_location=device)
    model.load_state_dict(best_state["model_state"])
    train_final = run_epoch(model, train_loader, optimizer, loss_fn, device, args.amp, train=False)
    val_final = run_epoch(model, val_loader, optimizer, loss_fn, device, args.amp, train=False)
    final_rows = [
        {"split": "train", **train_final},
        {"split": "val", **val_final},
    ]

    test_final = None
    if args.eval_test_final and rows_by_split.get("test"):
        test_loader = make_loader(DataLoader, DatasetCls, rows_by_split["test"], args, device, train=False)
        test_final = run_epoch(model, test_loader, optimizer, loss_fn, device, args.amp, train=False)
        final_rows.append({"split": "test", **test_final})

    with (output_dir / "reconstruction_metrics_train_val_test.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(final_rows[0].keys()))
        writer.writeheader()
        writer.writerows(final_rows)

    recon_path = write_reconstruction_examples(model, DatasetCls, val_rows, args, device, output_dir)
    reconstruction_case_paths = export_reconstruction_by_case(model, DatasetCls, rows_by_split, args, device, output_dir)
    embedding_paths = {} if args.no_export_embeddings else export_embeddings(model, DatasetCls, rows_by_split, args, device, output_dir)

    return {
        "mode": "smoke_train" if args.smoke else "train",
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history_rows": len(history),
        "final_train": train_final,
        "final_val": val_final,
        "test_final": test_final,
        "reconstruction_examples_val": str(recon_path) if recon_path else None,
        "reconstruction_by_case_exports": reconstruction_case_paths,
        "embedding_exports": embedding_paths,
    }


def write_manifest_outputs(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "manifest_outputs.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["artifact", "description", "selection_role"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split, counts = prepare_rows(args)
    if args.smoke:
        smoke_limit = max(1, args.batch_size * args.max_smoke_batches)
        rows_by_split["train"] = rows_by_split["train"][:smoke_limit]
        rows_by_split["val"] = rows_by_split["val"][:smoke_limit]
        counts["smoke_training_rows_train"] = len(rows_by_split["train"])
        counts["smoke_training_rows_val"] = len(rows_by_split["val"])
    manifest_path = write_manifest(rows_by_split, output_dir)
    config_path = save_config(args, output_dir, counts)

    if args.dry_run and not args.smoke:
        metrics = {"mode": "dry_run", "counts": counts}
    elif args.smoke:
        metrics = {"counts": counts, **smoke_check(rows_by_split, args)}
        metrics.update(train_model(rows_by_split, args, output_dir, config_path))
    else:
        if not args.allow_training:
            raise SystemExit(
                "Full autoencoder training requires --allow-training. "
                "Use --dry-run/--smoke for checks, or pass --allow-training in Colab."
            )
        metrics = {"counts": counts, **train_model(rows_by_split, args, output_dir, config_path)}

    metrics_path = output_dir / "metrics_basic.json"
    _write_json(metrics_path, metrics)
    manifest_outputs = write_manifest_outputs(
        output_dir,
        [
            {"artifact": "config.json", "description": "frozen AE run configuration", "selection_role": "audit"},
            {"artifact": "manifest_used_autoencoder.csv", "description": "train/val plus reserved test manifest", "selection_role": "audit"},
            {"artifact": "history.csv", "description": "epoch loss/LR history if training was run", "selection_role": "validation_only"},
            {"artifact": "checkpoint_best_val.pt", "description": "checkpoint selected by validation loss only", "selection_role": "validation_only"},
            {"artifact": "reconstruction_metrics_train_val_test.csv", "description": "aggregate reconstruction metrics; test only if explicitly enabled", "selection_role": "final_test_once"},
            {"artifact": "reconstruction_by_case_<split>.csv", "description": "per-case reconstruction metrics for downstream analysis; test only if explicitly enabled", "selection_role": "validation_only_or_final_test_once"},
            {"artifact": "metrics_basic.json", "description": "summary metrics and counts", "selection_role": "audit"},
        ],
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "config": str(config_path),
                "manifest_used": str(manifest_path),
                "metrics": str(metrics_path),
                "manifest_outputs": str(manifest_outputs),
                "counts": counts,
            },
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
