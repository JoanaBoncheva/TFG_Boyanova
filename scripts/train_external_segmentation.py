"""Train a conservative lesion segmentation model from audited manifests.

The script uses explicit split labels from the manifest. For principal project
segmentation data, the manifest must come from the official grouped split. Test
rows are never used for training or model selection; optional test evaluation is
only available after loading the best validation checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps


ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    REPO_ROOT
    / "docs"
    / "auditoria"
    / "diagnostics_external_segmentation"
    / "external_segmentation_manifest.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results_external_segmentation" / "smoke"
OFFICIAL_SPLIT = "data_splits/grouped_split_20260523_161200.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--source-dataset", default="principal_segmentation_resultados")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--mask-threshold", type=int, default=10)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision when available.")
    parser.add_argument("--augment-hflip", action="store_true", help="Apply random horizontal flip to train only.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-smoke-batches", type=int, default=2)
    parser.add_argument("--limit-train", type=int, default=0, help="Optional row limit for debugging only.")
    parser.add_argument("--limit-val", type=int, default=0, help="Optional row limit for debugging only.")
    parser.add_argument("--eval-test-final", action="store_true", help="Evaluate test once after best validation checkpoint.")
    parser.add_argument(
        "--allow-training",
        action="store_true",
        help="Required for non-dry-run/non-smoke training to avoid accidental long runs.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _truthy(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _emptyish(value: str | None) -> bool:
    return str(value or "").strip() == ""


def resolve_path(raw: str, manifest_path: Path) -> Path:
    value = Path(str(raw))
    if value.is_absolute() and value.exists():
        return value
    candidates = [manifest_path.parent / value, Path.cwd() / value, REPO_ROOT / value]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def eligible_rows(rows: list[dict[str, str]], source_dataset: str, manifest_path: Path) -> list[dict[str, str]]:
    selected = []
    for row in rows:
        if row.get("source_dataset") != source_dataset:
            continue
        image_path = resolve_path(row.get("image_path", ""), manifest_path)
        mask_path = resolve_path(row.get("mask_path", ""), manifest_path)
        image_ok = _truthy(row.get("image_exists")) or image_path.exists()
        mask_ok = _truthy(row.get("mask_exists")) or mask_path.exists()
        if not image_ok or not mask_ok:
            continue
        if row.get("image_read_error") or row.get("mask_read_error"):
            continue
        if _truthy(row.get("mask_empty")):
            continue
        copied = row.copy()
        copied["image_path"] = str(image_path)
        copied["mask_path"] = str(mask_path)
        selected.append(copied)

    if source_dataset == "principal_segmentation_resultados":
        bad_split_source = sorted(
            {row.get("split_source", "") for row in selected if row.get("split_source", "") != OFFICIAL_SPLIT}
        )
        if bad_split_source:
            raise ValueError(
                "Principal segmentation rows must come from the official grouped split. "
                f"Unexpected split_source values: {bad_split_source}"
            )
    return selected


def split_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    train = [row for row in rows if row.get("split") == "train"]
    val = [row for row in rows if row.get("split") == "val"]
    test = [row for row in rows if row.get("split") == "test"]
    if not train or not val:
        raise ValueError(
            "Segmentation training requires explicit train and val rows. "
            "External rows without compatible masks/splits must not be auto-split here."
        )
    return train, val, test


def maybe_limit(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    return rows[:limit] if limit and limit > 0 else rows


def copy_manifest_used(rows: list[dict[str, str]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "manifest_used_train_val.csv"
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    columns = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return out


def save_config(args: argparse.Namespace, output_dir: Path, counts: dict[str, Any]) -> Path:
    config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "manifest": str(args.manifest),
        "output_dir": str(output_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "source_dataset": args.source_dataset,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "mask_threshold": args.mask_threshold,
        "device": args.device,
        "amp": args.amp,
        "augment_hflip": args.augment_hflip,
        "dry_run": args.dry_run,
        "smoke": args.smoke,
        "max_smoke_batches": args.max_smoke_batches,
        "limit_train": args.limit_train,
        "limit_val": args.limit_val,
        "eval_test_final": args.eval_test_final,
        "counts": counts,
        "official_split_required_for_principal": OFFICIAL_SPLIT,
        "anti_leakage": (
            "Train/val are read from manifest split labels. Test rows are counted and only "
            "evaluated after the best validation checkpoint if --eval-test-final is explicitly set. "
            "DenseNet augmentation results are not used."
        ),
    }
    path = output_dir / "config.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def resize_pair(row: dict[str, str], image_size: int, mask_threshold: int) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(row["image_path"]) as image:
        image = ImageOps.exif_transpose(image).convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        image_arr = np.asarray(image, dtype=np.float32) / 255.0
    with Image.open(row["mask_path"]) as mask:
        mask = ImageOps.exif_transpose(mask).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
        mask_arr = (np.asarray(mask) > mask_threshold).astype(np.float32)
    return image_arr, mask_arr


def smoke_check(train: list[dict[str, str]], val: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    limit = max(1, args.batch_size * args.max_smoke_batches)
    metrics: dict[str, Any] = {
        "mode": "smoke",
        "loaded": {},
        "mask_area_fraction_mean": {},
        "mask_area_fraction_min": {},
        "mask_area_fraction_max": {},
    }
    for split_name, rows in [("train", train[:limit]), ("val", val[:limit])]:
        fractions = []
        for row in rows:
            _, mask = resize_pair(row, args.image_size, args.mask_threshold)
            fractions.append(float(mask.mean()))
        metrics["loaded"][split_name] = len(rows)
        metrics["mask_area_fraction_mean"][split_name] = float(np.mean(fractions)) if fractions else None
        metrics["mask_area_fraction_min"][split_name] = float(np.min(fractions)) if fractions else None
        metrics["mask_area_fraction_max"][split_name] = float(np.max(fractions)) if fractions else None
    return metrics


def write_metrics(output_dir: Path, metrics: dict[str, Any], name: str = "metrics_basic.json") -> Path:
    path = output_dir / name
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    return torch, nn, F, DataLoader, Dataset


def build_training_objects():
    torch, nn, F, DataLoader, Dataset = import_torch()

    class SegmentationDataset(Dataset):
        def __init__(self, rows: list[dict[str, str]], image_size: int, mask_threshold: int, augment_hflip: bool = False):
            self.rows = rows
            self.image_size = image_size
            self.mask_threshold = mask_threshold
            self.augment_hflip = augment_hflip

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            image, mask = resize_pair(self.rows[idx], self.image_size, self.mask_threshold)
            if self.augment_hflip and random.random() < 0.5:
                image = np.ascontiguousarray(image[:, ::-1, :])
                mask = np.ascontiguousarray(mask[:, ::-1])
            x = torch.from_numpy(image).permute(2, 0, 1).float()
            y = torch.from_numpy(mask[None, :, :]).float()
            return x, y

    class DoubleConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = DoubleConv(3, 32)
            self.enc2 = DoubleConv(32, 64)
            self.enc3 = DoubleConv(64, 128)
            self.pool = nn.MaxPool2d(2)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = DoubleConv(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = DoubleConv(64, 32)
            self.out = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            d2 = self.up2(e3)
            d2 = self.dec2(torch.cat([d2, e2], dim=1))
            d1 = self.up1(d2)
            d1 = self.dec1(torch.cat([d1, e1], dim=1))
            return self.out(d1)

    def dice_loss(logits, target, eps: float = 1e-6):
        prob = torch.sigmoid(logits)
        num = 2.0 * (prob * target).sum(dim=(1, 2, 3)) + eps
        den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
        return 1.0 - (num / den).mean()

    def loss_fn(logits, target):
        return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)

    return torch, DataLoader, SegmentationDataset, SmallUNet, loss_fn


def batch_metrics(logits, target) -> dict[str, float]:
    torch = __import__("torch")
    prob = torch.sigmoid(logits)
    pred = prob > 0.5
    truth = target > 0.5
    inter = torch.logical_and(pred, truth).sum().item()
    union = torch.logical_or(pred, truth).sum().item()
    pred_sum = pred.sum().item()
    truth_sum = truth.sum().item()
    dice = (2.0 * inter) / (pred_sum + truth_sum) if (pred_sum + truth_sum) else 1.0
    iou = inter / union if union else 1.0
    return {"dice": float(dice), "iou": float(iou)}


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
    total_dice = 0.0
    total_iou = 0.0
    n_batches = 0
    scaler = getattr(run_epoch, "scaler", None)
    if train and amp and device.type == "cuda" and scaler is None:
        scaler = torch.cuda.amp.GradScaler()
        setattr(run_epoch, "scaler", scaler)

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if amp and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    logits = model(x)
                    loss = loss_fn(logits, y)
            else:
                logits = model(x)
                loss = loss_fn(logits, y)
            if train:
                if amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            metrics = batch_metrics(logits.detach(), y.detach())
            total_loss += float(loss.detach().cpu().item())
            total_dice += metrics["dice"]
            total_iou += metrics["iou"]
            n_batches += 1

    denom = max(1, n_batches)
    return {"loss": total_loss / denom, "dice": total_dice / denom, "iou": total_iou / denom, "batches": n_batches}


def write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_val_dice: float, config_path: Path, metrics: dict[str, Any]) -> None:
    torch = __import__("torch")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_val_dice": best_val_dice,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config_path": str(config_path),
            "metrics": metrics,
        },
        path,
    )


def train_model(train_rows: list[dict[str, str]], val_rows: list[dict[str, str]], test_rows: list[dict[str, str]], args: argparse.Namespace, output_dir: Path, config_path: Path) -> dict[str, Any]:
    torch, DataLoader, SegmentationDataset, SmallUNet, loss_fn = build_training_objects()
    device = choose_device(args)
    train_ds = SegmentationDataset(train_rows, args.image_size, args.mask_threshold, augment_hflip=args.augment_hflip)
    val_ds = SegmentationDataset(val_rows, args.image_size, args.mask_threshold, augment_hflip=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = SmallUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    history: list[dict[str, Any]] = []
    best_val_dice = -math.inf
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, loss_fn, device, args.amp, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, loss_fn, device, args.amp, train=False)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        write_history_csv(output_dir / "history.csv", history)
        save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, epoch, best_val_dice, config_path, row)

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(output_dir / "checkpoint_best_val.pt", model, optimizer, epoch, best_val_dice, config_path, row)
        else:
            bad_epochs += 1

        print(json.dumps({"epoch": epoch, **row, "best_epoch": best_epoch, "device": str(device)}, ensure_ascii=False))
        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}; best_val_dice={best_val_dice:.6f}")
            break

    final = {"mode": "train", "best_epoch": best_epoch, "best_val_dice": best_val_dice, "history_rows": len(history)}

    if args.eval_test_final and test_rows:
        best_state = torch.load(output_dir / "checkpoint_best_val.pt", map_location=device)
        model.load_state_dict(best_state["model_state"])
        test_ds = SegmentationDataset(test_rows, args.image_size, args.mask_threshold, augment_hflip=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        test_metrics = run_epoch(model, test_loader, optimizer, loss_fn, device, args.amp, train=False)
        final["test_final"] = test_metrics
        write_metrics(output_dir, test_metrics, name="test_metrics_final.json")

    return final


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest)
    selected = eligible_rows(rows, args.source_dataset, args.manifest)
    train, val, test = split_rows(selected)
    train = maybe_limit(train, args.limit_train)
    val = maybe_limit(val, args.limit_val)
    train_val = train + val
    counts = {
        "selected_total": len(selected),
        "train": len(train),
        "val": len(val),
        "test_reserved_not_used": len(test),
        "labels_train": dict(Counter(row.get("label", "") for row in train)),
        "labels_val": dict(Counter(row.get("label", "") for row in val)),
    }

    config_path = save_config(args, output_dir, counts)
    manifest_used_path = copy_manifest_used(train_val, output_dir)

    if args.dry_run and not args.smoke:
        metrics = {"mode": "dry_run", **counts}
    elif args.smoke:
        metrics = {"counts": counts, **smoke_check(train, val, args)}
    else:
        if not args.allow_training:
            raise SystemExit(
                "Full segmentation training requires --allow-training. "
                "Use --dry-run/--smoke for local checks, or pass --allow-training in Colab."
            )
        metrics = {"counts": counts, **train_model(train, val, test, args, output_dir, config_path)}

    metrics_path = write_metrics(output_dir, metrics)
    print(
        json.dumps(
            {
                "config": str(config_path),
                "manifest_used": str(manifest_used_path),
                "metrics": str(metrics_path),
                "counts": counts,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
