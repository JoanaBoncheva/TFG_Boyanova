"""Optuna runner for DenseNet121 0blk CLAHE augmentation strategies.

This entrypoint intentionally does not rebuild splits and does not load or
evaluate test pixels during Optuna. Hyperparameters are selected with a mild
group-aware 3-fold CV over the official train+val pool, using validation F1 as
the primary criterion.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.model_selection import GroupKFold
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

cv2.setNumThreads(0)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest  # noqa: E402
from parteclasica.grouped_splits import validate_group_split  # noqa: E402


DEFAULT_MANIFEST = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "optuna_results" / "grouped_densenet_clahe_aug"
STRATEGIES = (
    "no_aug",
    "online_aug",
    "offline_classic_aug",
    "offline_minority_balance_aug",
)
SELECTION_ORDER = ("val_f1", "val_mcc", "val_pr_auc")
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
AUGMENTATION_COLUMNS = [
    "aug_index",
    "aug_type",
    "source_manifest_index",
    "source_row_idx",
    "ref",
    "filename",
    "label",
    "group_id",
    "source_split",
    "stored_path",
    "generation_policy",
]


@dataclass
class ExperimentData:
    X_train: np.ndarray
    y_train: np.ndarray
    metadata_train: pd.DataFrame
    X_val: np.ndarray
    y_val: np.ndarray
    metadata_val: pd.DataFrame
    grouped_manifest: pd.DataFrame
    augmentation_manifest: pd.DataFrame
    augmentation_decision: dict[str, Any]
    train_class_counts_before_aug: dict[str, int]
    train_class_counts_after_aug: dict[str, int]


@dataclass
class CVPoolData:
    X_pool: np.ndarray
    y_pool: np.ndarray
    metadata_pool: pd.DataFrame
    grouped_manifest: pd.DataFrame
    pool_class_counts: dict[str, int]
    pool_group_count: int
    source_split_counts: dict[str, int]


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _safe_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned or "run"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _class_counts(y: np.ndarray) -> dict[str, int]:
    counts = np.bincount(y.astype(int), minlength=2)
    return {str(idx): int(count) for idx, count in enumerate(counts)}


def _split_manifest(manifest: pd.DataFrame, split: str) -> pd.DataFrame:
    mask = manifest["split"].astype(str).str.lower().to_numpy() == split
    return manifest.loc[mask].reset_index(drop=True).copy()


def _apply_clahe_rgb(
    image_array: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    is_float = image_array.dtype.kind == "f"
    if is_float:
        img_uint8 = (image_array * 255).clip(0, 255).astype(np.uint8)
    else:
        img_uint8 = image_array.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    img_lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(img_lab)
    l_eq = clahe.apply(l_channel)
    img_lab_eq = cv2.merge((l_eq, a_channel, b_channel))
    output_uint8 = cv2.cvtColor(img_lab_eq, cv2.COLOR_LAB2RGB)
    if is_float:
        return output_uint8.astype(np.float32) / 255.0
    return output_uint8


def _load_image_from_path_clahe(img_path: str | Path, target_size: int = 128) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img_np = np.array(img)

    height, width = img_np.shape[:2]
    max_side = max(width, height)
    delta_w = max_side - width
    delta_h = max_side - height
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    img_padded = cv2.copyMakeBorder(
        img_np,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_REPLICATE,
    )
    img_resized = cv2.resize(
        img_padded,
        (target_size, target_size),
        interpolation=cv2.INTER_LANCZOS4,
    )
    img_float = img_resized.astype(np.float32) / 255.0
    return _apply_clahe_rgb(img_float).astype(np.float32)


def _load_split_arrays(
    manifest: pd.DataFrame,
    split: str,
    target_size: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    metadata = _split_manifest(manifest, split)
    if metadata.empty:
        raise ValueError(f"Split {split!r} is empty in grouped manifest.")
    images = [
        _load_image_from_path_clahe(path, target_size=target_size)
        for path in metadata["img_path"].astype(str)
    ]
    X = np.stack(images).astype(np.float32)
    y = metadata["label"].astype(int).to_numpy()
    return X, y, metadata


def _limit_split_for_smoke(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    max_items: int | None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if max_items is None or max_items <= 0 or len(y) <= max_items:
        return X, y, metadata

    classes = sorted(int(label) for label in np.unique(y))
    selected: list[int] = []
    per_class = max(1, max_items // max(1, len(classes)))
    for label in classes:
        label_indices = np.flatnonzero(y == label).tolist()
        selected.extend(label_indices[:per_class])

    if len(selected) < max_items:
        selected_set = set(selected)
        remaining = [idx for idx in range(len(y)) if idx not in selected_set]
        selected.extend(remaining[: max_items - len(selected)])

    selected = sorted(selected[:max_items])
    return X[selected], y[selected], metadata.iloc[selected].reset_index(drop=True).copy()


def _as_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype.kind == "f":
        return (img * 255).clip(0, 255).astype(np.uint8)
    return img.astype(np.uint8)


def _to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def aug_horizontal_flip(img: np.ndarray) -> np.ndarray:
    return img[:, ::-1, :].copy().astype(np.float32)


def aug_rotate_pos10(img: np.ndarray) -> np.ndarray:
    img_uint8 = _as_uint8(img)
    h, w = img_uint8.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 10, 1.0)
    rotated = cv2.warpAffine(img_uint8, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return _to_float(rotated)


def aug_rotate_neg10(img: np.ndarray) -> np.ndarray:
    img_uint8 = _as_uint8(img)
    h, w = img_uint8.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -10, 1.0)
    rotated = cv2.warpAffine(img_uint8, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return _to_float(rotated)


def aug_translate(img: np.ndarray, shift_frac: float = 0.05) -> np.ndarray:
    img_uint8 = _as_uint8(img)
    h, w = img_uint8.shape[:2]
    tx = int(round(w * shift_frac))
    ty = int(round(h * shift_frac))
    matrix = np.float32([[1, 0, tx], [0, 1, ty]])
    shifted = cv2.warpAffine(img_uint8, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return _to_float(shifted)


def aug_zoom(img: np.ndarray, scale: float = 0.90) -> np.ndarray:
    img_uint8 = _as_uint8(img)
    h, w = img_uint8.shape[:2]
    crop_h = max(1, int(round(h * scale)))
    crop_w = max(1, int(round(w * scale)))
    start_y = (h - crop_h) // 2
    start_x = (w - crop_w) // 2
    cropped = img_uint8[start_y : start_y + crop_h, start_x : start_x + crop_w]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return _to_float(resized)


OFFLINE_AUGMENTATIONS: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("hflip", aug_horizontal_flip),
    ("rot_pos10", aug_rotate_pos10),
    ("rot_neg10", aug_rotate_neg10),
    ("translate_5pct", aug_translate),
    ("zoom_crop_90pct", aug_zoom),
]


def _augmentation_row(
    aug_index: int,
    aug_type: str,
    source_pos: int,
    source_row: pd.Series,
    policy: str,
) -> dict[str, Any]:
    return {
        "aug_index": aug_index,
        "aug_type": aug_type,
        "source_manifest_index": int(source_pos),
        "source_row_idx": int(source_row["row_idx"]) if "row_idx" in source_row and not pd.isna(source_row["row_idx"]) else None,
        "ref": source_row.get("ref", pd.NA),
        "filename": source_row.get("filename", pd.NA),
        "label": int(source_row["label"]),
        "group_id": str(source_row["group_id"]),
        "source_split": "train",
        "stored_path": "",
        "generation_policy": policy,
    }


def _empty_augmentation_manifest() -> pd.DataFrame:
    return pd.DataFrame(columns=AUGMENTATION_COLUMNS)


def _build_offline_classic_aug(
    X_train: np.ndarray,
    y_train: np.ndarray,
    metadata_train: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    X_aug: list[np.ndarray] = []
    y_aug: list[int] = []
    rows: list[dict[str, Any]] = []
    aug_index = 0

    for source_pos, (img, label) in enumerate(zip(X_train, y_train)):
        source_row = metadata_train.iloc[source_pos]
        for aug_name, aug_fn in OFFLINE_AUGMENTATIONS:
            X_aug.append(aug_fn(img))
            y_aug.append(int(label))
            rows.append(
                _augmentation_row(
                    aug_index,
                    aug_name,
                    source_pos,
                    source_row,
                    "offline_classic_train_only_in_memory",
                )
            )
            aug_index += 1

    if not X_aug:
        return X_train, y_train, _empty_augmentation_manifest(), {
            "policy": "offline_classic_train_only_in_memory",
            "generated_variants": 0,
            "used_brightness_contrast": False,
            "brightness_contrast_note": "Omitted to keep online/offline comparable and avoid a luminance confound.",
        }

    X_combined = np.concatenate([X_train, np.stack(X_aug).astype(np.float32)], axis=0)
    y_combined = np.concatenate([y_train, np.array(y_aug, dtype=np.int64)], axis=0)
    manifest = pd.DataFrame(rows, columns=AUGMENTATION_COLUMNS)
    decision = {
        "policy": "offline_classic_train_only_in_memory",
        "generated_variants": int(len(manifest)),
        "augmentations": [name for name, _ in OFFLINE_AUGMENTATIONS],
        "validation_augmented": False,
        "test_augmented": False,
        "used_brightness_contrast": False,
        "brightness_contrast_note": (
            "Historical no-CLAHE offline augmentation used brightness/contrast, "
            "but this grouped_split runner omits it by design to avoid adding a "
            "new luminance factor to the DenseNet augmentation comparison."
        ),
    }
    return X_combined, y_combined, manifest, decision


def _build_offline_minority_balance_aug(
    X_train: np.ndarray,
    y_train: np.ndarray,
    metadata_train: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    counts = np.bincount(y_train.astype(int), minlength=2)
    minority_label = int(np.argmin(counts))
    majority_label = int(np.argmax(counts))
    deficit = int(counts[majority_label] - counts[minority_label])

    if deficit <= 0:
        return X_train, y_train, _empty_augmentation_manifest(), {
            "policy": "offline_minority_balance_train_only_in_memory",
            "minority_label": minority_label,
            "majority_label": majority_label,
            "generated_variants": 0,
            "note": "Training split was already balanced or inverted; no variants generated.",
        }

    minority_positions = np.flatnonzero(y_train == minority_label)
    if len(minority_positions) == 0:
        raise ValueError("Cannot minority-balance because the training split has no minority examples.")

    X_aug: list[np.ndarray] = []
    y_aug: list[int] = []
    rows: list[dict[str, Any]] = []
    aug_index = 0
    for step in range(deficit):
        source_pos = int(minority_positions[step % len(minority_positions)])
        aug_name, aug_fn = OFFLINE_AUGMENTATIONS[step % len(OFFLINE_AUGMENTATIONS)]
        source_row = metadata_train.iloc[source_pos]
        X_aug.append(aug_fn(X_train[source_pos]))
        y_aug.append(minority_label)
        row = _augmentation_row(
            aug_index,
            aug_name,
            source_pos,
            source_row,
            "offline_minority_balance_train_only_in_memory",
        )
        row["balance_step"] = int(step)
        rows.append(row)
        aug_index += 1

    X_combined = np.concatenate([X_train, np.stack(X_aug).astype(np.float32)], axis=0)
    y_combined = np.concatenate([y_train, np.array(y_aug, dtype=np.int64)], axis=0)
    manifest = pd.DataFrame(rows)
    decision = {
        "policy": "offline_minority_balance_train_only_in_memory",
        "minority_label": minority_label,
        "majority_label": majority_label,
        "class_counts_before": _class_counts(y_train),
        "class_counts_after": _class_counts(y_combined),
        "generated_variants": int(len(manifest)),
        "augmentations": [name for name, _ in OFFLINE_AUGMENTATIONS],
        "validation_augmented": False,
        "test_augmented": False,
        "used_brightness_contrast": False,
        "sampler_note": (
            "CrossEntropyLoss uses no WeightedRandomSampler by default. "
            "FocalLoss sampler use is recorded explicitly via weighted_sampler_effective."
        ),
    }
    return X_combined, y_combined, manifest, decision


def _build_online_transform(target_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.RandomResizedCrop(size=target_size, scale=(0.85, 1.0), antialias=True),
        ]
    )


def _prepare_experiment_data(args: argparse.Namespace, manifest: pd.DataFrame) -> ExperimentData:
    X_train, y_train, metadata_train = _load_split_arrays(manifest, "train", args.target_size)
    X_val, y_val, metadata_val = _load_split_arrays(manifest, "val", args.target_size)

    if args.smoke:
        X_train, y_train, metadata_train = _limit_split_for_smoke(
            X_train,
            y_train,
            metadata_train,
            args.smoke_max_train,
        )
        X_val, y_val, metadata_val = _limit_split_for_smoke(
            X_val,
            y_val,
            metadata_val,
            args.smoke_max_val,
        )

    before_counts = _class_counts(y_train)
    augmentation_manifest = _empty_augmentation_manifest()
    augmentation_decision: dict[str, Any] = {
        "policy": "none",
        "validation_augmented": False,
        "test_augmented": False,
        "used_brightness_contrast": False,
    }

    if args.strategy == "online_aug":
        augmentation_decision = {
            "policy": "online_train_only_torchvision",
            "augmentations": ["RandomHorizontalFlip", "RandomRotation(+/-10)", "RandomAffine(translate=0.05)", "RandomResizedCrop(scale=0.85-1.0)"],
            "validation_augmented": False,
            "test_augmented": False,
            "used_brightness_contrast": False,
        }
    elif args.strategy == "offline_classic_aug":
        X_train, y_train, augmentation_manifest, augmentation_decision = _build_offline_classic_aug(
            X_train,
            y_train,
            metadata_train,
        )
    elif args.strategy == "offline_minority_balance_aug":
        X_train, y_train, augmentation_manifest, augmentation_decision = _build_offline_minority_balance_aug(
            X_train,
            y_train,
            metadata_train,
        )

    return ExperimentData(
        X_train=X_train,
        y_train=y_train,
        metadata_train=metadata_train,
        X_val=X_val,
        y_val=y_val,
        metadata_val=metadata_val,
        grouped_manifest=manifest,
        augmentation_manifest=augmentation_manifest,
        augmentation_decision=augmentation_decision,
        train_class_counts_before_aug=before_counts,
        train_class_counts_after_aug=_class_counts(y_train),
    )


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    weighted_sampler: bool,
    num_workers: int,
    transform: Any = None,
    seed: int = 42,
):
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    class NumpyImageDataset(Dataset):
        def __init__(self, images: np.ndarray, labels: np.ndarray, transform: Any = None) -> None:
            self.images = images
            self.labels = labels
            self.transform = transform

        def __len__(self) -> int:
            return len(self.images)

        def __getitem__(self, idx: int):
            image = torch.tensor(self.images[idx], dtype=torch.float32).permute(2, 0, 1)
            if self.transform is not None:
                image = self.transform(image)
            label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return image, label

    def seed_worker(worker_id: int) -> None:
        worker_seed = (torch.initial_seed() + worker_id) % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = NumpyImageDataset(X, y, transform=transform)
    sampler = None
    if weighted_sampler:
        counts = np.bincount(y.astype(int), minlength=2)
        weights = np.zeros_like(counts, dtype=np.float64)
        nonzero = counts > 0
        weights[nonzero] = 1.0 / counts[nonzero]
        sample_weights = weights[y.astype(int)]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob_class_1: np.ndarray | None,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if prob_class_1 is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, prob_class_1))
        metrics["pr_auc"] = float(average_precision_score(y_true, prob_class_1))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def _evaluate(model, loader, criterion, device) -> dict[str, Any]:
    import torch

    model.eval()
    total_loss = 0.0
    total_items = 0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits during evaluation.")
            loss = criterion(logits, labels)
            loss_value = float(loss.item())
            if not np.isfinite(loss_value):
                raise FloatingPointError("Non-finite loss during evaluation.")
            probs = torch.softmax(logits, dim=1)
            if not torch.isfinite(probs).all():
                raise FloatingPointError("Non-finite probabilities during evaluation.")

            batch_size = int(labels.size(0))
            total_loss += loss_value * batch_size
            total_items += batch_size
            all_labels.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    y_true = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    y_pred = probs.argmax(axis=1)
    metrics = _compute_binary_metrics(y_true, y_pred, probs[:, 1])
    metrics["loss"] = float(total_loss / total_items) if total_items else 0.0
    return metrics


def _train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits during training.")
        loss = criterion(logits, labels)
        loss_value = float(loss.item())
        if not np.isfinite(loss_value):
            raise FloatingPointError("Non-finite loss during training.")
        loss.backward()
        optimizer.step()

        batch_size = int(labels.size(0))
        total_loss += loss_value * batch_size
        total_items += batch_size
    return float(total_loss / total_items) if total_items else 0.0


def _selection_tuple(metrics: dict[str, Any]) -> tuple[float, float, float]:
    pr_auc = metrics.get("pr_auc")
    return (
        float(metrics["f1"]),
        float(metrics["mcc"]),
        float(pr_auc) if pr_auc is not None else 0.0,
    )


def _selection_scalar(metrics: dict[str, Any]) -> float:
    f1, mcc, pr_auc = _selection_tuple(metrics)
    return float(f1 + 1e-6 * mcc + 1e-9 * pr_auc)


def _sample_trial_params(trial, args: argparse.Namespace) -> dict[str, Any]:
    if args.strategy == "offline_minority_balance_aug":
        if args.loss == "auto":
            loss_name = trial.suggest_categorical("loss", ["focal", "cross_entropy"])
        else:
            loss_name = args.loss
    else:
        loss_name = "focal"

    params: dict[str, Any] = {
        "dropout_rate": trial.suggest_float("dropout_rate", 0.10, 0.70),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        "optimizer": "AdamW",
        "loss": loss_name,
        "unfreeze_blocks": 0,
        "apply_clahe": True,
    }
    if loss_name == "focal":
        params["focal_alpha"] = trial.suggest_float("focal_alpha", 0.1, 0.9, step=0.1)
        params["focal_gamma"] = trial.suggest_float("focal_gamma", 0.5, 5.0, step=0.5)
    else:
        params["focal_alpha"] = None
        params["focal_gamma"] = None
    return params


def _resolve_weighted_sampler(args: argparse.Namespace, params: dict[str, Any]) -> tuple[bool, str]:
    if args.weighted_sampler == "on":
        return True, "forced_on_by_cli"
    if args.weighted_sampler == "off":
        return False, "forced_off_by_cli"
    if args.strategy == "offline_minority_balance_aug":
        return False, "auto_off_for_artificially_balanced_offline_train"
    return params["loss"] == "focal", "auto_on_for_focal_non_minority_strategy"


def _create_model(params: dict[str, Any], device):
    from parteclasica.models import DenseNet121Optuna

    model = DenseNet121Optuna(
        num_classes=2,
        dropout_rate=float(params["dropout_rate"]),
        unfreeze_blocks=0,
    )
    return model.to(device)


def _create_criterion(params: dict[str, Any]):
    import torch.nn as nn
    from parteclasica.models import FocalLoss

    if params["loss"] == "cross_entropy":
        return nn.CrossEntropyLoss()
    return FocalLoss(alpha=float(params["focal_alpha"]), gamma=float(params["focal_gamma"]))


def _prepare_cv_pool_data(args: argparse.Namespace, manifest: pd.DataFrame) -> CVPoolData:
    X_train, y_train, metadata_train = _load_split_arrays(manifest, "train", args.target_size)
    X_val, y_val, metadata_val = _load_split_arrays(manifest, "val", args.target_size)

    if args.smoke:
        X_train, y_train, metadata_train = _limit_split_for_smoke(
            X_train,
            y_train,
            metadata_train,
            args.smoke_max_train,
        )
        X_val, y_val, metadata_val = _limit_split_for_smoke(
            X_val,
            y_val,
            metadata_val,
            args.smoke_max_val,
        )

    metadata_train = metadata_train.reset_index(drop=True).copy()
    metadata_val = metadata_val.reset_index(drop=True).copy()
    metadata_train["source_split"] = "train"
    metadata_val["source_split"] = "val"
    metadata_pool = pd.concat([metadata_train, metadata_val], ignore_index=True, sort=False)
    X_pool = np.concatenate([X_train, X_val], axis=0).astype(np.float32)
    y_pool = np.concatenate([y_train, y_val], axis=0).astype(np.int64)
    return CVPoolData(
        X_pool=X_pool,
        y_pool=y_pool,
        metadata_pool=metadata_pool,
        grouped_manifest=manifest,
        pool_class_counts=_class_counts(y_pool),
        pool_group_count=int(metadata_pool["group_id"].astype(str).nunique()),
        source_split_counts={str(k): int(v) for k, v in metadata_pool["source_split"].value_counts().to_dict().items()},
    )


def _build_strategy_train_fold(
    args: argparse.Namespace,
    X_train: np.ndarray,
    y_train: np.ndarray,
    metadata_train: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any], dict[str, int], dict[str, int]]:
    before_counts = _class_counts(y_train)
    augmentation_manifest = _empty_augmentation_manifest()
    augmentation_decision: dict[str, Any] = {
        "policy": "none",
        "validation_augmented": False,
        "test_augmented": False,
        "used_brightness_contrast": False,
    }

    if args.strategy == "online_aug":
        augmentation_decision = {
            "policy": "online_train_fold_only_torchvision",
            "augmentations": ["RandomHorizontalFlip", "RandomRotation(+/-10)", "RandomAffine(translate=0.05)", "RandomResizedCrop(scale=0.85-1.0)"],
            "validation_augmented": False,
            "test_augmented": False,
            "used_brightness_contrast": False,
        }
    elif args.strategy == "offline_classic_aug":
        X_train, y_train, augmentation_manifest, augmentation_decision = _build_offline_classic_aug(
            X_train,
            y_train,
            metadata_train,
        )
    elif args.strategy == "offline_minority_balance_aug":
        X_train, y_train, augmentation_manifest, augmentation_decision = _build_offline_minority_balance_aug(
            X_train,
            y_train,
            metadata_train,
        )

    augmentation_decision = dict(augmentation_decision)
    augmentation_decision["scope"] = "cv_train_fold_only"
    return X_train, y_train, augmentation_manifest, augmentation_decision, before_counts, _class_counts(y_train)


def _run_cv_fold(
    trial,
    args: argparse.Namespace,
    params: dict[str, Any],
    data: CVPoolData,
    device,
    fold_idx: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    weighted_sampler: bool,
    sampler_reason: str,
) -> dict[str, Any]:
    import torch

    fold_seed = int(args.seed + int(trial.number) * 100 + fold_idx)
    _set_seed(fold_seed)
    metadata_train = data.metadata_pool.iloc[train_idx].reset_index(drop=True).copy()
    metadata_val = data.metadata_pool.iloc[val_idx].reset_index(drop=True).copy()
    X_train_fold, y_train_fold, aug_manifest, aug_decision, before_counts, after_counts = _build_strategy_train_fold(
        args,
        data.X_pool[train_idx],
        data.y_pool[train_idx],
        metadata_train,
    )
    X_val_fold = data.X_pool[val_idx]
    y_val_fold = data.y_pool[val_idx]

    train_transform = _build_online_transform(args.target_size) if args.strategy == "online_aug" else None
    train_loader = _make_loader(
        X_train_fold,
        y_train_fold,
        int(params["batch_size"]),
        shuffle=True,
        weighted_sampler=weighted_sampler,
        num_workers=args.num_workers,
        transform=train_transform,
        seed=fold_seed,
    )
    val_loader = _make_loader(
        X_val_fold,
        y_val_fold,
        int(params["batch_size"]),
        shuffle=False,
        weighted_sampler=False,
        num_workers=args.num_workers,
        transform=None,
        seed=fold_seed + 10_000,
    )

    model = _create_model(params, device)
    criterion = _create_criterion(params)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=max(1, args.lr_patience),
        factor=0.5,
    )

    best_rank = (-float("inf"), -float("inf"), -float("inf"))
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        try:
            train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
            if not np.isfinite(train_loss):
                raise FloatingPointError("Non-finite train loss after epoch.")
            val_metrics = _evaluate(model, val_loader, criterion, device)
        except FloatingPointError as exc:
            import optuna

            trial.set_user_attr("nonfinite_failure", str(exc))
            trial.set_user_attr("nonfinite_failure_fold", int(fold_idx))
            trial.set_user_attr("nonfinite_failure_epoch", int(epoch))
            print(f"Pruning trial {trial.number} for non-finite values at fold {fold_idx}, epoch {epoch}: {exc}")
            raise optuna.TrialPruned(str(exc)) from exc
        rank = _selection_tuple(val_metrics)
        selection_score = _selection_scalar(val_metrics)
        row = {
            "fold": int(fold_idx),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_mcc": val_metrics["mcc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "selection_score": selection_score,
        }
        history.append(row)

        trial.report(float(val_metrics["f1"]), step=(fold_idx - 1) * args.epochs + epoch)
        if rank > best_rank:
            best_rank = rank
            best_metrics = dict(val_metrics)
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"Trial {trial.number} | Fold {fold_idx}/{args.cv_folds} | Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_mcc={val_metrics['mcc']:.4f} val_pr_auc={val_metrics['pr_auc']}"
        )

        scheduler.step(selection_score)
        if trial.should_prune():
            import optuna

            raise optuna.TrialPruned()
        if patience_counter >= args.patience:
            print(f"Early stopping trial {trial.number} fold {fold_idx} at epoch {epoch}.")
            break

    if best_metrics is None:
        raise RuntimeError("Fold finished without validation metrics.")

    train_groups = set(metadata_train["group_id"].astype(str))
    val_groups = set(metadata_val["group_id"].astype(str))
    crossed = sorted(train_groups & val_groups)
    if crossed:
        raise RuntimeError(f"Group leakage inside CV fold {fold_idx}: {crossed[:5]}")

    return {
        "fold": int(fold_idx),
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics,
        "selection_tuple": list(best_rank),
        "history": history,
        "train_size_after_aug": int(len(y_train_fold)),
        "val_size": int(len(y_val_fold)),
        "train_group_count": int(len(train_groups)),
        "val_group_count": int(len(val_groups)),
        "crossed_groups": 0,
        "augmentation": aug_decision,
        "augmentation_rows": int(len(aug_manifest)),
        "train_class_counts_before_aug": before_counts,
        "train_class_counts_after_aug": after_counts,
        "weighted_sampler_effective": bool(weighted_sampler),
        "weighted_sampler_reason": sampler_reason,
    }


def _mean_fold_metrics(fold_results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = ["accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc", "loss"]
    means: dict[str, Any] = {}
    for key in metric_keys:
        values = [result["best_metrics"].get(key) for result in fold_results]
        numeric = [float(value) for value in values if value is not None and not pd.isna(value)]
        means[key] = float(np.mean(numeric)) if numeric else None
    return means


def _objective(trial, args: argparse.Namespace, data: CVPoolData, device) -> float:
    params = _sample_trial_params(trial, args)
    weighted_sampler, sampler_reason = _resolve_weighted_sampler(args, params)
    groups = data.metadata_pool["group_id"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=int(args.cv_folds))

    fold_results: list[dict[str, Any]] = []
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(data.X_pool, data.y_pool, groups), start=1):
        fold_results.append(
            _run_cv_fold(
                trial,
                args,
                params,
                data,
                device,
                fold_idx,
                train_idx,
                val_idx,
                weighted_sampler,
                sampler_reason,
            )
        )

    mean_metrics = _mean_fold_metrics(fold_results)
    fold_best_epochs = [int(result["best_epoch"]) for result in fold_results]
    trial.set_user_attr("best_epoch", int(np.median(fold_best_epochs)))
    trial.set_user_attr("fold_best_epochs", fold_best_epochs)
    trial.set_user_attr("val_mcc", mean_metrics["mcc"])
    trial.set_user_attr("val_f1", mean_metrics["f1"])
    trial.set_user_attr("val_pr_auc", mean_metrics["pr_auc"])
    trial.set_user_attr("val_roc_auc", mean_metrics["roc_auc"])
    trial.set_user_attr("val_loss", mean_metrics["loss"])
    trial.set_user_attr("selection_tuple", [mean_metrics["f1"], mean_metrics["mcc"], mean_metrics["pr_auc"]])
    trial.set_user_attr("selection_score", float(mean_metrics["f1"] or 0.0))
    trial.set_user_attr("loss_effective", params["loss"])
    trial.set_user_attr("weighted_sampler_effective", bool(weighted_sampler))
    trial.set_user_attr("weighted_sampler_reason", sampler_reason)
    trial.set_user_attr("fold_metrics", fold_results)
    trial.set_user_attr("history", [row for result in fold_results for row in result["history"]])
    trial.set_user_attr("test_not_loaded", True)
    trial.set_user_attr("apply_clahe", True)
    return float(mean_metrics["f1"] or 0.0)

def _select_best_trial(study) -> Any:
    completed = [trial for trial in study.trials if trial.state.name == "COMPLETE"]
    if not completed:
        raise RuntimeError("No completed Optuna trials are available.")

    def key(trial) -> tuple[float, float, float, int]:
        attrs = trial.user_attrs
        return (
            float(attrs.get("val_f1", -float("inf"))),
            float(attrs.get("val_mcc", -float("inf"))),
            float(attrs.get("val_pr_auc") or 0.0),
            -int(trial.number),
        )

    return max(completed, key=key)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _save_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    study,
    best_trial,
    data: CVPoolData,
    validation: dict[str, Any],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(output_dir / "trials.csv", index=False)
    trials_df.to_csv(output_dir / "optuna_trials.csv", index=False)
    data.grouped_manifest.to_csv(output_dir / "grouped_manifest_used.csv", index=False)
    data.metadata_pool.to_csv(output_dir / "cv_pool_train_val_manifest_used.csv", index=False)

    fold_metrics = []
    for fold_result in best_trial.user_attrs.get("fold_metrics", []):
        row = {
            "fold": fold_result["fold"],
            "best_epoch": fold_result["best_epoch"],
            "train_size_after_aug": fold_result["train_size_after_aug"],
            "val_size": fold_result["val_size"],
            "train_group_count": fold_result["train_group_count"],
            "val_group_count": fold_result["val_group_count"],
            "crossed_groups": fold_result["crossed_groups"],
            "augmentation_rows": fold_result["augmentation_rows"],
            **{f"val_{key}": value for key, value in fold_result["best_metrics"].items() if key not in {"y_true", "y_pred", "probs", "logits"}},
        }
        fold_metrics.append(row)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics_best_trial.csv", index=False)

    val_metrics = {
        "trial_number": int(best_trial.number),
        "best_epoch_median": int(best_trial.user_attrs["best_epoch"]),
        "fold_best_epochs": best_trial.user_attrs.get("fold_best_epochs", []),
        "selection_order": list(SELECTION_ORDER),
        "cv_folds": int(args.cv_folds),
        "score_definition": "mean_val_f1_across_groupkfold_folds",
        "val_f1": best_trial.user_attrs["val_f1"],
        "val_mcc": best_trial.user_attrs["val_mcc"],
        "val_pr_auc": best_trial.user_attrs["val_pr_auc"],
        "val_roc_auc": best_trial.user_attrs["val_roc_auc"],
        "val_loss": best_trial.user_attrs["val_loss"],
        "weighted_sampler_effective": best_trial.user_attrs["weighted_sampler_effective"],
        "weighted_sampler_reason": best_trial.user_attrs["weighted_sampler_reason"],
        "loss_effective": best_trial.user_attrs["loss_effective"],
    }
    _write_json(output_dir / "val_metrics_best.json", val_metrics)

    best_params = dict(best_trial.params)
    best_params.update(
        {
            "fixed_unfreeze_blocks": 0,
            "fixed_apply_clahe": True,
            "apply_clahe": True,
            "fixed_model": "DenseNet121Optuna",
            "selection_order": list(SELECTION_ORDER),
            "selection_criterion": "val_f1_primary_then_val_mcc_then_val_pr_auc",
            "best_trial_number": int(best_trial.number),
            "best_epoch_median": int(best_trial.user_attrs["best_epoch"]),
            "fold_best_epochs": best_trial.user_attrs.get("fold_best_epochs", []),
            "weighted_sampler_effective": bool(best_trial.user_attrs["weighted_sampler_effective"]),
            "weighted_sampler_reason": best_trial.user_attrs["weighted_sampler_reason"],
            "loss": best_trial.user_attrs["loss_effective"],
            "cv_folds": int(args.cv_folds),
            "score_mean_val_f1": best_trial.user_attrs["val_f1"],
        }
    )
    _write_json(output_dir / "best_params.json", best_params)

    if args.strategy == "offline_minority_balance_aug" and args.loss == "auto":
        loss_comparison = {}
        completed = [trial for trial in study.trials if trial.state.name == "COMPLETE"]
        for loss_name in ("focal", "cross_entropy"):
            loss_trials = [trial for trial in completed if trial.user_attrs.get("loss_effective") == loss_name]
            if loss_trials:
                best_for_loss = max(
                    loss_trials,
                    key=lambda trial: (
                        float(trial.user_attrs.get("val_f1", -float("inf"))),
                        float(trial.user_attrs.get("val_mcc", -float("inf"))),
                        float(trial.user_attrs.get("val_pr_auc") or 0.0),
                    ),
                )
                loss_comparison[loss_name] = {
                    "best_trial_number": int(best_for_loss.number),
                    "val_f1": best_for_loss.user_attrs.get("val_f1"),
                    "val_mcc": best_for_loss.user_attrs.get("val_mcc"),
                    "val_pr_auc": best_for_loss.user_attrs.get("val_pr_auc"),
                    "weighted_sampler_effective": best_for_loss.user_attrs.get("weighted_sampler_effective"),
                }
            else:
                loss_comparison[loss_name] = {"status": "not_sampled"}
    else:
        loss_comparison = None

    summary = {
        "created_at": config["created_at"],
        "output_dir": str(output_dir),
        "strategy": args.strategy,
        "smoke": bool(args.smoke),
        "dry_run": False,
        "manifest": str(args.manifest),
        "split_counts": validation["split_counts"],
        "class_counts": validation["class_counts"],
        "crossed_groups": len(validation["crossed_groups"]),
        "test_crossed_groups": len(validation["test_crossed_groups"]),
        "has_group_leakage": bool(validation["has_group_leakage"]),
        "cv_folds": int(args.cv_folds),
        "cv_pool_source_splits": data.source_split_counts,
        "cv_pool_class_counts": data.pool_class_counts,
        "cv_pool_group_count": data.pool_group_count,
        "apply_clahe": True,
        "clahe": {"clip_limit": CLAHE_CLIP_LIMIT, "tile_grid_size": list(CLAHE_TILE_GRID_SIZE)},
        "selection_order": list(SELECTION_ORDER),
        "selection_criterion": "val_f1_primary_then_val_mcc_then_val_pr_auc",
        "test_not_loaded": True,
        "test_usage": "test_not_loaded_for_optuna_and_not_evaluated",
        "best_trial_number": int(best_trial.number),
        "best_value_returned_to_optuna": float(best_trial.value),
        "best_val_metrics": val_metrics,
        "loss_comparison": loss_comparison,
    }
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "config.json", config)

    output_manifest_rows = [
        ("config.json", "run configuration and guardrails"),
        ("trials.csv", "Optuna trials dataframe"),
        ("optuna_trials.csv", "Optuna trials dataframe compatibility copy"),
        ("best_params.json", "best parameters selected by val_f1 then val_mcc then val_pr_auc"),
        ("summary.json", "run summary with guardrails"),
        ("val_metrics_best.json", "mean validation metrics for best trial across GroupKFold folds"),
        ("fold_metrics_best_trial.csv", "per-fold validation metrics for the best trial"),
        ("grouped_manifest_used.csv", "resolved official grouped manifest; test rows metadata only"),
        ("cv_pool_train_val_manifest_used.csv", "train+val pool used for GroupKFold CV"),
        ("study.db", "Optuna sqlite storage"),
    ]
    pd.DataFrame(output_manifest_rows, columns=["artifact", "description"]).to_csv(
        output_dir / "manifest_outputs.csv",
        index=False,
    )

def _build_run_config(
    args: argparse.Namespace,
    output_dir: Path,
    validation: dict[str, Any],
    data: CVPoolData | None,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "script": str(Path(__file__).resolve()),
        "strategy": args.strategy,
        "manifest": str(args.manifest),
        "official_split_expected": str(DEFAULT_MANIFEST),
        "output_dir": str(output_dir),
        "model": "DenseNet121Optuna",
        "unfreeze_blocks": 0,
        "apply_clahe": True,
        "selection_order": list(SELECTION_ORDER),
        "selection_criterion": "val_f1_primary_then_val_mcc_then_val_pr_auc",
        "test_not_loaded": True,
        "test_usage": "metadata_only_no_test_metrics_no_selection",
        "cv_folds": int(args.cv_folds),
        "cv_protocol": "GroupKFold over official train+val pool by group_id; official test excluded",
        "clahe": {"clip_limit": CLAHE_CLIP_LIMIT, "tile_grid_size": list(CLAHE_TILE_GRID_SIZE)},
        "loss_cli": args.loss,
        "weighted_sampler_cli": args.weighted_sampler,
        "trials": args.trials,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr_patience": args.lr_patience,
        "num_workers": args.num_workers,
        "target_size": args.target_size,
        "seed": args.seed,
        "smoke": bool(args.smoke),
        "smoke_max_train": args.smoke_max_train,
        "smoke_max_val": args.smoke_max_val,
        "crossed_groups": len(validation["crossed_groups"]),
        "test_crossed_groups": len(validation["test_crossed_groups"]),
        "has_group_leakage": bool(validation["has_group_leakage"]),
        "split_validation": {
            "split_counts": validation["split_counts"],
            "class_counts": validation["class_counts"],
            "group_counts": validation["group_counts"],
            "crossed_groups": len(validation["crossed_groups"]),
            "test_crossed_groups": len(validation["test_crossed_groups"]),
            "has_group_leakage": bool(validation["has_group_leakage"]),
        },
        "cv_pool_source_splits": data.source_split_counts if data else None,
        "cv_pool_class_counts": data.pool_class_counts if data else None,
        "cv_pool_group_count": data.pool_group_count if data else None,
        "augmentation_decision": "train_fold_only; regenerated inside each CV fold",
    }


def _print_contract(
    args: argparse.Namespace,
    validation: dict[str, Any],
) -> None:
    loss_effective = "focal" if args.strategy != "offline_minority_balance_aug" else args.loss
    print("Grouped DenseNet121 0blk CLAHE Optuna augmentation contract")
    print(f"Strategy: {args.strategy}")
    print(f"Manifest: {args.manifest}")
    print("Model: DenseNet121Optuna, unfreeze_blocks=0, apply_clahe=True")
    print(f"Loss request: {args.loss} | effective/search: {loss_effective}")
    print("Selection: val_f1 -> val_mcc -> val_pr_auc")
    print("Test usage: no test pixels or test metrics in Optuna/CV/early stopping/selection")
    print(f"Split counts: {validation['split_counts']}")
    print(f"Class counts: {validation['class_counts']}")
    print(f"Group counts: {validation['group_counts']}")
    print(f"Crossed groups: {len(validation['crossed_groups'])}")
    print(f"Test-crossed groups: {len(validation['test_crossed_groups'])}")
    print(f"Target size: {args.target_size}")
    print(f"CV folds: {args.cv_folds} GroupKFold over train+val groups")
    print(f"Trials: {args.trials} | Epochs: {args.epochs} | Smoke: {args.smoke}")
    print("Old augmented_ims manifests are not reused; offline variants are regenerated from each CV train fold only.")


def _preload_densenet_weights() -> None:
    from torchvision.models import DenseNet121_Weights, densenet121

    _ = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)


def _run_optuna(args: argparse.Namespace, manifest: pd.DataFrame, validation: dict[str, Any]) -> Path:
    import optuna
    import torch
    from optuna.pruners import MedianPruner, NopPruner

    data = _prepare_cv_pool_data(args, manifest)
    n_trials = 1 if args.smoke else args.trials
    if args.strategy == "offline_minority_balance_aug" and args.loss == "auto":
        n_trials = max(2, n_trials)

    run_tag = _safe_tag(args.tag)
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.strategy}_{run_tag}"
    if args.smoke:
        run_name += "_smoke"
    output_dir = Path(args.output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=False)

    config = _build_run_config(args, output_dir, validation, data)
    _write_json(output_dir / "config.json", config)
    data.grouped_manifest.to_csv(output_dir / "grouped_manifest_used.csv", index=False)
    data.metadata_pool.to_csv(output_dir / "cv_pool_train_val_manifest_used.csv", index=False)

    if args.preload_weights:
        print("Pre-loading DenseNet121 ImageNet weights...")
        _preload_densenet_weights()

    storage = optuna.storages.RDBStorage(url=f"sqlite:///{output_dir / 'study.db'}")
    pruner = NopPruner() if args.smoke or args.no_pruner else MedianPruner(
        n_startup_trials=args.pruner_startup_trials,
        n_warmup_steps=args.pruner_warmup_steps,
    )
    study_name = args.study_name or f"grouped_densenet_clahe_cv_{args.strategy}"
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        storage=storage,
        load_if_exists=False,
        pruner=pruner,
    )
    if args.strategy == "offline_minority_balance_aug" and args.loss == "auto":
        study.enqueue_trial({"loss": "focal"})
        study.enqueue_trial({"loss": "cross_entropy"})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Optimizing on {device}; output_dir={output_dir}")
    study.optimize(
        lambda trial: _objective(trial, args, data, device),
        n_trials=n_trials,
        n_jobs=args.jobs,
        show_progress_bar=not args.no_progress,
    )

    best_trial = _select_best_trial(study)
    _save_outputs(output_dir, args, study, best_trial, data, validation, config)
    print(
        "Best trial by validation rank: "
        f"#{best_trial.number} val_f1={best_trial.user_attrs['val_f1']:.4f} "
        f"val_mcc={best_trial.user_attrs['val_mcc']:.4f} "
        f"val_pr_auc={best_trial.user_attrs['val_pr_auc']}"
    )
    print(f"Outputs saved in: {output_dir}")
    return output_dir


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.trials < 1:
        parser.error("--trials must be at least 1.")
    if args.jobs != 1:
        parser.error("--jobs must stay 1 for GPU memory safety and reproducibility.")
    if args.cv_folds < 3:
        parser.error("--cv-folds must be at least 3 for the CLAHE grouped CV protocol.")
    if args.strategy != "offline_minority_balance_aug" and args.loss == "cross_entropy":
        parser.error("--loss cross_entropy is only allowed with --strategy offline_minority_balance_aug.")
    if args.strategy != "offline_minority_balance_aug" and args.loss == "auto":
        args.loss = "focal"
    if args.strategy == "offline_minority_balance_aug" and args.loss == "auto" and args.trials < 2 and not args.smoke:
        parser.error("--loss auto requires --trials >= 2 so focal and cross_entropy can both be sampled.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--cv-folds", type=int, default=3, help="GroupKFold splits over official train+val pool.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--loss", choices=("focal", "cross_entropy", "auto"), default="auto")
    parser.add_argument("--weighted-sampler", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run a tiny 1-epoch smoke; no scientific result.")
    parser.add_argument("--smoke-max-train", type=int, default=12)
    parser.add_argument("--smoke-max-val", type=int, default=6)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-pruner", action="store_true")
    parser.add_argument("--pruner-startup-trials", type=int, default=5)
    parser.add_argument("--pruner-warmup-steps", type=int, default=10)
    parser.add_argument("--preload-weights", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    args.manifest = str(Path(args.manifest))
    args.output_root = str(Path(args.output_root))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_grouped_manifest(args.manifest)
    validation_df = manifest.copy()
    validation_df["matched"] = True
    validation = validate_group_split(validation_df, "split")
    if validation["has_group_leakage"]:
        raise RuntimeError("Grouped manifest validation found crossed groups.")

    _print_contract(args, validation)
    if args.dry_run:
        print("Dry run only. No arrays loaded, no Optuna study created, no training run started.")
        return 0

    _run_optuna(args, manifest, validation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
