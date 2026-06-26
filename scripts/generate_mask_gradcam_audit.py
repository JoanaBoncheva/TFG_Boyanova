"""Generate mask-aligned Grad-CAM audit artifacts for the grouped DenseNet0 run.

This script is post-hoc only. It does not train, tune, rebuild splits, edit
historic notebooks, or modify source images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torchvision.models import densenet121


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest  # noqa: E402


AUDIT_DIR = REPO_ROOT / "docs" / "auditoria"
DIAGNOSTICS_DIR = AUDIT_DIR / "diagnostics_mask_gradcam"
FIGURES_DIR = AUDIT_DIR / "figures_mask_gradcam"
BACKUP_MANIFEST = AUDIT_DIR / "MANIFEST_BACKUPS.csv"
SEGMENTATION_ROOT = Path("/home/boyanova/joana/servidor/Datos/segmentacion_resultados")
OFFICIAL_SPLIT = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"
RUN_DIR = REPO_ROOT / "results_grouped_split" / "20260524_135032_densenet0_full_cpu"
PREDICTIONS_ALL = AUDIT_DIR / "diagnostics_grouped_split" / "densenet0_predictions_all_splits.csv"
MODEL_KEY = "densenet0"
MODEL_LABEL = "0blk Optuna refiltrado"
TARGET_LAYER_NAME = "densenet.features.denseblock4"
GRADCAM_CLASS_POLICY = "predicted_class"
HEATMAP_NORMALIZATION = "relu_per_case_minmax_before_bicubic_resize"
TOPK_FRACTIONS = (0.10, 0.20, 0.30)
OVERLAY_ALPHA = 0.42
TARGET_SIZE = 128
CROP_MATCH_OK_THRESHOLD = 0.98
CROP_MATCH_LOW_THRESHOLD = 0.95
MASK_THRESHOLD = 10


MANIFEST_COLUMNS = [
    "ref",
    "filename",
    "filename_grouped_split",
    "split",
    "label",
    "stage",
    "ruta_classicdata_RGB",
    "ruta_original_jpg",
    "ruta_mask_jpg",
    "ruta_overlay_jpg",
    "hash_classicdata_RGB",
    "hash_original_jpg",
    "hash_mask_jpg",
    "hash_overlay_jpg",
    "width_classicdata_RGB",
    "height_classicdata_RGB",
    "width_original_jpg",
    "height_original_jpg",
    "width_mask_jpg",
    "height_mask_jpg",
    "width_overlay_jpg",
    "height_overlay_jpg",
    "mask_area",
    "mask_empty",
    "mask_binary_or_rgb",
    "match_status",
    "notas",
]


METRIC_COLUMNS = [
    "model_key",
    "run_dir",
    "split",
    "ref",
    "filename",
    "mask_source_path",
    "original_source_path",
    "stage",
    "label",
    "pred",
    "prob_class_1",
    "correct",
    "error_type",
    "target_layer",
    "gradcam_class",
    "original_width_px",
    "original_height_px",
    "mask_width_px",
    "mask_height_px",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "margin_px",
    "crop_xmin",
    "crop_ymin",
    "crop_xmax",
    "crop_ymax",
    "crop_width_px",
    "crop_height_px",
    "pad_left_px",
    "pad_top_px",
    "pad_right_px",
    "pad_bottom_px",
    "input_width_px",
    "input_height_px",
    "mask_area_px",
    "cam_energy_total",
    "cam_energy_inside_mask",
    "cam_energy_outside_mask",
    "cam_energy_inside_fraction",
    "cam_mean_inside_mask",
    "cam_mean_outside_mask",
    "cam_inside_outside_ratio",
    "cam_argmax_in_mask",
    "cam_peak_distance_to_mask_px",
    "cam_centroid_x",
    "cam_centroid_y",
    "mask_centroid_x",
    "mask_centroid_y",
    "centroid_distance_px",
    "top10_iou",
    "top20_iou",
    "top30_iou",
    "top10_dice",
    "top20_dice",
    "top30_dice",
    "visual_alignment_approved",
    "notes",
]


@dataclass(frozen=True)
class CropMatch:
    status: str
    score: float | None
    x: int | None
    y: int | None
    width: int | None
    height: int | None
    note: str


@dataclass(frozen=True)
class SpatialTransform:
    crop_xmin: int
    crop_ymin: int
    crop_xmax: int
    crop_ymax: int
    crop_width: int
    crop_height: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    input_width: int
    input_height: int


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


class GradCAM:
    def __init__(self, model: DenseNet121OptunaNoDownload, target_module: nn.Module):
        self.model = model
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

    def __call__(self, input_tensor: torch.Tensor, class_idx: int) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        logits[:, class_idx].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        acts = self.activations[0]
        grads = self.gradients[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=0))
        cam_np = cam.detach().cpu().numpy()
        cam_min = float(np.nanmin(cam_np))
        cam_max = float(np.nanmax(cam_np))
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        cam_np = cv2.resize(cam_np, (input_tensor.shape[-1], input_tensor.shape[-2]), interpolation=cv2.INTER_CUBIC)
        cam_np = np.clip(cam_np, 0.0, 1.0).astype(np.float32)
        probs = torch.softmax(logits.detach(), dim=1).cpu().numpy()[0]
        return cam_np, probs


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def image_size(path: Path) -> tuple[int | None, int | None]:
    if not path.exists():
        return None, None
    try:
        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except Exception:
        return None, None


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path).convert("RGB") as img:
        return np.array(img)


def read_mask_binary(path: Path) -> np.ndarray:
    mask = read_rgb(path)
    return (mask.max(axis=2) > MASK_THRESHOLD)


def mask_kind(path: Path) -> tuple[str, int, bool]:
    if not path.exists():
        return "missing", 0, True
    mask = read_rgb(path)
    max_channel = mask.max(axis=2)
    binary = max_channel > MASK_THRESHOLD
    area = int(binary.sum())
    empty = area == 0
    channel_equal = bool(np.array_equal(mask[:, :, 0], mask[:, :, 1]) and np.array_equal(mask[:, :, 1], mask[:, :, 2]))
    nonzero_values = np.unique(max_channel[max_channel > MASK_THRESHOLD])
    if channel_equal and len(nonzero_values) <= 2:
        kind = "binary_or_near_binary_grayscale"
    elif channel_equal:
        kind = "grayscale_mask"
    else:
        kind = "rgb_mask"
    return kind, area, empty


def resolve_roi_path(row: pd.Series) -> Path:
    return REPO_ROOT / "parteclasica" / "classicdata_RGB" / str(row["filename"])


def _segmentation_dir_candidates(ref: str) -> list[str]:
    candidates: list[str] = []

    def add(value: str) -> None:
        value = value.strip()
        if value and value not in candidates:
            candidates.append(value)

    add(ref)
    lower = ref.lower()
    if lower.endswith((".jpg", ".jpeg", ".png")):
        add(ref.rsplit(".", 1)[0])
    if ref.endswith("_seg"):
        add(ref[: -len("_seg")])
    for value in list(candidates):
        lower_value = value.lower()
        if lower_value.endswith((".jpg", ".jpeg", ".png")):
            add(value.rsplit(".", 1)[0])
        if value.endswith("_seg"):
            add(value[: -len("_seg")])
    return candidates


def resolve_segmentation_case_dir(ref: str) -> Path:
    candidates = _segmentation_dir_candidates(ref)
    for candidate in candidates:
        direct = SEGMENTATION_ROOT / candidate
        if direct.exists():
            return direct

    # Fallback case-insensitive lookup for extension differences such as .JPG/.jpg.
    lookup = {path.name.lower(): path for path in SEGMENTATION_ROOT.iterdir() if path.is_dir()}
    for candidate in candidates:
        match = lookup.get(candidate.lower())
        if match is not None:
            return match
    return SEGMENTATION_ROOT / ref


def segmentation_paths(ref: str) -> tuple[Path, Path, Path]:
    case_dir = resolve_segmentation_case_dir(ref)
    return case_dir / "original.jpg", case_dir / "mask.jpg", case_dir / "overlay.jpg"


def downscaled_template_match(original_gray: np.ndarray, roi_gray: np.ndarray) -> tuple[float, int, int]:
    roi_h, roi_w = roi_gray.shape[:2]
    max_template_side = max(roi_w, roi_h)
    scale = min(1.0, 320.0 / float(max_template_side))
    if scale < 1.0:
        scaled_roi = cv2.resize(roi_gray, (max(8, int(round(roi_w * scale))), max(8, int(round(roi_h * scale)))), interpolation=cv2.INTER_AREA)
        scaled_original = cv2.resize(
            original_gray,
            (max(8, int(round(original_gray.shape[1] * scale))), max(8, int(round(original_gray.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scaled_roi = roi_gray
        scaled_original = original_gray

    if scaled_roi.shape[0] > scaled_original.shape[0] or scaled_roi.shape[1] > scaled_original.shape[1]:
        return float("nan"), 0, 0

    result = cv2.matchTemplate(scaled_original, scaled_roi, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    x = int(round(loc[0] / scale))
    y = int(round(loc[1] / scale))
    return float(score), x, y


def refine_template_match(original_gray: np.ndarray, roi_gray: np.ndarray, approx_x: int, approx_y: int) -> tuple[float, int, int]:
    roi_h, roi_w = roi_gray.shape[:2]
    original_h, original_w = original_gray.shape[:2]
    margin = 18
    x0 = max(0, approx_x - margin)
    y0 = max(0, approx_y - margin)
    x1 = min(original_w, approx_x + roi_w + margin)
    y1 = min(original_h, approx_y + roi_h + margin)
    search = original_gray[y0:y1, x0:x1]
    if search.shape[0] < roi_h or search.shape[1] < roi_w:
        return float("nan"), approx_x, approx_y
    result = cv2.matchTemplate(search, roi_gray, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    return float(score), int(x0 + loc[0]), int(y0 + loc[1])


def locate_roi_in_original(roi_path: Path, original_path: Path) -> CropMatch:
    if not roi_path.exists() or not original_path.exists():
        missing = []
        if not roi_path.exists():
            missing.append("roi")
        if not original_path.exists():
            missing.append("original")
        return CropMatch("missing_" + "_".join(missing), None, None, None, None, None, "missing source file")

    roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
    original = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE)
    if roi is None or original is None:
        return CropMatch("read_error", None, None, None, None, None, "cv2 could not read ROI or original")

    roi_h, roi_w = roi.shape[:2]
    original_h, original_w = original.shape[:2]
    if roi_h > original_h or roi_w > original_w:
        return CropMatch("roi_larger_than_original", None, None, None, roi_w, roi_h, "ROI dimensions exceed original dimensions")

    approx_score, approx_x, approx_y = downscaled_template_match(original, roi)
    score, x, y = refine_template_match(original, roi, approx_x, approx_y)
    if math.isnan(score):
        score = approx_score
        x, y = approx_x, approx_y

    if score >= CROP_MATCH_OK_THRESHOLD:
        status = "ok_crop_match"
    elif score >= CROP_MATCH_LOW_THRESHOLD:
        status = "low_crop_match"
    else:
        status = "failed_crop_match"
    note = f"roi_in_original_score={score:.6f}; crop_xywh={x},{y},{roi_w},{roi_h}"
    return CropMatch(status, score, x, y, roi_w, roi_h, note)


def contrast_pad_resize_image(roi_path: Path, target_size: int) -> tuple[np.ndarray, SpatialTransform]:
    with Image.open(roi_path).convert("RGB") as img:
        img = ImageEnhance.Contrast(img).enhance(1.5)
        arr = np.array(img)

    height, width = arr.shape[:2]
    max_side = max(width, height)
    delta_w = max_side - width
    delta_h = max_side - height
    top = delta_h // 2
    bottom = delta_h - top
    left = delta_w // 2
    right = delta_w - left
    padded = cv2.copyMakeBorder(arr, top, bottom, left, right, cv2.BORDER_REPLICATE)
    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
    transform = SpatialTransform(
        crop_xmin=0,
        crop_ymin=0,
        crop_xmax=width,
        crop_ymax=height,
        crop_width=width,
        crop_height=height,
        pad_left=left,
        pad_top=top,
        pad_right=right,
        pad_bottom=bottom,
        input_width=target_size,
        input_height=target_size,
    )
    return resized.astype(np.float32) / 255.0, transform


def transform_mask(mask_path: Path, crop: CropMatch, target_size: int) -> tuple[np.ndarray, SpatialTransform]:
    if crop.x is None or crop.y is None or crop.width is None or crop.height is None:
        raise ValueError(f"Cannot transform mask without valid crop: {crop}")

    mask = read_mask_binary(mask_path).astype(np.uint8)
    crop_ymax = crop.y + crop.height
    crop_xmax = crop.x + crop.width
    cropped = mask[crop.y:crop_ymax, crop.x:crop_xmax]

    height, width = cropped.shape[:2]
    max_side = max(width, height)
    delta_w = max_side - width
    delta_h = max_side - height
    top = delta_h // 2
    bottom = delta_h - top
    left = delta_w // 2
    right = delta_w - left

    padded = cv2.copyMakeBorder(cropped, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    binary = (resized > 0)
    transform = SpatialTransform(
        crop_xmin=int(crop.x),
        crop_ymin=int(crop.y),
        crop_xmax=int(crop_xmax),
        crop_ymax=int(crop_ymax),
        crop_width=int(width),
        crop_height=int(height),
        pad_left=int(left),
        pad_top=int(top),
        pad_right=int(right),
        pad_bottom=int(bottom),
        input_width=int(target_size),
        input_height=int(target_size),
    )
    return binary, transform


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    return np.clip((1.0 - alpha) * np.clip(image, 0, 1) + alpha * heatmap_rgb(cam), 0, 1)


def contour_mask(image: np.ndarray, mask: np.ndarray, color: tuple[float, float, float] = (0.0, 1.0, 1.0)) -> np.ndarray:
    out = np.clip(image.copy(), 0, 1)
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_u8 = np.uint8(out * 255)
    cv2.drawContours(out_u8, contours, -1, tuple(int(c * 255) for c in color), thickness=1, lineType=cv2.LINE_AA)
    return out_u8.astype(np.float32) / 255.0


def mask_bbox(mask: np.ndarray) -> tuple[int | None, int | None, int | None, int | None]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None, None, None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def centroid_binary(mask: np.ndarray) -> tuple[float | None, float | None]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None
    return float(xs.mean()), float(ys.mean())


def centroid_weighted(cam: np.ndarray) -> tuple[float | None, float | None]:
    total = float(cam.sum())
    if total <= 0:
        return None, None
    ys, xs = np.indices(cam.shape)
    return float((xs * cam).sum() / total), float((ys * cam).sum() / total)


def point_distance_to_mask(mask: np.ndarray, x: int, y: int) -> float:
    if mask[y, x]:
        return 0.0
    inv = (~mask).astype(np.uint8)
    distance = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    return float(distance[y, x])


def topk_mask(cam: np.ndarray, fraction: float) -> np.ndarray:
    flat = cam.ravel()
    k = max(1, int(math.ceil(flat.size * fraction)))
    threshold = np.partition(flat, flat.size - k)[flat.size - k]
    return cam >= threshold


def iou_dice(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    total = int(a.sum() + b.sum())
    iou = float(inter / union) if union else 0.0
    dice = float((2 * inter) / total) if total else 0.0
    return iou, dice


def load_model(device: torch.device) -> DenseNet121OptunaNoDownload:
    config = json.loads((RUN_DIR / "config.json").read_text(encoding="utf-8"))
    model_config = config["model_config"]
    model = DenseNet121OptunaNoDownload(
        num_classes=2,
        dropout_rate=float(model_config["dropout_rate"]),
        unfreeze_blocks=int(model_config["unfreeze_blocks"]),
    )
    state = torch.load(RUN_DIR / "model_state.pt", map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def select_preliminary_cases(pred_df: pd.DataFrame, limit: int) -> pd.DataFrame:
    test = pred_df[pred_df["split"].eq("test") | pred_df["split_eval"].eq("test")].copy()
    test["confidence"] = test[["prob_class_0", "prob_class_1"]].max(axis=1)
    test["margin_from_0_5"] = (test["prob_class_1"] - 0.5).abs()
    pieces = []
    for kind in ["TN", "TP", "FP", "FN"]:
        subset = test[test["error_type"].eq(kind)].sort_values(["confidence", "ref"], ascending=[False, True]).head(1)
        pieces.append(subset)
    pieces.append(test.sort_values(["margin_from_0_5", "ref"], ascending=[True, True]).head(1))
    selected = pd.concat(pieces, ignore_index=True).drop_duplicates("ref").head(limit)
    return selected.reset_index(drop=True)


def select_final_cases(pred_df: pd.DataFrame) -> pd.DataFrame:
    test = pred_df[pred_df["split"].eq("test") | pred_df["split_eval"].eq("test")].copy()
    test["confidence"] = test[["prob_class_0", "prob_class_1"]].max(axis=1)
    test["margin_from_0_5"] = (test["prob_class_1"] - 0.5).abs()
    pieces = []
    for kind in ["TN", "TP", "FP", "FN"]:
        pieces.append(test[test["error_type"].eq(kind)].sort_values(["confidence", "ref"], ascending=[False, True]).head(3))
    pieces.append(test[~test["correct"].astype(bool)].sort_values(["confidence", "ref"], ascending=[False, True]).head(4))
    pieces.append(test.sort_values(["margin_from_0_5", "ref"], ascending=[True, True]).head(4))
    return pd.concat(pieces, ignore_index=True).drop_duplicates("ref").reset_index(drop=True)


def create_manifest() -> tuple[pd.DataFrame, dict[str, CropMatch]]:
    manifest = load_grouped_manifest(OFFICIAL_SPLIT)
    rows: list[dict[str, Any]] = []
    crop_matches: dict[str, CropMatch] = {}

    for _, row in manifest.iterrows():
        ref = str(row["ref"])
        filename = str(row["filename"])
        roi_path = resolve_roi_path(row)
        original_path, mask_path, overlay_path = segmentation_paths(ref)
        crop = locate_roi_in_original(roi_path, original_path)
        crop_matches[ref] = crop

        roi_w, roi_h = image_size(roi_path)
        original_w, original_h = image_size(original_path)
        mask_w, mask_h = image_size(mask_path)
        overlay_w, overlay_h = image_size(overlay_path)
        kind, area, empty = mask_kind(mask_path)
        statuses = [crop.status]
        notes = [crop.note]
        if not mask_path.exists():
            statuses.append("missing_mask")
        if not overlay_path.exists():
            statuses.append("missing_overlay")
        if mask_w != original_w or mask_h != original_h:
            statuses.append("mask_original_dimension_mismatch")
        if overlay_w != original_w or overlay_h != original_h:
            statuses.append("overlay_original_dimension_mismatch")
        if empty:
            statuses.append("empty_mask")
        match_status = ";".join(dict.fromkeys(statuses))

        rows.append(
            {
                "ref": ref,
                "filename": filename,
                "filename_grouped_split": filename,
                "split": row["split"],
                "label": int(row["label"]),
                "stage": int(row["stage"]),
                "ruta_classicdata_RGB": str(roi_path),
                "ruta_original_jpg": str(original_path),
                "ruta_mask_jpg": str(mask_path),
                "ruta_overlay_jpg": str(overlay_path),
                "hash_classicdata_RGB": sha256_file(roi_path),
                "hash_original_jpg": sha256_file(original_path),
                "hash_mask_jpg": sha256_file(mask_path),
                "hash_overlay_jpg": sha256_file(overlay_path),
                "width_classicdata_RGB": roi_w,
                "height_classicdata_RGB": roi_h,
                "width_original_jpg": original_w,
                "height_original_jpg": original_h,
                "width_mask_jpg": mask_w,
                "height_mask_jpg": mask_h,
                "width_overlay_jpg": overlay_w,
                "height_overlay_jpg": overlay_h,
                "mask_area": area,
                "mask_empty": empty,
                "mask_binary_or_rgb": kind,
                "match_status": match_status,
                "notas": "; ".join(notes),
            }
        )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS), crop_matches


def ensure_metric_header(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=METRIC_COLUMNS).to_csv(path, index=False)


def backup_existing(paths: list[Path], reason: str, summary: str) -> Path | None:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = REPO_ROOT / "audit_backups" / timestamp
    manifest_exists = BACKUP_MANIFEST.exists()
    if manifest_exists and BACKUP_MANIFEST not in existing:
        existing.append(BACKUP_MANIFEST)

    records = []
    for original in existing:
        relative = original.relative_to(REPO_ROOT)
        backup_path = backup_root / relative
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, backup_path)
        records.append(
            {
                "fecha_hora": datetime.now().astimezone().isoformat(timespec="seconds"),
                "ruta_original": str(relative),
                "ruta_backup": str(backup_path.relative_to(REPO_ROOT)),
                "tamano": original.stat().st_size,
                "hash_sha256_original": sha256_file(original),
                "motivo_modificacion": reason,
                "archivo_modificado_resultante": str(relative),
                "resumen_cambio": summary,
            }
        )

    BACKUP_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    write_header = not BACKUP_MANIFEST.exists()
    with BACKUP_MANIFEST.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "fecha_hora",
                "ruta_original",
                "ruta_backup",
                "tamano",
                "hash_sha256_original",
                "motivo_modificacion",
                "archivo_modificado_resultante",
                "resumen_cambio",
            ],
        )
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    return backup_root


def metric_row_for_case(
    row: pd.Series,
    crop: CropMatch,
    roi_transform: SpatialTransform,
    mask_transform: SpatialTransform,
    cam: np.ndarray,
    mask: np.ndarray,
    probs: np.ndarray,
    notes: str,
) -> dict[str, Any]:
    original_path, mask_path, _ = segmentation_paths(str(row["ref"]))
    original_w, original_h = image_size(original_path)
    mask_w, mask_h = image_size(mask_path)

    bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = mask_bbox(mask)
    area = int(mask.sum())
    energy_total = float(cam.sum())
    energy_inside = float(cam[mask].sum()) if area else 0.0
    energy_outside = float(cam[~mask].sum())
    mean_inside = float(cam[mask].mean()) if area else 0.0
    mean_outside = float(cam[~mask].mean()) if (~mask).sum() else 0.0
    ratio = float(mean_inside / mean_outside) if mean_outside > 0 else float("nan")

    peak_y, peak_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    argmax_in_mask = bool(mask[peak_y, peak_x])
    peak_distance = point_distance_to_mask(mask, int(peak_x), int(peak_y)) if area else float("nan")
    cam_cx, cam_cy = centroid_weighted(cam)
    mask_cx, mask_cy = centroid_binary(mask)
    if cam_cx is None or mask_cx is None or cam_cy is None or mask_cy is None:
        centroid_distance = float("nan")
    else:
        centroid_distance = float(math.hypot(cam_cx - mask_cx, cam_cy - mask_cy))

    top_metrics: dict[str, float] = {}
    for fraction in TOPK_FRACTIONS:
        top = topk_mask(cam, fraction)
        iou, dice = iou_dice(mask, top)
        pct = int(round(fraction * 100))
        top_metrics[f"top{pct}_iou"] = iou
        top_metrics[f"top{pct}_dice"] = dice

    return {
        "model_key": MODEL_KEY,
        "run_dir": str(RUN_DIR),
        "split": row["split"],
        "ref": str(row["ref"]),
        "filename": str(row["filename"]),
        "mask_source_path": str(mask_path),
        "original_source_path": str(original_path),
        "stage": int(row["stage"]),
        "label": int(row["label"]),
        "pred": int(row["pred"]),
        "prob_class_1": float(probs[1]),
        "correct": bool(row["correct"]),
        "error_type": row["error_type"],
        "target_layer": TARGET_LAYER_NAME,
        "gradcam_class": int(row["pred"]),
        "original_width_px": original_w,
        "original_height_px": original_h,
        "mask_width_px": mask_w,
        "mask_height_px": mask_h,
        "bbox_xmin": bbox_xmin,
        "bbox_ymin": bbox_ymin,
        "bbox_xmax": bbox_xmax,
        "bbox_ymax": bbox_ymax,
        "margin_px": 0,
        "crop_xmin": mask_transform.crop_xmin,
        "crop_ymin": mask_transform.crop_ymin,
        "crop_xmax": mask_transform.crop_xmax,
        "crop_ymax": mask_transform.crop_ymax,
        "crop_width_px": mask_transform.crop_width,
        "crop_height_px": mask_transform.crop_height,
        "pad_left_px": roi_transform.pad_left,
        "pad_top_px": roi_transform.pad_top,
        "pad_right_px": roi_transform.pad_right,
        "pad_bottom_px": roi_transform.pad_bottom,
        "input_width_px": TARGET_SIZE,
        "input_height_px": TARGET_SIZE,
        "mask_area_px": area,
        "cam_energy_total": energy_total,
        "cam_energy_inside_mask": energy_inside,
        "cam_energy_outside_mask": energy_outside,
        "cam_energy_inside_fraction": float(energy_inside / energy_total) if energy_total > 0 else 0.0,
        "cam_mean_inside_mask": mean_inside,
        "cam_mean_outside_mask": mean_outside,
        "cam_inside_outside_ratio": ratio,
        "cam_argmax_in_mask": argmax_in_mask,
        "cam_peak_distance_to_mask_px": peak_distance,
        "cam_centroid_x": cam_cx,
        "cam_centroid_y": cam_cy,
        "mask_centroid_x": mask_cx,
        "mask_centroid_y": mask_cy,
        "centroid_distance_px": centroid_distance,
        "top10_iou": top_metrics["top10_iou"],
        "top20_iou": top_metrics["top20_iou"],
        "top30_iou": top_metrics["top30_iou"],
        "top10_dice": top_metrics["top10_dice"],
        "top20_dice": top_metrics["top20_dice"],
        "top30_dice": top_metrics["top30_dice"],
        "visual_alignment_approved": False,
        "notes": f"{notes}; crop_match_status={crop.status}; crop_match_score={crop.score}; mask_padding_mode=constant_zero",
    }


def save_case_figure(row: pd.Series, image: np.ndarray, cam: np.ndarray, mask: np.ndarray, output_stem: Path) -> list[str]:
    views = [
        ("ROI", image),
        ("ROI + mascara", contour_mask(image, mask)),
        ("ROI + Grad-CAM", overlay_cam(image, cam)),
        ("ROI + Grad-CAM + mascara", contour_mask(overlay_cam(image, cam), mask)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.35), constrained_layout=False)
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.045, top=0.82, wspace=0.025)
    for ax, (title, arr) in zip(axes, views):
        ax.imshow(arr)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(
        f"{row['error_type']} | y={int(row['label'])} pred={int(row['pred'])} | P1={float(row['prob_class_1']):.3f} | {row['ref']}",
        fontsize=8.5,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png = output_stem.with_suffix(".png")
    pdf = output_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=180, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return [str(png), str(pdf)]


def save_gallery(cases: list[tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray]], output_stem: Path) -> list[str]:
    if not cases:
        return []
    fig, axes = plt.subplots(len(cases), 4, figsize=(7.6, 2.15 * len(cases)), constrained_layout=False)
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.018, top=0.982, wspace=0.025, hspace=0.42)
    axes = np.array(axes).reshape(len(cases), 4)
    titles = ["ROI", "ROI + mascara", "ROI + Grad-CAM", "ROI + Grad-CAM + mascara"]
    for row_idx, (row, image, cam, mask) in enumerate(cases):
        views = [image, contour_mask(image, mask), overlay_cam(image, cam), contour_mask(overlay_cam(image, cam), mask)]
        for col_idx, arr in enumerate(views):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=8)
        axes[row_idx, 0].text(
            0.0,
            -0.10,
            f"{row['error_type']} | y={int(row['label'])} pred={int(row['pred'])} | P1={float(row['prob_class_1']):.3f} | {str(row['ref'])[:36]}",
            transform=axes[row_idx, 0].transAxes,
            fontsize=7.2,
            va="top",
            clip_on=False,
        )
    gallery_kind = "final" if "final" in output_stem.name else "preliminares"
    fig.suptitle(f"densenet0: {gallery_kind} Grad-CAM alineado a mascara irregular", fontsize=10)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png = output_stem.with_suffix(".png")
    pdf = output_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=180, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return [str(png), str(pdf)]


def generate_cases(selected: pd.DataFrame, crop_matches: dict[str, CropMatch], output_subdir: str) -> tuple[pd.DataFrame, list[str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    gradcam = GradCAM(model, model.densenet.features.denseblock4)
    rows: list[dict[str, Any]] = []
    figures: list[str] = []
    gallery_cases: list[tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray]] = []
    manifest = load_grouped_manifest(OFFICIAL_SPLIT).set_index("ref")

    try:
        for _, row in selected.iterrows():
            ref = str(row["ref"])
            split_row = manifest.loc[ref]
            roi_path = resolve_roi_path(split_row)
            original_path, mask_path, _ = segmentation_paths(ref)
            crop = crop_matches.get(ref) or locate_roi_in_original(roi_path, original_path)
            if crop.status not in {"ok_crop_match", "low_crop_match"}:
                continue

            image, roi_transform = contrast_pad_resize_image(roi_path, TARGET_SIZE)
            mask, mask_transform = transform_mask(mask_path, crop, TARGET_SIZE)
            tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            pred_class = int(row["pred"])
            cam, probs = gradcam(tensor, class_idx=pred_class)

            metric_row = metric_row_for_case(
                row,
                crop,
                roi_transform,
                mask_transform,
                cam,
                mask,
                probs,
                notes=(
                    f"target_layer={TARGET_LAYER_NAME}; gradcam_class_policy={GRADCAM_CLASS_POLICY}; "
                    f"heatmap_normalization={HEATMAP_NORMALIZATION}; topk=10/20/30; overlay_alpha={OVERLAY_ALPHA}; "
                    "historical_roi_crop_recovered_by_template_matching; no_mask_bbox_margin"
                ),
            )
            rows.append(metric_row)
            safe_ref = ref.replace("/", "_").replace(".", "_")
            stem = FIGURES_DIR / output_subdir / f"{MODEL_KEY}_{safe_ref}_mask_gradcam"
            figures.extend(save_case_figure(row, image, cam, mask, stem))
            gallery_cases.append((row, image, cam, mask))
    finally:
        gradcam.close()

    figures.extend(save_gallery(gallery_cases, FIGURES_DIR / output_subdir / f"{MODEL_KEY}_mask_gradcam_{output_subdir}_gallery"))
    return pd.DataFrame(rows, columns=METRIC_COLUMNS), figures


def write_fixed_config(preliminary_refs: list[str]) -> Path:
    config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "frozen_before_final_batch_pending_visual_approval",
        "model_key": MODEL_KEY,
        "model_label": MODEL_LABEL,
        "run_dir": str(RUN_DIR),
        "official_split": str(OFFICIAL_SPLIT),
        "segmentation_root": str(SEGMENTATION_ROOT),
        "target_size": TARGET_SIZE,
        "spatial_preprocessing_image": "classicdata_RGB ROI -> PIL contrast 1.5 -> square replicate padding -> Lanczos resize 128 -> [0,1]",
        "spatial_preprocessing_mask": "recover historical ROI crop in original by template matching -> crop mask -> same square padding dimensions with background zero -> nearest-neighbor resize 128 -> binarize",
        "target_layer": TARGET_LAYER_NAME,
        "gradcam_class_policy": GRADCAM_CLASS_POLICY,
        "heatmap_normalization": HEATMAP_NORMALIZATION,
        "topk_iou_dice": [10, 20, 30],
        "mask_bbox_margin_px": 0,
        "overlay_alpha": OVERLAY_ALPHA,
        "crop_match_ok_threshold": CROP_MATCH_OK_THRESHOLD,
        "preliminary_refs": preliminary_refs,
        "anti_leakage": (
            "Grad-CAM vs mask metrics are post-hoc diagnostics only and are not used to choose model, checkpoint, "
            "target layer, target class, ROI margin, top-k, normalization, hyperparameters, or training decisions."
        ),
    }
    path = DIAGNOSTICS_DIR / "mask_gradcam_fixed_config_pre_final.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_report_stub(preliminary_metrics: pd.DataFrame, figures: list[str]) -> Path:
    path = AUDIT_DIR / "21_gradcam_mascaras_irregulares.md"
    if preliminary_metrics.empty:
        metrics_text = "No se generaron metricas preliminares validas."
    else:
        frac = preliminary_metrics["cam_energy_inside_fraction"].astype(float)
        metrics_text = (
            f"Ejemplos preliminares generados: {len(preliminary_metrics)}. "
            f"Fraccion de energia dentro de mascara, rango preliminar: {frac.min():.3f}-{frac.max():.3f}. "
            "Estos valores no se usan para ajustar ninguna decision."
        )
    figure_lines = "\n".join(f"- `{Path(item).relative_to(REPO_ROOT)}`" for item in figures)
    text = f"""# Grad-CAM con mascaras irregulares

Fecha: {datetime.now().astimezone().isoformat(timespec="seconds")}.

## Estado

Se deja preparado el protocolo y los ejemplos preliminares para aprobacion visual antes del lote final. El lote final TN/TP/FP/FN, errores confiados e inciertos no debe generarse hasta aprobar esta alineacion.

## Metodo fijado antes del lote final

- Benchmark: `densenet0` grouped split v1.
- Split oficial: `data_splits/grouped_split_20260523_161200.csv`.
- Checkpoint: `results_grouped_split/20260524_135032_densenet0_full_cpu/model_state.pt`.
- Capa Grad-CAM: `{TARGET_LAYER_NAME}`.
- Clase Grad-CAM: clase predicha, siguiendo el diagnostico post-hoc previo.
- Normalizacion heatmap: ReLU y min-max por caso antes del resize bicubico a 128x128.
- Top-k para IoU/Dice: 10%, 20% y 30%.
- Margen bbox de mascara: 0 px; no se deriva una ROI nueva desde la mascara. Se recupera el crop historico de `classicdata_RGB` dentro del original por template matching.
- Alpha overlay: {OVERLAY_ALPHA}.
- Preprocesado espacial de imagen: ROI historica, contraste 1.5, padding replicado a cuadrado y resize Lanczos a 128.
- Preprocesado espacial de mascara: mismo crop historico recuperado en el original, padding con fondo cero usando las mismas dimensiones, resize nearest-neighbor y binarizacion posterior.

## Controles anti-leakage

Las mascaras y las metricas Grad-CAM vs mascara son diagnostico post-hoc. No se usan para elegir modelo, checkpoint, capa, clase objetivo, margen ROI, top-k, normalizacion, hiperparametros ni decisiones de entrenamiento. No se reconstruye el split agrupado y no se modifican datos crudos, notebooks historicos ni recortes existentes.

## Preliminares

{metrics_text}

Figuras preliminares:

{figure_lines}

## Limitaciones

La alineacion depende de recuperar el crop historico ROI-original por template matching. Los casos con baja confianza de correspondencia quedan marcados en el manifest y no deben interpretarse como alineacion aprobada. La mascara irregular mide solapamiento espacial de activacion, no causalidad ni suficiencia clinica.

## Lectura principal

Pendiente de aprobacion visual y de generacion del lote final.
"""
    path.write_text(text, encoding="utf-8")
    return path


def summarize_manifest(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(df)),
        "ok_crop_match": int(df["match_status"].str.contains("ok_crop_match", regex=False).sum()),
        "low_crop_match": int(df["match_status"].str.contains("low_crop_match", regex=False).sum()),
        "failed_crop_match": int(df["match_status"].str.contains("failed_crop_match", regex=False).sum()),
        "missing_mask": int(df["match_status"].str.contains("missing_mask", regex=False).sum()),
        "empty_mask": int(df["match_status"].str.contains("empty_mask", regex=False).sum()),
    }


def run(args: argparse.Namespace) -> int:
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mode = args.mode

    outputs_to_backup = [DIAGNOSTICS_DIR / "mask_source_manifest.csv"]
    outputs_to_backup.append(DIAGNOSTICS_DIR / f"mask_gradcam_{mode}_run_summary.json")
    if mode == "final":
        outputs_to_backup.extend(
            [
                DIAGNOSTICS_DIR / "mask_gradcam_alignment_metrics.csv",
                DIAGNOSTICS_DIR / "mask_gradcam_final_cases.csv",
            ]
        )
        outputs_to_backup.extend(path for path in (FIGURES_DIR / "final").glob("*") if path.is_file())
    if mode == "preliminary":
        outputs_to_backup.extend(
            [
                DIAGNOSTICS_DIR / "mask_gradcam_alignment_metrics_preliminary.csv",
                DIAGNOSTICS_DIR / "mask_gradcam_preliminary_cases.csv",
                DIAGNOSTICS_DIR / "mask_gradcam_fixed_config_pre_final.json",
                AUDIT_DIR / "21_gradcam_mascaras_irregulares.md",
            ]
        )
        outputs_to_backup.extend(path for path in (FIGURES_DIR / "preliminary").glob("*") if path.is_file())

    backup_root = backup_existing(
        outputs_to_backup,
        reason="Actualizar auditoria Grad-CAM con mascaras irregulares",
        summary="Se regeneran manifest de mascaras y artefactos preliminares de alineacion sin tocar datos crudos",
    )
    if backup_root:
        print(f"Backups written to: {backup_root.relative_to(REPO_ROOT)}")

    manifest_df, crop_matches = create_manifest()
    manifest_path = DIAGNOSTICS_DIR / "mask_source_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    metric_path = DIAGNOSTICS_DIR / "mask_gradcam_alignment_metrics.csv"
    ensure_metric_header(metric_path)

    pred_df = pd.read_csv(PREDICTIONS_ALL)
    selected: pd.DataFrame
    metrics_df: pd.DataFrame
    figures: list[str]
    if mode == "manifest":
        selected = pd.DataFrame()
        metrics_df = pd.DataFrame(columns=METRIC_COLUMNS)
        figures = []
    elif mode == "preliminary":
        selected = select_preliminary_cases(pred_df, args.preliminary_n)
        selected.to_csv(DIAGNOSTICS_DIR / "mask_gradcam_preliminary_cases.csv", index=False)
        write_fixed_config(selected["ref"].astype(str).tolist())
        metrics_df, figures = generate_cases(selected, crop_matches, "preliminary")
        metrics_df.to_csv(DIAGNOSTICS_DIR / "mask_gradcam_alignment_metrics_preliminary.csv", index=False)
        write_report_stub(metrics_df, figures)
    elif mode == "final":
        selected = select_final_cases(pred_df)
        selected.to_csv(DIAGNOSTICS_DIR / "mask_gradcam_final_cases.csv", index=False)
        metrics_df, figures = generate_cases(selected, crop_matches, "final")
        metrics_df.to_csv(metric_path, index=False)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    summary = {
        "mode": mode,
        "manifest": str(manifest_path.relative_to(REPO_ROOT)),
        "metric_path": str(metric_path.relative_to(REPO_ROOT)),
        "manifest_summary": summarize_manifest(manifest_df),
        "selected_refs": selected["ref"].astype(str).tolist() if not selected.empty else [],
        "metrics_rows": int(len(metrics_df)),
        "figures": [str(Path(item).relative_to(REPO_ROOT)) for item in figures],
    }
    summary_path = DIAGNOSTICS_DIR / f"mask_gradcam_{mode}_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["manifest", "preliminary", "final"], default="preliminary")
    parser.add_argument("--preliminary-n", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
