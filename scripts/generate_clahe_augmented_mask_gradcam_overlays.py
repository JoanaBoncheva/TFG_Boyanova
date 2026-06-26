"""Generate CLAHE Grad-CAM overlays with original irregular lesion masks for aug suite.

This is a post-hoc audit script. It reads model states and selected Grad-CAM
cases from the existing Colab zips, aligns the original irregular mask to the
same padding/resize/CLAHE space as the model input, and saves small figures plus a
CSV of overlap diagnostics. It does not train, tune, select models, or modify
source images.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest  # noqa: E402
from scripts.optuna_grouped_densenet_clahe_aug import _load_image_from_path_clahe  # noqa: E402
import scripts.generate_mask_gradcam_audit as mask_gradcam_audit  # noqa: E402
from scripts.generate_mask_gradcam_audit import (  # noqa: E402
    GradCAM,
    DenseNet121OptunaNoDownload,
    centroid_binary,
    centroid_weighted,
    contour_mask,
    iou_dice,
    locate_roi_in_original,
    overlay_cam,
    point_distance_to_mask,
    resolve_roi_path,
    segmentation_paths,
    topk_mask,
    transform_mask,
)


DEFAULT_SUITE_ZIP = REPO_ROOT / "training_augmentedcolab" / "final_grouped_densenet_aug-20260602T134009Z-3-001.zip"
DEFAULT_ANALYSIS_ZIP = REPO_ROOT / "training_augmentedcolab" / "final_grouped_densenet_aug_analysis-20260602T134013Z-3-001.zip"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "auditoria" / "figures_clahe_aug_final" / "mask_gradcam"
DEFAULT_DIAGNOSTICS_DIR = REPO_ROOT / "docs" / "auditoria" / "diagnostics_clahe_aug_final" / "mask_gradcam"
OFFICIAL_SPLIT = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"

TARGET_SIZE = 128
TARGET_LAYER = "densenet.features.denseblock4"
GRADCAM_CLASS_POLICY = "predicted_class"
OVERLAY_ALPHA_NOTE = "overlay alpha inherited from generate_mask_gradcam_audit.OVERLAY_ALPHA"

STRATEGIES: tuple[tuple[str, str], ...] = (
    ("no_aug", "Sin augmentacion"),
    ("online_aug", "Augmentacion online"),
    ("offline_classic_aug", "Augmentacion offline clasica"),
    ("offline_minority_balance_aug", "Balanceo minoritario offline"),
)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, bool):
        return bool(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _find_member(zf: zipfile.ZipFile, strategy: str, filename: str) -> str:
    suffix = f"_{strategy}/{filename}"
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} for {strategy}, found {len(matches)}")
    return matches[0]


def _read_csv_member(zf: zipfile.ZipFile, member: str) -> pd.DataFrame:
    with zf.open(member) as fh:
        return pd.read_csv(io.BytesIO(fh.read()))


def _read_json_member(zf: zipfile.ZipFile, member: str) -> dict[str, Any]:
    with zf.open(member) as fh:
        return json.loads(fh.read().decode("utf-8"))


def _read_torch_member(zf: zipfile.ZipFile, member: str) -> dict[str, torch.Tensor]:
    with zf.open(member) as fh:
        payload = io.BytesIO(fh.read())
    state = torch.load(payload, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    return state


def _selected_cases_member(strategy: str) -> str:
    return (
        "final_grouped_densenet_aug_analysis/20260601_grouped_densenet_aug_final_200e_analysis/"
        f"diagnostics/{strategy}_gradcam_selected_cases.csv"
    )


def _safe_ref(ref: str) -> str:
    return (
        ref.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "_")
    )


def load_model_from_zip(zf: zipfile.ZipFile, strategy: str, device: torch.device) -> DenseNet121OptunaNoDownload:
    config_member = _find_member(zf, strategy, "config.json")
    state_member = _find_member(zf, strategy, "model_state.pt")
    config = _read_json_member(zf, config_member)
    model_config = config.get("model_config", {})
    params = config.get("params_effective", {})
    dropout = float(model_config.get("dropout_rate", params.get("dropout_rate")))
    model = DenseNet121OptunaNoDownload(
        num_classes=2,
        dropout_rate=dropout,
        unfreeze_blocks=int(model_config.get("unfreeze_blocks", 0)),
    )
    model.load_state_dict(_read_torch_member(zf, state_member))
    model.to(device)
    model.eval()
    return model


def load_selected_cases(
    analysis_zip: Path,
    suite_zip: Path,
    strategy: str,
    max_cases: int,
) -> pd.DataFrame:
    if analysis_zip.exists():
        with zipfile.ZipFile(analysis_zip) as zf:
            member = _selected_cases_member(strategy)
            if member in zf.namelist():
                return _read_csv_member(zf, member).head(max_cases).copy()

    with zipfile.ZipFile(suite_zip) as zf:
        pred_member = _find_member(zf, strategy, "predictions_test.csv")
        df = _read_csv_member(zf, pred_member)
    df["confidence"] = df[["prob_class_0", "prob_class_1"]].max(axis=1)
    pieces = []
    for kind in ["TN", "TP", "FP", "FN"]:
        subset = df[df["error_type"].eq(kind)].sort_values(["confidence", "ref"], ascending=[False, True]).head(2)
        pieces.append(subset)
    pieces.append(df.sort_values(["margin_from_0_5", "ref"], ascending=[True, True]).head(2))
    return pd.concat(pieces, ignore_index=True).drop_duplicates("ref").head(max_cases).copy()


def metric_row(
    *,
    strategy: str,
    label: str,
    row: pd.Series,
    cam: np.ndarray,
    mask: np.ndarray,
    crop_status: str,
    crop_score: float | None,
    figure_path: Path,
) -> dict[str, Any]:
    area = int(mask.sum())
    energy_total = float(cam.sum())
    energy_inside = float(cam[mask].sum()) if area else 0.0
    energy_outside = float(cam[~mask].sum())
    mean_inside = float(cam[mask].mean()) if area else 0.0
    mean_outside = float(cam[~mask].mean()) if int((~mask).sum()) else 0.0
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    cam_cx, cam_cy = centroid_weighted(cam)
    mask_cx, mask_cy = centroid_binary(mask)
    centroid_distance = (
        float(math.hypot(cam_cx - mask_cx, cam_cy - mask_cy))
        if cam_cx is not None and cam_cy is not None and mask_cx is not None and mask_cy is not None
        else float("nan")
    )
    top20 = topk_mask(cam, 0.20)
    top20_iou, top20_dice = iou_dice(mask, top20)
    return {
        "model_key": strategy,
        "model_label": label,
        "ref": str(row["ref"]),
        "filename": str(row["filename"]),
        "split": str(row.get("split_eval", row.get("split", "test"))),
        "label": int(row["label"]),
        "pred": int(row["pred"]),
        "prob_class_1": float(row["prob_class_1"]),
        "error_type": str(row["error_type"]),
        "target_layer": TARGET_LAYER,
        "gradcam_class": int(row["pred"]),
        "mask_area_px_128": area,
        "cam_energy_inside_fraction": float(energy_inside / energy_total) if energy_total > 0 else 0.0,
        "cam_mean_inside_mask": mean_inside,
        "cam_mean_outside_mask": mean_outside,
        "cam_argmax_in_mask": bool(mask[peak_y, peak_x]) if area else False,
        "cam_peak_distance_to_mask_px": point_distance_to_mask(mask, int(peak_x), int(peak_y)) if area else float("nan"),
        "centroid_distance_px": centroid_distance,
        "top20_iou": top20_iou,
        "top20_dice": top20_dice,
        "crop_match_status": crop_status,
        "crop_match_score": crop_score,
        "figure_path": _display_path(figure_path),
        "notes": (
            "posthoc_only; mask aligned by historical ROI template matching; "
            "ROI input uses RGB contrast 1.5, replicate padding, Lanczos4 resize, then LAB-L CLAHE; "
            "mask transformed with nearest-neighbor after crop/pad/resize; "
            f"{OVERLAY_ALPHA_NOTE}"
        ),
    }


def save_case_figure(
    *,
    strategy: str,
    label: str,
    row: pd.Series,
    image: np.ndarray,
    cam: np.ndarray,
    mask: np.ndarray,
    output_stem: Path,
) -> list[Path]:
    views = [
        ("ROI", image),
        ("ROI + mascara irregular", contour_mask(image, mask)),
        ("ROI + Grad-CAM", overlay_cam(image, cam)),
        ("ROI + Grad-CAM + mascara", contour_mask(overlay_cam(image, cam), mask)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.7, 2.35), constrained_layout=False)
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.045, top=0.80, wspace=0.025)
    for ax, (title, arr) in zip(axes, views):
        ax.imshow(arr)
        ax.set_title(title, fontsize=7.8)
        ax.axis("off")
    fig.suptitle(
        f"{label} | {row['error_type']} | y={int(row['label'])} pred={int(row['pred'])} "
        f"| P1={float(row['prob_class_1']):.3f} | {row['ref']}",
        fontsize=8.2,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png = output_stem.with_suffix(".png")
    pdf = output_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=190, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return [png, pdf]


def save_gallery(strategy: str, label: str, cases: list[tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray]], output_stem: Path) -> list[Path]:
    if not cases:
        return []
    fig, axes = plt.subplots(len(cases), 4, figsize=(7.8, 2.1 * len(cases)), constrained_layout=False)
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.018, top=0.968, wspace=0.025, hspace=0.46)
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
            -0.12,
            f"{row['error_type']} | y={int(row['label'])} pred={int(row['pred'])} | "
            f"P1={float(row['prob_class_1']):.3f} | {str(row['ref'])[:38]}",
            transform=axes[row_idx, 0].transAxes,
            fontsize=7.1,
            va="top",
            clip_on=False,
        )
    fig.suptitle(f"{label}: Grad-CAM post-hoc con contorno de mascara irregular", fontsize=10)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png = output_stem.with_suffix(".png")
    pdf = output_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=190, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return [png, pdf]


def generate_for_strategy(
    *,
    suite_zf: zipfile.ZipFile,
    analysis_zip: Path,
    suite_zip: Path,
    manifest: pd.DataFrame,
    strategy: str,
    label: str,
    max_cases: int,
    output_dir: Path,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected = load_selected_cases(analysis_zip, suite_zip, strategy, max_cases=max_cases)
    manifest_by_ref = manifest.set_index("ref")
    model = load_model_from_zip(suite_zf, strategy, device)
    gradcam = GradCAM(model, model.densenet.features.denseblock4)
    rows: list[dict[str, Any]] = []
    figure_rows: list[dict[str, Any]] = []
    gallery_cases: list[tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray]] = []

    try:
        for _, row in selected.iterrows():
            ref = str(row["ref"])
            if ref not in manifest_by_ref.index:
                figure_rows.append({"model_key": strategy, "ref": ref, "status": "missing_ref_in_manifest"})
                continue
            split_row = manifest_by_ref.loc[ref]
            roi_path = resolve_roi_path(split_row)
            original_path, mask_path, _ = segmentation_paths(ref)
            crop = locate_roi_in_original(roi_path, original_path)
            if crop.status not in {"ok_crop_match", "low_crop_match"}:
                figure_rows.append({"model_key": strategy, "ref": ref, "status": crop.status})
                continue

            image = _load_image_from_path_clahe(roi_path, TARGET_SIZE)
            mask, _mask_transform = transform_mask(mask_path, crop, TARGET_SIZE)
            tensor = torch.tensor(image[None, ...], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            cam, _probs = gradcam(tensor, class_idx=int(row["pred"]))

            stem = output_dir / strategy / f"{strategy}_{_safe_ref(ref)}_mask_gradcam"
            saved = save_case_figure(strategy=strategy, label=label, row=row, image=image, cam=cam, mask=mask, output_stem=stem)
            rows.append(
                metric_row(
                    strategy=strategy,
                    label=label,
                    row=row,
                    cam=cam,
                    mask=mask,
                    crop_status=crop.status,
                    crop_score=crop.score,
                    figure_path=saved[0],
                )
            )
            for path in saved:
                figure_rows.append(
                    {
                        "model_key": strategy,
                        "model_label": label,
                        "ref": ref,
                        "figure_path": _display_path(path),
                        "status": "generated",
                    }
                )
            gallery_cases.append((row, image, cam, mask))
    finally:
        gradcam.close()

    gallery_paths = save_gallery(strategy, label, gallery_cases, output_dir / strategy / f"{strategy}_mask_gradcam_gallery")
    for path in gallery_paths:
        figure_rows.append(
            {
                "model_key": strategy,
                "model_label": label,
                "ref": "__gallery__",
                "figure_path": _display_path(path),
                "status": "generated",
            }
        )
    return rows, figure_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-zip", type=Path, default=DEFAULT_SUITE_ZIP)
    parser.add_argument("--analysis-zip", type=Path, default=DEFAULT_ANALYSIS_ZIP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_DIAGNOSTICS_DIR)
    parser.add_argument(
        "--segmentation-root",
        type=Path,
        default=mask_gradcam_audit.SEGMENTATION_ROOT,
        help="Root with <ref>/original.jpg, mask.jpg and overlay.jpg for irregular masks.",
    )
    parser.add_argument("--max-cases-per-strategy", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.suite_zip.exists():
        raise FileNotFoundError(args.suite_zip)
    if not args.analysis_zip.exists():
        raise FileNotFoundError(args.analysis_zip)
    if not args.segmentation_root.exists():
        raise FileNotFoundError(args.segmentation_root)
    mask_gradcam_audit.SEGMENTATION_ROOT = args.segmentation_root
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.diagnostics_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    manifest = load_grouped_manifest(OFFICIAL_SPLIT)
    all_rows: list[dict[str, Any]] = []
    figure_rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(args.suite_zip) as suite_zf:
        for strategy, label in STRATEGIES:
            rows, figs = generate_for_strategy(
                suite_zf=suite_zf,
                analysis_zip=args.analysis_zip,
                suite_zip=args.suite_zip,
                manifest=manifest,
                strategy=strategy,
                label=label,
                max_cases=args.max_cases_per_strategy,
                output_dir=args.output_dir,
                device=device,
            )
            all_rows.extend(rows)
            figure_rows.extend(figs)

    metrics_path = args.diagnostics_dir / "mask_gradcam_alignment_metrics_clahe.csv"
    manifest_path = args.diagnostics_dir / "mask_gradcam_figures_manifest_clahe.csv"
    summary_path = args.diagnostics_dir / "mask_gradcam_summary_clahe.json"
    pd.DataFrame(all_rows).to_csv(metrics_path, index=False)
    pd.DataFrame(figure_rows).to_csv(manifest_path, index=False)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "suite_zip": str(args.suite_zip),
        "analysis_zip": str(args.analysis_zip),
        "output_dir": str(args.output_dir),
        "diagnostics_dir": str(args.diagnostics_dir),
        "segmentation_root": str(args.segmentation_root),
        "target_layer": TARGET_LAYER,
        "gradcam_class_policy": GRADCAM_CLASS_POLICY,
        "apply_clahe": True,
        "preprocessing": "RGB contrast 1.5 -> replicate square padding -> Lanczos4 resize -> LAB-L CLAHE; mask nearest-neighbor",
        "target_size": TARGET_SIZE,
        "device": str(device),
        "strategies": [key for key, _ in STRATEGIES],
        "rows_generated": len(all_rows),
        "figures_generated": int(pd.DataFrame(figure_rows)["status"].eq("generated").sum()) if figure_rows else 0,
        "methodological_note": (
            "Post-hoc descriptive Grad-CAM with original irregular mask contour. "
            "These figures are not used for model selection, threshold selection, or test-time tuning."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=_json_default))


if __name__ == "__main__":
    main()

