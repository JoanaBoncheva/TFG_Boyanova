"""Create limited QC figures for segmentation image/mask manifests.

The script reads the derived CSV manifest and writes a small, bounded set of
figures: selected image/mask/overlay examples plus compact size and mask-area
distributions. It does not generate mass exports by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "auditoria" / "figures_external_segmentation_qc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-dataset", default="principal_segmentation_resultados")
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def eligible_rows(rows: list[dict[str, str]], source_dataset: str) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row.get("source_dataset") == source_dataset
        and row.get("image_exists") == "True"
        and row.get("mask_exists") == "True"
        and not row.get("image_read_error")
        and not row.get("mask_read_error")
        and row.get("mask_empty") != "True"
    ]


def read_pair(row: dict[str, str], image_size: int) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(row["image_path"]) as image:
        image = ImageOps.exif_transpose(image).convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        image_arr = np.asarray(image, dtype=np.float32) / 255.0
    with Image.open(row["mask_path"]) as mask:
        mask = ImageOps.exif_transpose(mask).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
        mask_arr = np.asarray(mask) > 10
    return image_arr, mask_arr


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    color = np.zeros_like(out)
    color[:, :, 0] = 1.0
    color[:, :, 1] = 0.75
    out[mask] = 0.55 * out[mask] + 0.45 * color[mask]
    return np.clip(out, 0, 1)


def save_case_grid(rows: list[dict[str, str]], output_dir: Path, image_size: int) -> Path | None:
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.4, max(2.1, 2.05 * len(rows))))
    axes = np.asarray(axes).reshape(len(rows), 3)
    for idx, row in enumerate(rows):
        image, mask = read_pair(row, image_size)
        views = [image, mask.astype(float), overlay(image, mask)]
        titles = ["imagen", "mascara", "overlay"]
        for col, (view, title) in enumerate(zip(views, titles, strict=True)):
            ax = axes[idx, col]
            cmap = "gray" if col == 1 else None
            ax.imshow(view, cmap=cmap, vmin=0, vmax=1)
            ax.axis("off")
            if idx == 0:
                ax.set_title(title, fontsize=9)
        axes[idx, 0].text(
            0.0,
            -0.08,
            f"{row.get('split', '')} | y={row.get('label', '')} | {str(row.get('case_id', ''))[:42]}",
            transform=axes[idx, 0].transAxes,
            fontsize=7.3,
            va="top",
        )
    fig.suptitle("QC segmentacion: imagen, mascara y overlay", fontsize=11)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "qc_image_mask_overlay_cases.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_size_distribution(rows: list[dict[str, str]], output_dir: Path) -> Path | None:
    widths = [int(float(row["image_width"])) for row in rows if row.get("image_width")]
    heights = [int(float(row["image_height"])) for row in rows if row.get("image_height")]
    if not widths or not heights:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(widths, heights, s=16, alpha=0.65)
    ax.set_xlabel("ancho px")
    ax.set_ylabel("alto px")
    ax.set_title("Distribucion de tamanos de imagen")
    ax.grid(True, alpha=0.25)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "qc_image_size_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_mask_area_distribution(rows: list[dict[str, str]], output_dir: Path) -> Path | None:
    areas = [float(row["mask_area_fraction"]) for row in rows if row.get("mask_area_fraction")]
    if not areas:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.hist(areas, bins=min(30, max(5, len(areas) // 8)), color="#0072B2", alpha=0.75)
    ax.set_xlabel("fraccion de area de mascara")
    ax.set_ylabel("casos")
    ax.set_title("Distribucion de area de mascara")
    ax.grid(True, axis="y", alpha=0.25)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "qc_mask_area_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_selected(rows: list[dict[str, str]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "qc_selected_cases.csv"
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    args = parse_args()
    rows = eligible_rows(load_manifest(args.manifest), args.source_dataset)
    rng = random.Random(args.seed)
    selected = rows.copy()
    rng.shuffle(selected)
    selected = sorted(selected[: max(0, args.max_cases)], key=lambda row: (row.get("split", ""), row.get("case_id", "")))

    figure_paths = []
    for path in [
        save_case_grid(selected, args.output_dir, args.image_size),
        save_size_distribution(rows, args.output_dir),
        save_mask_area_distribution(rows, args.output_dir),
    ]:
        if path is not None:
            figure_paths.append(str(path))
    selected_path = write_selected(selected, args.output_dir)
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "manifest": str(args.manifest),
        "source_dataset": args.source_dataset,
        "eligible_rows": len(rows),
        "selected_cases": len(selected),
        "seed": args.seed,
        "figures": figure_paths,
        "selected_cases_csv": str(selected_path),
        "bounded_output": "No mass export; max cases controlled by --max-cases.",
    }
    summary_path = args.output_dir / "qc_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
