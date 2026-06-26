"""Audit the external malignant_lesions_foraug dataset without training.

This script is intentionally analysis-only:

- it does not mix datasets;
- it does not train models or run Optuna;
- it does not recreate the official grouped split;
- it reads the external image directory in place;
- it writes derived diagnostics under docs/auditoria/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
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
from PIL import Image, ImageDraw, ImageFile, ImageOps


ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_ROOT = Path("/home/boyanova/joana/servidor/Datos/malignant_lesions_foraug")
EXTERNAL_SOURCE_URL = "https://data.mendeley.com/datasets/mhjyrn35p4/2"
EXTERNAL_SOURCE_DOI = "10.17632/mhjyrn35p4.2"
EXTERNAL_SOURCE_LICENSE = "CC BY 4.0"
EXTERNAL_SOURCE_SECTION = "original_data / malignant lesions"
CLASSIC_ROOT = REPO_ROOT / "parteclasica" / "classicdata_RGB"
SPLIT_PATH = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"

DIAG_DIR = REPO_ROOT / "docs" / "auditoria" / "diagnostics_external_dataset"
FIG_DIR = REPO_ROOT / "docs" / "auditoria" / "figures_external_dataset_audit"
BACKUP_MANIFEST = REPO_ROOT / "docs" / "auditoria" / "MANIFEST_BACKUPS.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SAMPLE_SEED = 20260531
PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#000000",
}


@dataclass
class BackupRecord:
    fecha_hora: str
    ruta_original: str
    ruta_backup: str
    tamano: int
    hash_sha256_original: str
    motivo_modificacion: str
    archivo_modificado_resultante: str
    resumen_cambio: str


class BackupManager:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.started = datetime.now().astimezone()
        self.timestamp = self.started.strftime("%Y%m%d_%H%M%S")
        self.iso_timestamp = self.started.isoformat(timespec="seconds")
        self.backup_root = repo_root / "audit_backups" / self.timestamp
        self.records: list[BackupRecord] = []

    def sha256_file(self, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest().upper()

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.repo_root))

    def backup_if_exists(self, path: Path, *, motivo: str, resumen: str) -> None:
        if not path.exists():
            return
        rel_path = path.relative_to(self.repo_root)
        backup_path = self.backup_root / rel_path
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_path)
        self.records.append(
            BackupRecord(
                fecha_hora=self.iso_timestamp,
                ruta_original=str(rel_path),
                ruta_backup=str(backup_path.relative_to(self.repo_root)),
                tamano=path.stat().st_size,
                hash_sha256_original=self.sha256_file(path),
                motivo_modificacion=motivo,
                archivo_modificado_resultante=str(rel_path),
                resumen_cambio=resumen,
            )
        )

    def append_manifest_if_needed(self) -> None:
        if not self.records:
            return
        manifest_record: BackupRecord | None = None
        if BACKUP_MANIFEST.exists():
            rel_path = BACKUP_MANIFEST.relative_to(self.repo_root)
            backup_path = self.backup_root / rel_path
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BACKUP_MANIFEST, backup_path)
            manifest_record = BackupRecord(
                fecha_hora=self.iso_timestamp,
                ruta_original=str(rel_path),
                ruta_backup=str(backup_path.relative_to(self.repo_root)),
                tamano=BACKUP_MANIFEST.stat().st_size,
                hash_sha256_original=self.sha256_file(BACKUP_MANIFEST),
                motivo_modificacion="Registrar backups antes de regenerar auditoria de dataset externo",
                archivo_modificado_resultante=str(rel_path),
                resumen_cambio="Se registraron backups de entregables existentes y del propio manifiesto",
            )

        rows = self.records.copy()
        if manifest_record is not None:
            rows.append(manifest_record)

        BACKUP_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        file_exists = BACKUP_MANIFEST.exists()
        with BACKUP_MANIFEST.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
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
            if not file_exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(row.__dict__)


def natural_key(path: Path) -> list[Any]:
    parts: list[Any] = []
    token = ""
    for char in path.name:
        if char.isdigit():
            token += char
        else:
            if token:
                parts.append(int(token))
                token = ""
            parts.append(char.lower())
    if token:
        parts.append(int(token))
    return parts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_paths(root: Path) -> list[Path]:
    return sorted(
        [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=natural_key,
    )


def open_image(path: Path) -> tuple[Image.Image, str]:
    img = Image.open(path)
    mode = img.mode
    img = ImageOps.exif_transpose(img)
    return img, mode


def resize_for_stats(rgb: np.ndarray, max_dim: int = 384) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return rgb


def bits_to_hex(bits: np.ndarray) -> str:
    value = 0
    for bit in bits.astype(bool).flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def dhash_from_rgb(rgb: np.ndarray) -> str:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    return bits_to_hex(bits)


def phash_from_rgb(rgb: np.ndarray) -> str:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].copy()
    coeffs = low.flatten()
    median = np.median(coeffs[1:])
    bits = coeffs > median
    return bits_to_hex(bits)


def hamming_hex(a: str, b: str) -> int:
    return int(a, 16).__xor__(int(b, 16)).bit_count()


def compute_features(path: Path, dataset: str, metadata: dict[str, Any]) -> dict[str, Any]:
    stat = path.stat()
    row: dict[str, Any] = {
        "dataset": dataset,
        "ruta": str(path),
        "relative_path": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "sha256": sha256_file(path),
        "bytes": int(stat.st_size),
        "ancho": np.nan,
        "alto": np.nan,
        "ratio": np.nan,
        "modo_color": "",
        "clase_asumida": metadata.get("clase_asumida", ""),
        "origen_procedencia_conocida": metadata.get("origen_procedencia_conocida", ""),
        "notas": metadata.get("notas", ""),
        "split": metadata.get("split", ""),
        "label": metadata.get("label", ""),
        "stage": metadata.get("stage", ""),
        "group_id": metadata.get("group_id", ""),
        "dhash": "",
        "phash": "",
        "megapixels": np.nan,
        "rgb_mean_r": np.nan,
        "rgb_mean_g": np.nan,
        "rgb_mean_b": np.nan,
        "rgb_std_r": np.nan,
        "rgb_std_g": np.nan,
        "rgb_std_b": np.nan,
        "lab_mean_l": np.nan,
        "lab_mean_a": np.nan,
        "lab_mean_b": np.nan,
        "lab_std_l": np.nan,
        "lab_std_a": np.nan,
        "lab_std_b": np.nan,
        "hsv_s_mean": np.nan,
        "hsv_v_mean": np.nan,
        "white_like_fraction": np.nan,
        "dark_fraction": np.nan,
        "red_dominant_fraction": np.nan,
        "edge_density": np.nan,
        "laplacian_var": np.nan,
        "border_center_l_delta": np.nan,
        "read_error": "",
    }
    try:
        img, original_mode = open_image(path)
        row["modo_color"] = original_mode
        row["ancho"], row["alto"] = img.size
        row["ratio"] = float(img.size[0] / img.size[1]) if img.size[1] else np.nan
        row["megapixels"] = float((img.size[0] * img.size[1]) / 1_000_000)

        rgb_img = img.convert("RGB")
        rgb = np.asarray(rgb_img)
        row["dhash"] = dhash_from_rgb(rgb)
        row["phash"] = phash_from_rgb(rgb)

        arr = resize_for_stats(rgb)
        arr_float = arr.astype(np.float32)
        means = arr_float.reshape(-1, 3).mean(axis=0)
        stds = arr_float.reshape(-1, 3).std(axis=0)
        row["rgb_mean_r"], row["rgb_mean_g"], row["rgb_mean_b"] = [float(x) for x in means]
        row["rgb_std_r"], row["rgb_std_g"], row["rgb_std_b"] = [float(x) for x in stds]

        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_l = lab[:, :, 0] * (100.0 / 255.0)
        lab_a = lab[:, :, 1] - 128.0
        lab_b = lab[:, :, 2] - 128.0
        lab_stack = np.stack([lab_l, lab_a, lab_b], axis=2)
        lab_means = lab_stack.reshape(-1, 3).mean(axis=0)
        lab_stds = lab_stack.reshape(-1, 3).std(axis=0)
        row["lab_mean_l"], row["lab_mean_a"], row["lab_mean_b"] = [float(x) for x in lab_means]
        row["lab_std_l"], row["lab_std_a"], row["lab_std_b"] = [float(x) for x in lab_stds]

        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        s = hsv[:, :, 1].astype(np.float32)
        v = hsv[:, :, 2].astype(np.float32)
        row["hsv_s_mean"] = float(s.mean())
        row["hsv_v_mean"] = float(v.mean())
        row["white_like_fraction"] = float(((s < 45) & (v > 185)).mean())
        row["dark_fraction"] = float((v < 35).mean())
        red = (
            (arr[:, :, 0].astype(np.float32) > 120)
            & (arr[:, :, 0].astype(np.float32) > arr[:, :, 1].astype(np.float32) * 1.15)
            & (arr[:, :, 0].astype(np.float32) > arr[:, :, 2].astype(np.float32) * 1.15)
        )
        row["red_dominant_fraction"] = float(red.mean())

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        row["edge_density"] = float((edges > 0).mean())
        row["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        h, w = gray.shape
        y0, y1 = int(h * 0.25), int(h * 0.75)
        x0, x1 = int(w * 0.25), int(w * 0.75)
        center_l = lab_l[y0:y1, x0:x1]
        border_mask = np.ones((h, w), dtype=bool)
        border_mask[y0:y1, x0:x1] = False
        row["border_center_l_delta"] = float(center_l.mean() - lab_l[border_mask].mean())
    except Exception as exc:  # noqa: BLE001
        row["read_error"] = repr(exc)
    return row


def write_csv(df: pd.DataFrame, path: Path, backup: BackupManager, *, summary: str) -> None:
    backup.backup_if_exists(
        path,
        motivo="Regenerar auditoria de dataset externo malignant_lesions_foraug",
        resumen=summary,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_json(data: dict[str, Any], path: Path, backup: BackupManager, *, summary: str) -> None:
    backup.backup_if_exists(
        path,
        motivo="Regenerar auditoria de dataset externo malignant_lesions_foraug",
        resumen=summary,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_fig(fig: plt.Figure, name: str, backup: BackupManager, *, pdf: bool = True) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    png_path = FIG_DIR / f"{name}.png"
    backup.backup_if_exists(
        png_path,
        motivo="Regenerar figuras de auditoria de dataset externo",
        resumen=f"Se regenero {png_path.name}",
    )
    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    paths.append(str(png_path.relative_to(REPO_ROOT)))
    if pdf:
        pdf_path = FIG_DIR / f"{name}.pdf"
        backup.backup_if_exists(
            pdf_path,
            motivo="Regenerar figuras de auditoria de dataset externo",
            resumen=f"Se regenero {pdf_path.name}",
        )
        fig.savefig(pdf_path, bbox_inches="tight")
        paths.append(str(pdf_path.relative_to(REPO_ROOT)))
    plt.close(fig)
    return paths


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 320,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
        }
    )


def resolve_classic_path(filename: str) -> Path:
    path = CLASSIC_ROOT / filename
    if path.exists():
        return path
    matches = list(CLASSIC_ROOT.rglob(filename))
    if matches:
        return matches[0]
    return path


def load_classic_features() -> pd.DataFrame:
    split = pd.read_csv(SPLIT_PATH)
    rows: list[dict[str, Any]] = []
    for rec in split.to_dict(orient="records"):
        path = resolve_classic_path(str(rec["filename"]))
        metadata = {
            "clase_asumida": f"classic_label_{int(rec['label'])}",
            "origen_procedencia_conocida": "classicdata_RGB segun grouped_split oficial",
            "notas": "Dataset principal ROI; fila resuelta desde data_splits/grouped_split_20260523_161200.csv",
            "split": rec.get("split", ""),
            "label": int(rec["label"]),
            "stage": rec.get("stage", ""),
            "group_id": rec.get("group_id", ""),
        }
        rows.append(compute_features(path, "classic_grouped_split", metadata))
    return pd.DataFrame(rows)


def load_external_features() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metadata = {
        "clase_asumida": "malignant_mendeley_original_data_no_equivale_advanced",
        "origen_procedencia_conocida": (
            f"Mendeley Data {EXTERNAL_SOURCE_DOI}; {EXTERNAL_SOURCE_URL}; "
            f"seccion {EXTERNAL_SOURCE_SECTION}; licencia {EXTERNAL_SOURCE_LICENSE}"
        ),
        "notas": (
            "No mezclado; malignant es etiqueta diagnostica/fuente externa y no equivale "
            "automaticamente a Estadio 2/advanced del dataset principal"
        ),
    }
    for path in image_paths(EXTERNAL_ROOT):
        rows.append(compute_features(path, "external_malignant_lesions_foraug", metadata))
    return pd.DataFrame(rows)


def summarize_numeric(df: pd.DataFrame, dataset_label: str, subset_label: str) -> list[dict[str, Any]]:
    metrics = [
        "bytes",
        "ancho",
        "alto",
        "ratio",
        "megapixels",
        "rgb_mean_r",
        "rgb_mean_g",
        "rgb_mean_b",
        "lab_mean_l",
        "lab_mean_a",
        "lab_mean_b",
        "hsv_s_mean",
        "hsv_v_mean",
        "white_like_fraction",
        "dark_fraction",
        "red_dominant_fraction",
        "edge_density",
        "laplacian_var",
        "border_center_l_delta",
    ]
    rows = []
    for metric in metrics:
        values = pd.to_numeric(df[metric], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append(
            {
                "dataset": dataset_label,
                "subset": subset_label,
                "metric": metric,
                "n": int(values.shape[0]),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "min": float(values.min()),
                "p25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "p75": float(values.quantile(0.75)),
                "max": float(values.max()),
            }
        )
    return rows


def domain_summary(external: pd.DataFrame, classic: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows += summarize_numeric(external, "external", "all")
    rows += summarize_numeric(classic, "classic", "all_grouped_split")
    for label, subset in classic.groupby("label"):
        rows += summarize_numeric(subset, "classic", f"label_{label}")
    for split_name, subset in classic.groupby("split"):
        rows += summarize_numeric(subset, "classic", f"split_{split_name}")

    summary_df = pd.DataFrame(rows)

    def counts(df: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_images": int(len(df)),
            "extensions": {str(k): int(v) for k, v in df["extension"].value_counts(dropna=False).sort_index().items()},
            "color_modes": {str(k): int(v) for k, v in df["modo_color"].value_counts(dropna=False).sort_index().items()},
            "read_errors": int((df["read_error"].fillna("") != "").sum()),
            "width_unique": int(df["ancho"].nunique(dropna=True)),
            "height_unique": int(df["alto"].nunique(dropna=True)),
        }

    def metric_median(df: pd.DataFrame, metric: str) -> float:
        return float(pd.to_numeric(df[metric], errors="coerce").median())

    summary_json = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_seed": SAMPLE_SEED,
        "external_root": str(EXTERNAL_ROOT),
        "external_source": {
            "url": EXTERNAL_SOURCE_URL,
            "doi": EXTERNAL_SOURCE_DOI,
            "license": EXTERNAL_SOURCE_LICENSE,
            "section": EXTERNAL_SOURCE_SECTION,
            "label_semantics": "malignant no equivale automaticamente a Estadio 2/advanced",
        },
        "classic_root": str(CLASSIC_ROOT),
        "split_path": str(SPLIT_PATH.relative_to(REPO_ROOT)),
        "counts": {
            "external": counts(external),
            "classic_grouped_split": counts(classic),
            "classic_by_label": {
                str(label): counts(subset)
                for label, subset in classic.groupby("label")
            },
            "classic_by_split": {
                str(split_name): counts(subset)
                for split_name, subset in classic.groupby("split")
            },
        },
        "median_comparison": {
            "width_external_vs_classic": [metric_median(external, "ancho"), metric_median(classic, "ancho")],
            "height_external_vs_classic": [metric_median(external, "alto"), metric_median(classic, "alto")],
            "ratio_external_vs_classic": [metric_median(external, "ratio"), metric_median(classic, "ratio")],
            "bytes_external_vs_classic": [metric_median(external, "bytes"), metric_median(classic, "bytes")],
            "lab_l_external_vs_classic": [metric_median(external, "lab_mean_l"), metric_median(classic, "lab_mean_l")],
            "lab_a_external_vs_classic": [metric_median(external, "lab_mean_a"), metric_median(classic, "lab_mean_a")],
            "lab_b_external_vs_classic": [metric_median(external, "lab_mean_b"), metric_median(classic, "lab_mean_b")],
            "white_like_fraction_external_vs_classic": [
                metric_median(external, "white_like_fraction"),
                metric_median(classic, "white_like_fraction"),
            ],
            "dark_fraction_external_vs_classic": [
                metric_median(external, "dark_fraction"),
                metric_median(classic, "dark_fraction"),
            ],
            "red_dominant_fraction_external_vs_classic": [
                metric_median(external, "red_dominant_fraction"),
                metric_median(classic, "red_dominant_fraction"),
            ],
        },
    }
    return summary_df, summary_json


def duplicate_candidates(external: pd.DataFrame, classic: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for sha, group in external.groupby("sha256"):
        if len(group) < 2:
            continue
        records = group.to_dict(orient="records")
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                rows.append(
                    {
                        "candidate_type": "exact_internal_external",
                        "left_dataset": records[i]["dataset"],
                        "left_path": records[i]["ruta"],
                        "left_filename": records[i]["filename"],
                        "right_dataset": records[j]["dataset"],
                        "right_path": records[j]["ruta"],
                        "right_filename": records[j]["filename"],
                        "sha256_match": True,
                        "dhash_distance": 0,
                        "phash_distance": 0,
                        "combined_distance": 0,
                        "notes": "Mismo SHA256 dentro del dataset externo",
                    }
                )

    classic_by_sha = {row["sha256"]: row for row in classic.to_dict(orient="records")}
    for row in external.to_dict(orient="records"):
        match = classic_by_sha.get(row["sha256"])
        if match is None:
            continue
        rows.append(
            {
                "candidate_type": "exact_external_vs_classic",
                "left_dataset": row["dataset"],
                "left_path": row["ruta"],
                "left_filename": row["filename"],
                "right_dataset": match["dataset"],
                "right_path": match["ruta"],
                "right_filename": match["filename"],
                "sha256_match": True,
                "dhash_distance": 0,
                "phash_distance": 0,
                "combined_distance": 0,
                "notes": "Mismo SHA256 entre externo y classicdata_RGB",
            }
        )

    external_records = external.dropna(subset=["dhash", "phash"]).to_dict(orient="records")
    classic_records = classic.dropna(subset=["dhash", "phash"]).to_dict(orient="records")

    min_internal = {"dhash": None, "phash": None, "combined": None}
    for i in range(len(external_records)):
        for j in range(i + 1, len(external_records)):
            left = external_records[i]
            right = external_records[j]
            dd = hamming_hex(str(left["dhash"]), str(right["dhash"]))
            pdist = hamming_hex(str(left["phash"]), str(right["phash"]))
            combined = dd + pdist
            min_internal["dhash"] = dd if min_internal["dhash"] is None else min(min_internal["dhash"], dd)
            min_internal["phash"] = pdist if min_internal["phash"] is None else min(min_internal["phash"], pdist)
            min_internal["combined"] = combined if min_internal["combined"] is None else min(min_internal["combined"], combined)
            if dd <= DHASH_THRESHOLD or pdist <= PHASH_THRESHOLD:
                rows.append(
                    {
                        "candidate_type": "perceptual_internal_external",
                        "left_dataset": left["dataset"],
                        "left_path": left["ruta"],
                        "left_filename": left["filename"],
                        "right_dataset": right["dataset"],
                        "right_path": right["ruta"],
                        "right_filename": right["filename"],
                        "sha256_match": False,
                        "dhash_distance": dd,
                        "phash_distance": pdist,
                        "combined_distance": combined,
                        "notes": (
                            "Revision manual 2026-05-31: usuario confirma duplicado visual identico "
                            "para 91.jpg/125.jpg; SHA256 distinto. "
                            f"Candidato detectado por dHash <= {DHASH_THRESHOLD} o pHash <= {PHASH_THRESHOLD}"
                            if {str(left["filename"]), str(right["filename"])} == {"91.jpg", "125.jpg"}
                            else f"dHash <= {DHASH_THRESHOLD} o pHash <= {PHASH_THRESHOLD}; revisar visualmente"
                        ),
                    }
                )

    min_cross = {"dhash": None, "phash": None, "combined": None}
    for left in external_records:
        for right in classic_records:
            dd = hamming_hex(str(left["dhash"]), str(right["dhash"]))
            pdist = hamming_hex(str(left["phash"]), str(right["phash"]))
            combined = dd + pdist
            min_cross["dhash"] = dd if min_cross["dhash"] is None else min(min_cross["dhash"], dd)
            min_cross["phash"] = pdist if min_cross["phash"] is None else min(min_cross["phash"], pdist)
            min_cross["combined"] = combined if min_cross["combined"] is None else min(min_cross["combined"], combined)
            if dd <= DHASH_THRESHOLD or pdist <= PHASH_THRESHOLD:
                rows.append(
                    {
                        "candidate_type": "perceptual_external_vs_classic",
                        "left_dataset": left["dataset"],
                        "left_path": left["ruta"],
                        "left_filename": left["filename"],
                        "right_dataset": right["dataset"],
                        "right_path": right["ruta"],
                        "right_filename": right["filename"],
                        "sha256_match": False,
                        "dhash_distance": dd,
                        "phash_distance": pdist,
                        "combined_distance": combined,
                        "notes": f"dHash <= {DHASH_THRESHOLD} o pHash <= {PHASH_THRESHOLD}; revisar visualmente",
                    }
                )

    out = pd.DataFrame(
        rows,
        columns=[
            "candidate_type",
            "left_dataset",
            "left_path",
            "left_filename",
            "right_dataset",
            "right_path",
            "right_filename",
            "sha256_match",
            "dhash_distance",
            "phash_distance",
            "combined_distance",
            "notes",
        ],
    )
    if not out.empty:
        out = out.sort_values(["sha256_match", "combined_distance", "phash_distance", "dhash_distance"], ascending=[False, True, True, True])
    summary = {
        "thresholds": {"dhash": DHASH_THRESHOLD, "phash": PHASH_THRESHOLD},
        "exact_internal_external_pairs": int((out["candidate_type"] == "exact_internal_external").sum()) if not out.empty else 0,
        "exact_external_vs_classic_pairs": int((out["candidate_type"] == "exact_external_vs_classic").sum()) if not out.empty else 0,
        "perceptual_internal_external_pairs": int((out["candidate_type"] == "perceptual_internal_external").sum()) if not out.empty else 0,
        "perceptual_external_vs_classic_pairs": int((out["candidate_type"] == "perceptual_external_vs_classic").sum()) if not out.empty else 0,
        "minimum_internal_distances": min_internal,
        "minimum_cross_distances": min_cross,
    }
    return out, summary


def sample_rows(df: pd.DataFrame, n: int, *, label: Any | None = None) -> pd.DataFrame:
    subset = df.copy()
    if label is not None:
        subset = subset[subset["label"].astype(str).eq(str(label))]
    subset = subset[subset["read_error"].fillna("").eq("")]
    n = min(n, len(subset))
    if n == 0:
        return subset.head(0)
    return subset.sample(n=n, random_state=SAMPLE_SEED).sort_values("filename")


def make_contact_sheet(
    df: pd.DataFrame,
    path: Path,
    backup: BackupManager,
    *,
    title: str,
    columns: int = 6,
    tile_w: int = 190,
    tile_h: int = 170,
) -> None:
    backup.backup_if_exists(
        path,
        motivo="Regenerar hojas de contacto de auditoria de dataset externo",
        resumen=f"Se regenero {path.name}",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = int(math.ceil(len(df) / columns))
    header_h = 42
    label_h = 34
    sheet = Image.new("RGB", (columns * tile_w, header_h + rows * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, sheet.width, header_h], fill=(245, 245, 245))
    draw.text((10, 12), title, fill=(20, 20, 20))

    for idx, rec in enumerate(df.to_dict(orient="records")):
        col = idx % columns
        row = idx // columns
        x = col * tile_w
        y = header_h + row * (tile_h + label_h)
        try:
            img, _ = open_image(Path(rec["ruta"]))
            img = img.convert("RGB")
            img.thumbnail((tile_w - 12, tile_h - 12), Image.Resampling.LANCZOS)
            bg = Image.new("RGB", (tile_w, tile_h), (250, 250, 250))
            px = (tile_w - img.width) // 2
            py = (tile_h - img.height) // 2
            bg.paste(img, (px, py))
            sheet.paste(bg, (x, y))
        except Exception as exc:  # noqa: BLE001
            draw.rectangle([x, y, x + tile_w, y + tile_h], fill=(250, 230, 230))
            draw.text((x + 8, y + 8), repr(exc)[:80], fill=(120, 0, 0))

        label = str(rec["filename"])
        if len(label) > 28:
            label = label[:25] + "..."
        extra = []
        if str(rec.get("label", "")) not in {"", "nan"}:
            extra.append(f"y={rec.get('label')}")
        if str(rec.get("split", "")) not in {"", "nan"}:
            extra.append(str(rec.get("split")))
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + label_h], fill=(255, 255, 255))
        draw.text((x + 6, y + tile_h + 4), label, fill=(30, 30, 30))
        if extra:
            draw.text((x + 6, y + tile_h + 18), " | ".join(extra), fill=(80, 80, 80))

    sheet.save(path)


def make_visual_samples(external: pd.DataFrame, classic: pd.DataFrame, backup: BackupManager) -> pd.DataFrame:
    samples: list[pd.DataFrame] = []
    ext_sample = sample_rows(external, 36)
    ext_sample = ext_sample.assign(sample_name="external_seeded_36")
    samples.append(ext_sample)
    make_contact_sheet(
        ext_sample,
        FIG_DIR / "external_seeded_sample_contact_sheet.png",
        backup,
        title=f"External malignant_lesions_foraug | seed={SAMPLE_SEED} | n={len(ext_sample)}",
    )

    classic_all = sample_rows(classic, 36)
    classic_all = classic_all.assign(sample_name="classic_grouped_split_seeded_36")
    samples.append(classic_all)
    make_contact_sheet(
        classic_all,
        FIG_DIR / "classic_grouped_split_seeded_sample_contact_sheet.png",
        backup,
        title=f"Classic grouped_split ROI sample | seed={SAMPLE_SEED} | n={len(classic_all)}",
    )

    classic_label1 = sample_rows(classic, 24, label=1)
    classic_label1 = classic_label1.assign(sample_name="classic_label1_seeded_24")
    samples.append(classic_label1)
    make_contact_sheet(
        classic_label1,
        FIG_DIR / "classic_label1_seeded_sample_contact_sheet.png",
        backup,
        title=f"Classic grouped_split label=1 ROI sample | seed={SAMPLE_SEED} | n={len(classic_label1)}",
    )

    classic_label0 = sample_rows(classic, 24, label=0)
    classic_label0 = classic_label0.assign(sample_name="classic_label0_seeded_24")
    samples.append(classic_label0)
    make_contact_sheet(
        classic_label0,
        FIG_DIR / "classic_label0_seeded_sample_contact_sheet.png",
        backup,
        title=f"Classic grouped_split label=0 ROI sample | seed={SAMPLE_SEED} | n={len(classic_label0)}",
    )

    combined = pd.concat(
        [
            ext_sample.head(18).assign(sample_name="external_vs_classic_external_18"),
            classic_label1.head(18).assign(sample_name="external_vs_classic_classic_label1_18"),
        ],
        ignore_index=True,
    )
    samples.append(combined)
    make_contact_sheet(
        combined,
        FIG_DIR / "external_vs_classic_label1_contact_sheet.png",
        backup,
        title="External sample followed by classic label=1 ROI sample",
        columns=6,
    )

    return pd.concat(samples, ignore_index=True)


def plot_resolution(external: pd.DataFrame, classic: pd.DataFrame, backup: BackupManager) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.scatter(classic["ancho"], classic["alto"], s=18, alpha=0.55, color=OKABE_ITO["blue"], label="classic ROI grouped_split")
    ax.scatter(external["ancho"], external["alto"], s=22, alpha=0.7, color=OKABE_ITO["orange"], label="external malignant")
    ax.set_xlabel("Ancho (px)")
    ax.set_ylabel("Alto (px)")
    ax.set_title("Resolucion: externo vs classicdata_RGB")
    ax.grid(True)
    ax.legend(frameon=True)
    return save_fig(fig, "resolution_scatter_external_vs_classic", backup)


def plot_boxplots(external: pd.DataFrame, classic: pd.DataFrame, backup: BackupManager) -> list[str]:
    plot_df = pd.concat(
        [
            external.assign(dataset_short="external"),
            classic.assign(dataset_short="classic"),
        ],
        ignore_index=True,
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6))
    metrics = [
        ("ratio", "Ratio ancho/alto"),
        ("bytes", "Tamano archivo (bytes)"),
        ("megapixels", "Megapixels"),
    ]
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        data = [
            pd.to_numeric(plot_df.loc[plot_df["dataset_short"].eq("classic"), metric], errors="coerce").dropna(),
            pd.to_numeric(plot_df.loc[plot_df["dataset_short"].eq("external"), metric], errors="coerce").dropna(),
        ]
        ax.boxplot(data, labels=["classic", "external"], showfliers=False, patch_artist=True)
        for patch, color in zip(ax.artists, [OKABE_ITO["blue"], OKABE_ITO["orange"]], strict=False):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        ax.set_title(label)
        ax.grid(True, axis="y")
    fig.suptitle("Distribuciones basicas de dominio", y=1.03)
    return save_fig(fig, "domain_basic_boxplots_external_vs_classic", backup)


def plot_color_summary(external: pd.DataFrame, classic: pd.DataFrame, backup: BackupManager) -> list[str]:
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    metrics = [
        ("lab_mean_l", "LAB L*: luminosidad"),
        ("lab_mean_a", "LAB a*: rojo-verde"),
        ("lab_mean_b", "LAB b*: amarillo-azul"),
        ("white_like_fraction", "Fraccion blanca/brillante"),
        ("dark_fraction", "Fraccion oscura"),
        ("red_dominant_fraction", "Fraccion rojo dominante"),
    ]
    for ax, (metric, label) in zip(axes.flatten(), metrics, strict=True):
        cvals = pd.to_numeric(classic[metric], errors="coerce").dropna()
        evals = pd.to_numeric(external[metric], errors="coerce").dropna()
        ax.hist(cvals, bins=26, alpha=0.58, color=OKABE_ITO["blue"], label="classic")
        ax.hist(evals, bins=26, alpha=0.58, color=OKABE_ITO["orange"], label="external")
        ax.axvline(cvals.median(), color=OKABE_ITO["blue"], linewidth=1.2)
        ax.axvline(evals.median(), color=OKABE_ITO["orange"], linewidth=1.2)
        ax.set_title(label)
        ax.grid(True)
    axes[0, 0].legend(frameon=True)
    fig.suptitle("Resumen de color externo vs ROI principal", y=1.02)
    return save_fig(fig, "color_domain_histograms_external_vs_classic", backup)


def plot_split_label_counts(classic: pd.DataFrame, external: pd.DataFrame, backup: BackupManager) -> list[str]:
    counts = classic.groupby(["split", "label"]).size().reset_index(name="n")
    pivot = counts.pivot(index="split", columns="label", values="n").fillna(0).sort_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bottom = np.zeros(len(pivot))
    colors = {0: OKABE_ITO["blue"], 1: OKABE_ITO["orange"]}
    for label in sorted(pivot.columns):
        values = pivot[label].to_numpy()
        ax.bar(pivot.index.astype(str), values, bottom=bottom, label=f"classic label={label}", color=colors.get(label, OKABE_ITO["green"]))
        bottom += values
    ax.bar(["external"], [len(external)], color=OKABE_ITO["red"], label="external clase asumida maligna")
    ax.set_ylabel("Imagenes")
    ax.set_title("Balance observado sin mezclar datasets")
    ax.legend(frameon=True)
    ax.grid(True, axis="y")
    return save_fig(fig, "class_balance_external_context_no_mix", backup)


def validate_pngs() -> dict[str, Any]:
    checked = []
    for path in sorted(FIG_DIR.glob("*.png")):
        try:
            with Image.open(path) as img:
                arr = np.asarray(img.convert("L"))
                checked.append(
                    {
                        "path": str(path.relative_to(REPO_ROOT)),
                        "width": int(img.width),
                        "height": int(img.height),
                        "nonwhite_fraction": float((arr < 250).mean()),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            checked.append({"path": str(path.relative_to(REPO_ROOT)), "error": repr(exc)})
    return {"png_checked": checked, "n_png": len(checked)}


def main() -> None:
    if not EXTERNAL_ROOT.exists():
        raise FileNotFoundError(f"External root not found: {EXTERNAL_ROOT}")
    if not CLASSIC_ROOT.exists():
        raise FileNotFoundError(f"Classic root not found: {CLASSIC_ROOT}")
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Official split not found: {SPLIT_PATH}")

    setup_style()
    backup = BackupManager(REPO_ROOT)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    external = load_external_features()
    classic = load_classic_features()

    external_manifest_cols = [
        "ruta",
        "filename",
        "extension",
        "sha256",
        "bytes",
        "ancho",
        "alto",
        "ratio",
        "modo_color",
        "clase_asumida",
        "origen_procedencia_conocida",
        "notas",
        "dhash",
        "phash",
        "read_error",
    ]
    write_csv(
        external[external_manifest_cols],
        DIAG_DIR / "external_manifest.csv",
        backup,
        summary="Se genero manifest externo con hashes, resolucion, tamano, modo y clase asumida",
    )
    write_csv(
        external,
        DIAG_DIR / "external_image_features.csv",
        backup,
        summary="Se generaron caracteristicas de dominio por imagen externa",
    )
    write_csv(
        classic,
        DIAG_DIR / "classic_grouped_split_image_features.csv",
        backup,
        summary="Se generaron caracteristicas comparables del dataset principal segun split oficial",
    )

    dup_df, dup_summary = duplicate_candidates(external, classic)
    write_csv(
        dup_df,
        DIAG_DIR / "duplicate_candidates.csv",
        backup,
        summary="Se regeneraron duplicados exactos y candidatos perceptuales dHash/pHash",
    )

    summary_df, summary_json = domain_summary(external, classic)
    summary_json["duplicates"] = dup_summary
    write_csv(
        summary_df,
        DIAG_DIR / "domain_summary.csv",
        backup,
        summary="Se regenero resumen estadistico de dominio externo vs principal",
    )

    sample_df = make_visual_samples(external, classic, backup)
    write_csv(
        sample_df[
            [
                "sample_name",
                "dataset",
                "ruta",
                "filename",
                "split",
                "label",
                "stage",
                "group_id",
                "ancho",
                "alto",
                "ratio",
                "sha256",
            ]
        ],
        DIAG_DIR / "sample_selection.csv",
        backup,
        summary="Se guardo seleccion reproducible usada en hojas de contacto",
    )

    figure_paths: list[str] = []
    figure_paths += plot_resolution(external, classic, backup)
    figure_paths += plot_boxplots(external, classic, backup)
    figure_paths += plot_color_summary(external, classic, backup)
    figure_paths += plot_split_label_counts(classic, external, backup)
    figure_paths += [
        str((FIG_DIR / name).relative_to(REPO_ROOT))
        for name in [
            "external_seeded_sample_contact_sheet.png",
            "classic_grouped_split_seeded_sample_contact_sheet.png",
            "classic_label1_seeded_sample_contact_sheet.png",
            "classic_label0_seeded_sample_contact_sheet.png",
            "external_vs_classic_label1_contact_sheet.png",
        ]
    ]
    summary_json["figures"] = figure_paths
    summary_json["validation"] = validate_pngs()
    write_json(
        summary_json,
        DIAG_DIR / "domain_summary.json",
        backup,
        summary="Se regenero resumen JSON de auditoria externa",
    )

    backup.append_manifest_if_needed()

    print(
        json.dumps(
            {
                "external_images": int(len(external)),
                "classic_images_from_grouped_split": int(len(classic)),
                "duplicate_candidates": int(len(dup_df)),
                "outputs": str(DIAG_DIR.relative_to(REPO_ROOT)),
                "figures": str(FIG_DIR.relative_to(REPO_ROOT)),
                "backups_created": len(backup.records),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
