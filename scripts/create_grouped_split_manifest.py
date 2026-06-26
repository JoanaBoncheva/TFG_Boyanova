"""Create a grouped train/val/test split manifest without training models."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_splits import (
    assign_split_column,
    build_metadata_table,
    make_grouped_holdout_split,
    save_split_manifest,
    validate_group_split,
)


def default_paths(repo: Path) -> tuple[Path, Path]:
    img_dir_candidates = [
        repo / "parteclasica" / "classicdata_RGB",
        repo.parent / "classicdata_RGB",
    ]
    img_dir = next((path for path in img_dir_candidates if path.exists()), img_dir_candidates[0])
    excel_path = repo.parent / "Datos" / "Casos_cancer_red_241104_anon.xlsx"
    return img_dir, excel_path


def assign_current_image_split(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Reconstruct the current image-level stratified split."""
    work = df[df["matched"]].copy() if "matched" in df.columns else df.copy()
    labels = work["label"].astype(int).to_numpy()
    positions = np.arange(len(work))

    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    dev_pos, test_pos = next(sss_test.split(np.zeros((len(work), 1)), labels))

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=15 / 85, random_state=seed)
    train_rel, val_rel = next(
        sss_val.split(np.zeros((len(dev_pos), 1)), labels[dev_pos])
    )
    train_pos = dev_pos[train_rel]
    val_pos = dev_pos[val_rel]

    out = work.copy()
    out["split_current"] = pd.NA
    out.iloc[train_pos, out.columns.get_loc("split_current")] = "train"
    out.iloc[val_pos, out.columns.get_loc("split_current")] = "val"
    out.iloc[test_pos, out.columns.get_loc("split_current")] = "test"
    return out


def pct(value: int, total: int) -> str:
    if total == 0:
        return "0.0%"
    return f"{value / total:.1%}"


def split_table(validation: dict[str, object]) -> str:
    split_counts = validation["split_counts"]
    class_counts = validation["class_counts"]
    group_counts = validation["group_counts"]
    lines = [
        "| Split | Imagenes | Clase 0 | Clase 1 | % clase 1 | Grupos |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        total = int(split_counts.get(split, 0))
        c0 = int(class_counts.get(split, {}).get(0, 0))
        c1 = int(class_counts.get(split, {}).get(1, 0))
        groups = int(group_counts.get(split, 0))
        lines.append(f"| `{split}` | {total} | {c0} | {c1} | {pct(c1, total)} | {groups} |")
    return "\n".join(lines)


def comparison_table(current: dict[str, object], grouped: dict[str, object]) -> str:
    lines = [
        "| Metrica | Split actual | Split agrupado propuesto |",
        "|---|---:|---:|",
        f"| Imagenes evaluadas | {current['n_images']} | {grouped['n_images']} |",
        f"| Grupos totales | {current['total_groups']} | {grouped['total_groups']} |",
        f"| Grupos multi-imagen | {current['multi_image_groups']} | {grouped['multi_image_groups']} |",
        f"| Grupos cruzando splits | {len(current['crossed_groups'])} | {len(grouped['crossed_groups'])} |",
        f"| Grupos cruzando test | {len(current['test_crossed_groups'])} | {len(grouped['test_crossed_groups'])} |",
        f"| Grupos con labels mixtos | {len(current['mixed_label_groups'])} | {len(grouped['mixed_label_groups'])} |",
    ]
    return "\n".join(lines)


def build_report(
    metadata: pd.DataFrame,
    current_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    current_validation: dict[str, object],
    grouped_validation: dict[str, object],
    manifest_path: Path,
    img_dir: Path,
    excel_path: Path,
    timestamp: str,
) -> str:
    matched_count = int(metadata["matched"].sum())
    unmatched_count = int((~metadata["matched"]).sum())
    mixed_examples = grouped_validation["mixed_label_groups"][:10]
    mixed_lines = [
        "| Group id | Imagenes | Labels | Splits |",
        "|---|---:|---|---|",
    ]
    for item in mixed_examples:
        mixed_lines.append(
            f"| `{item['group_id']}` | {item['n_images']} | {item['labels']} | {', '.join(item['splits'])} |"
        )
    if not mixed_examples:
        mixed_lines.append("| N/A | 0 | N/A | N/A |")

    current_c1 = current_validation["class_counts"]
    grouped_c1 = grouped_validation["class_counts"]

    return f"""# Propuesta de split agrupado por paciente/caso

Fecha: {timestamp}

## Decision metodologica

Se usa como `group_id` el primer bloque numerico de `Referencia`. Esta decision no procede de una columna explicita de paciente en el Excel, sino de la auditoria previa: inspeccion visual, coherencia de sexo/nacimiento/hospital y patron de nombres. Por prudencia metodologica, todas las imagenes con el mismo `group_id` deben permanecer en una sola particion.

## Datos usados

- Excel: `{excel_path}`
- Imagenes ROI: `{img_dir}`
- Imagenes emparejadas: {matched_count}
- Filas del Excel sin imagen emparejada: {unmatched_count}
- Manifest generado: `{manifest_path}`

## Split actual reconstruido

El split actual usa estratificacion por imagen (`StratifiedShuffleSplit`) y no usa grupos.

{split_table(current_validation)}

- Grupos cruzando splits: {len(current_validation['crossed_groups'])}
- Grupos cruzando test: {len(current_validation['test_crossed_groups'])}

## Split agrupado propuesto

El split propuesto usa candidatos de `GroupShuffleSplit` y selecciona el que conserva mejor el balance de clases y tamanos, manteniendo siempre cero solapamiento de `group_id`.

{split_table(grouped_validation)}

- Grupos cruzando splits: {len(grouped_validation['crossed_groups'])}
- Grupos cruzando test: {len(grouped_validation['test_crossed_groups'])}

## Comparacion directa

{comparison_table(current_validation, grouped_validation)}

## Advertencias

Hay grupos con labels mixtos, es decir, imagenes del mismo `group_id` con `Estadio 1` y `Estadio 2`. Esto puede ocurrir por seguimiento temporal, lesiones distintas del mismo paciente/caso o progresion. El split agrupado conserva el grupo completo en una particion para evitar leakage.

{chr(10).join(mixed_lines)}

## Consecuencia para entrenamientos futuros

Los resultados previos deben tratarse como benchmark historico/preliminar. Para una estimacion final defendible, los modelos baseline, DenseNet y cualquier comparacion QCNN deberian reentrenarse usando este protocolo agrupado o uno equivalente validado.

## Que no se hizo

- No se entrenaron modelos.
- No se modificaron notebooks.
- No se modificaron datasets ni labels.
- No se sobrescribieron resultados previos.
"""


def markdown_to_text(markdown: str) -> str:
    text = markdown.replace("`", "")
    text = text.replace("|", " ")
    text = text.replace("# ", "")
    text = text.replace("## ", "")
    return "\n".join(line.rstrip() for line in text.splitlines())


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    default_img_dir, default_excel = default_paths(repo)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img-dir", default=str(default_img_dir))
    parser.add_argument("--excel-path", default=str(default_excel))
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-candidates", type=int, default=1000)
    parser.add_argument("--overwrite-docs", action="store_true")
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    excel_path = Path(args.excel_path)
    timestamp = args.timestamp

    metadata = build_metadata_table(img_dir, excel_path)
    matched = metadata[metadata["matched"]].copy()

    current_df = assign_current_image_split(matched, seed=args.seed)
    current_validation = validate_group_split(current_df, "split_current")

    train_idx, val_idx, test_idx = make_grouped_holdout_split(
        matched,
        test_size=0.15,
        val_size=0.15,
        seed=args.seed,
        n_candidates=args.n_candidates,
    )
    grouped_df = assign_split_column(matched, train_idx, val_idx, test_idx, split_col="split")
    grouped_validation = validate_group_split(grouped_df, "split")

    manifest_path = repo / "data_splits" / f"grouped_split_{timestamp}.csv"
    save_split_manifest(grouped_df, manifest_path)

    report_md = build_report(
        metadata,
        current_df,
        grouped_df,
        current_validation,
        grouped_validation,
        manifest_path,
        img_dir,
        excel_path,
        timestamp,
    )

    docs_dir = repo / "docs" / "auditoria"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / "11_grouped_split_proposal.md"
    txt_path = docs_dir / "11_grouped_split_proposal.txt"
    for path in (md_path, txt_path):
        if path.exists() and not args.overwrite_docs:
            raise FileExistsError(f"Documentation file already exists: {path}")

    md_path.write_text(report_md, encoding="utf-8")
    txt_path.write_text(markdown_to_text(report_md), encoding="utf-8")

    print(f"Metadata rows: {len(metadata)}")
    print(f"Matched rows: {len(matched)}")
    print(f"Current crossed groups: {len(current_validation['crossed_groups'])}")
    print(f"Grouped crossed groups: {len(grouped_validation['crossed_groups'])}")
    print(f"Grouped test-crossed groups: {len(grouped_validation['test_crossed_groups'])}")
    print(f"Manifest: {manifest_path}")
    print(f"Report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
