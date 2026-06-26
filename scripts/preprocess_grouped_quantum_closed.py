"""Closed-circuit quantum preprocessing for the official grouped split.

This script adapts the tutors' ``quantum_preprocessing.py`` to the current
project protocol:

- it reads the official grouped manifest instead of rebuilding splits;
- it uses the same RGB ROI preprocessing as the classical grouped pipeline;
- it maps normalized pixels from [0, 1] to rotation angles in [0, pi];
- it runs only the closed 12-qubit circuit, so each output feature map has
  12 quantum channels;
- it skips existing output files by default and never deletes historical data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import (  # noqa: E402
    load_grouped_manifest,
    load_image_from_path,
)


DEFAULT_MANIFEST = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"
DEFAULT_OUTPUT_BASE = REPO_ROOT / "cuantica"
SPLITS = ("train", "val", "test")
N_QUBITS = 12

# Tutors' closed nearest-neighbour graph for a 2x2 RGB patch.
# Qubit order is:
#   top-left RGB, top-right RGB, bottom-left RGB, bottom-right RGB.
CLOSED_GRAPH: tuple[tuple[int, int], ...] = (
    (0, 6),
    (6, 9),
    (9, 3),
    (3, 0),
    (0, 1),
    (6, 7),
    (9, 10),
    (3, 4),
    (1, 7),
    (7, 10),
    (10, 4),
    (4, 1),
    (1, 2),
    (7, 8),
    (10, 11),
    (4, 5),
    (2, 8),
    (8, 11),
    (11, 5),
    (5, 2),
)

_CLOSED_CIRCUIT = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Output directory. Defaults to "
            "cuantica/quantum_closed_grouped_{image_size}_str{stride}[_tag]."
        ),
    )
    parser.add_argument("--tag", default="", help="Optional suffix for the output directory.")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=0,
        help="Process only the first N rows per selected split. Useful for smoke runs.",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--backend",
        choices=("numpy", "pennylane"),
        default="numpy",
        help="Quantum simulator backend. numpy is a batched statevector implementation of the same circuit.",
    )
    parser.add_argument(
        "--quantum-batch-size",
        type=int,
        default=512,
        help="Number of 2x2 patches simulated together by the numpy backend.",
    )
    parser.add_argument(
        "--allow-processing",
        action="store_true",
        help="Required for full, non-limited preprocessing because this is expensive.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help=(
            "Recompute files and allow metadata overwrite. Default is to skip existing "
            "feature maps and protect existing run metadata."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the manifest and print the planned work without writing outputs.",
    )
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
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _safe_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_")


def resolve_output_root(args: argparse.Namespace) -> Path:
    if args.output_root is not None:
        return args.output_root
    suffix = f"quantum_closed_grouped_{args.image_size}_str{args.stride}"
    if args.tag:
        suffix = f"{suffix}_{_safe_tag(args.tag)}"
    return DEFAULT_OUTPUT_BASE / suffix


def _make_closed_circuit():
    import pennylane as qml

    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def closed_circuit(params):
        for idx in range(N_QUBITS):
            qml.RY(params[idx], wires=idx)
            qml.Hadamard(wires=idx)

        for t in (0.05, 0.1):
            for qubit in range(N_QUBITS):
                qml.RX(t, wires=qubit)
                qml.RZ(t / 2, wires=qubit)
            for control, target in CLOSED_GRAPH:
                qml.CNOT(wires=[control, target])
                qml.RZ(math.pi / 3, wires=target)
                qml.CNOT(wires=[control, target])

        for qubit in range(N_QUBITS):
            qml.RY(math.pi / 2, wires=qubit)

        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    return closed_circuit


def get_closed_circuit():
    global _CLOSED_CIRCUIT
    if _CLOSED_CIRCUIT is None:
        _CLOSED_CIRCUIT = _make_closed_circuit()
    return _CLOSED_CIRCUIT


_NUMPY_GATE_CACHE: dict[str, np.ndarray] = {}
_CNOT_PERMUTATIONS: dict[tuple[int, int], np.ndarray] = {}
_Z_SIGNS: np.ndarray | None = None


def _wire_mask(wire: int) -> int:
    # Numpy tensor axes use wire 0 as the most significant basis bit, matching PennyLane.
    return 1 << (N_QUBITS - 1 - wire)


def _rx_matrix(angle: float) -> np.ndarray:
    half = angle / 2
    return np.array(
        [[math.cos(half), -1j * math.sin(half)], [-1j * math.sin(half), math.cos(half)]],
        dtype=np.complex64,
    )


def _ry_matrix(angle: float) -> np.ndarray:
    half = angle / 2
    return np.array(
        [[math.cos(half), -math.sin(half)], [math.sin(half), math.cos(half)]],
        dtype=np.complex64,
    )


def _rz_matrix(angle: float) -> np.ndarray:
    half = angle / 2
    return np.array(
        [[np.exp(-1j * half), 0.0], [0.0, np.exp(1j * half)]],
        dtype=np.complex64,
    )


def _cached_gate(name: str, angle: float) -> np.ndarray:
    key = f"{name}_{angle:.12g}"
    if key not in _NUMPY_GATE_CACHE:
        if name == "rx":
            _NUMPY_GATE_CACHE[key] = _rx_matrix(angle)
        elif name == "ry":
            _NUMPY_GATE_CACHE[key] = _ry_matrix(angle)
        elif name == "rz":
            _NUMPY_GATE_CACHE[key] = _rz_matrix(angle)
        else:
            raise ValueError(f"Unsupported gate: {name}")
    return _NUMPY_GATE_CACHE[key]


def _apply_single_qubit_gate_batch(state: np.ndarray, gate: np.ndarray, wire: int) -> np.ndarray:
    batch = state.shape[0]
    tensor = state.reshape((batch,) + (2,) * N_QUBITS)
    tensor = np.moveaxis(tensor, 1 + wire, -1)
    tensor = np.einsum("...i,ji->...j", tensor, gate, optimize=True)
    tensor = np.moveaxis(tensor, -1, 1 + wire)
    return np.ascontiguousarray(tensor.reshape(batch, -1))


def _cnot_permutation(control: int, target: int) -> np.ndarray:
    key = (control, target)
    if key not in _CNOT_PERMUTATIONS:
        control_mask = _wire_mask(control)
        target_mask = _wire_mask(target)
        basis = np.arange(2**N_QUBITS, dtype=np.int64)
        _CNOT_PERMUTATIONS[key] = np.where((basis & control_mask) != 0, basis ^ target_mask, basis)
    return _CNOT_PERMUTATIONS[key]


def _apply_cnot_batch(state: np.ndarray, control: int, target: int) -> np.ndarray:
    return np.ascontiguousarray(state[:, _cnot_permutation(control, target)])


def _z_signs() -> np.ndarray:
    global _Z_SIGNS
    if _Z_SIGNS is None:
        basis = np.arange(2**N_QUBITS, dtype=np.int64)
        signs = np.empty((2**N_QUBITS, N_QUBITS), dtype=np.float32)
        for wire in range(N_QUBITS):
            signs[:, wire] = np.where((basis & _wire_mask(wire)) == 0, 1.0, -1.0)
        _Z_SIGNS = signs
    return _Z_SIGNS


def _initial_state_batch(params: np.ndarray) -> np.ndarray:
    half = params / 2.0
    cos_half = np.cos(half, dtype=np.float32)
    sin_half = np.sin(half, dtype=np.float32)
    inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
    amp_zero = (cos_half + sin_half) * inv_sqrt2
    amp_one = (cos_half - sin_half) * inv_sqrt2

    batch = params.shape[0]
    state = np.ones((batch, 1), dtype=np.complex64)
    for wire in range(N_QUBITS):
        pair = np.stack([amp_zero[:, wire], amp_one[:, wire]], axis=1).astype(np.complex64)
        state = (state[:, :, None] * pair[:, None, :]).reshape(batch, -1)
    return np.ascontiguousarray(state)


def closed_circuit_numpy_batch(params: np.ndarray) -> np.ndarray:
    """Batched numpy statevector simulation of the closed PennyLane circuit."""
    if params.ndim != 2 or params.shape[1] != N_QUBITS:
        raise ValueError(f"Expected params with shape (batch, {N_QUBITS}), got {params.shape}.")

    state = _initial_state_batch(params.astype(np.float32, copy=False))
    for layer_angle in (0.05, 0.1):
        rx = _cached_gate("rx", layer_angle)
        rz = _cached_gate("rz", layer_angle / 2)
        for wire in range(N_QUBITS):
            state = _apply_single_qubit_gate_batch(state, rx, wire)
            state = _apply_single_qubit_gate_batch(state, rz, wire)
        entangle_rz = _cached_gate("rz", math.pi / 3)
        for control, target in CLOSED_GRAPH:
            state = _apply_cnot_batch(state, control, target)
            state = _apply_single_qubit_gate_batch(state, entangle_rz, target)
            state = _apply_cnot_batch(state, control, target)

    final_ry = _cached_gate("ry", math.pi / 2)
    for wire in range(N_QUBITS):
        state = _apply_single_qubit_gate_batch(state, final_ry, wire)

    probabilities = np.square(state.real, dtype=np.float32) + np.square(state.imag, dtype=np.float32)
    return (probabilities @ _z_signs()).astype(np.float32, copy=False)


def extract_patch_params_rgb_2x2(image: np.ndarray, stride: int) -> tuple[np.ndarray, int, int]:
    rows = list(range(0, image.shape[0] - 1, stride))
    cols = list(range(0, image.shape[1] - 1, stride))
    params = np.empty((len(rows) * len(cols), N_QUBITS), dtype=np.float32)
    index = 0
    for row in rows:
        for col in cols:
            params[index, :] = [
                image[row, col, 0],
                image[row, col, 1],
                image[row, col, 2],
                image[row, col + 1, 0],
                image[row, col + 1, 1],
                image[row, col + 1, 2],
                image[row + 1, col, 0],
                image[row + 1, col, 1],
                image[row + 1, col, 2],
                image[row + 1, col + 1, 0],
                image[row + 1, col + 1, 1],
                image[row + 1, col + 1, 2],
            ]
            index += 1
    return params * np.float32(math.pi), len(rows), len(cols)


def encode_patch_rgb_2x2(image: np.ndarray, row: int, col: int) -> np.ndarray:
    """Return the tutors' 12-value RGB patch ordering, scaled to [0, pi]."""
    values = np.array(
        [
            image[row, col, 0],
            image[row, col, 1],
            image[row, col, 2],
            image[row, col + 1, 0],
            image[row, col + 1, 1],
            image[row, col + 1, 2],
            image[row + 1, col, 0],
            image[row + 1, col, 1],
            image[row + 1, col, 2],
            image[row + 1, col + 1, 0],
            image[row + 1, col + 1, 1],
            image[row + 1, col + 1, 2],
        ],
        dtype=np.float64,
    )
    return values * math.pi


def quantum_convolve_closed(
    image: np.ndarray,
    stride: int,
    backend: str = "numpy",
    quantum_batch_size: int = 512,
) -> np.ndarray:
    """Apply the closed circuit to every 2x2 RGB patch."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image.shape}.")
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError(f"Image is too small for 2x2 patches: {image.shape}.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")
    if quantum_batch_size < 1:
        raise ValueError("quantum_batch_size must be >= 1.")

    if backend == "numpy":
        params, n_rows, n_cols = extract_patch_params_rgb_2x2(image, stride)
        flat_out = np.empty((params.shape[0], N_QUBITS), dtype=np.float32)
        for start in range(0, params.shape[0], quantum_batch_size):
            end = min(start + quantum_batch_size, params.shape[0])
            flat_out[start:end, :] = closed_circuit_numpy_batch(params[start:end])
        return flat_out.reshape(n_rows, n_cols, N_QUBITS)

    if backend != "pennylane":
        raise ValueError(f"Unsupported backend: {backend}")

    rows = list(range(0, image.shape[0] - 1, stride))
    cols = list(range(0, image.shape[1] - 1, stride))
    out = np.zeros((len(rows), len(cols), N_QUBITS), dtype=np.float32)
    circuit = get_closed_circuit()

    for out_row, row in enumerate(rows):
        for out_col, col in enumerate(cols):
            params = encode_patch_rgb_2x2(image, row, col)
            result = circuit(params)
            out[out_row, out_col, :] = np.asarray([float(value) for value in result], dtype=np.float32)

    return out


def config_payload(args: argparse.Namespace, output_root: Path) -> dict[str, Any]:
    return {
        "script": Path(__file__).name,
        "manifest": args.manifest,
        "output_root": output_root,
        "image_size": int(args.image_size),
        "stride": int(args.stride),
        "splits": list(args.splits),
        "limit_per_split": int(args.limit_per_split),
        "num_workers": int(args.num_workers),
        "backend": args.backend,
        "quantum_batch_size": int(args.quantum_batch_size),
        "circuit": "closed",
        "n_qubits": N_QUBITS,
        "output_channels": N_QUBITS,
        "closed_graph": [list(pair) for pair in CLOSED_GRAPH],
        "patch_size": "2x2 RGB",
        "patch_value_order": [
            "top_left_R",
            "top_left_G",
            "top_left_B",
            "top_right_R",
            "top_right_G",
            "top_right_B",
            "bottom_left_R",
            "bottom_left_G",
            "bottom_left_B",
            "bottom_right_R",
            "bottom_right_G",
            "bottom_right_B",
        ],
        "angle_mapping": "normalized_pixel_[0,1] * pi",
        "spatial_preprocessing": (
            "grouped_manifest_loader.load_image_from_path: RGB ROI, contrast 1.5, "
            "square replicate padding, Lanczos4 resize, float32 [0,1]"
        ),
        "existing_file_policy": (
            "skip existing outputs unless --overwrite-existing is explicitly passed"
        ),
    }


def build_tasks(
    args: argparse.Namespace,
    output_root: Path,
) -> list[dict[str, Any]]:
    manifest = load_grouped_manifest(args.manifest)
    tasks: list[dict[str, Any]] = []

    for split in SPLITS:
        if split not in args.splits:
            continue
        split_df = manifest[manifest["split"].astype(str).str.lower() == split].reset_index()
        if args.limit_per_split > 0:
            split_df = split_df.head(args.limit_per_split)

        for split_index, row in split_df.iterrows():
            prefix = split
            out_path = output_root / split / f"{prefix}_{split_index:06d}.pkl"
            tasks.append(
                {
                    "split": split,
                    "split_index": int(split_index),
                    "source_manifest_position": int(row["index"]),
                    "row_idx": _optional_int(row.get("row_idx")),
                    "ref": _optional_str(row.get("ref")),
                    "filename": _optional_str(row.get("filename")),
                    "label": int(row["label"]),
                    "stage": int(row["stage"]),
                    "group_id": str(row["group_id"]),
                    "img_path": str(row["img_path"]),
                    "quantum_path": str(out_path),
                    "image_size": int(args.image_size),
                    "stride": int(args.stride),
                    "backend": args.backend,
                    "quantum_batch_size": int(args.quantum_batch_size),
                    "overwrite_existing": bool(args.overwrite_existing),
                }
            )

    return tasks


def _optional_int(value: Any) -> int | str:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return int(value)
    except (TypeError, ValueError):
        return ""


def _optional_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except TypeError:
        pass
    return str(value)


def _process_task(task: dict[str, Any]) -> dict[str, Any]:
    start = time.time()
    output_path = Path(task["quantum_path"])
    result = dict(task)
    result.update(
        {
            "status": "pending",
            "output_shape": "",
            "output_min": "",
            "output_max": "",
            "runtime_seconds": "",
            "error": "",
        }
    )

    try:
        if output_path.exists() and not task["overwrite_existing"]:
            result["status"] = "skipped_existing"
            result["runtime_seconds"] = round(time.time() - start, 6)
            return result

        image = load_image_from_path(task["img_path"], target_size=int(task["image_size"]))
        features = quantum_convolve_closed(
            image,
            stride=int(task["stride"]),
            backend=str(task.get("backend", "numpy")),
            quantum_batch_size=int(task.get("quantum_batch_size", 512)),
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with temp_path.open("wb") as handle:
            pickle.dump(features, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(output_path)

        result["status"] = "processed"
        result["output_shape"] = "x".join(str(dim) for dim in features.shape)
        result["output_min"] = float(np.min(features))
        result["output_max"] = float(np.max(features))
        result["runtime_seconds"] = round(time.time() - start, 6)
        return result
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["runtime_seconds"] = round(time.time() - start, 6)
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def run_tasks(
    tasks: list[dict[str, Any]],
    num_workers: int,
    progress_every: int,
) -> list[dict[str, Any]]:
    if num_workers <= 1:
        results = []
        for index, task in enumerate(tasks, start=1):
            results.append(_process_task(task))
            maybe_print_progress(index, len(tasks), results[-1], progress_every)
        return results

    results = []
    ctx = get_context("spawn")
    with ctx.Pool(processes=num_workers) as pool:
        for index, result in enumerate(pool.imap_unordered(_process_task, tasks), start=1):
            results.append(result)
            maybe_print_progress(index, len(tasks), result, progress_every)
    return results


def maybe_print_progress(
    index: int,
    total: int,
    result: dict[str, Any],
    progress_every: int,
) -> None:
    if progress_every <= 0:
        return
    if index == 1 or index == total or index % progress_every == 0:
        print(
            f"[{index}/{total}] {result['status']} "
            f"{result['split']}#{result['split_index']} -> {result['quantum_path']}",
            flush=True,
        )


def write_quantum_manifest(output_root: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_root / "quantum_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "split_index",
        "source_manifest_position",
        "row_idx",
        "ref",
        "filename",
        "label",
        "stage",
        "group_id",
        "img_path",
        "quantum_path",
        "status",
        "output_shape",
        "output_min",
        "output_max",
        "runtime_seconds",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (SPLITS.index(item["split"]), item["split_index"])):
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return path


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(row["status"] for row in rows)
    split_counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        split_counts[split] = dict(Counter(row["status"] for row in split_rows))

    return {
        "total": len(rows),
        "status_counts": dict(status_counts),
        "split_status_counts": split_counts,
        "has_errors": bool(status_counts.get("error", 0)),
    }


def print_contract(args: argparse.Namespace, output_root: Path, tasks: list[dict[str, Any]]) -> None:
    counts = Counter(task["split"] for task in tasks)
    print("Quantum preprocessing contract")
    print(f"  Manifest: {args.manifest}")
    print(f"  Output root: {output_root}")
    print(f"  Circuit: closed only")
    print(f"  Backend: {args.backend}")
    print(f"  Quantum batch size: {args.quantum_batch_size}")
    print(f"  Output channels: {N_QUBITS}")
    print(f"  Image size: {args.image_size}x{args.image_size}")
    print(f"  Stride: {args.stride}")
    print(f"  Planned rows: {len(tasks)} ({dict(counts)})")
    print("  Existing outputs: skipped unless --overwrite-existing is set")


def ensure_output_metadata_is_safe(output_root: Path, overwrite_existing: bool) -> None:
    if overwrite_existing:
        return
    protected = [
        output_root / "config.json",
        output_root / "summary.json",
        output_root / "quantum_manifest.csv",
    ]
    existing = [path for path in protected if path.exists()]
    if existing:
        preview = ", ".join(str(path) for path in existing)
        raise SystemExit(
            "Output metadata already exists and will not be overwritten by default. "
            f"Choose a new --output-root/--tag or pass --overwrite-existing. Existing: {preview}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.image_size < 2:
        raise SystemExit("--image-size must be >= 2.")
    if args.stride < 1:
        raise SystemExit("--stride must be >= 1.")
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1.")
    if args.quantum_batch_size < 1:
        raise SystemExit("--quantum-batch-size must be >= 1.")

    output_root = resolve_output_root(args)
    tasks = build_tasks(args, output_root)
    print_contract(args, output_root, tasks)

    if args.dry_run:
        print("Dry run: no quantum files were written.")
        return 0

    if not args.allow_processing and args.limit_per_split <= 0:
        raise SystemExit(
            "Full quantum preprocessing is expensive. Pass --allow-processing "
            "or use --limit-per-split for a small smoke run."
        )

    ensure_output_metadata_is_safe(output_root, overwrite_existing=args.overwrite_existing)
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "config.json", config_payload(args, output_root))

    started = time.time()
    rows = run_tasks(tasks, num_workers=args.num_workers, progress_every=args.progress_every)
    manifest_path = write_quantum_manifest(output_root, rows)
    summary = summarize_results(rows)
    summary["elapsed_seconds"] = round(time.time() - started, 6)
    summary["manifest_path"] = str(manifest_path)
    _write_json(output_root / "summary.json", summary)

    print(f"Manifest written: {manifest_path}")
    print(f"Summary: {summary}")
    return 1 if summary["has_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
