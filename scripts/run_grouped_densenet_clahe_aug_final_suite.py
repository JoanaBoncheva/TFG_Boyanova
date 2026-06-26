"""Run the four predefined final grouped DenseNet CLAHE augmentation branches.

The suite runs branches sequentially, writes per-branch logs, records params
sources and statuses, and continues after failures unless --stop-on-fail is set.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_grouped_densenet_clahe_aug_final import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_ROOT,
    STRATEGIES,
    _candidate_param_files,
    _safe_tag,
)


TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_grouped_densenet_clahe_aug_final.py"


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = sorted({key for row in rows for key in row})
    else:
        fieldnames = [
            "strategy",
            "status",
            "returncode",
            "output_dir",
            "params_source",
            "started_at",
            "finished_at",
            "duration_seconds",
        ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _find_params_file(params_root: Path | None, strategy: str) -> Path | None:
    if params_root is None:
        return None
    for candidate in _candidate_param_files(params_root, strategy):
        if candidate.exists():
            return candidate
    return None


def _parse_output_dir(stdout: str) -> str | None:
    for line in stdout.splitlines():
        marker = "Outputs saved in:"
        if marker in line:
            return line.split(marker, 1)[1].strip()
    return None


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _build_command(args: argparse.Namespace, suite_dir: Path, strategy: str) -> tuple[list[str], str]:
    params_file = _find_params_file(Path(args.params_root) if args.params_root else None, strategy)
    params_source = str(params_file) if params_file else ("embedded_known_params" if args.use_known_optuna_params else "missing")

    command = [
        args.python,
        str(TRAIN_SCRIPT),
        "--strategy",
        strategy,
        "--manifest",
        args.manifest,
        "--output-root",
        str(suite_dir / "runs"),
        "--tag",
        f"{args.tag}_{strategy}",
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--lr-patience",
        str(args.lr_patience),
        "--lr-factor",
        str(args.lr_factor),
        "--min-lr",
        str(args.min_lr),
        "--target-size",
        str(args.target_size),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--selection-mode",
        args.selection_mode,
        "--histogram-every",
        str(args.histogram_every),
        "--activation-histogram-batches",
        str(args.activation_histogram_batches),
    ]
    if not args.tensorboard_log:
        command.append("--no-tensorboard-log")
    if args.batch_size is not None:
        command += ["--batch-size", str(args.batch_size)]
    if params_file is not None:
        command += ["--params-json", str(params_file)]
    elif args.use_known_optuna_params:
        command.append("--use-known-optuna-params")
    if args.dry_run:
        command.append("--dry-run")
    if args.smoke:
        command.append("--smoke")
        command += ["--smoke-epochs", str(args.smoke_epochs)]
        command += ["--smoke-max-train", str(args.smoke_max_train)]
        command += ["--smoke-max-val", str(args.smoke_max_val)]
        command += ["--smoke-max-test", str(args.smoke_max_test)]
    if args.force_cpu:
        command.append("--force-cpu")
    return command, params_source


def _run_branch(args: argparse.Namespace, suite_dir: Path, strategy: str) -> dict[str, Any]:
    logs_dir = suite_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    command, params_source = _build_command(args, suite_dir, strategy)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    start_time = time.time()
    print(f"\n=== {strategy} ===")
    print(" ".join(command))
    completed = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    duration = time.time() - start_time
    finished = datetime.now().astimezone().isoformat(timespec="seconds")
    stdout_path = logs_dir / f"{strategy}.stdout.log"
    stderr_path = logs_dir / f"{strategy}.stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    output_dir = _parse_output_dir(completed.stdout)
    status = "completed" if completed.returncode == 0 and (args.dry_run or output_dir) else "failed"
    if completed.returncode == 0 and args.dry_run:
        status = "dry_run_ok"
    row = {
        "strategy": strategy,
        "status": status,
        "returncode": completed.returncode,
        "params_source": params_source,
        "output_dir": output_dir,
        "stdout_log": _display_path(stdout_path),
        "stderr_log": _display_path(stderr_path),
        "started_at": started,
        "finished_at": finished,
        "duration_seconds": round(duration, 3),
        "command": " ".join(command),
    }
    print(f"{strategy}: {status} (returncode={completed.returncode})")
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.splitlines()[-8:])
        if tail:
            print(tail)
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--suite-name", default=None)
    parser.add_argument("--tag", default="clahe_final_suite")
    parser.add_argument("--params-root", default=None, help="Directory with per-strategy grouped best_params JSON files.")
    parser.add_argument("--use-known-optuna-params", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-mode", choices=("val_rank", "val_loss"), default="val_rank")
    parser.add_argument("--tensorboard-log", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--histogram-every", type=int, default=1)
    parser.add_argument("--activation-histogram-batches", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--smoke-max-train", type=int, default=12)
    parser.add_argument("--smoke-max-val", type=int, default=6)
    parser.add_argument("--smoke-max-test", type=int, default=6)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    args.manifest = str(Path(args.manifest))
    args.output_root = str(Path(args.output_root))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    suite_name = args.suite_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_safe_tag(args.tag)}"
    if args.dry_run and not suite_name.endswith("_dry_run"):
        suite_name += "_dry_run"
    if args.smoke and not suite_name.endswith("_smoke"):
        suite_name += "_smoke"
    suite_dir = Path(args.output_root) / suite_name
    suite_dir.mkdir(parents=True, exist_ok=False)

    suite_config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "suite_dir": str(suite_dir),
        "manifest": args.manifest,
        "strategies": list(STRATEGIES),
        "dry_run": bool(args.dry_run),
        "smoke": bool(args.smoke),
        "tensorboard_log": bool(args.tensorboard_log),
        "histogram_every": int(args.histogram_every),
        "activation_histogram_batches": int(args.activation_histogram_batches),
        "continues_after_failure": not bool(args.stop_on_fail),
        "apply_clahe": True,
        "selection_criterion": "val_f1_primary_then_val_mcc_then_val_pr_auc",
        "checkpoint_tiebreakers": ["val_roc_auc", "negative_val_loss"],
        "test_usage_contract": "test evaluated only inside branch after best validation checkpoint",
    }
    _write_json(suite_dir / "suite_config.json", suite_config)

    rows: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        row = _run_branch(args, suite_dir, strategy)
        rows.append(row)
        _write_json(suite_dir / "suite_manifest.json", {"config": suite_config, "branches": rows})
        _write_csv(suite_dir / "suite_manifest.csv", rows)
        if row["status"] not in {"completed", "dry_run_ok"} and args.stop_on_fail:
            break

    summary = {
        "completed": sum(row["status"] == "completed" for row in rows),
        "dry_run_ok": sum(row["status"] == "dry_run_ok" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
        "total_attempted": len(rows),
    }
    suite_config["summary"] = summary
    _write_json(suite_dir / "suite_manifest.json", {"config": suite_config, "branches": rows})
    _write_csv(suite_dir / "suite_manifest.csv", rows)
    print(f"\nSuite manifest: {suite_dir / 'suite_manifest.csv'}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
