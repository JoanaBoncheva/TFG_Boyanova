"""Optuna for DenseNet121 on k-channel quantum feature maps.

Fixed model family: DenseNet121 with conv0 adapted to selected quantum channels.
The official test split is excluded from the CV pool and is not loaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_grouped_quantum_densenet_channels as qdc  # noqa: E402

DEFAULT_OUTPUT_ROOT = REPO_ROOT / "optuna_results" / "grouped_quantum_densenet_channels"
SELECTION_ORDER = ("val_mcc", "val_f1", "val_pr_auc")
FOLD_SELECTION_MODE = "val_mcc_rank"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantum-root", type=Path, default=qdc.DEFAULT_QUANTUM_ROOT)
    parser.add_argument("--quantum-manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="quantum_densenet_channels_cv_valmcc_alpha03_06")
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--loss", choices=("focal", "cross_entropy", "auto"), default="auto")
    parser.add_argument("--channel-mode", choices=("all", "topk", "list"), default="topk")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--channels", default="")
    parser.add_argument("--normalization", choices=("train_standardize", "minmax_train", "none"), default="train_standardize")
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--unfreeze-blocks", type=int, default=0, choices=(0, 1, 2, 3, 4))
    parser.add_argument("--train-conv0", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reinit-conv0", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260611)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-pruner", action="store_true")
    parser.add_argument("--pruner-startup-trials", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=qdc.json_default) + "\n", encoding="utf-8")


def safe_tag(value: str) -> str:
    return qdc.safe_tag(value)


def resolve_manifest(args: argparse.Namespace) -> Path:
    return args.quantum_manifest if args.quantum_manifest is not None else args.quantum_root / "quantum_manifest.csv"


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = safe_tag(args.tag) if args.tag else "run"
    mode = "all12" if args.channel_mode == "all" else f"{args.channel_mode}{args.top_k if args.channel_mode == 'topk' else ''}"
    return args.output_root / f"{stamp}_quantum_densenet_{mode}_{tag}"


def load_cv_pool(args: argparse.Namespace) -> pd.DataFrame:
    pool = qdc.read_quantum_manifest(resolve_manifest(args), allowed_splits={"train", "val"}, check_paths=True)
    if pool.empty:
        raise ValueError("Train+val quantum CV pool is empty.")
    return pool.reset_index(drop=True)


def sample_trial_params(trial, args: argparse.Namespace) -> dict[str, Any]:
    loss_name = trial.suggest_categorical("loss", ["focal", "cross_entropy"]) if args.loss == "auto" else args.loss
    params = {
        "dropout_rate": trial.suggest_float("dropout_rate", 0.10, 0.70),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "loss": loss_name,
    }
    if loss_name == "focal":
        params["focal_alpha"] = trial.suggest_float("focal_alpha", 0.3, 0.6, step=0.1)
        params["focal_gamma"] = trial.suggest_float("focal_gamma", 0.5, 5.0, step=0.5)
    return params


def fold_args(args: argparse.Namespace, params: dict[str, Any], seed: int) -> argparse.Namespace:
    return argparse.Namespace(
        quantum_root=args.quantum_root,
        quantum_manifest=resolve_manifest(args),
        output_root=args.output_root,
        tag=args.tag,
        model_key="quantum_densenet_channels_cv_fold",
        params_json=None,
        epochs=args.epochs,
        batch_size=int(params["batch_size"]),
        learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        dropout_rate=float(params["dropout_rate"]),
        loss=params["loss"],
        focal_alpha=float(params.get("focal_alpha", 0.6)),
        focal_gamma=float(params.get("focal_gamma", 3.5)),
        selection_mode=FOLD_SELECTION_MODE,
        patience=args.patience,
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
        min_lr=args.min_lr,
        threshold=args.threshold,
        seed=seed,
        num_workers=args.num_workers,
        device=args.device,
        channel_mode=args.channel_mode,
        top_k=args.top_k,
        channels=args.channels,
        normalization=args.normalization,
        weights=args.weights,
        unfreeze_blocks=args.unfreeze_blocks,
        train_conv0=args.train_conv0,
        reinit_conv0=args.reinit_conv0,
        limit_train=0,
        limit_val=0,
        limit_test=0,
        dry_run=False,
        smoke=False,
        smoke_epochs=1,
        smoke_limit_per_split=4,
        allow_training=True,
        eval_test_final=False,
    )


def clean_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key not in {"pred", "prob_class_0", "prob_class_1", "logits"}}


def prefixed_metrics(metrics: dict[str, Any], prefix: str = "val") -> dict[str, Any]:
    keys = ["loss", "accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]
    return {f"{prefix}_{key}": metrics.get(key) for key in keys}


def run_fold(trial, args: argparse.Namespace, params: dict[str, Any], train_rows: pd.DataFrame, val_rows: pd.DataFrame, fold_idx: int, device) -> dict[str, Any]:
    import torch

    seed = int(args.seed + trial.number * 100 + fold_idx)
    qdc.set_seed(seed, cuda=device.type == "cuda")
    fargs = fold_args(args, params, seed)
    rows_by_split = {"train": train_rows.reset_index(drop=True), "val": val_rows.reset_index(drop=True)}
    leakage = qdc.validate_no_group_leakage(rows_by_split)
    if leakage["has_group_leakage"]:
        raise RuntimeError(f"Group leakage inside CV fold {fold_idx}: {leakage}")
    channel_stats = qdc.compute_channel_stats(rows_by_split["train"])
    selected_channels = qdc.select_channels(fargs, channel_stats)
    train_dataset = qdc.QuantumDenseNetChannelsDataset(rows_by_split["train"], selected_channels, channel_stats, fargs.normalization)
    val_dataset = qdc.QuantumDenseNetChannelsDataset(rows_by_split["val"], selected_channels, channel_stats, fargs.normalization)
    train_loader = qdc.make_loader(train_dataset, fargs.batch_size, shuffle=True, num_workers=fargs.num_workers)
    val_loader = qdc.make_loader(val_dataset, fargs.batch_size, shuffle=False, num_workers=fargs.num_workers)
    model = qdc.create_model(fargs, input_channels=len(selected_channels), device=device)
    criterion = qdc.create_criterion(fargs)
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=fargs.learning_rate, weight_decay=fargs.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=fargs.lr_patience, factor=fargs.lr_factor, min_lr=fargs.min_lr)
    best_rank = None
    best_metrics = None
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = qdc.train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = qdc.evaluate(model, val_loader, criterion, device, args.threshold)
        scheduler.step(val_metrics["loss"])
        rank = qdc.validation_rank(val_metrics, FOLD_SELECTION_MODE)
        history.append({"epoch": epoch, "train_loss_optim": train_loss, "lr": optimizer.param_groups[0]["lr"], **prefixed_metrics(val_metrics)})
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_metrics = clean_metrics(val_metrics)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        trial.report(float(val_metrics.get("mcc") or 0.0), step=(fold_idx - 1) * args.epochs + epoch)
        print(
            f"Trial {trial.number} | Fold {fold_idx}/{args.cv_folds} | Epoch {epoch}/{args.epochs} | "
            f"val_mcc={val_metrics['mcc']:.4f} val_f1={val_metrics['f1']:.4f} val_loss={val_metrics['loss']:.4f}",
            flush=True,
        )
        if trial.should_prune():
            import optuna

            raise optuna.TrialPruned()
        if stale >= args.patience:
            print(f"Early stopping trial {trial.number} fold {fold_idx} at epoch {epoch}", flush=True)
            break
    if best_metrics is None or best_rank is None:
        raise RuntimeError(f"No validation metrics collected for fold {fold_idx}")
    return {
        "fold": int(fold_idx),
        "best_epoch": int(best_epoch),
        "selected_channels": selected_channels,
        "train_n": int(len(train_rows)),
        "val_n": int(len(val_rows)),
        "train_groups": int(train_rows["group_id"].nunique()),
        "val_groups": int(val_rows["group_id"].nunique()),
        "best_rank": [float(value) for value in best_rank],
        "metrics": best_metrics,
        "history": history,
    }


def mean_metrics(fold_results: list[dict[str, Any]]) -> dict[str, float]:
    keys = ["loss", "accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc"]
    out = {}
    for key in keys:
        values = [result["metrics"].get(key) for result in fold_results]
        finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
        out[key] = float(np.mean(finite)) if finite else float("nan")
    return out


def objective(trial, args: argparse.Namespace, cv_pool: pd.DataFrame, device) -> float:
    params = sample_trial_params(trial, args)
    groups = cv_pool["group_id"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=int(args.cv_folds))
    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(cv_pool, cv_pool["label"].to_numpy(), groups), start=1):
        train_rows = cv_pool.iloc[train_idx].reset_index(drop=True)
        val_rows = cv_pool.iloc[val_idx].reset_index(drop=True)
        fold_results.append(run_fold(trial, args, params, train_rows, val_rows, fold_idx, device))
    means = mean_metrics(fold_results)
    trial.set_user_attr("val_f1", means["f1"])
    trial.set_user_attr("val_mcc", means["mcc"])
    trial.set_user_attr("val_pr_auc", means["pr_auc"])
    trial.set_user_attr("val_roc_auc", means["roc_auc"])
    trial.set_user_attr("val_loss", means["loss"])
    trial.set_user_attr("best_epoch", int(np.median([result["best_epoch"] for result in fold_results])))
    trial.set_user_attr("fold_best_epochs", [int(result["best_epoch"]) for result in fold_results])
    trial.set_user_attr("fold_selected_channels", [result["selected_channels"] for result in fold_results])
    trial.set_user_attr("fold_metrics", fold_results)
    trial.set_user_attr("loss_effective", params["loss"])
    trial.set_user_attr("test_not_loaded", True)
    return float(means["mcc"] if math.isfinite(means["mcc"]) else 0.0)


def select_best_trial(study) -> Any:
    completed = [trial for trial in study.trials if trial.state.name == "COMPLETE"]
    if not completed:
        raise RuntimeError("No completed Optuna trials are available.")
    return max(
        completed,
        key=lambda trial: (
            float(trial.user_attrs.get("val_mcc", -float("inf"))),
            float(trial.user_attrs.get("val_f1", -float("inf"))),
            float(trial.user_attrs.get("val_pr_auc") or 0.0),
            -int(trial.number),
        ),
    )


def save_outputs(output_dir: Path, args: argparse.Namespace, study, best_trial, cv_pool: pd.DataFrame) -> None:
    study.trials_dataframe().to_csv(output_dir / "trials.csv", index=False)
    study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False)
    cv_pool.to_csv(output_dir / "cv_pool_train_val_manifest_used.csv", index=False)
    fold_rows = []
    for fold_result in best_trial.user_attrs.get("fold_metrics", []):
        row = {
            "fold": fold_result["fold"],
            "best_epoch": fold_result["best_epoch"],
            "selected_channels": ",".join(str(value) for value in fold_result["selected_channels"]),
            "train_n": fold_result["train_n"],
            "val_n": fold_result["val_n"],
            "train_groups": fold_result["train_groups"],
            "val_groups": fold_result["val_groups"],
        }
        row.update(prefixed_metrics(fold_result["metrics"]))
        fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(output_dir / "fold_metrics_best_trial.csv", index=False)
    best_params = dict(best_trial.params)
    best_params.update(
        {
            "loss": best_trial.user_attrs["loss_effective"],
            "channel_mode": args.channel_mode,
            "top_k": args.top_k if args.channel_mode == "topk" else None,
            "channels": args.channels if args.channel_mode == "list" else None,
            "normalization": args.normalization,
            "weights": args.weights,
            "unfreeze_blocks": args.unfreeze_blocks,
            "train_conv0": args.train_conv0,
            "reinit_conv0": args.reinit_conv0,
        }
    )
    payload = {
        "params": best_params,
        "trial_number": int(best_trial.number),
        "selection_order": list(SELECTION_ORDER),
        "selection_criterion": "mean_val_mcc_across_groupkfold_then_val_f1_then_val_pr_auc",
        "score_definition": "mean_val_mcc_across_groupkfold_folds",
        "fold_checkpoint_selection_mode": FOLD_SELECTION_MODE,
        "fold_checkpoint_selection_order": qdc.selection_label(FOLD_SELECTION_MODE),
        "val_f1": best_trial.user_attrs["val_f1"],
        "val_mcc": best_trial.user_attrs["val_mcc"],
        "val_pr_auc": best_trial.user_attrs["val_pr_auc"],
        "val_roc_auc": best_trial.user_attrs["val_roc_auc"],
        "val_loss": best_trial.user_attrs["val_loss"],
        "best_epoch_median": best_trial.user_attrs["best_epoch"],
        "fold_best_epochs": best_trial.user_attrs["fold_best_epochs"],
        "fold_selected_channels": best_trial.user_attrs["fold_selected_channels"],
        "test_not_loaded": True,
    }
    write_json(output_dir / "best_params.json", payload)
    write_json(output_dir / "val_metrics_best.json", {key: payload[key] for key in ["val_f1", "val_mcc", "val_pr_auc", "val_roc_auc", "val_loss", "best_epoch_median"]})
    write_json(
        output_dir / "summary.json",
        {
            "script": Path(__file__).name,
            "quantum_manifest": resolve_manifest(args),
            "cv_pool_splits": ["train", "val"],
            "cv_pool_n": int(len(cv_pool)),
            "cv_pool_groups": int(cv_pool["group_id"].nunique()),
            "official_test_excluded": True,
            "test_not_loaded": True,
            "cv_protocol": "GroupKFold over official train+val pool by group_id; official test excluded",
            "cv_folds": int(args.cv_folds),
            "selection_order": list(SELECTION_ORDER),
            "selection_criterion": "val_mcc_primary_then_val_f1_then_val_pr_auc",
            "fold_checkpoint_selection_mode": FOLD_SELECTION_MODE,
            "fold_checkpoint_selection_order": qdc.selection_label(FOLD_SELECTION_MODE),
            "channel_mode": args.channel_mode,
            "top_k": args.top_k,
            "input_contract": "DenseNet121 conv0 replaced to selected quantum channel count; conv0 reinitialized and trainable by default",
            "loss_space": args.loss,
            "focal_alpha_space_if_focal": [0.3, 0.6],
            "trials": args.trials,
            "epochs": args.epochs,
            "best_trial_number": int(best_trial.number),
        },
    )
    with (output_dir / "outputs_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "description", "selection_role"])
        writer.writerow(["best_params.json", "best parameters selected by mean val_mcc then val_f1 then val_pr_auc", "validation_cv_only"])
        writer.writerow(["trials.csv", "Optuna trials dataframe", "validation_cv_only"])
        writer.writerow(["val_metrics_best.json", "mean validation metrics for best trial across GroupKFold folds", "validation_cv_only"])
        writer.writerow(["fold_metrics_best_trial.csv", "per-fold validation metrics for best trial", "validation_cv_only"])
        writer.writerow(["cv_pool_train_val_manifest_used.csv", "official train+val pool used for GroupKFold CV", "traceability"])
        writer.writerow(["summary.json", "guardrails and protocol summary", "audit"])


def run_optuna(args: argparse.Namespace) -> Path:
    import optuna
    from optuna.pruners import MedianPruner, NopPruner

    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv_pool = load_cv_pool(args)
    cv_pool.to_csv(output_dir / "cv_pool_train_val_manifest_used.csv", index=False)
    config = {
        "script": Path(__file__).name,
        "quantum_manifest": resolve_manifest(args),
        "output_dir": output_dir,
        "args": vars(args),
        "selection_order": list(SELECTION_ORDER),
        "fold_checkpoint_selection_mode": FOLD_SELECTION_MODE,
        "fold_checkpoint_selection_order": qdc.selection_label(FOLD_SELECTION_MODE),
        "focal_alpha_space_if_focal": [0.3, 0.6],
        "test_usage": "official test split not loaded; not used for Optuna scheduler early stopping params loss thresholds or strategy",
    }
    write_json(output_dir / "config.json", config)
    if args.dry_run:
        write_json(output_dir / "summary.json", {**config, "dry_run": True, "cv_pool_n": int(len(cv_pool)), "cv_pool_groups": int(cv_pool["group_id"].nunique())})
        print("Dry run only. No Optuna study created, no training run started.")
        print(f"CV pool: n={len(cv_pool)} groups={cv_pool['group_id'].nunique()} folds={args.cv_folds}")
        return output_dir
    if args.cv_folds < 2 or cv_pool["group_id"].nunique() < args.cv_folds:
        raise ValueError("Invalid GroupKFold setup.")

    device = qdc.resolve_device(args.device)
    n_trials = 1 if args.smoke else args.trials
    pruner = NopPruner() if args.no_pruner else MedianPruner(n_startup_trials=args.pruner_startup_trials)
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{output_dir / 'study.db'}")
    study_name = args.study_name or f"grouped_quantum_densenet_channels_{args.channel_mode}_{args.top_k}"
    study = optuna.create_study(study_name=study_name, direction="maximize", sampler=sampler, pruner=pruner, storage=storage, load_if_exists=False)
    if args.loss == "auto":
        study.enqueue_trial({"loss": "focal"})
        study.enqueue_trial({"loss": "cross_entropy"})
    study.optimize(lambda trial: objective(trial, args, cv_pool, device), n_trials=n_trials, gc_after_trial=True)
    best_trial = select_best_trial(study)
    save_outputs(output_dir, args, study, best_trial, cv_pool)
    print(
        "Best trial by validation CV rank: "
        f"#{best_trial.number} val_mcc={best_trial.user_attrs['val_mcc']:.4f} "
        f"val_f1={best_trial.user_attrs['val_f1']:.4f} val_pr_auc={best_trial.user_attrs['val_pr_auc']}",
        flush=True,
    )
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.trials < 1:
        raise SystemExit("--trials must be at least 1.")
    if args.loss == "auto" and args.trials < 2 and not args.smoke:
        raise SystemExit("--loss auto requires --trials >= 2 so focal and cross_entropy can both be sampled.")
    print("Grouped quantum DenseNet k-channel Optuna contract")
    print(f"Quantum manifest: {resolve_manifest(args)}")
    print(f"Channel mode: {args.channel_mode} top_k={args.top_k} channels={args.channels or 'auto'}")
    print("Model: DenseNet121 with conv0 adapted to selected quantum channels")
    print("Selection: mean val_mcc across GroupKFold folds -> val_f1 -> val_pr_auc")
    print("Focal alpha search space when focal loss is active: 0.3..0.6 step 0.1")
    print("Test usage: official test split excluded from CV pool and not loaded")
    run_optuna(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
