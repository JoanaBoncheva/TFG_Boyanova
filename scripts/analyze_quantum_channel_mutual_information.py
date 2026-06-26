"""Explore train-only mutual information for quantum channel selection.

This diagnostic compares the current variance-based top-k channel selection
against a label-aware mutual-information ranking computed only on the official
train split. It is post-hoc and must not reopen model or checkpoint selection.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif


N_CHANNELS = 12

CHANNEL_SEMANTICS = {
    0: ("top_left", "R"),
    1: ("top_left", "G"),
    2: ("top_left", "B"),
    6: ("top_right", "R"),
    7: ("top_right", "G"),
    8: ("top_right", "B"),
    9: ("bottom_left", "R"),
    10: ("bottom_left", "G"),
    11: ("bottom_left", "B"),
    3: ("bottom_right", "R"),
    4: ("bottom_right", "G"),
    5: ("bottom_right", "B"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantum-root", type=Path, required=True)
    parser.add_argument("--channel-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--selected-channels", default="11,5,8,2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "case"


def parse_channels(value: str) -> list[int]:
    channels = [int(item.strip()) for item in value.split(",") if item.strip()]
    bad = [channel for channel in channels if channel < 0 or channel >= N_CHANNELS]
    if bad:
        raise ValueError(f"Channel ids out of range 0-{N_CHANNELS - 1}: {bad}")
    return channels


def load_feature(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        arr = np.asarray(pickle.load(handle), dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != N_CHANNELS:
        raise ValueError(f"Expected (H,W,12), got {arr.shape} from {path}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {path}")
    return arr


def read_manifest(quantum_root: Path) -> pd.DataFrame:
    manifest_path = quantum_root / "quantum_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path)
    train = manifest[manifest["split"].astype(str).str.lower().eq("train")].copy().reset_index(drop=True)
    if train.empty:
        raise ValueError("Train split is empty in quantum manifest.")
    fixed_paths = []
    for split, path in zip(train["split"], train["quantum_path"]):
        p = Path(str(path))
        if not p.exists():
            p = quantum_root / str(split) / p.name
        if not p.exists():
            raise FileNotFoundError(f"Missing quantum map: {p}")
        fixed_paths.append(p)
    train["quantum_path"] = [str(path) for path in fixed_paths]
    train["label"] = train["label"].astype(int)
    return train


def image_channel_summaries(train: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, Any]] = []
    first_arr: np.ndarray | None = None
    for idx, row in train.iterrows():
        path = Path(row["quantum_path"])
        arr = load_feature(path)
        if first_arr is None:
            first_arr = arr
        ref = row.get("ref", path.stem)
        flat = arr.reshape(-1, N_CHANNELS)
        means = flat.mean(axis=0)
        stds = flat.std(axis=0)
        abs_means = np.abs(flat).mean(axis=0)
        energies = np.square(flat).mean(axis=0)
        q10 = np.quantile(flat, 0.10, axis=0)
        q90 = np.quantile(flat, 0.90, axis=0)
        for channel in range(N_CHANNELS):
            position, rgb = CHANNEL_SEMANTICS[channel]
            rows.append(
                {
                    "row_index": int(idx),
                    "ref": ref,
                    "filename": row.get("filename", ""),
                    "label": int(row["label"]),
                    "group_id": row.get("group_id", ""),
                    "quantum_path": str(path),
                    "channel": channel,
                    "patch_position": position,
                    "rgb_component": rgb,
                    "mean": float(means[channel]),
                    "std": float(stds[channel]),
                    "abs_mean": float(abs_means[channel]),
                    "energy": float(energies[channel]),
                    "q10": float(q10[channel]),
                    "q90": float(q90[channel]),
                    "iqr_10_90": float(q90[channel] - q10[channel]),
                }
            )
    if first_arr is None:
        raise RuntimeError("No train arrays loaded.")
    return pd.DataFrame(rows), first_arr


def mi_by_channel(summary: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_names = ["mean", "std", "abs_mean", "energy", "iqr_10_90"]
    labels = (
        summary[["row_index", "label"]]
        .drop_duplicates()
        .sort_values("row_index")["label"]
        .to_numpy(dtype=int)
    )
    rows = []
    for feature in feature_names:
        pivot = summary.pivot(index="row_index", columns="channel", values=feature).sort_index()
        mi = mutual_info_classif(
            pivot.to_numpy(dtype=np.float64),
            labels,
            discrete_features=False,
            random_state=seed,
        )
        for channel, value in zip(pivot.columns, mi):
            position, rgb = CHANNEL_SEMANTICS[int(channel)]
            rows.append(
                {
                    "channel": int(channel),
                    "patch_position": position,
                    "rgb_component": rgb,
                    "summary_feature": feature,
                    "mutual_information": float(value),
                }
            )
    long = pd.DataFrame(rows)
    wide = long.pivot(index=["channel", "patch_position", "rgb_component"], columns="summary_feature", values="mutual_information").reset_index()
    wide["mi_mean_across_summaries"] = wide[feature_names].mean(axis=1)
    wide["mi_max_across_summaries"] = wide[feature_names].max(axis=1)
    wide["mi_primary_mean_feature"] = wide["mean"]
    return long, wide


def comparison_table(mi_wide: pd.DataFrame, channel_stats: pd.DataFrame, selected_channels: list[int]) -> pd.DataFrame:
    stats = channel_stats.copy()
    if "channel" not in stats.columns or "variance_train" not in stats.columns:
        raise ValueError("channel_stats must include channel and variance_train columns.")
    stats["channel"] = stats["channel"].astype(int)
    out = mi_wide.merge(stats[["channel", "variance_train", "mean_train", "std_train", "min_train", "max_train"]], on="channel", how="left")
    out["variance_rank"] = out["variance_train"].rank(ascending=False, method="min").astype(int)
    out["mi_rank_primary_mean"] = out["mi_primary_mean_feature"].rank(ascending=False, method="min").astype(int)
    out["mi_rank_mean_across_summaries"] = out["mi_mean_across_summaries"].rank(ascending=False, method="min").astype(int)
    out["mi_rank_max_across_summaries"] = out["mi_max_across_summaries"].rank(ascending=False, method="min").astype(int)
    out["selected_by_variance_current"] = out["channel"].isin(selected_channels)
    return out.sort_values(["mi_rank_primary_mean", "variance_rank", "channel"]).reset_index(drop=True)


def normalize(values: pd.Series) -> pd.Series:
    arr = values.astype(float)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo:
        return pd.Series(np.zeros(len(arr)), index=values.index)
    return (arr - lo) / (hi - lo)


def save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_outputs(comparison: pd.DataFrame, mi_long: pd.DataFrame, first_arr: np.ndarray, selected_channels: list[int], figures_dir: Path) -> list[Path]:
    sns.set_theme(style="whitegrid", context="notebook")
    figures: list[Path] = []
    ordered = comparison.sort_values("channel").copy()
    ordered["variance_norm"] = normalize(ordered["variance_train"])
    ordered["mi_primary_norm"] = normalize(ordered["mi_primary_mean_feature"])
    melted = ordered.melt(
        id_vars=["channel", "selected_by_variance_current", "patch_position", "rgb_component"],
        value_vars=["variance_norm", "mi_primary_norm"],
        var_name="criterion",
        value_name="normalized_score",
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=melted, x="channel", y="normalized_score", hue="criterion", ax=ax)
    for channel in selected_channels:
        ax.axvline(channel - 0.5, color="#333333", alpha=0.08)
    ax.set_title("Quantum channel selection: variance vs train-only mutual information")
    ax.set_ylabel("Normalized score within criterion")
    ax.set_xlabel("Quantum channel")
    ax.legend(title="")
    figures.append(save_fig(fig, figures_dir / "quantum_channel_selection_variance_vs_mi_bars.png"))

    heat = mi_long.pivot(index="summary_feature", columns="channel", values="mutual_information")
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    sns.heatmap(heat, cmap="mako", annot=True, fmt=".3f", linewidths=0.4, ax=ax)
    ax.set_title("Train-only mutual information by channel summary")
    figures.append(save_fig(fig, figures_dir / "quantum_channel_mutual_information_heatmap.png"))

    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.scatter(comparison["variance_rank"], comparison["mi_rank_primary_mean"], s=80, color="#4C72B0")
    for _, row in comparison.iterrows():
        color = "#D55E00" if bool(row["selected_by_variance_current"]) else "#333333"
        ax.annotate(str(int(row["channel"])), (row["variance_rank"], row["mi_rank_primary_mean"]), xytext=(4, 4), textcoords="offset points", color=color)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("Variance rank (1 = highest)")
    ax.set_ylabel("MI rank using channel mean (1 = highest)")
    ax.set_title("Rank agreement: variance vs mutual information")
    figures.append(save_fig(fig, figures_dir / "quantum_channel_rank_scatter_variance_vs_mi.png"))

    top_var = comparison.sort_values("variance_rank").head(4)["channel"].astype(int).tolist()
    top_mi = comparison.sort_values("mi_rank_primary_mean").head(4)["channel"].astype(int).tolist()
    channels = list(dict.fromkeys(top_var + top_mi))
    ncols = len(channels)
    fig, axes = plt.subplots(2, ncols, figsize=(max(9, 2.4 * ncols), 4.6))
    if ncols == 1:
        axes = np.asarray([[axes[0]], [axes[1]]])
    for col, channel in enumerate(channels):
        channel_map = first_arr[:, :, channel]
        position, rgb = CHANNEL_SEMANTICS[channel]
        ax = axes[0, col]
        im = ax.imshow(channel_map, cmap="viridis")
        ax.set_title(f"ch {channel}\\n{position} {rgb}", fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax2 = axes[1, col]
        ax2.axis("off")
        labels = []
        if channel in top_var:
            labels.append("top-var")
        if channel in top_mi:
            labels.append("top-MI")
        ax2.text(0.5, 0.55, "\\n".join(labels), ha="center", va="center", fontsize=10)
    fig.suptitle("Example train feature maps for top variance / top MI channels", y=1.02)
    fig.tight_layout()
    figures.append(save_fig(fig, figures_dir / "quantum_top_channels_example_maps_variance_vs_mi.png"))
    return figures


def main() -> int:
    args = parse_args()
    selected_channels = parse_channels(args.selected_channels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    train = read_manifest(args.quantum_root)
    summary, first_arr = image_channel_summaries(train)
    mi_long, mi_wide = mi_by_channel(summary, args.seed)
    channel_stats = pd.read_csv(args.channel_stats)
    comparison = comparison_table(mi_wide, channel_stats, selected_channels)
    figures = plot_outputs(comparison, mi_long, first_arr, selected_channels, args.figures_dir)

    summary.to_csv(args.output_dir / "quantum_train_channel_image_summaries.csv", index=False)
    mi_long.to_csv(args.output_dir / "quantum_channel_mutual_information_long.csv", index=False)
    mi_wide.to_csv(args.output_dir / "quantum_channel_mutual_information_by_channel.csv", index=False)
    comparison.to_csv(args.output_dir / "quantum_channel_selection_variance_vs_mi.csv", index=False)

    top_var = comparison.sort_values("variance_rank").head(4)["channel"].astype(int).tolist()
    top_mi_primary = comparison.sort_values("mi_rank_primary_mean").head(4)["channel"].astype(int).tolist()
    top_mi_mean = comparison.sort_values("mi_rank_mean_across_summaries").head(4)["channel"].astype(int).tolist()
    payload = {
        "protocol": "posthoc_exploratory_train_only_mutual_information",
        "quantum_root": args.quantum_root,
        "channel_stats": args.channel_stats,
        "n_train_images": int(train.shape[0]),
        "feature_map_shape": list(first_arr.shape),
        "current_variance_selected_channels": selected_channels,
        "top4_by_variance_train": top_var,
        "top4_by_mi_primary_channel_mean": top_mi_primary,
        "top4_by_mi_mean_across_summaries": top_mi_mean,
        "overlap_current_vs_mi_primary": sorted(set(selected_channels).intersection(top_mi_primary)),
        "overlap_current_vs_mi_mean_across_summaries": sorted(set(selected_channels).intersection(top_mi_mean)),
        "current_channel_semantics": {
            str(channel): {
                "patch_position": CHANNEL_SEMANTICS[channel][0],
                "rgb_component": CHANNEL_SEMANTICS[channel][1],
            }
            for channel in selected_channels
        },
        "figures": [str(path) for path in figures],
        "selection_role": "diagnostic_only_not_used_for_training_or_model_selection",
    }
    write_json(args.output_dir / "quantum_channel_selection_mi_summary.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
