#!/usr/bin/env python3
"""Generate trajectory inspection plots for the RSS challenge dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-rss-challenge")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TASKS = ("insert-mouse-battery", "seal-water-bottle-cap", "tower-of-hanoi-game")
SUBSETS = ("expert-data", "failure-data", "success-and-hil-data")

JOINT_NAMES = (
    "L waist",
    "L shoulder",
    "L elbow",
    "L forearm",
    "L wrist ang",
    "L wrist rot",
    "L grip",
    "R waist",
    "R shoulder",
    "R elbow",
    "R forearm",
    "R wrist ang",
    "R wrist rot",
    "R grip",
)

MODE_COLORS = {
    "teleop": "#2ca02c",
    "inference": "#1f77b4",
    "pre_teleop": "#ff7f0e",
    "restore": "#9467bd",
    "align": "#8c564b",
    "record": "#7f7f7f",
}


def parse_episodes(value: str) -> list[int]:
    episodes: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, end = part.split(":", 1)
            episodes.extend(range(int(start), int(end)))
        else:
            episodes.append(int(part))
    return episodes


def load_episode_lengths(meta_path: Path) -> list[dict]:
    rows = []
    with meta_path.open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def select_episodes(root: Path, task: str, subset: str, selector: str, limit: int) -> list[int]:
    meta_path = root / task / subset / "meta" / "episodes.jsonl"
    rows = load_episode_lengths(meta_path)

    if selector == "first":
        return [int(row["episode_index"]) for row in rows[:limit]]

    if selector == "longest":
        ordered = sorted(rows, key=lambda row: row["length"], reverse=True)
        return [int(row["episode_index"]) for row in ordered[:limit]]

    if selector == "shortest":
        ordered = sorted(rows, key=lambda row: row["length"])
        return [int(row["episode_index"]) for row in ordered[:limit]]

    if selector == "mixed":
        selected = []
        data_dir = root / task / subset / "data" / "chunk-000"
        for row in rows:
            episode_index = int(row["episode_index"])
            parquet_path = data_dir / f"episode_{episode_index:06d}.parquet"
            df = pd.read_parquet(parquet_path, columns=["observation.commander_state"])
            modes = set(map(str, df["observation.commander_state"].tolist()))
            if "inference" in modes and "teleop" in modes:
                selected.append(episode_index)
                if len(selected) >= limit:
                    break
        return selected

    raise ValueError(f"Unknown selector: {selector}")


def maybe_downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    idx = np.linspace(0, len(df) - 1, max_points, dtype=int)
    return df.iloc[idx].reset_index(drop=True)


def stack_column(df: pd.DataFrame, column: str) -> np.ndarray:
    return np.stack(df[column].to_numpy()).astype(np.float32)


def mode_runs(modes: Iterable[str]) -> list[tuple[str, int, int]]:
    modes = list(modes)
    if not modes:
        return []
    runs = []
    start = 0
    for idx in range(1, len(modes) + 1):
        if idx == len(modes) or modes[idx] != modes[start]:
            runs.append((modes[start], start, idx))
            start = idx
    return runs


def add_mode_background(ax: plt.Axes, x: np.ndarray, modes: list[str], alpha: float = 0.10) -> None:
    for mode, start, end in mode_runs(modes):
        color = MODE_COLORS.get(mode, "#dddddd")
        ax.axvspan(x[start], x[end - 1], color=color, alpha=alpha, linewidth=0)


def plot_episode(parquet_path: Path, out_path: Path, title: str, max_points: int) -> None:
    df_full = pd.read_parquet(
        parquet_path,
        columns=[
            "timestamp",
            "frame_index",
            "observation.commander_state",
            "observation.state",
            "action",
        ],
    )
    df = maybe_downsample(df_full, max_points=max_points)

    timestamp = df["timestamp"].to_numpy(dtype=np.float32)
    if len(timestamp) and np.all(np.isfinite(timestamp)):
        x = timestamp - timestamp[0]
        x_label = "time (s)"
    else:
        x = df["frame_index"].to_numpy(dtype=np.float32)
        x_label = "frame"

    modes = list(map(str, df["observation.commander_state"].tolist()))
    states = stack_column(df, "observation.state")
    actions = stack_column(df, "action")
    error = actions - states

    fig, axes = plt.subplots(6, 1, figsize=(16, 16), sharex=True)
    fig.suptitle(title, fontsize=15, y=0.995)

    ax = axes[0]
    ax.set_title("commander_state")
    for mode, start, end in mode_runs(modes):
        color = MODE_COLORS.get(mode, "#dddddd")
        ax.broken_barh([(x[start], max(x[end - 1] - x[start], 1e-6))], (0, 1), facecolors=color)
        if end - start > 8:
            ax.text((x[start] + x[end - 1]) / 2, 0.5, mode, ha="center", va="center", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([])

    groups = [
        ("left arm joints: state solid, action dashed", range(0, 6)),
        ("right arm joints: state solid, action dashed", range(7, 13)),
        ("grippers: state solid, action dashed", (6, 13)),
    ]
    for ax, (label, dims) in zip(axes[1:4], groups, strict=True):
        add_mode_background(ax, x, modes)
        ax.set_title(label)
        for dim in dims:
            ax.plot(x, states[:, dim], linewidth=1.2, label=f"{JOINT_NAMES[dim]} state")
            ax.plot(x, actions[:, dim], linewidth=1.0, linestyle="--", label=f"{JOINT_NAMES[dim]} action")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=4, fontsize=7, loc="upper right")

    ax = axes[4]
    add_mode_background(ax, x, modes)
    ax.set_title("abs(action - state), mean and max over 14 dims")
    ax.plot(x, np.abs(error).mean(axis=1), label="mean |a-s|")
    ax.plot(x, np.abs(error).max(axis=1), label="max |a-s|")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[5]
    add_mode_background(ax, x, modes)
    ax.set_title("gripper command deltas")
    ax.plot(x, np.gradient(actions[:, 6]), label="left gripper d(action)")
    ax.plot(x, np.gradient(actions[:, 13]), label="right gripper d(action)")
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_xlabel(x_label)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_index(out_dir: Path, images: list[Path]) -> None:
    rel_images = [path.relative_to(out_dir) for path in images]
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Trajectory Inspection</title>",
        "<style>body{font-family:sans-serif;margin:24px;max-width:1400px} img{max-width:100%;border:1px solid #ddd} .item{margin-bottom:36px}</style>",
        "</head><body>",
        "<h1>Trajectory Inspection</h1>",
    ]
    for rel in rel_images:
        lines.append(f"<div class='item'><h2>{rel}</h2><img src='{rel}'></div>")
    lines.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/Challenge-phase1-dataset-parquet"))
    parser.add_argument("--out", type=Path, default=Path("reports/trajectory_inspection"))
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--subset", choices=SUBSETS, action="append")
    parser.add_argument("--episodes", help="Comma-separated episode ids or half-open ranges, e.g. 0,1,10:13")
    parser.add_argument("--select", choices=("first", "longest", "shortest", "mixed"), default="mixed")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--max-points", type=int, default=2500)
    args = parser.parse_args()

    tasks = args.task or list(TASKS)
    subsets = args.subset or ["success-and-hil-data"]
    images: list[Path] = []

    for task in tasks:
        for subset in subsets:
            if args.episodes:
                episodes = parse_episodes(args.episodes)
            else:
                episodes = select_episodes(args.root, task, subset, args.select, args.limit)

            for episode_index in episodes:
                parquet_path = args.root / task / subset / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
                if not parquet_path.exists():
                    print(f"missing: {parquet_path}")
                    continue
                out_path = args.out / task / subset / f"episode_{episode_index:06d}.png"
                title = f"{task} / {subset} / episode {episode_index:06d}"
                print(f"plotting {title}")
                plot_episode(parquet_path, out_path, title, max_points=args.max_points)
                images.append(out_path)

    build_index(args.out, images)
    print(f"wrote {len(images)} plots to {args.out}")
    print(f"open {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
