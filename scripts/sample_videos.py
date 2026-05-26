#!/usr/bin/env python3
"""Sample a small set of challenge videos and build a local gallery."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

import pandas as pd
from huggingface_hub import hf_hub_download


REPO_ID = "Posttraining-RFM-RSS2026/Challenge-phase1-dataset"
TASKS = ("insert-mouse-battery", "seal-water-bottle-cap", "tower-of-hanoi-game")
SUBSETS = ("expert-data", "failure-data", "success-and-hil-data")
CAMERAS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")


def load_episode_rows(meta_root: Path, task: str, subset: str) -> list[dict]:
    path = meta_root / task / subset / "meta" / "episodes.jsonl"
    rows = []
    with path.open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def episode_modes(parquet_root: Path, task: str, subset: str, episode_index: int) -> set[str]:
    path = parquet_root / task / subset / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
    df = pd.read_parquet(path, columns=["observation.commander_state"])
    return set(map(str, df["observation.commander_state"].tolist()))


def select_episodes(meta_root: Path, parquet_root: Path, task: str, subset: str, count: int) -> list[int]:
    rows = load_episode_rows(meta_root, task, subset)

    if subset == "success-and-hil-data":
        selected = []
        for row in rows:
            episode_index = int(row["episode_index"])
            modes = episode_modes(parquet_root, task, subset, episode_index)
            if "inference" in modes and "teleop" in modes:
                selected.append(episode_index)
                if len(selected) >= count:
                    return selected
        return selected

    if subset == "failure-data":
        # Prefer non-trivial inference rollouts with enough frames for visual diagnosis.
        ordered = sorted(rows, key=lambda row: row["length"], reverse=True)
        return [int(row["episode_index"]) for row in ordered[:count]]

    return [int(row["episode_index"]) for row in rows[:count]]


def download_video(task: str, subset: str, camera: str, episode_index: int, out_root: Path) -> Path:
    remote_path = f"{task}/{subset}/videos/chunk-000/{camera}/episode_{episode_index:06d}.mp4"
    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=remote_path,
            repo_type="dataset",
            local_dir=out_root,
        )
    )


def ensure_trajectory_plot(
    task: str,
    subset: str,
    episode_index: int,
    trajectory_root: Path,
) -> Path | None:
    path = trajectory_root / task / subset / f"episode_{episode_index:06d}.png"
    return path if path.exists() else None


def rel(path: Path, base: Path) -> str:
    return os.path.relpath(path.resolve(), start=base.resolve())


def build_gallery(out_dir: Path, rows: list[dict], trajectory_root: Path) -> None:
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>RSS Challenge Video Samples</title>",
        "<style>",
        "body{font-family:Inter,Arial,sans-serif;margin:24px;background:#f8fafc;color:#111827}",
        "h1{margin-bottom:4px}.subtitle{color:#4b5563;margin-bottom:24px}",
        ".episode{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:16px;margin-bottom:24px}",
        ".meta{font-size:14px;color:#374151;margin-bottom:12px}",
        ".videos{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}",
        "video{width:100%;background:#111;border-radius:6px}",
        ".label{font-size:13px;font-weight:600;margin-bottom:4px;color:#111827}",
        ".plot{margin-top:14px}.plot img{width:100%;border:1px solid #e5e7eb;border-radius:6px}",
        "code{background:#eef2ff;padding:1px 4px;border-radius:4px}",
        "</style></head><body>",
        "<h1>RSS Challenge Video Samples</h1>",
        "<div class='subtitle'>Small sampled set for trajectory and HIL/failure inspection. Videos are local files.</div>",
    ]

    for row in rows:
        task = row["task"]
        subset = row["subset"]
        episode_index = row["episode_index"]
        modes = ", ".join(row["modes"])
        length = row["length"]
        lines.append("<section class='episode'>")
        lines.append(
            f"<h2><code>{task}</code> / <code>{subset}</code> / episode <code>{episode_index:06d}</code></h2>"
        )
        lines.append(f"<div class='meta'>frames: {length:,} · modes: {modes}</div>")
        lines.append("<div class='videos'>")
        for camera, path in row["videos"].items():
            lines.append("<div>")
            lines.append(f"<div class='label'>{camera}</div>")
            lines.append(f"<video controls preload='metadata' src='{rel(path, out_dir)}'></video>")
            lines.append("</div>")
        lines.append("</div>")
        plot_path = row.get("trajectory_plot")
        if plot_path:
            lines.append("<div class='plot'>")
            lines.append("<div class='label'>trajectory plot</div>")
            lines.append(f"<img src='{rel(plot_path, out_dir)}'>")
            lines.append("</div>")
        lines.append("</section>")

    lines.append("</body></html>")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-root", type=Path, default=Path("data/Challenge-phase1-dataset-meta"))
    parser.add_argument("--parquet-root", type=Path, default=Path("data/Challenge-phase1-dataset-parquet"))
    parser.add_argument("--out", type=Path, default=Path("reports/video_samples"))
    parser.add_argument("--trajectory-root", type=Path, default=Path("reports/trajectory_inspection"))
    parser.add_argument("--tasks", nargs="*", choices=TASKS, default=list(TASKS))
    parser.add_argument("--subsets", nargs="*", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--per-subset", type=int, default=1)
    args = parser.parse_args()

    rows: list[dict] = []
    for task in args.tasks:
        for subset in args.subsets:
            episodes = select_episodes(args.meta_root, args.parquet_root, task, subset, args.per_subset)
            episode_rows = load_episode_rows(args.meta_root, task, subset)
            lengths = {int(row["episode_index"]): int(row["length"]) for row in episode_rows}
            for episode_index in episodes:
                modes = sorted(episode_modes(args.parquet_root, task, subset, episode_index))
                print(f"sampling {task}/{subset}/episode_{episode_index:06d} modes={modes}")
                videos = {}
                for camera in CAMERAS:
                    videos[camera] = download_video(task, subset, camera, episode_index, args.out)
                rows.append(
                    {
                        "task": task,
                        "subset": subset,
                        "episode_index": episode_index,
                        "length": lengths[episode_index],
                        "modes": modes,
                        "videos": videos,
                        "trajectory_plot": ensure_trajectory_plot(task, subset, episode_index, args.trajectory_root),
                    }
                )

    build_gallery(args.out, rows, args.trajectory_root)
    print(f"wrote gallery: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
