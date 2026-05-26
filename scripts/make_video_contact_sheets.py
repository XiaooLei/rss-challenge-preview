#!/usr/bin/env python3
"""Create compact contact sheets from sampled challenge videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)

CAMERA_LABELS = {
    "observation.images.cam_high": "cam_high",
    "observation.images.cam_left_wrist": "left_wrist",
    "observation.images.cam_right_wrist": "right_wrist",
}


def find_episode_video_groups(video_root: Path) -> list[dict]:
    groups: dict[tuple[str, str, str], dict] = {}
    for path in video_root.glob("*/*/videos/chunk-000/*/episode_*.mp4"):
        rel = path.relative_to(video_root)
        task = rel.parts[0]
        subset = rel.parts[1]
        camera = rel.parts[4]
        episode = path.stem.removeprefix("episode_")
        key = (task, subset, episode)
        groups.setdefault(key, {"task": task, "subset": subset, "episode": episode, "videos": {}})
        groups[key]["videos"][camera] = path

    complete = []
    for group in groups.values():
        if all(camera in group["videos"] for camera in CAMERAS):
            complete.append(group)
    return sorted(complete, key=lambda row: (row["task"], row["subset"], row["episode"]))


def sample_frames(video_path: Path, frames_per_video: int, width: int) -> list[Image.Image]:
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    frame_count = int(stream.frames or 0)
    target_ids = set(np.linspace(0, max(frame_count - 1, 0), frames_per_video, dtype=int).tolist())

    # Some containers do not expose frame counts. In that case, sample while decoding.
    if frame_count <= 0:
        decoded = []
        for frame_idx, frame in enumerate(container.decode(video=0)):
            if frame_idx % 300 == 0:
                decoded.append(frame.to_image())
            if len(decoded) >= frames_per_video:
                break
        raw_frames = decoded
    else:
        raw_frames = []
        for frame_idx, frame in enumerate(container.decode(video=0)):
            if frame_idx in target_ids:
                raw_frames.append(frame.to_image())
                if len(raw_frames) >= len(target_ids):
                    break

    container.close()

    frames: list[Image.Image] = []
    for image in raw_frames:
        image = image.convert("RGB")
        height = max(1, int(image.height * (width / image.width)))
        frames.append(image.resize((width, height), Image.Resampling.LANCZOS))
    return frames


def draw_label(image: Image.Image, text: str) -> Image.Image:
    label_h = 24
    out = Image.new("RGB", (image.width, image.height + label_h), "white")
    out.paste(image, (0, label_h))
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, image.width, label_h), fill=(17, 24, 39))
    draw.text((6, 5), text, fill=(255, 255, 255))
    return out


def make_sheet(group: dict, out_path: Path, frames_per_camera: int, frame_width: int, gap: int) -> None:
    rows = []
    for camera in CAMERAS:
        frames = sample_frames(group["videos"][camera], frames_per_camera, frame_width)
        if not frames:
            continue
        frames = [draw_label(frame, f"{CAMERA_LABELS[camera]}  t{i+1}/{len(frames)}") for i, frame in enumerate(frames)]
        row_w = sum(frame.width for frame in frames) + gap * (len(frames) - 1)
        row_h = max(frame.height for frame in frames)
        row = Image.new("RGB", (row_w, row_h), (245, 247, 250))
        x = 0
        for frame in frames:
            row.paste(frame, (x, 0))
            x += frame.width + gap
        rows.append(row)

    if not rows:
        raise RuntimeError(f"No frames sampled for {group}")

    title_h = 42
    sheet_w = max(row.width for row in rows)
    sheet_h = title_h + sum(row.height for row in rows) + gap * (len(rows) - 1)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    title = f"{group['task']} / {group['subset']} / episode {group['episode']}"
    draw.rectangle((0, 0, sheet_w, title_h), fill=(15, 118, 110))
    draw.text((12, 13), title, fill=(255, 255, 255))

    y = title_h
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88, optimize=True)


def rel(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def build_index(out_dir: Path, rows: list[dict]) -> None:
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Video Contact Sheets</title>",
        "<style>body{font-family:sans-serif;margin:24px;background:#f8fafc} img{max-width:100%;border:1px solid #ddd;border-radius:6px}.item{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:16px;margin-bottom:24px}</style>",
        "</head><body><h1>Video Contact Sheets</h1>",
    ]
    for row in rows:
        lines.append("<section class='item'>")
        lines.append(f"<h2>{row['task']} / {row['subset']} / episode {row['episode']}</h2>")
        lines.append(f"<img src='{rel(row['sheet'], out_dir)}'>")
        lines.append("</section>")
    lines.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, default=Path("reports/video_samples"))
    parser.add_argument("--out", type=Path, default=Path("reports/video_contact_sheets"))
    parser.add_argument("--frames-per-camera", type=int, default=10)
    parser.add_argument("--frame-width", type=int, default=176)
    parser.add_argument("--gap", type=int, default=6)
    args = parser.parse_args()

    groups = find_episode_video_groups(args.video_root)
    rows = []
    for group in groups:
        out_path = args.out / group["task"] / group["subset"] / f"episode_{group['episode']}.jpg"
        print(f"writing {out_path}")
        make_sheet(group, out_path, args.frames_per_camera, args.frame_width, args.gap)
        rows.append({**group, "sheet": out_path})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(rows, indent=2, default=str))
    build_index(args.out, rows)
    print(f"wrote {len(rows)} sheets to {args.out}")


if __name__ == "__main__":
    main()
