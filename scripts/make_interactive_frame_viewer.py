#!/usr/bin/env python3
"""Build a GitHub-friendly interactive frame viewer from sampled videos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image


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


def sample_frames(video_path: Path, n_frames: int, width: int) -> list[Image.Image]:
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    frame_count = int(stream.frames or 0)

    if frame_count > 0:
        target_ids = set(np.linspace(0, max(frame_count - 1, 0), n_frames, dtype=int).tolist())
        raw_frames = []
        for frame_idx, frame in enumerate(container.decode(video=0)):
            if frame_idx in target_ids:
                raw_frames.append(frame.to_image().convert("RGB"))
                if len(raw_frames) >= len(target_ids):
                    break
    else:
        raw_frames = []
        stride = 180
        for frame_idx, frame in enumerate(container.decode(video=0)):
            if frame_idx % stride == 0:
                raw_frames.append(frame.to_image().convert("RGB"))
            if len(raw_frames) >= n_frames:
                break

    container.close()

    frames = []
    for image in raw_frames:
        height = max(1, int(image.height * (width / image.width)))
        frames.append(image.resize((width, height), Image.Resampling.LANCZOS))
    return frames


def rel(path: Path, base: Path) -> str:
    return os.path.relpath(path.resolve(), start=base.resolve())


def write_episode_assets(group: dict, out_dir: Path, frames_per_camera: int, frame_width: int, quality: int) -> dict:
    episode_dir = out_dir / "assets" / group["task"] / group["subset"] / f"episode_{group['episode']}"
    episode_dir.mkdir(parents=True, exist_ok=True)

    camera_frames: dict[str, list[str]] = {}
    min_len = frames_per_camera
    for camera in CAMERAS:
        frames = sample_frames(group["videos"][camera], frames_per_camera, frame_width)
        min_len = min(min_len, len(frames))
        camera_dir = episode_dir / CAMERA_LABELS[camera]
        camera_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for idx, frame in enumerate(frames):
            frame_path = camera_dir / f"frame_{idx:03d}.jpg"
            frame.save(frame_path, quality=quality, optimize=True)
            paths.append(rel(frame_path, out_dir))
        camera_frames[CAMERA_LABELS[camera]] = paths

    # Keep all cameras aligned if one decode returned fewer frames.
    for key in list(camera_frames):
        camera_frames[key] = camera_frames[key][:min_len]

    return {
        "task": group["task"],
        "subset": group["subset"],
        "episode": group["episode"],
        "n_frames": min_len,
        "cameras": camera_frames,
    }


def build_html(out_dir: Path, episodes: list[dict]) -> None:
    data = json.dumps(episodes)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Interactive Frame Viewer</title>
  <style>
    body {{ margin: 0; font-family: Inter, Arial, sans-serif; background: #f7f8fa; color: #111827; }}
    main {{ max-width: 1280px; margin: 0 auto; padding: 22px; }}
    h1 {{ margin: 0 0 6px; }}
    .sub {{ color: #4b5563; margin-bottom: 18px; }}
    .episode {{ background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; margin-bottom: 24px; }}
    .topbar {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }}
    button {{ border: 1px solid #d1d5db; background: #ffffff; border-radius: 6px; padding: 7px 10px; cursor: pointer; }}
    button:hover {{ background: #f3f4f6; }}
    input[type=range] {{ flex: 1 1 260px; }}
    .frame-label {{ font-weight: 700; min-width: 92px; }}
    .views {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
    .view {{ background: #111827; border-radius: 8px; overflow: hidden; border: 1px solid #e5e7eb; }}
    .view-title {{ color: white; font-size: 13px; padding: 7px 9px; background: #111827; }}
    .view img {{ display: block; width: 100%; background: #111827; }}
    .slices {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(34px, 1fr)); gap: 4px; margin-top: 12px; }}
    .slice {{ height: 28px; border-radius: 4px; border: 1px solid #d1d5db; background: #eef2ff; font-size: 11px; padding: 0; }}
    .slice.active {{ background: #0f766e; color: white; border-color: #0f766e; }}
    code {{ background: #eef2ff; padding: 1px 5px; border-radius: 4px; }}
    @media (max-width: 900px) {{ .views {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
<main>
  <h1>Interactive Frame Viewer</h1>
  <div class="sub">Compressed frame slices sampled from raw MP4s. Use play, slider, or click numbered slices.</div>
  <div id="episodes"></div>
</main>
<script>
const EPISODES = {data};
const state = new Map();

function cameraKeys(ep) {{
  return Object.keys(ep.cameras);
}}

function setFrame(root, ep, idx) {{
  idx = Math.max(0, Math.min(ep.n_frames - 1, idx));
  state.get(root).frame = idx;
  root.querySelector('.frame-label').textContent = `${{idx + 1}} / ${{ep.n_frames}}`;
  root.querySelector('input[type=range]').value = idx;
  for (const cam of cameraKeys(ep)) {{
    root.querySelector(`img[data-cam="${{cam}}"]`).src = ep.cameras[cam][idx];
  }}
  for (const btn of root.querySelectorAll('.slice')) {{
    btn.classList.toggle('active', Number(btn.dataset.idx) === idx);
  }}
}}

function togglePlay(root, ep) {{
  const st = state.get(root);
  const playBtn = root.querySelector('.play');
  if (st.timer) {{
    clearInterval(st.timer);
    st.timer = null;
    playBtn.textContent = 'Play';
    return;
  }}
  playBtn.textContent = 'Pause';
  st.timer = setInterval(() => {{
    const next = (st.frame + 1) % ep.n_frames;
    setFrame(root, ep, next);
  }}, 180);
}}

function renderEpisode(ep) {{
  const root = document.createElement('section');
  root.className = 'episode';
  root.innerHTML = `
    <h2><code>${{ep.task}}</code> / <code>${{ep.subset}}</code> / episode <code>${{ep.episode}}</code></h2>
    <div class="topbar">
      <button class="play">Play</button>
      <button class="prev">Prev</button>
      <button class="next">Next</button>
      <input type="range" min="0" max="${{ep.n_frames - 1}}" value="0">
      <span class="frame-label">1 / ${{ep.n_frames}}</span>
    </div>
    <div class="views">
      ${{cameraKeys(ep).map(cam => `
        <div class="view">
          <div class="view-title">${{cam}}</div>
          <img data-cam="${{cam}}" src="${{ep.cameras[cam][0]}}" alt="${{cam}}">
        </div>
      `).join('')}}
    </div>
    <div class="slices">
      ${{Array.from({{length: ep.n_frames}}, (_, idx) => `<button class="slice" data-idx="${{idx}}">${{idx + 1}}</button>`).join('')}}
    </div>
  `;
  state.set(root, {{frame: 0, timer: null}});
  root.querySelector('.play').addEventListener('click', () => togglePlay(root, ep));
  root.querySelector('.prev').addEventListener('click', () => setFrame(root, ep, state.get(root).frame - 1));
  root.querySelector('.next').addEventListener('click', () => setFrame(root, ep, state.get(root).frame + 1));
  root.querySelector('input[type=range]').addEventListener('input', event => setFrame(root, ep, Number(event.target.value)));
  for (const btn of root.querySelectorAll('.slice')) {{
    btn.addEventListener('click', () => setFrame(root, ep, Number(btn.dataset.idx)));
  }}
  setFrame(root, ep, 0);
  return root;
}}

const mount = document.getElementById('episodes');
for (const ep of EPISODES) {{
  mount.appendChild(renderEpisode(ep));
}}
</script>
</body>
</html>
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, default=Path("reports/video_samples"))
    parser.add_argument("--out", type=Path, default=Path("reports/frame_viewer"))
    parser.add_argument("--frames-per-camera", type=int, default=32)
    parser.add_argument("--frame-width", type=int, default=320)
    parser.add_argument("--quality", type=int, default=72)
    parser.add_argument("--standalone", action="store_true", help="Also write a standalone index.html viewer.")
    args = parser.parse_args()

    groups = find_episode_video_groups(args.video_root)
    episodes = []
    for group in groups:
        print(f"extracting {group['task']}/{group['subset']}/episode_{group['episode']}")
        episodes.append(write_episode_assets(group, args.out, args.frames_per_camera, args.frame_width, args.quality))

    (args.out / "manifest.json").write_text(json.dumps(episodes, indent=2))
    if args.standalone:
        build_html(args.out, episodes)
        print(f"wrote standalone viewer: {args.out / 'index.html'}")
    print(f"wrote frame assets: {args.out}")


if __name__ == "__main__":
    main()
