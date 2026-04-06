#!/usr/bin/env python3
"""
Visualize multiple videos (or image sequences) in a 2-column grid.

Assumptions:
- root_directory contains subdirectories whose names start with "view" (e.g., view0, view1, view2, view3)
- Each "view*" directory contains either:
  (A) a video file (*.mp4, *.avi, *.mov, *.mkv, *.webm, *.m4v), or
  (B) an image sequence (*.png, *.jpg, *.jpeg, *.bmp)

Usage:
  python /media/ssd3/jaeyeong/MV-Kubric/visualize/visualize_video_only.py /path/to/root_directory
  python /media/ssd3/jaeyeong/MV-Kubric/visualize/visualize_video_only.py /media/ssd3/jaeyeong/MV-Kubric/output/03020534_1_singleview_frames81_res832x480_cammove6.0/frames/00002 --cell 256 --fps 12 --out_dir /media/ssd3/jaeyeong/MV-Kubric/visualizations/single --out_name video_grid${i}.mp4 --cols 1

Controls:
  - Press 'q' or ESC to quit.
"""

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def list_view_dirs(root: str) -> List[str]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"root_directory not found or not a directory: {root}")
    dirs = []
    for name in os.listdir(root):
        full = os.path.join(root, name)
        if os.path.isdir(full) and name.startswith("view"):
            dirs.append(full)
    dirs.sort(key=lambda p: natural_key(os.path.basename(p)))
    return dirs


def find_first_video_file(folder: str) -> Optional[str]:
    files = []
    for name in os.listdir(folder):
        full = os.path.join(folder, name)
        if os.path.isfile(full) and os.path.splitext(name)[1].lower() in VIDEO_EXTS:
            files.append(full)
    files.sort(key=lambda p: natural_key(os.path.basename(p)))
    return files[0] if files else None


def list_image_files(folder: str) -> List[str]:
    files = []
    for name in os.listdir(folder):
        full = os.path.join(folder, name)
        if os.path.isfile(full) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            files.append(full)

    files = [f for f in files if "rgba" in f]
    files.sort(key=lambda p: natural_key(os.path.basename(p)))
    return files


@dataclass
class Source:
    name: str
    kind: str  # "video" or "images"
    cap: Optional[cv2.VideoCapture] = None
    image_files: Optional[List[str]] = None
    img_idx: int = 0
    fps: Optional[float] = None
    done: bool = False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.done:
            return False, None

        if self.kind == "video":
            assert self.cap is not None
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.done = True
                return False, None
            return True, frame

        assert self.image_files is not None
        while self.img_idx < len(self.image_files):
            path = self.image_files[self.img_idx]
            self.img_idx += 1
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is not None:
                return True, frame
        self.done = True
        return False, None

    def release(self):
        if self.cap is not None:
            self.cap.release()


def build_sources(view_dirs: List[str]) -> List[Source]:
    sources: List[Source] = []
    for d in view_dirs:
        base = os.path.basename(d)
        vid = find_first_video_file(d)
        if vid is not None:
            cap = cv2.VideoCapture(vid)
            if not cap.isOpened():
                print(f"[WARN] Failed to open video: {vid}", file=sys.stderr)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 1e-6 else None
            sources.append(Source(name=base, kind="video", cap=cap, fps=fps))
            continue

        imgs = list_image_files(d)
        if imgs:
            sources.append(Source(name=base, kind="images", image_files=imgs))
        else:
            print(f"[WARN] No video or image sequence found in: {d}", file=sys.stderr)

    return sources


def resize_to_cell(frame: np.ndarray, cell: int) -> np.ndarray:
    return cv2.resize(frame, (cell, cell), interpolation=cv2.INTER_AREA)


def ensure_outfile(out_dir: str, out_name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    if not out_name.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
        out_name = out_name + ".mp4"
    return os.path.join(out_dir, out_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root_directory", type=str)
    ap.add_argument("--cell", type=int, default=256, help="Cell size (cell x cell). Default: 256")
    ap.add_argument("--cols", type=int, default=2, help="Number of columns. Default: 2")
    ap.add_argument("--fps", type=float, default=12.0, help="Output FPS. Default: 12")
    ap.add_argument("--out_dir", type=str, default="viz_out", help="Output directory. Default: ./viz_out")
    ap.add_argument("--out_name", type=str, default="grid.mp4", help="Output video filename. Default: grid.mp4")
    ap.add_argument("--codec", type=str, default="mp4v", help="FourCC codec (e.g., mp4v, avc1, XVID). Default: mp4v")
    ap.add_argument("--show", action="store_true", help="Display window (requires GUI/DISPLAY).")
    ap.add_argument("--no_labels", action="store_true", help="Disable per-cell labels.")
    args = ap.parse_args()

    view_dirs = list_view_dirs(args.root_directory)
    if not view_dirs:
        raise RuntimeError(f"No subdirectories starting with 'view' found in: {args.root_directory}")

    sources = build_sources(view_dirs)
    if not sources:
        raise RuntimeError("No readable sources found (no videos/images opened successfully).")

    cols = max(1, int(args.cols))
    rows = int(math.ceil(len(sources) / cols))
    cell = int(args.cell)

    out_path = ensure_outfile(args.out_dir, args.out_name)
    out_w, out_h = cols * cell, rows * cell

    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(out_path, fourcc, float(args.fps), (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(
            f"Failed to open VideoWriter: {out_path}\n"
            f"Try a different --codec (e.g., avc1, XVID) or a different extension."
        )

    # Headless-safe: only create windows if explicitly asked.
    if args.show:
        if not os.environ.get("DISPLAY"):
            print("[WARN] DISPLAY is not set. --show will likely fail on this machine.", file=sys.stderr)
        cv2.namedWindow("Grid", cv2.WINDOW_NORMAL)

    black = np.zeros((cell, cell, 3), dtype=np.uint8)

    try:
        while True:
            frames: List[np.ndarray] = []
            any_alive = False

            for s in sources:
                ok, frame = s.read()
                if ok and frame is not None:
                    any_alive = True
                    frames.append(resize_to_cell(frame, cell))
                else:
                    frames.append(black.copy())

            if not any_alive:
                break

            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            for i, fr in enumerate(frames):
                r = i // cols
                c = i % cols
                y0, y1 = r * cell, (r + 1) * cell
                x0, x1 = c * cell, (c + 1) * cell
                canvas[y0:y1, x0:x1] = fr

                if not args.no_labels:
                    label = sources[i].name
                    cv2.putText(
                        canvas, label, (x0 + 6, y0 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA
                    )

            writer.write(canvas)

            if args.show:
                cv2.imshow("Grid", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

    finally:
        for s in sources:
            s.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(out_path)


if __name__ == "__main__":
    main()
    
    
# /media/ssd3/jaeyeong/MV-Kubric/visualizations/grids