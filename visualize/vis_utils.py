from glob import glob
from matplotlib import cm

import numpy as np
import math
import cv2
import os

def load_image_sequence(path: str, start: int = 0, end: int = None) -> np.ndarray:
    """
    Load a sequence of images from a directory.
    Assumes images are named in a sortable manner (e.g., img_0001.png, img_0002.png, ...).
    """

    image_files = sorted(glob(os.path.join(path, "rgba_*.png")))
    if end is not None:
        image_files = image_files[start:end]
    else:
        image_files = image_files[start:]

    images = [cv2.imread(f) for f in image_files]
    
    return np.array(images)

def plot_track_video(
    video: np.ndarray,          
    track: np.ndarray,          
    visible: np.ndarray,        
    out_path: str,
    point_size: int = 3,
    ref_idx: int = 0,           
    colors=None,                
    fps: int = 30,
):
    F, H, W, _ = video.shape
    N = track.shape[1]


    # if visible.ndim == 3:            # (F, N, 1) -> (F, N)
    #     visible = visible[..., 0]
    # visible = visible.astype(bool)
    
    # H, W 안에 있으면 VISIBLE true
    visible = np.where(
        (track[:, :, 0] >= 0) & (track[:, :, 0] < W) &
        (track[:, :, 1] >= 0) & (track[:, :, 1] < H),
        True, False
    )

    selected = visible[ref_idx]          # (N,) bool
    sel_idx  = np.flatnonzero(selected)  # indices
    if len(sel_idx) == 0:
        raise ValueError("No points visible in the reference frame!!!!!")

    if colors == 'auto':
        x_norm = track[ref_idx, sel_idx, 0] / (W - 1)
        y_norm = track[ref_idx, sel_idx, 1] / (H - 1)
        colors_norm = 0.83 * (x_norm + y_norm) / 2.0            # (M,)
        track_colors_full = (cm.hsv(colors_norm)[:, :3] * 255).astype(np.uint8)
    else:
        x_norm = colors[0]
        y_norm = colors[1]
        track_colors_full = (cm.hsv(x_norm + y_norm)[:, :3] * 255).astype(np.uint8)                     
        
    M = len(sel_idx)

    # init!
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

    canvas  = np.zeros((H, W, 3), dtype=np.uint8)               # cumulative canvas
    prev_xy = track[0, sel_idx]                                 # (M,2)

    for f in range(F):
        frame = video[f]
        if frame.dtype != np.uint8:
            frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)

        vis_now = visible[f, sel_idx]                           # (M,) bool

        if f > 0:
            vis_prev = visible[f - 1, sel_idx]
            vis_both = vis_now & vis_prev
            for i, ok in enumerate(vis_both):
                if ok:
                    p0 = tuple(prev_xy[i].astype(int))
                    p1 = tuple(track[f, sel_idx[i]].astype(int))
                    cv2.line(canvas, p0, p1,
                             track_colors_full[i].tolist(), thickness=1)

        frame_out = cv2.add(frame, canvas)

        cnt = 0
        
        for i, ok in enumerate(vis_now):
            if ok:
                center = tuple(track[f, sel_idx[i]].astype(int))
                cv2.circle(frame_out, center, point_size,
                           track_colors_full[i].tolist(), -1)
                cnt += 1
        print(f"Frame {f+1}/{F}: {cnt} points drawn.")

        writer.write(cv2.cvtColor(frame_out, cv2.COLOR_RGB2BGR))
        prev_xy = track[f, sel_idx]

    writer.release()
    print(f"Trace video saved -> {out_path}")
    
def _auto_grid(n: int):
    r = int(math.floor(math.sqrt(n)))
    c = int(math.ceil(n / max(r, 1)))
    return r, c

def _ensure_bgr(frame: np.ndarray):
    if frame is None:
        return None
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame  # already BGR

def concat_videos_grid(
    video_paths,
    out_path: str,
    grid_shape = None,  # (rows, cols). If None, auto.
    tile_size = None,   # (width, height). If None, use first video size.
    fps = None,                   # If None, use first video's FPS or 30.
    end_mode: str = "min",                         # "min" stops at shortest; "pad_last" pads with last frames to longest.
    pad_color = (0, 0, 0),   # BGR
):
    assert len(video_paths) > 0, "No videos to concatenate."
    if grid_shape is None:
        grid_shape = _auto_grid(len(video_paths))
    R, C = grid_shape
    total_slots = R * C

    # Open captures; pad with None for empty slots.
    caps = [cv2.VideoCapture(p) for p in video_paths]
    if len(caps) < total_slots:
        caps += [None] * (total_slots - len(caps))
    caps = caps[:total_slots]

    # Probe first valid cap
    first_cap = next((c for c in caps if c is not None), None)
    if first_cap is None:
        raise ValueError("All grid slots are empty.")
    base_w = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    base_h = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    base_fps = float(first_cap.get(cv2.CAP_PROP_FPS)) or 30.0

    if tile_size is None:
        tile_w, tile_h = base_w, base_h
    else:
        tile_w, tile_h = tile_size

    if fps is None:
        fps = base_fps

    grid_w = tile_w * C
    grid_h = tile_h * R

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (grid_w, grid_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer: {out_path}")

    last_frames = [None] * total_slots
    ended = [False] * total_slots
    blank_tile = np.full((tile_h, tile_w, 3), pad_color, np.uint8)

    def _read_and_resize(idx):
        cap = caps[idx]
        if cap is None:
            return blank_tile, True
        ok, frame = cap.read()
        if not ok:
            return None, True
        frame = _ensure_bgr(frame)
        if (frame.shape[1], frame.shape[0]) != (tile_w, tile_h):
            frame = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        return frame, False

    frame_idx = 0
    while True:
        tiles = []
        someone_failed_this_round = False

        for i in range(total_slots):
            if ended[i]:
                # already ended earlier
                if end_mode == "min":
                    someone_failed_this_round = True
                    tiles.append(blank_tile)
                else:  # pad_last
                    tiles.append(last_frames[i] if last_frames[i] is not None else blank_tile)
                continue

            frame, fail = _read_and_resize(i)
            if fail:
                ended[i] = True
                if end_mode == "min":
                    someone_failed_this_round = True
                    tiles.append(blank_tile)
                else:
                    tiles.append(last_frames[i] if last_frames[i] is not None else blank_tile)
            else:
                last_frames[i] = frame
                tiles.append(frame)

        if end_mode == "min" and someone_failed_this_round:
            break
        if end_mode == "pad_last" and all(ended):
            # wrote last padded frame already; exit after this iteration
            pass

        # compose grid
        rows = []
        k = 0
        for r in range(R):
            row = np.hstack(tiles[k:k + C])
            rows.append(row)
            k += C
        grid_frame = np.vstack(rows)

        writer.write(grid_frame)

        frame_idx += 1
        if end_mode == "pad_last" and all(ended):
            break

    writer.release()
    for c in caps:
        if c is not None:
            c.release()

    print(f"[INFO] Saved grid video -> {out_path} ({R}x{C}, tile={tile_w}x{tile_h}, fps={fps})")

