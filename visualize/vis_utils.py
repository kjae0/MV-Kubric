from glob import glob
from matplotlib import cm

import numpy as np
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
    