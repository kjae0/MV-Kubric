import os
import cv2
import numpy as np
import argparse

from vis_utils import concat_videos_grid
from glob import glob
from PIL import Image
from tqdm import tqdm
from matplotlib import cm

def load_annotation(npy_path):
    if str(npy_path).endswith('.npz'):
        return np.load(npy_path, allow_pickle=False)
    elif str(npy_path).endswith('.npy'):
        return np.load(npy_path, allow_pickle=True).item()
    else:
        raise ValueError("Unknown file extension. Expected npz or npy.")


def plot_track_video(
    video, track, visible, track_colors, out_path,
    point_size=3,
    fps=30
):
    F, H, W, _ = video.shape
    N = track.shape[1]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

    canvas = np.zeros((H, W, 3), dtype=np.uint8)    

    for f in tqdm(range(F), desc=f"Generating video for {os.path.basename(out_path)}", leave=False):
        frame = video[f].copy()
        if frame.dtype != np.uint8:
            frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
          
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
    
        vis_now = visible[f]

        if f > 0:
            vis_prev = visible[f - 1]
            vis_both = vis_now & vis_prev
            
            p0s = track[f - 1, vis_both].astype(int)
            p1s = track[f, vis_both].astype(int)
            colors_line = track_colors[vis_both]
            
            for p0, p1, color in zip(p0s, p1s, colors_line):
                cv2.line(canvas, tuple(p0), tuple(p1), color.tolist(), thickness=1)
        
        frame_out = cv2.add(frame, canvas)

        centers = track[f, vis_now].astype(int)
        colors_point = track_colors[vis_now]
        for center, color in zip(centers, colors_point):
            cv2.circle(frame_out, tuple(center), point_size, color.tolist(), -1)

        writer.write(cv2.cvtColor(frame_out, cv2.COLOR_RGB2BGR))

    writer.release()
    print(f"Trace video saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True,
                        help="Root directory containing 'frames' and 'tracks' directories.")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory to save visualizations.")
    parser.add_argument("--scene_name", type=str, required=False, default="00001",
                        help="Scene name to process.")
    parser.add_argument("--stride", type=int, default=100,
                        help="Stride for sampling points to visualize.")
    parser.add_argument("--point_size", type=int, default=2,
                        help="Point size for visualization.")
    parser.add_argument("--fps", type=int, default=15,
                        help="Frames per second for the output video.")
    parser.add_argument("--object_only", default=False, action='store_true',
                        help="If set, visualize only object points (not background).")
    args = parser.parse_args()
    
    root_dir = args.root_dir
    output_dir = args.out_dir
    scene_name = args.scene_name
    stride = args.stride 
    point_size = args.point_size
    fps = args.fps

    image_dir = os.path.join(root_dir, "frames")
    track_dir = os.path.join(root_dir, "tracks_proj")
    os.makedirs(output_dir, exist_ok=True)

    views = sorted([v for v in os.listdir(os.path.join(image_dir, scene_name)) if os.path.isdir(os.path.join(image_dir, scene_name, v))])
    
    frames_per_view = {}
    tracks_per_view = {}

    for view in tqdm(views, desc="Loading data for all views"):
        frame_paths = sorted(glob(os.path.join(image_dir, scene_name, view, "rgba_*.png")))
        frames = [np.array(Image.open(p)) for p in frame_paths]
        frames_per_view[view] = np.array(frames)
        
        try:
            track_path = os.path.join(track_dir, scene_name, view, "tracks.npz")
            # tracks_per_view[view] = np.load(track_path, allow_pickle=True).item()
            tracks_per_view[view] = load_annotation(track_path)
        except:
            track_path = os.path.join(track_dir, scene_name, view, "tracks.npy")
            # tracks_per_view[view] = np.load(track_path, allow_pickle=True).item()
            tracks_per_view[view] = load_annotation(track_path)

    num_total_points = tracks_per_view[views[0]]['coords'].shape[0]
    print(f"[INFO] Total points in the scene: {num_total_points}")
    sampled_indices = np.arange(0, num_total_points, stride)
    H, W, _ = frames_per_view[views[0]][0].shape

    target_points_per_view = {}
    visibles_per_view = {}

    for view in views:
    
        target_points_sampled = tracks_per_view[view]['coords'][sampled_indices]
        target_points_per_view[view] = np.transpose(target_points_sampled, (1, 0, 2))

        occluded_sampled = tracks_per_view[view]['occluded'][sampled_indices]
        
        if args.object_only:
            if len(tracks_per_view[view]['is_bkgd'][sampled_indices].shape) == 1:
                object_mask = np.transpose(~tracks_per_view[view]['is_bkgd'][sampled_indices][:, None], (1, 0))
            else:
                object_mask = np.transpose(~tracks_per_view[view]['is_bkgd'][sampled_indices], (1, 0))
            visibles_per_view[view] = (~np.transpose(occluded_sampled, (1, 0)) & object_mask)
        else:
            visibles_per_view[view] = ~np.transpose(occluded_sampled, (1, 0))


    ref_view = views[0]
    ref_idx = 0
    ref_coords = target_points_per_view[ref_view][ref_idx, :, 0] / (W - 1)
    ref_vis = visibles_per_view[ref_view][ref_idx]
    
    colors_norm = np.zeros(len(sampled_indices))
    colors_norm[ref_vis] = 0.83 * (ref_coords[ref_vis])
    
    track_colors = (cm.hsv(colors_norm)[:, :3] * 255).astype(np.uint8)
    video_paths = []
    
    for view in tqdm(views, desc="Generating videos per view"):
        video_path = os.path.join(output_dir, f"{scene_name}_{view}_track_video.mp4")
        
        plot_track_video(
            video=frames_per_view[view],
            track=target_points_per_view[view],
            visible=visibles_per_view[view],
            track_colors=track_colors,
            out_path=video_path,
            point_size=point_size,
            fps=fps
        )
        
        video_paths.append(video_path)
        
        
    concat_out_dir = os.path.join(output_dir, f"{scene_name}_all_views_grid.mp4")
    concat_videos_grid(
        video_paths=video_paths,
        out_path=concat_out_dir,
        grid_shape=None,          # auto
        tile_size=None,           # use first video's size per tile
        fps=None,                 # use first video's FPS
        end_mode="min",           # or "pad_last"
        pad_color=(0, 0, 0)
    )
    