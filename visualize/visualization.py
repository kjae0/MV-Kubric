import os
import cv2
import numpy as np
from glob import glob
from PIL import Image
from tqdm import tqdm
from matplotlib import cm

def plot_track_video(
    video, track, visible, track_colors, out_path,
    point_size=3,
    fps=30,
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
    root_dir = "/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0805_a1030_e1030_f24_res256"
    scene_name = "00021"
    stride = 100 
    point_size = 2
    fps = 15

    image_dir = os.path.join(root_dir, "frames")
    track_dir = os.path.join(root_dir, "tracks")
    output_dir = os.path.join("/media/ssd4/jaeyeong/kubric/challenges/tracked_points", "visualizations", scene_name)
    os.makedirs(output_dir, exist_ok=True)

    views = sorted([v for v in os.listdir(os.path.join(image_dir, scene_name)) if os.path.isdir(os.path.join(image_dir, scene_name, v))])
    
    frames_per_view = {}
    tracks_per_view = {}

    for view in tqdm(views, desc="Loading data for all views"):
        frame_paths = sorted(glob(os.path.join(image_dir, scene_name, view, "rgba_*.png")))
        frames = [np.array(Image.open(p)) for p in frame_paths]
        frames_per_view[view] = np.array(frames)
        
    
        track_path = os.path.join(track_dir, scene_name, view, "tracks.npy")
        tracks_per_view[view] = np.load(track_path, allow_pickle=True).item()

    num_total_points = tracks_per_view[views[0]]['target_points'].shape[0]
    sampled_indices = np.arange(0, num_total_points, stride)
    H, W, _ = frames_per_view[views[0]][0].shape

    target_points_per_view = {}
    visibles_per_view = {}

    for view in views:
    
        target_points_sampled = tracks_per_view[view]['target_points'][sampled_indices]
        target_points_per_view[view] = np.transpose(target_points_sampled, (1, 0, 2))

        occluded_sampled = tracks_per_view[view]['occluded'][sampled_indices]
        visibles_per_view[view] = ~np.transpose(occluded_sampled, (1, 0))


    ref_view = views[0]
    ref_idx = 0
    ref_coords = target_points_per_view[ref_view][ref_idx, :, 0] / (W - 1)
    ref_vis = visibles_per_view[ref_view][ref_idx]
    
    colors_norm = np.zeros(len(sampled_indices))
    colors_norm[ref_vis] = 0.83 * (ref_coords[ref_vis])
    
    track_colors = (cm.hsv(colors_norm)[:, :3] * 255).astype(np.uint8)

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
        