"""project_tracks_from_reference.py
===================================

Generate per‑view track annotations by **re‑projecting** tracks from a reference
view into one or more *target* views and updating the visibility mask via each
view's depth map.

Usage example
-------------
```bash
python project_tracks_from_reference.py \
    --img_dir /path/to/frames/00001 \
    --ref_view_npy /path/to/tracks/00001/view_0001/tracks.npy \
    --save_dir /tmp/annotations/00001 \
    --target_views view_0002 view_0003 \
    --occlusion_threshold 2
```
"""

import os
import json
import argparse
import numpy as np
import tifffile as tiff
import imageio.v2 as imageio
import multiprocessing as mp

from tqdm import tqdm
from pathlib import Path
from scipy.spatial.transform import Rotation


# -----------------------------------------------------------------------------
# Helper I/O utilities (no typing hints)
# -----------------------------------------------------------------------------

def read_rgb_stack(view_dir, rgba_key="rgba"):
    pngs = sorted([p for p in Path(view_dir).iterdir() if rgba_key in p.name])
    frames = [imageio.imread(p) for p in pngs]
    return np.stack(frames, axis=0)  # (F,H,W,4)

def read_depth_stack(view_dir, depth_key="depth"):
    tifs = sorted([p for p in Path(view_dir).iterdir() if depth_key in p.name])
    depths = [tiff.imread(p) for p in tifs]
    return np.stack(depths, axis=0)  # (F,H,W)

def load_annotation(npy_path):
    if str(npy_path).endswith('.npz'):
        return np.load(npy_path, allow_pickle=False)
    elif str(npy_path).endswith('.npy'):
        return np.load(npy_path, allow_pickle=True).item()
    else:
        raise ValueError("Unknown file extension. Expected npz or npy.")

def get_camera_params_from_json(cam, image_size):
    """
    Extract per-frame intrinsics and extrinsics from camera dict in metadata.json.

    Args:
        cam (dict): camera section from metadata.json.
        image_size (tuple): (width, height) in pixels.

    Returns:
        (intrinsics_pixel [F,3,3], cam_rot_mats [F,3,3], cam_trans_mats [F,3])
    """
    focal_length = float(cam['focal_length'])
    sensor_width = float(cam['sensor_width'])
    positions = np.array(cam['positions'])
    quaternions = np.array(cam['quaternions'])  # [w,x,y,z]
    image_width, image_height = float(image_size[0]), float(image_size[1])
    num_frames = quaternions.shape[0]

    all_intrinsics_pixel, all_cam_rot_mats, all_cam_trans_mats = [], [], []

    for i in range(num_frames):
        fx = (focal_length / sensor_width) * image_width
        fy = (focal_length / sensor_width) * image_height
        px = image_width / 2.0
        py = image_height / 2.0
        intrinsics_pixel = np.array([[fx, 0, px], [0, fy, py], [0, 0, 1]])
        all_intrinsics_pixel.append(intrinsics_pixel)

        quat_wxyz = quaternions[i]
        quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
        rotation_matrix = Rotation.from_quat(quat_xyzw).as_matrix()

        position = positions[i]
        matrix_world = np.eye(4)
        matrix_world[:3, :3] = rotation_matrix
        matrix_world[:3, 3] = position

        homo_transform = np.linalg.inv(matrix_world)
        cam_rot_mat = homo_transform[:3, :3]
        cam_trans_mat = homo_transform[:3, 3]

        all_cam_rot_mats.append(cam_rot_mat)
        all_cam_trans_mats.append(cam_trans_mat)

    return (
        np.array(all_intrinsics_pixel, dtype=np.float32),
        np.array(all_cam_rot_mats, dtype=np.float32),
        np.array(all_cam_trans_mats, dtype=np.float32),
    )

def project_points(tracks_px, depth, 
                   K1, R1, T1, 
                   K2, R2, T2):
    P, F, _ = tracks_px.shape

    hom = np.concatenate([tracks_px, np.ones_like(tracks_px[..., :1])], axis=-1)  # (P,F,3)
    K1_inv = np.linalg.inv(K1)                                                   # (F,3,3)
    dirs = np.einsum("pfj,fji->pfi", hom, K1_inv.transpose(0, 2, 1))            # (P,F,3)
    # dirs = np.einsum("pfj,fji->pfi", hom, K1_inv.transpose(0,2,1))

    D = np.diag([1, -1, -1])
    dirs_bl = dirs @ D.T
    norm_bl = np.linalg.norm(dirs_bl, axis=-1, keepdims=True)

    X_c1 = dirs_bl / norm_bl * depth[..., None]
    X_w = np.einsum("pfj,fjk->pfk", X_c1 - T1, R1)                              # cam1→world
    X_c2 = np.einsum("pfj,fjk->pfk", X_w, R2.transpose(0, 2, 1)) + T2          # world→cam2

    X_c2_cv = X_c2 @ D.T
    P_raw = np.einsum("pfj,fji->pfi", X_c2_cv, K2.transpose(0, 2, 1))
    depth_c = P_raw[..., 2:3] + 1e-8
    uv = P_raw[..., :2] / depth_c
    
    return uv, depth_c

def compute_visibility(depth_c, uv, depth_stack, img_h, img_w, thresh):
    P, F, _ = uv.shape
    oob = (uv[..., 0] < 0) | (uv[..., 0] >= img_w) | (uv[..., 1] < 0) | (uv[..., 1] >= img_h)

    uv_clamp = np.stack([np.clip(uv[..., 0], 0, img_w - 1), np.clip(uv[..., 1], 0, img_h - 1)], axis=-1).astype(np.int32)
    sampled = depth_stack[np.arange(F)[None, :], uv_clamp[..., 1], uv_clamp[..., 0]]  # (P,F)

    deeper = depth_c[..., 0] > sampled[..., 0]
    far = np.abs(depth_c[..., 0] - sampled[..., 0]) > thresh
    return (deeper & far) | oob
    # return deeper | oob

def process_view(target_view_dir, ref_track_paths, save_dir, occl_thresh, add_video=False):
    # Load target RGB & depth once
    rgb_stack = read_rgb_stack(target_view_dir)        # (F,H,W,4)
    depth_stack = read_depth_stack(target_view_dir)    # (F,H,W)
    F, H, W, _ = rgb_stack.shape
    # print(depth_stack.min(), depth_stack.max())

    # Target camera parameters
    cam_meta = json.load(open(Path(target_view_dir) / "metadata.json"))
    cam = cam_meta["camera"]
    K_tgt, R_tgt, T_tgt = get_camera_params_from_json(cam, (H, W))

    # Per-reference projection, then stack on point dimension
    uv_blocks = []
    vis_blocks = []
    is_bkgd = []

    for ref_path in ref_track_paths:
        ref = load_annotation(ref_path)
        ref_tracks = ref["coords"]          # (P,F,2)
        K_ref = ref["intrinsics"]           # (F,3,3)
        R_ref = ref["cam_rot"]              # (F,3,3)
        T_ref = ref["cam_trans"]            # (F,3)
        depth_abs = ref["abs_depth"]        # (P,F)

        # Sanity on frame count
        if ref_tracks.shape[1] != F:
            raise ValueError(
                f"Frame count mismatch between target ({F}) and reference '{ref_path}' ({ref_tracks.shape[1]})."
            )

        uv, depth_c = project_points(ref_tracks, depth_abs,
                                     K_ref, R_ref, T_ref,
                                     K_tgt, R_tgt, T_tgt)

        vis_tgt = compute_visibility(depth_c, uv, depth_stack, H, W, occl_thresh)

        uv_blocks.append(uv)                                                        # (P,F,2)
        vis_blocks.append(vis_tgt)                                                  # (P,F)
        
        bkgd_flag = ref.get("is_bkgd", np.zeros((ref_tracks.shape[0]), dtype=bool))
        
        assert len(bkgd_flag.shape) == 2 and bkgd_flag.shape[-1] == 1
        # bkgd_flag = bkgd_flag[:, None]                                              # (P,1)
        is_bkgd.append(bkgd_flag)                                                   # (P,1)

    coords_all = np.concatenate(uv_blocks, axis=0)           # (total_P,F,2)
    occluded_all = np.concatenate(vis_blocks, axis=0)        # (total_P,F)
    bkgd_all = np.concatenate(is_bkgd, axis=0)               # (total_P,1)

    # Pack & save
    out = {
        "coords":       coords_all,     # (total_P,F,2)
        "occluded":     occluded_all,   # (total_P,F), True=occluded
        "intrinsics":   K_tgt,          # (F,3,3)
        "is_bkgd":      bkgd_all,       # (total_P,1), True=bkgd
        "cam_rot":      R_tgt,          # (F,3,3)
        "cam_trans":    T_tgt,          # (F,3)
    }
    
    # if add_video:
    #     assert len(rgb_stack.shape) == 4
    #     out["video"] = rgb_stack[..., :3]  # (F,H,W,3)
        
        # debug
        # print(f"[INFO] Added video to output with shape {rgb_stack[..., :3].shape}")
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    # np.save(Path(save_dir) / "tracks.npy", out)
    np.savez_compressed(Path(save_dir) / "tracks.npz", **out)


def process_scene(scene_name, args):
    try:
        # Build per-scene reference annotation paths
        ref_paths = [
            Path(args.track_dir) / scene_name / r / "tracks.npz"
            for r in args.reference_views
        ]
        for p in ref_paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing reference tracks: {p}")

        for v in args.target_views:
            tgt_dir = Path(args.img_dir) / scene_name / v
            save_path = Path(args.save_dir) / scene_name / v
            save_path.parent.mkdir(parents=True, exist_ok=True)

            process_view(
                tgt_dir,
                ref_paths,
                save_path,
                args.occlusion_threshold,
                # add_video=args.add_video
            )
            
        print(f"[INFO] Processed scene {scene_name}")

    except Exception as e:
        print(f"[ERROR] Error processing scene {scene_name}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Re-project tracks from one or more reference views into target view(s)."
    )
    parser.add_argument("--img_dir", required=True,
                        help="Root image dir containing per-scene folders, each with view_* subfolders.")
    parser.add_argument("--track_dir", required=True,
                        help="Root tracks dir containing per-scene folders with reference view track files.")
    parser.add_argument("--save_dir", required=True,
                        help="Root output dir to save per-target-view re-projected tracks.")
    parser.add_argument("--reference_views", nargs="+", required=True,
                        help="List of reference view folder names (e.g., view_0001 view_0003).")
    parser.add_argument("--target_views", nargs="+", required=True,
                        help="List of target view folder names to receive re-projected tracks.")
    parser.add_argument("--occlusion_threshold", type=float, default=0.1)
    parser.add_argument("--n_procs", type=int, default=1,
                        help="Number of worker processes for parallel execution.")
    # parser.add_argument("--add_video", action='store_true',
    #                     help="If set, include the RGB video in the saved .npy file.")


    args = parser.parse_args()

    print("[INFO] target views:", args.target_views)
    print("[INFO] reference views:", args.reference_views)
    scene_names = sorted(os.listdir(args.img_dir))

    if args.n_procs > 1:
        print(f"[INFO] Using multiprocessing with {args.n_procs} workers. {len(scene_names)} scenes to process.")
        tasks = [(scene, args) for scene in scene_names]
        with mp.Pool(processes=args.n_procs) as pool:
            list(tqdm(
                pool.starmap(process_scene, tasks),
                total=len(scene_names),
                desc="Processing scenes (parallel)"
            ))
    else:
        print("[WARNING] Running in single-process mode. This may be slow for many scenes.")
        for scene_name in tqdm(scene_names, desc="Processing scenes (sequential)"):
            process_scene(scene_name, args)

    print("[INFO] All scenes processed.")
