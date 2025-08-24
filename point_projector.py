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
import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import tifffile as tiff
import multiprocessing as mp
from tqdm import tqdm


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
    return np.load(npy_path, allow_pickle=True).item()

# -----------------------------------------------------------------------------
# Camera helpers
# -----------------------------------------------------------------------------

import json
import numpy as np
from scipy.spatial.transform import Rotation

def get_camera_params_from_json(cam, image_size):
    """
    metadata.json 파일에서 카메라의 내장 및 외장 파라미터를 추출합니다.

    Args:
        json_path (str): metadata.json 파일의 경로.
        image_size (tuple): (width, height) 형식의 이미지 크기 (픽셀 단위).

    Returns:
        tuple: 다음 NumPy 배열들을 포함하는 튜플:
            - intrinsics_pixel (np.ndarray): 각 프레임의 픽셀 단위 내장 파라미터 행렬 [N, 3, 3]
            - cam_rot_mats (np.ndarray): 각 프레임의 월드->카메라 회전 행렬 [N, 3, 3]
            - cam_trans_mats (np.ndarray): 각 프레임의 월드->카메라 변환 벡터 [N, 3]
    """
    # 1. JSON 파일 로드 및 데이터 추출
    cam_data = cam
    focal_length = float(cam_data['focal_length'])
    sensor_width = float(cam_data['sensor_width'])
    
    # NumPy 배열로 변환
    positions = np.array(cam_data['positions'])
    quaternions = np.array(cam_data['quaternions']) # [w, x, y, z] 형식으로 가정
    
    image_width, image_height = float(image_size[0]), float(image_size[1])
    num_frames = quaternions.shape[0]

    # 결과를 저장할 리스트 초기화
    all_intrinsics_pixel = []
    all_cam_rot_mats = []
    all_cam_trans_mats = []

    # 2. 각 프레임에 대해 파라미터 계산
    for i in range(num_frames):
        # --- 내장 파라미터 (Intrinsics) 계산 ---
        fx = (focal_length / sensor_width) * image_width
        fy = (focal_length / sensor_width) * image_height
        px = image_width / 2.0
        py = image_height / 2.0

        intrinsics_pixel = np.array([
            [fx, 0, px],
            [0, fy, py],
            [0, 0, 1]
        ])
        all_intrinsics_pixel.append(intrinsics_pixel)

        # --- 외장 파라미터 (Extrinsics) 계산 ---
        # 쿼터니언을 회전 행렬로 변환
        # Scipy는 [x, y, z, w] 형식을 사용하므로 순서 변경
        quat_wxyz = quaternions[i]
        quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
        rotation_matrix = Rotation.from_quat(quat_xyzw).as_matrix()

        # 카메라->월드 변환 행렬 (matrix_world) 생성
        position = positions[i]
        matrix_world = np.identity(4)
        matrix_world[:3, :3] = rotation_matrix
        matrix_world[:3, 3] = position
        
        # 월드->카메라 변환 행렬 (homo_transform) 계산
        homo_transform = np.linalg.inv(matrix_world)

        # 회전 및 변환 성분 추출
        cam_rot_mat = homo_transform[:3, :3]
        cam_trans_mat = homo_transform[:3, 3]
        
        all_cam_rot_mats.append(cam_rot_mat)
        all_cam_trans_mats.append(cam_trans_mat)

    # 리스트를 NumPy 배열로 변환하여 반환
    return (
        np.array(all_intrinsics_pixel, dtype=np.float32),
        np.array(all_cam_rot_mats, dtype=np.float32),
        np.array(all_cam_trans_mats, dtype=np.float32),
    )

# -----------------------------------------------------------------------------
# Maths – projection + visibility
# -----------------------------------------------------------------------------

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

# -----------------------------------------------------------------------------
# Core routine
# -----------------------------------------------------------------------------

def process_view(target_view_dir, ref_track_path, save_dir, occl_thresh):
    # RGB & depth for target view
    rgb_stack = read_rgb_stack(target_view_dir)        # (F,H,W,4)
    depth_stack = read_depth_stack(target_view_dir)    # (F,H,W)
    F, H, W, _ = rgb_stack.shape

    # Reference view annotation (.npy)
    ref = load_annotation(ref_track_path)
    ref_tracks = ref["coords"]        # (P,F,2)
    ref_vis = ref["occluded"]                # (P,F)
    K_ref = ref["intrinsics"]               # (F,3,3)
    R_ref = ref["cam_rot"]                  # (F,3,3)
    T_ref = ref["cam_trans"]                # (F,3)
    depth_abs = ref["abs_depth"]       # (P,F)

    # Target camera parameters from metadata.json inside target view dir
    cam_meta = json.load(open(Path(target_view_dir) / "metadata.json"))
    cam = cam_meta["camera"]
    
    K_tgt, R_tgt, T_tgt = get_camera_params_from_json(cam, (H, W))
    # print(f"[DEBUG] Target view K shape: {K_tgt.shape}")
    # print(f"[DEBUG] Target view R shape: {R_tgt.shape}")
    # print(f"[DEBUG] Target view T shape: {T_tgt.shape}")


    # Re‑project
    uv, depth_c = project_points(ref_tracks, depth_abs, 
                                 K_ref, R_ref, T_ref, 
                                 K_tgt, R_tgt, T_tgt,)

    # Visibility update for target view
    vis_tgt = compute_visibility(depth_c, uv, depth_stack, H, W, occl_thresh)

    # Pack & save
    out = {
        # "video": rgb_stack,        # (F,H,W,4)
        "coords": uv,             # (P,F,2)
        "occluded": vis_tgt,    # (P,F)
        "intrinsics": K_tgt,    # (F,3,3)
        "cam_rot": R_tgt,       # (F,3,3)
        "cam_trans": T_tgt,     # (F,3)
    }
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(save_dir) / "tracks.npy", out)

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def process_scene(scene_name, args):
    try:
        for v in args.target_views:
            tgt_dir = Path(args.img_dir) / scene_name / v
            ref_view_npy = Path(args.track_dir) / scene_name / args.ref_flag / "tracks.npy"
            
            save_path = Path(args.track_dir) / scene_name / v
            save_path.parent.mkdir(parents=True, exist_ok=True) 
            process_view(tgt_dir, ref_view_npy, save_path, args.occlusion_threshold)

    except Exception as e:
        print(f"Error processing scene {scene_name}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re‑project tracks from a reference view into target view(s).")
    parser.add_argument("--img_dir", required=True, help="Directory containing target view folders (view_0002, …)")
    parser.add_argument("--track_dir", required=True, help="Reference view tracks.npy file")
    parser.add_argument("--target_views", nargs="+", required=True, help="List of target view folder names")
    parser.add_argument("--occlusion_threshold", type=float, default=2.0)
    parser.add_argument("--ref_flag", type=str, default="view_0001")
    parser.add_argument("--n_procs", type=int, default=1, help="Number of worker processes for parallel execution.")
    parser.add_argument("--mode", type=str, default="exhaustive", help="Mode: exhaustive or single")

    args = parser.parse_args()

    print("[INFO] processing views:", args.target_views)
    scene_names = sorted(os.listdir(args.img_dir))
    
    if args.n_procs > 1:
        print(f"[INFO] Using multiprocessing with {args.n_procs} workers")
        tasks = [(scene, args) for scene in scene_names]

        with mp.Pool(processes=args.n_procs) as pool:
            list(tqdm(
                pool.starmap(process_scene, tasks),
                total=len(scene_names),
                desc="Processing scenes (parallel)"
            ))
    else:
        print("[WANRING] Running in single-process mode. This may be extremely slow for many scenes.")
        for scene_name in tqdm(scene_names, desc="Processing scenes (sequential)"):
            process_scene(scene_name, args)

    print("[INFO] All scenes processed.")
    
    # for scene_name in scene_names:
    #     for v in tqdm(args.target_views, desc="views"):
    #         tgt_dir = Path(args.img_dir) / scene_name / v
    #         ref_view_npy = Path(args.track_dir) / scene_name / args.ref_flag / "tracks.npy"
    #         save_path = Path(args.save_dir) / v
    #         process_view(tgt_dir, Path(ref_view_npy), save_path, args.occlusion_threshold)


# python project_tracks_from_reference.py     \
#     --img_dir /media/ssd4/jaeyeong/kubric/challenges/kubric_output_0806_a1030_e1030_f24_res256_cmv_12.0/frames/00048     \
#         --track_dir /media/ssd4/jaeyeong/kubric/challenges/kubric_output_0806_a1030_e1030_f24_res256_cmv_12.0/tracks/00048    \
#                 --occlusion_threshold 2       \
#                     --target_views view_0002 view_0003 view_0004 view_0005 view_0006 view_0007 view_0008