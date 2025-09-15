import os
import argparse
import numpy as np

from pathlib import Path
from typing import List, Tuple, Dict

def find_tracks_in_scene(scene_dir: Path, tracks_name: str, recursive: bool) -> Path:
    """
    Return the first tracks.npy path inside a scene directory.
    If recursive is False, look only at scene_dir/tracks_name.
    """
    if not recursive:
        p = scene_dir / tracks_name
        if p.exists():
            return p
        raise FileNotFoundError(f"No {tracks_name} in {scene_dir}")
    # recursive search
    matches = list(scene_dir.rglob(tracks_name))
    if not matches:
        raise FileNotFoundError(f"No {tracks_name} found under {scene_dir}")
    # deterministic order
    return sorted(matches)[0]

def load_visible(path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Load a tracks.npy and return visible tensor of shape (N_views, N_points, N_frames) as bool.
    """
    d = np.load(str(path), allow_pickle=True).item()
    occluded = d["occluded"]  # (Nv, Np, Nf)
    # Robust conversion: True/1 => occluded, 0/False => visible
    if occluded.dtype == bool:
        visible = ~occluded
    else:
        # Treat >0.5 as occluded
        visible = (occluded <= 0.5)
    # Sanity checks
    assert visible.ndim == 3, f"Expected 3D occlusion/visibility, got {visible.shape}"
    return visible.astype(bool), d  # return dict in case future checks are needed

def build_volumes(root: Path, tracks_name: str, recursive: bool
                  ) -> Tuple[np.ndarray, np.ndarray, List[str], List[Tuple[int,int,int]]]:
    """
    Build:
      vis4d: (S, Vmax, Pmax, Fmax) bool visibility, padded with False
      valid3d: (S, Vmax, Pmax) bool mask where cells are valid
    Also return scene names and per-scene shapes.
    """
    # Scene directories: immediate children that are directories
    scene_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not scene_dirs:
        raise RuntimeError(f"No scene directories found under {root}")

    scene_names = [p.name for p in scene_dirs]
    per_scene_visible = []
    per_scene_shapes = []

    for sd in scene_dirs:
        tracks_path = find_tracks_in_scene(sd, tracks_name, recursive)
        visible, _ = load_visible(tracks_path)
        Nv, Np, Nf = visible.shape
        per_scene_visible.append(visible)
        per_scene_shapes.append((Nv, Np, Nf))

    Vmax = max(s[0] for s in per_scene_shapes)
    Pmax = max(s[1] for s in per_scene_shapes)
    Fmax = max(s[2] for s in per_scene_shapes)
    S = len(scene_dirs)

    vis4d = np.zeros((S, Vmax, Pmax, Fmax), dtype=bool)
    valid3d = np.zeros((S, Vmax, Pmax), dtype=bool)

    for s_idx, vis in enumerate(per_scene_visible):
        Nv, Np, Nf = vis.shape
        vis4d[s_idx, :Nv, :Np, :Nf] = vis
        valid3d[s_idx, :Nv, :Np] = True

    return vis4d, valid3d, scene_names, per_scene_shapes

def compress_along_frames(vis4d: np.ndarray,
                          valid3d: np.ndarray,
                          per_scene_shapes: List[Tuple[int,int,int]],
                          threshold: float) -> np.ndarray:
    """
    Compute keep3d of shape (S, Vmax, Pmax) where keep is True if
    visible_ratio >= threshold over the ORIGINAL frame count for that scene.
    Padded frames do not affect the ratio.
    """
    S, Vmax, Pmax, Fmax = vis4d.shape
    keep3d = np.zeros((S, Vmax, Pmax), dtype=bool)
    for s in range(S):
        Nv, Np, Nf = per_scene_shapes[s]
        if Nf == 0:
            continue
        # Sum visibility over the real frames
        vis_sum = vis4d[s, :Nv, :Np, :Nf].sum(axis=-1)  # (Nv, Np)
        ratio = vis_sum / float(Nf)
        keep = ratio >= threshold
        keep3d[s, :Nv, :Np] = keep
        # Cells outside valid area remain False
    # Ensure we never mark invalid cells as kept
    keep3d &= valid3d
    return keep3d

def summarize_scene_axis(keep3d: np.ndarray, valid3d: np.ndarray, scene_names: List[str]) -> None:
    """
    For each scene: kept_count / valid_count and percentage.
    """
    S = keep3d.shape[0]
    print("\n=== Scene summary ===")
    scene_ratios = []
    for s in range(S):
        kept = int(keep3d[s].sum())
        valid = int(valid3d[s].sum())
        ratio = (kept / valid) if valid > 0 else 0.0
        scene_ratios.append(ratio)
        print(f"Scene[{s}] {scene_names[s]}: kept {kept}/{valid} ({ratio*100:.2f}%)")
    if scene_ratios:
        arr = np.asarray(scene_ratios, dtype=float)
        print(f"Scene ratio stats: mean={arr.mean():.4f}, std={arr.std(ddof=0):.4f}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}")

def summarize_view_axis(keep3d: np.ndarray, valid3d: np.ndarray) -> None:
    """
    Across scenes and points, per view index: kept/valid ratio.
    """
    _, Vmax, _ = keep3d.shape
    print("\n=== View summary ===")
    ratios = []
    for v in range(Vmax):
        kept = int(keep3d[:, v, :].sum())
        valid = int(valid3d[:, v, :].sum())
        ratio = (kept / valid) if valid > 0 else 0.0
        ratios.append(ratio)
        print(f"View[{v}]: kept {kept}/{valid} ({ratio*100:.2f}%)")
    if ratios:
        arr = np.asarray(ratios, dtype=float)
        print(f"View ratio stats: mean={arr.mean():.4f}, std={arr.std(ddof=0):.4f}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}")

def summarize_point_axis(keep3d: np.ndarray, valid3d: np.ndarray, topk: int = 10) -> None:
    """
    Across scenes and views, per point index: kept/valid ratio.
    Print descriptive stats and top/bottom points.
    """
    _, _, Pmax = keep3d.shape
    print("\n=== Point summary ===")
    ratios = []
    counts = []
    for p in range(Pmax):
        kept = int(keep3d[:, :, p].sum())
        valid = int(valid3d[:, :, p].sum())
        ratio = (kept / valid) if valid > 0 else 0.0
        ratios.append(ratio)
        counts.append((p, kept, valid, ratio))
    arr = np.asarray(ratios, dtype=float) if ratios else np.array([], dtype=float)
    if arr.size:
        print(f"Point ratio stats: mean={arr.mean():.4f}, std={arr.std(ddof=0):.4f}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}")
        # Show extremes
        counts_sorted = sorted(counts, key=lambda x: x[3])
        bottom = counts_sorted[:min(topk, len(counts_sorted))]
        top = counts_sorted[-min(topk, len(counts_sorted)):]
        print(f"\nBottom {len(bottom)} points by ratio:")
        for p, kept, valid, ratio in bottom:
            print(f"  Point[{p}]: {kept}/{valid} ({ratio*100:.2f}%)")
        print(f"\nTop {len(top)} points by ratio:")
        for p, kept, valid, ratio in reversed(top):
            print(f"  Point[{p}]: {kept}/{valid} ({ratio*100:.2f}%)")
    else:
        print("No points to summarize.")

def main():
    parser = argparse.ArgumentParser(
        description="Compute visibility statistics from tracks.npy across scenes."
    )
    parser.add_argument("--root", type=str, required=True,
                    help="Root directory containing scene subfolders.")
    parser.add_argument("--threshold", type=float, default=0.5,
                    help="Visible ratio threshold in [0,1]. A point is kept if ratio >= threshold.")
    parser.add_argument("--target", type=str, default="visible",
                    choices=["visible", "object", "both"],
                    help="Type of tracks to analyze. Currently only 'visible' is supported.") 
    parser.add_argument("--tracks-name", type=str, default="tracks.npy",
                    help="File name of tracks files to find.")
    parser.add_argument("--recursive", action="store_true",
                    help="Search recursively within each scene for tracks-name.")
    parser.add_argument("--save-prefix", type=str, default=None,
                    help="If set, save keep3d.npy, vis4d_shape.json, and valid3d.npy under this prefix.")
    args = parser.parse_args()
    
    print(args)
    
    # raise ValueError("Currently only 'visible' target is supported.")
    raise NotImplementedError("For stacked_tracks. Go to srv 15.")

    python /media/ssd3/jaeyeong/MV-Kubric/summarize_statistics.py \
        --root /media/ssd3/jaeyeong/MV-Kubric/output/08270807_2views_azim1030_elev1030_frames24_res256_cammove6.0 \
        --threshold 0.5 \
        --tracks-name tracks.npy \
        --recursive \
        --save-prefix /media/ssd3/jaeyeong/MV-Kubric/output/08270807_2views_azim1030_elev1030_frames24_res256_cammove6.0/tracks/summary

    if not (0.0 <= args.threshold <= 1.0):
        raise ValueError(f"Invalid threshold {args.threshold}. Must be in [0,1].")

    root = Path(args.root).expanduser().resolve()
    vis4d, valid3d, scene_names, per_scene_shapes = build_volumes(
        root, args.tracks_name, args.recursive
    )
    keep3d = compress_along_frames(vis4d, valid3d, per_scene_shapes, args.threshold)

    S, Vmax, Pmax, Fmax = vis4d.shape
    print("=== Dataset ===")
    print(f"Root: {root}")
    print(f"Scenes: {S}")
    print(f"Max views: {Vmax}, Max points: {Pmax}, Max frames: {Fmax}")
    # Also show ranges
    Vmin = min(v for v,_,_ in per_scene_shapes)
    Pmin = min(p for _,p,_ in per_scene_shapes)
    Fmin = min(f for _,_,f in per_scene_shapes)
    print(f"Per-scene shape ranges -> views: [{Vmin},{Vmax}], points: [{Pmin},{Pmax}], frames: [{Fmin},{Fmax}]")
    print(f"Threshold: {args.threshold}")

    # Global kept ratio
    total_kept = int(keep3d.sum())
    total_valid = int(valid3d.sum())
    global_ratio = (total_kept / total_valid) if total_valid > 0 else 0.0
    print(f"\n=== Global ===")
    print(f"Kept total: {total_kept}/{total_valid} ({global_ratio*100:.2f}%)")

    # Axis summaries
    summarize_scene_axis(keep3d, valid3d, scene_names)
    summarize_view_axis(keep3d, valid3d)
    summarize_point_axis(keep3d, valid3d, topk=10)

    if args.save_prefix:
        prefix = Path(args.save_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(prefix) + "_keep3d.npy", keep3d.astype(np.uint8))
        np.save(str(prefix) + "_valid3d.npy", valid3d.astype(np.uint8))
        # Keep shapes for reference without heavy arrays
        try:
            import json
            meta = {
                "scenes": scene_names,
                "per_scene_shapes": [{"views": v, "points": p, "frames": f} for (v,p,f) in per_scene_shapes],
                "Vmax": int(Vmax), "Pmax": int(Pmax), "Fmax": int(Fmax),
                "threshold": float(args.threshold),
            }
            with open(str(prefix) + "_meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"\nSaved: {prefix}_keep3d.npy, {prefix}_valid3d.npy, {prefix}_meta.json")
        except Exception as e:
            print(f"\nWarning: failed to save meta JSON due to: {e}")

if __name__ == "__main__":
    main()
