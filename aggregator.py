# export_views.py

import argparse
import os
import re
import sys
import numpy as np

from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
from itertools import repeat
from functools import partial

def load_annotation(npy_path):
    if str(npy_path).endswith('.npz'):
        return np.load(npy_path, allow_pickle=False)
    elif str(npy_path).endswith('.npy'):
        return np.load(npy_path, allow_pickle=True).item()
    else:
        raise ValueError("Unknown file extension. Expected npz or npy.")

def load_view_dict(view_dir: Path, filename: str):
    f = view_dir / filename
    if not f.is_file():
        print(f"[ERR] missing file: {f}", file=sys.stderr)
        sys.exit(2)
    # d = np.load(f, allow_pickle=True).item()
    d = load_annotation(f)
    # if not isinstance(d, dict):
    #     print(f"[ERR] not a dict: {f}", file=sys.stderr)
    #     sys.exit(2)
    return d

def process_scene(args, scene_dir: str):
    view_dirs = sorted(
        [d for d in Path(scene_dir).iterdir() if d.is_dir() and d.name.startswith("view_")],
        key=lambda x: int(x.name.split("_")[-1])
    )
    if not view_dirs:
        print(f"[ERR] no view_* folders found in {scene_dir}", file=sys.stderr)
        return

    dicts = [load_view_dict(d, args.filename) for d in view_dirs]

    # check key matching
    base_keys = set(dicts[0].keys())
    for i, d in enumerate(dicts[1:], 1):
        if set(d.keys()) != base_keys:
            print(f"[ERR] key mismatch at {view_dirs[i].name} in {scene_dir}", file=sys.stderr)
            print(f"  base: {sorted(base_keys)}")
            print(f"  this: {sorted(d.keys())}")
            return

    combined = {}
    for k in sorted(base_keys):
        arrays = [d[k] for d in dicts]
        ref_shape = arrays[0].shape[1:]
        for i, a in enumerate(arrays):
            if a.shape[1:] != ref_shape:
                print(f"[ERR] shape mismatch for key '{k}' at {view_dirs[i].name} in {scene_dir}", file=sys.stderr)
                print(f"  ref: (n?,){ref_shape}, this: {a.shape}")
                return
        try:
            stacked = np.stack(arrays, axis=0)  # (n_views, ...)
        except Exception as e:
            print(f"[ERR] stack failed for key '{k}' in {scene_dir}: {e}", file=sys.stderr)
            return
        combined[k] = stacked

    combined["view_ids"] = np.array([d.name for d in view_dirs])

    out_root = Path(args.output_path).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    scene_name = Path(scene_dir).name
    
    if not os.path.exists(out_root / scene_name):
        os.makedirs(out_root / scene_name)
    
    out_path = out_root / scene_name / args.filename

    # np.save(out_path, combined, allow_pickle=True)
    np.savez_compressed(out_path, **combined)
    print(f"[INFO] saved: {out_path}")

    for k in sorted(combined.keys()):
        arr = combined[k]
        if k == "view_ids":
            print(f"{scene_name} :: {k}: {arr.shape} {arr.dtype}")
        else:
            print(f"{scene_name} :: {k}: shape={arr.shape}, dtype={arr.dtype}")

def main(args):
    root_dir = args.input_dir
    if not os.path.isdir(root_dir):
        print(f"[ERR] root not found: {root_dir}", file=sys.stderr)
        sys.exit(2)

    scenes = sorted(os.listdir(root_dir))
    scene_dirs = [os.path.join(root_dir, s) for s in scenes if os.path.isdir(os.path.join(root_dir, s))]
    print(f"[INFO] {len(scene_dirs)} scenes found.")

    with Pool(processes=args.n_procs) as pool:
        worker = partial(process_scene, args)  # args 고정
        for _ in tqdm(
            pool.imap_unordered(worker, scene_dirs),
            total=len(scene_dirs), ncols=100, desc="Processing scenes"
        ):
            pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stack per-view tracks dicts into (n_views, ...) and export one .npy per scene."
    )
    parser.add_argument("--input_dir", required=True, help="Directory containing scene folders")
    parser.add_argument("--output_path", required=True, help="Output directory to store <scene>.npy files")
    parser.add_argument("--filename", default="tracks.npy", help="Per-view filename (default: tracks.npy)")
    parser.add_argument("--n_procs", type=int, default=1, help="Number of processes")
    args = parser.parse_args()

    main(args)
    