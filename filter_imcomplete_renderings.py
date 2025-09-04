# import os
# import sys
# import shutil
# import argparse

# from pathlib import Path

# def main():
#     p = argparse.ArgumentParser(description="Check case folders for required subfolders and delete deficient cases.")
#     p.add_argument("--root", help="Root path containing case folders (e.g., /data/seq)")
#     p.add_argument("--required", nargs="+", help="Subfolders that must exist in each case")
#     p.add_argument("--threshold", type=float, default=0.05,
#                    help="Max allowed fraction to delete (default 0.05 = 5%)")
#     p.add_argument("--no-safe-lock", action="store_true",
#                    help="Disable safe lock (delete even if fraction exceeds threshold)")
#     p.add_argument("--safe_run", action="store_true",
#                    help="Perform a safe run (no deletion, just report)")
#     args = p.parse_args()

#     root = Path(args.root).resolve()
#     if not root.is_dir():
#         print(f"[ERR] Root path not found: {root}", file=sys.stderr)
#         sys.exit(2)

#     # 1) collect direct child directories as cases
#     cases = sorted([d for d in root.iterdir() if d.is_dir()])
#     total = len(cases)
#     if total == 0:
#         print("[INFO] No case folders found.")
#         return

#     # 2) find deficient cases
#     required = args.required
#     bad = []
#     for c in cases:
#         missing = [r for r in required if not (c / r).is_dir()]
#         if missing:
#             bad.append((c, missing))

#     bad_cnt = len(bad)
#     ratio = bad_cnt / total if total else 0.0

#     print(f"[SUMMARY] total={total}, deficient={bad_cnt}, ratio={ratio:.3f}, threshold={args.threshold:.3f}")
#     if bad_cnt == 0:
#         print("[OK] All cases satisfy requirements. Nothing to delete.")
#         return

#     # show a short list of missing info
#     for c, missing in bad[:20]:
#         print(f"  - {c.name}: missing={missing}")
#     if bad_cnt > 20:
#         print(f"  ... and {bad_cnt-20} more")

#     # 3) safe lock
#     if not args.no_safe_lock and ratio > args.threshold:
#         print("[SAFE-LOCK] Ratio exceeds threshold. Skipping deletion. Use --no-safe-lock to override.")
#         return

#     # 4) delete deficient cases
#     failures = 0
#     for c, _ in bad:
#         try:
#             if args.safe_run:
#                 print(f"[SAFE RUN] Would delete: {c}")
#             else:
#                 shutil.rmtree(c)
#                 print(f"[DEL] {c}")
#         except Exception as e:
#             failures += 1
#             print(f"[ERR] Delete failed: {c} ({e})", file=sys.stderr)

#     print(f"[DONE] attempted={bad_cnt}, failed={failures}")

# if __name__ == "__main__":
#     main()
    
import os
import sys
import shutil
import argparse

from pathlib import Path

def list_files_shallow(root: Path):
    # 재귀 없이, 폴더 제외, 파일만 수집 (직계)
    return sorted(p.name for p in root.iterdir() if p.is_file())

def main():
    p = argparse.ArgumentParser(description="Check case folders for required subfolders and delete deficient cases.")
    p.add_argument("--root", help="Root path containing case folders (e.g., /data/seq)")
    p.add_argument("--required", nargs="+", help="Subfolders that must exist in each case")
    p.add_argument("--threshold", type=float, default=0.05,
                   help="Max allowed fraction to delete (default 0.05 = 5%)")
    p.add_argument("--no-safe-lock", action="store_true",
                   help="Disable safe lock (delete even if fraction exceeds threshold)")
    p.add_argument("--safe_run", action="store_true",
                   help="Perform a safe run (no deletion, just report)")
    p.add_argument("--reference-path", dest="reference_path",
                   help="Reference path to compare file layout against. "
                        "If it has a subfolder matching each --required name, compare against that; "
                        "otherwise compare against the reference root itself.")
    args = p.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"[ERR] Root path not found: {root}", file=sys.stderr)
        sys.exit(2)

    ref_dir = None
    if args.reference_path:
        ref_dir = Path(args.reference_path).resolve()
        if not ref_dir.is_dir():
            print(f"[ERR] Reference path not found: {ref_dir}", file=sys.stderr)
            sys.exit(2)

    # 1) collect direct child directories as cases
    cases = sorted([d for d in root.iterdir() if d.is_dir()])
    total = len(cases)
    if total == 0:
        print("[INFO] No case folders found.")
        return

    # 2) find deficient cases
    required = args.required
    bad = []
    for c in cases:
        missing = [r for r in required if not (c / r).is_dir()]

        info = {}
        if missing:
            info["missing"] = missing

        # 파일 구성 비교: 재귀 없음, 폴더 제외, 파일명만
        if ref_dir:
            mismatches = {}
            for r in required:
                c_sub = c / r
                if not c_sub.is_dir():
                    continue
                ref_sub = ref_dir / r if (ref_dir / r).is_dir() else ref_dir
                if not ref_sub.is_dir():
                    mismatches[r] = {"reason": "invalid_reference_subpath"}
                    continue

                case_files = set(list_files_shallow(c_sub))
                ref_files  = set(list_files_shallow(ref_sub))

                if case_files != ref_files:
                    extra = sorted(case_files - ref_files)
                    missing_files = sorted(ref_files - case_files)
                    mismatches[r] = {
                        "extra_preview": extra[:10],
                        "missing_preview": missing_files[:10],
                        "extra_count": len(extra),
                        "missing_count": len(missing_files),
                    }

            if mismatches:
                info["mismatch"] = mismatches

        if info:
            bad.append((c, info))

    bad_cnt = len(bad)
    ratio = bad_cnt / total if total else 0.0

    print(f"[SUMMARY] total={total}, deficient={bad_cnt}, ratio={ratio:.3f}, threshold={args.threshold:.3f}")
    if bad_cnt == 0:
        print("[OK] All cases satisfy requirements. Nothing to delete.")
        return

    for c, info in bad[:20]:
        line_parts = []
        if isinstance(info, dict):
            if "missing" in info and info["missing"]:
                line_parts.append(f"missing={info['missing']}")
            if "mismatch" in info and info["mismatch"]:
                mismatch_keys = sorted(list(info["mismatch"].keys()))
                line_parts.append(f"mismatch_in={mismatch_keys}")
        else:
            line_parts.append(f"missing={info}")
        details = ", ".join(line_parts) if line_parts else "(no details)"
        print(f"  - {c.name}: {details}")
    if bad_cnt > 20:
        print(f"  ... and {bad_cnt-20} more")

    if not args.no_safe_lock and ratio > args.threshold:
        print("[SAFE-LOCK] Ratio exceeds threshold. Skipping deletion. Use --no-safe-lock to override.")
        return

    failures = 0
    for c, _ in bad:
        try:
            if args.safe_run:
                print(f"[SAFE RUN] Would delete: {c}")
            else:
                shutil.rmtree(c)
                print(f"[DEL] {c}")
        except Exception as e:
            failures += 1
            print(f"[ERR] Delete failed: {c} ({e})", file=sys.stderr)

    print(f"[DONE] attempted={bad_cnt}, failed={failures}")

if __name__ == "__main__":
    main()
