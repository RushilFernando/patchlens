import argparse
import os
import shutil
import subprocess
import sys

PATCH_SIZES = [0.10, 0.15, 0.20]
PATCH_DIR = "./patches"
RESULTS_DIR = "./results"
TARGET_CLASS = 14
ORIGINAL_PATCH = os.path.join(PATCH_DIR, f"patch_target{TARGET_CLASS}.pt")


def _size_tag(size):
    return f"size{int(round(size * 100)):03d}"


def _renamed_path(size):
    """Where we stash the trained patch for this size."""
    return os.path.join(PATCH_DIR, f"patch_target{TARGET_CLASS}_{_size_tag(size)}.pt")


def train_patch(size):
    """Train a single patch at the given size, then move it out of the way
    so it doesn't get overwritten by the next training run."""
    target_renamed = _renamed_path(size)
    if os.path.exists(target_renamed):
        print(f"[skip] {target_renamed} already exists")
        return
    backup = None
    if os.path.exists(ORIGINAL_PATCH):
        backup = ORIGINAL_PATCH + ".sweepbak"
        print(f"[stash] {ORIGINAL_PATCH} -> {backup}")
        shutil.move(ORIGINAL_PATCH, backup)

    try:
        print(f"\n=== Training patch at size={size} ===\n")
        cmd = [sys.executable, "generate_patches.py",
               "--target_class", str(TARGET_CLASS),
               "--patch_size", str(size)]
        subprocess.check_call(cmd)
        if not os.path.exists(ORIGINAL_PATCH):
            raise RuntimeError(f"Expected {ORIGINAL_PATCH} after training, not found")
        shutil.move(ORIGINAL_PATCH, target_renamed)
        print(f"[saved] {target_renamed}")
    finally:
        if backup and os.path.exists(backup):
            shutil.move(backup, ORIGINAL_PATCH)
            print(f"[restored] {ORIGINAL_PATCH}")


def eval_patch(size, num_images):
    """Run the full diagnostic against the trained patch at this size."""
    patch_path = _renamed_path(size)
    if not os.path.exists(patch_path):
        print(f"[error] no patch at {patch_path}, run --train first")
        return
    out_path = os.path.join(RESULTS_DIR, f"dilation_diagnostic_{_size_tag(size)}.json")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists")
        return

    print(f"\n=== Diagnostic at size={size} ===\n")
    cmd = [sys.executable, "diagnostic_dilation.py",
           "--patch", patch_path,
           "--num_images", str(num_images),
           "--out", out_path]
    subprocess.check_call(cmd, env={**os.environ, "HF_HUB_OFFLINE": "1"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true",
                    help="Train patches at all sizes (long: ~hours per size)")
    ap.add_argument("--eval", action="store_true",
                    help="Run full diagnostic at each size (long: ~4h per size)")
    ap.add_argument("--num_images", type=int, default=500)
    ap.add_argument("--sizes", type=str, default=None,
                    help="Comma-separated overrides, e.g. '0.10,0.15'")
    args = ap.parse_args()

    if not (args.train or args.eval):
        ap.print_help()
        return

    sizes = PATCH_SIZES
    if args.sizes:
        sizes = [float(s) for s in args.sizes.split(",")]

    os.makedirs(PATCH_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.train:
        for s in sizes:
            train_patch(s)

    if args.eval:
        for s in sizes:
            eval_patch(s, args.num_images)


if __name__ == "__main__":
    main()
