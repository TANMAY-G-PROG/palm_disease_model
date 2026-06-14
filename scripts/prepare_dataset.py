#!/usr/bin/env python3
"""
scripts/prepare_dataset.py

Performs dataset preparation for palm-disease-detector:
- Normalizes class folder names (lowercase, spaces -> underscore)
- Optional deduplication (SHA256) and move duplicates to dataset/raw/duplicates
- Renames images into <class>_<zero-padded-id>.<ext>
- Creates stratified train/val/test CSVs at dataset/splits/{train,val,test}.csv
- Builds dataset/metadata.csv with width/height/sha256 and logs unreadable images
- Prints a short report and warnings for small classes or failures

Usage:
    python scripts/prepare_dataset.py \
        --images_dir dataset/images \
        --val_frac 0.1 --test_frac 0.1 --dedupe

Requirements: Pillow (PIL) -> pip install pillow

"""

from pathlib import Path
import argparse
import hashlib
import shutil
import math
import random
import csv
import sys
from collections import defaultdict
from PIL import Image, UnidentifiedImageError

SEED = 42


def compute_sha256(path: Path, chunk_size: int = 8192) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def normalize_class_folders(images_dir: Path) -> None:
    # rename folders in-place: lowercase, spaces -> underscore
    for p in list(images_dir.iterdir()):
        if not p.is_dir():
            continue
        norm = p.name.lower().replace(" ", "_")
        if norm != p.name:
            target = p.with_name(norm)
            if target.exists():
                # merge contents
                for child in p.iterdir():
                    shutil.move(str(child), str(target / child.name))
                p.rmdir()
                print(f"Merged folder {p} -> {target}")
            else:
                p.rename(target)
                print(f"Renamed folder {p.name} -> {norm}")


def dedupe_images(images_dir: Path, duplicates_dir: Path) -> int:
    duplicates_dir.mkdir(parents=True, exist_ok=True)
    seen = {}
    moved = 0
    for f in images_dir.rglob("*.*"):
        if not f.is_file():
            continue
        # skip files that are already in duplicates_dir
        if duplicates_dir in f.parents:
            continue
        try:
            h = compute_sha256(f)
        except Exception as e:
            print(f"Skipping (read error) {f}: {e}")
            continue
        if h in seen:
            # move duplicate to duplicates_dir preserving class subfolder
            rel_class = f.parent.name
            out_dir = duplicates_dir / rel_class
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / f.name
            # ensure no name collision
            if dest.exists():
                dest = out_dir / (f.stem + "_dup" + f.suffix)
            shutil.move(str(f), str(dest))
            moved += 1
            print(f"Moved duplicate {f} -> {dest}")
        else:
            seen[h] = f
    return moved


def rename_images_per_class(images_dir: Path) -> None:
    for cls_dir in sorted([d for d in images_dir.iterdir() if d.is_dir()]):
        files = sorted([p for p in cls_dir.iterdir() if p.is_file()])
        if not files:
            print(f"Warning: class folder empty -> {cls_dir}")
            continue
        n = len(files)
        pad = max(4, math.ceil(math.log10(n + 1)))
        i = 1
        for p in files:
            ext = p.suffix.lower()
            new_name = f"{cls_dir.name}_{i:0{pad}d}{ext}"
            new_path = cls_dir / new_name
            if p.name != new_name:
                # avoid overwriting accidentally
                if new_path.exists():
                    # choose a unique name
                    new_path = cls_dir / f"{cls_dir.name}_{i:0{pad}d}_{random.randint(0,9999)}{ext}"
                p.rename(new_path)
            i += 1
        print(f"Renamed {n} files in {cls_dir.name} (pad={pad})")


def build_metadata(images_dir: Path, metadata_csv: Path):
    rows = []
    bad = []
    for p in sorted(images_dir.rglob("*.*")):
        if not p.is_file():
            continue
        # skip files in splits or duplicates folder if they exist in tree
        if "splits" in p.parts:
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
            sha = compute_sha256(p)
            rows.append((str(p), p.parent.name, w, h, sha))
        except UnidentifiedImageError:
            bad.append((str(p), "unidentified"))
        except Exception as e:
            bad.append((str(p), str(e)))
    # write metadata
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "width", "height", "sha256"])
        writer.writerows(rows)
    return rows, bad


def stratified_split(images_dir: Path, val_frac: float, test_frac: float, out_dir: Path):
    data = {}
    for cls in sorted([d for d in images_dir.iterdir() if d.is_dir()]):
        files = sorted([p for p in cls.iterdir() if p.is_file()])
        data[cls.name] = files
    random.seed(SEED)
    train_rows, val_rows, test_rows = [], [], []
    for label, files in data.items():
        files = list(files)
        random.shuffle(files)
        n = len(files)
        n_val = int(round(n * val_frac))
        n_test = int(round(n * test_frac))
        n_train = n - n_val - n_test
        if n_train < 0:
            n_train = 0
        train = files[:n_train]
        val = files[n_train:n_train + n_val]
        test = files[n_train + n_val: n_train + n_val + n_test]
        train_rows += [(str(p), label) for p in train]
        val_rows += [(str(p), label) for p in val]
        test_rows += [(str(p), label) for p in test]
    out_dir.mkdir(parents=True, exist_ok=True)
    def write(path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label"])
            writer.writerows(rows)
    write(out_dir / "train.csv", train_rows)
    write(out_dir / "val.csv", val_rows)
    write(out_dir / "test.csv", test_rows)
    return len(train_rows), len(val_rows), len(test_rows)


def class_counts(images_dir: Path):
    counts = {}
    for cls in sorted([d for d in images_dir.iterdir() if d.is_dir()]):
        counts[cls.name] = len([p for p in cls.iterdir() if p.is_file()])
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", default="dataset/images", help="root folder that contains class subfolders")
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--test_frac", type=float, default=0.1)
    p.add_argument("--dedupe", action="store_true")
    p.add_argument("--duplicates_to", default="dataset/raw/duplicates")
    p.add_argument("--metadata_csv", default="dataset/metadata.csv")
    p.add_argument("--splits_dir", default="dataset/splits")
    args = p.parse_args()

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        print(f"ERROR: images_dir does not exist: {images_dir}")
        sys.exit(1)

    print("Step 1: normalize class folder names")
    normalize_class_folders(images_dir)

    if args.dedupe:
        print("Step 2: deduplicate images (SHA256) -> moving duplicates")
        moved = dedupe_images(images_dir, Path(args.duplicates_to))
        print(f"Moved {moved} duplicate files to {args.duplicates_to}")

    print("Step 3: rename images per class")
    rename_images_per_class(images_dir)

    print("Step 4: build metadata (width/height/sha256) and check for unreadable images")
    rows, bad = build_metadata(images_dir, Path(args.metadata_csv))
    print(f"Metadata rows: {len(rows)}")
    if bad:
        print(f"Unreadable or failed images: {len(bad)}")
        for b in bad[:10]:
            print(" -", b[0], b[1])

    print("Step 5: stratified split into train/val/test CSVs")
    train_n, val_n, test_n = stratified_split(images_dir, args.val_frac, args.test_frac, Path(args.splits_dir))
    print(f"Splits saved to {args.splits_dir} (train={train_n}, val={val_n}, test={test_n})")

    counts = class_counts(images_dir)
    print("Class counts:")
    for k, v in counts.items():
        note = "" if v >= 50 else " <-- small (recommended >=50)"
        print(f"  {k}: {v}{note}")

    # quick sanity checks
    total = sum(counts.values())
    if total == 0:
        print("ERROR: no images found. Check your images_dir structure.")
        sys.exit(2)
    if any(v == 0 for v in counts.values()):
        print("Warning: one or more class folders are empty.")

    print("Done. Next: use dataset/splits/*.csv in your training script (Keras tf.data or PyTorch Dataset).")
    print("If you want, I can now generate a ready-to-run tf.data pipeline or a PyTorch Dataset + training skeleton.")


if __name__ == '__main__':
    main()
