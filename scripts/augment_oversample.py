#!/usr/bin/env python3
"""
scripts/augment_oversample.py (PIL-only, verbose)
- For each class in images_dir, if class_count < target_count, generate (target_count - class_count)
  augmented images into out_dir/<class>/ .
- Uses simple, conservative PIL transforms (rotate, flip, color/contrast jitter, slight crop).
- Prints progress and summaries.

Usage (PowerShell single-line):
python scripts/augment_oversample.py --images_dir dataset/images --target_count 800 --out_dir dataset/oversampled --seed 42

Notes:
- This script does NOT modify dataset/images. It writes augmented images into out_dir/<class>/ .
- Inspect out_dir before merging augments into your training set.
"""
import argparse
from pathlib import Path
import random
import uuid
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

def pil_augment(im):
    # conservative transforms that preserve disease patterns
    # input: PIL.Image (RGB)
    # returns augmented PIL.Image (RGB)
    # Random horizontal flip
    if random.random() < 0.5:
        im = ImageOps.mirror(im)
    # Random small rotate
    angle = random.uniform(-25, 25)
    im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
    # Random slight crop + resize back
    if random.random() < 0.4:
        w, h = im.size
        cx = random.uniform(0.92, 1.0)
        nw, nh = int(w * cx), int(h * cx)
        left = random.randint(0, max(0, w - nw))
        top = random.randint(0, max(0, h - nh))
        im = im.crop((left, top, left + nw, top + nh)).resize((w, h), resample=Image.BICUBIC)
    # Color jitter (color & contrast)
    if random.random() < 0.7:
        fac = random.uniform(0.9, 1.12)
        im = ImageEnhance.Color(im).enhance(fac)
    if random.random() < 0.7:
        fac = random.uniform(0.9, 1.12)
        im = ImageEnhance.Contrast(im).enhance(fac)
    # slight blur/noise chance
    if random.random() < 0.15:
        im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3,1.2)))
    return im

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", default="dataset/images", help="source images root with class subfolders")
    p.add_argument("--out_dir", default="dataset/oversampled", help="where to write augmented images")
    p.add_argument("--target_count", type=int, default=800, help="target images per class")
    p.add_argument("--max_per_batch", type=int, default=200, help="generate in batches to avoid long runs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    if not images_dir.exists():
        print("ERROR: images_dir does not exist:", images_dir)
        return
    classes = sorted([d for d in images_dir.iterdir() if d.is_dir() and not d.name.startswith("._")])
    if not classes:
        print("No class directories found in", images_dir)
        return

    total_to_create = 0
    plan = {}
    for cls in classes:
        files = [p for p in cls.iterdir() if p.is_file()]
        count = len(files)
        need = max(0, args.target_count - count)
        plan[cls.name] = {"srcs": files, "count": count, "need": need}
        total_to_create += need
    if total_to_create == 0:
        print("All classes already meet target_count. Nothing to generate.")
        return

    print("Augmentation plan summary:")
    for k, v in plan.items():
        print(f"  {k:22s} count={v['count']:5d} need={v['need']:5d}")
    print(f"Total images to create: {total_to_create}\nOutput dir: {out_dir.resolve()}")

    created = 0
    # iterate classes and generate
    for cls_name, info in plan.items():
        need = info["need"]
        srcs = info["srcs"]
        if need <= 0:
            continue
        if not srcs:
            print(f"WARNING: class {cls_name} has no source images — skipping")
            continue
        out_cls_dir = out_dir / cls_name
        out_cls_dir.mkdir(parents=True, exist_ok=True)
        # generate in chunks to avoid very long loops
        batch_size = args.max_per_batch
        remaining = need
        iteration = 0
        while remaining > 0:
            iteration += 1
            this_batch = min(batch_size, remaining)
            print(f"[{cls_name}] Iter {iteration}: creating {this_batch} images (remaining before: {remaining})")
            for i in range(this_batch):
                src = random.choice(srcs)
                try:
                    with Image.open(src) as im:
                        im = im.convert("RGB")
                        aug = pil_augment(im)
                        out_name = f"{cls_name}_aug_{uuid.uuid4().hex[:10]}.jpg"
                        out_path = out_cls_dir / out_name
                        aug.save(out_path, format="JPEG", quality=90)
                        created += 1
                except Exception as e:
                    print(f"  ERROR reading {src}: {e}")
            remaining -= this_batch
        print(f"[{cls_name}] Done. Created {info['need']} images into {out_cls_dir}")
    print(f"\nFinished. Total created: {created}.")
    print("Inspect augments before merging. To merge all augments into dataset/images run:")
    print(f"  copy dataset/oversampled/* dataset/images/ -Recurse    (PowerShell)")
    print("Then re-run prepare_dataset.py to rebuild metadata & splits.")

if __name__ == "__main__":
    main()
