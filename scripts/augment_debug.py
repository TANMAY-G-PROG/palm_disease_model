#!/usr/bin/env python3
"""
Debug augment script (PIL-only, verbose)
- Prints class counts and how many images needed to reach target.
- Writes up to `sample_per_class` augmented images per class into out_dir for verification.
Usage:
    python scripts/augment_debug.py --images_dir dataset/images --target_count 800 --out_dir dataset/oversample --sample_per_class 5
"""
import argparse
from pathlib import Path
import random
import uuid
from PIL import Image, ImageOps, ImageEnhance

def simple_pil_augment(im):
    # basic augmentations that preserve leaf structure
    # rotate small angle, horizontal flip, slight color/contrast jitter
    if random.random() < 0.5:
        im = ImageOps.mirror(im)
    angle = random.uniform(-20, 20)
    im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
    # color jitter
    if random.random() < 0.6:
        fac = random.uniform(0.9, 1.15)
        im = ImageEnhance.Color(im).enhance(fac)
    if random.random() < 0.6:
        fac = random.uniform(0.9, 1.15)
        im = ImageEnhance.Contrast(im).enhance(fac)
    return im

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", default="dataset/images")
    p.add_argument("--out_dir", default="dataset/oversample")
    p.add_argument("--target_count", type=int, default=800)
    p.add_argument("--sample_per_class", type=int, default=5,
                   help="number of test augmented images to actually create per class (min)")
    args = p.parse_args()

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = sorted([d for d in images_dir.iterdir() if d.is_dir() and not d.name.startswith("._")])
    total_created = 0
    print("Classes found:", classes)
    for cls in classes:
        files = [p for p in cls.iterdir() if p.is_file()]
        count = len(files)
        need = max(0, args.target_count - count)
        print(f"Class: {cls.name:20s}  count={count:5d}  need_to_reach={need:5d}")

        # We'll create only up to sample_per_class to verify write works,
        # but print the total that would be created.
        if need == 0:
            print("  -> SKIP (already meets target)")
            continue

        sample_n = min(args.sample_per_class, need)
        print(f"  -> Creating {sample_n} sample augment(s) into {out_dir}/{cls.name}/")

        out_class_dir = out_dir / cls.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        for i in range(sample_n):
            src = random.choice(files)
            try:
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    aug = simple_pil_augment(im)
                    out_name = f"{cls.name}_aug_debug_{uuid.uuid4().hex[:8]}.jpg"
                    out_path = out_class_dir / out_name
                    aug.save(out_path, format="JPEG", quality=90)
                    print(f"    saved: {out_path.name}")
                    total_created += 1
            except Exception as e:
                print(f"    ERROR opening {src}: {e}")

    print(f"Done. Total created: {total_created}")
    print(f"Check the directories under: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
