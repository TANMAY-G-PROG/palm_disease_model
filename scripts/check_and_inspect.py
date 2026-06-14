# ===== scripts/check_and_inspect.py =====
"""
Performs the remaining Phase 1 verification steps:

1) Re-checks image readability using Pillow.
   - Moves unreadable/corrupt images to dataset/raw/bad_images/<class_name>

2) Produces a CSV report containing class counts.
   - Flags: empty class, small class (< threshold: default=50)

3) Creates an HTML gallery sampling images for visual inspection.

Usage:
    python scripts/check_and_inspect.py --images_dir dataset/images --sample_per_class 20

Requirements:
    pip install pillow
"""

from pathlib import Path
import argparse
import csv
import random
from PIL import Image, UnidentifiedImageError
import shutil


# -------------------------------------------------------------
# Check images & move corrupt ones
# -------------------------------------------------------------
def check_and_move_bad(images_dir: Path, bad_dir: Path):
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_list = []

    for p in sorted(images_dir.rglob('*.*')):
        if not p.is_file():
            continue

        # Skip already moved bad images
        if bad_dir in p.parents:
            continue

        try:
            with Image.open(p) as im:
                im.verify()      # Detects corruption without loading fully
        except (UnidentifiedImageError, OSError, ValueError) as e:
            rel_class = p.parent.name
            out_dir = bad_dir / rel_class
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / p.name
            shutil.move(str(p), dest)

            bad_list.append((str(dest), str(e)))

    return bad_list


# -------------------------------------------------------------
# Count images per class and generate CSV summary
# -------------------------------------------------------------
def class_counts_and_report(images_dir: Path, report_csv: Path, min_threshold: int = 50):
    rows = []

    for cls in sorted([d for d in images_dir.iterdir() if d.is_dir()]):
        count = len([p for p in cls.iterdir() if p.is_file()])

        # Flag classes with very few images
        if count == 0:
            flag = 'empty'
        elif count < min_threshold:
            flag = 'small'
        else:
            flag = ''

        rows.append([cls.name, count, flag])

    # Write CSV
    with open(report_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["class", "count", "flag"])
        writer.writerows(rows)

    return rows


# -------------------------------------------------------------
# HTML Gallery for Manual Inspection
# -------------------------------------------------------------
def create_html_gallery(images_dir: Path, output_html: Path, sample_per_class: int = 20):
    html = ["<html><head><style>",
            "img { width: 180px; margin: 5px; border-radius: 8px; }",
            "body { font-family: Arial; }",
            "</style></head><body>"]

    html.append("<h1>Palm Dataset Inspection Gallery</h1>")

    for cls in sorted([d for d in images_dir.iterdir() if d.is_dir()]):
        images = [p for p in cls.iterdir() if p.is_file()]
        if not images:
            continue

        sample = random.sample(images, min(sample_per_class, len(images)))

        html.append(f"<h2>{cls.name} ({len(images)} images)</h2>")
        for img in sample:
            rel = img.as_posix()
            html.append(f'<img src="{rel}" />')

    html.append("</body></html>")

    output_html.write_text("\n".join(html), encoding="utf-8")


# -------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase 1 dataset validation tool")
    parser.add_argument("--images_dir", required=True, type=Path)
    parser.add_argument("--sample_per_class", type=int, default=20)

    args = parser.parse_args()
    images_dir = args.images_dir

    bad_dir = images_dir.parent / "bad_images"
    report_csv = images_dir.parent / "class_report.csv"
    gallery_html = images_dir.parent / "gallery.html"

    print("➡ Checking for corrupted images...")
    bad = check_and_move_bad(images_dir, bad_dir)
    print(f"Found & moved {len(bad)} bad images.")

    print("➡ Generating class count report...")
    rows = class_counts_and_report(images_dir, report_csv)
    print(f"Report saved to {report_csv}")

    print("➡ Creating HTML gallery...")
    create_html_gallery(images_dir, gallery_html, args.sample_per_class)
    print(f"Gallery generated: {gallery_html}")

    print("\n✔ Phase 1 dataset inspection completed successfully!")


if __name__ == "__main__":
    main()
