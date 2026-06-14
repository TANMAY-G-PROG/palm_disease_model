import os
from pathlib import Path
import pandas as pd
from PIL import Image
import imagehash
from collections import defaultdict

# ---------- CONFIG ----------
SPLITS_DIR = Path("dataset/splits")
TRAIN_CSV = SPLITS_DIR / "train.csv"
TEST_CSV = SPLITS_DIR / "test.csv"
OUTPUT_CSV = SPLITS_DIR / "test_clean.csv"

# How strict to be with "near-duplicate":
# 0 = exactly same; 1 or 2 = very similar; 3 = more tolerant
MAX_HAMMING_DISTANCE = 3

PATH_COL_CANDIDATES = ["filepath", "path", "image_path", "file", "img_path", "filename"]
# ----------------------------

def find_path_col(df: pd.DataFrame) -> str:
    for c in PATH_COL_CANDIDATES:
        if c in df.columns:
            return c
    # fallback: guess
    for c in df.columns:
        if df[c].astype(str).str.contains(".jpg|.jpeg|.png", case=False, regex=True).any():
            print(f"Guessing path column as '{c}'")
            return c
    raise ValueError(f"Could not find a path column in columns: {list(df.columns)}")

def normalize_path(p: str) -> str:
    # Convert backslashes to forward slashes and normalize
    p = str(p).replace("\\", "/")
    return p

def compute_hash(image_path: str):
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            return imagehash.phash(img)
    except Exception as e:
        print(f"Error hashing {image_path}: {e}")
        return None

def main():
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        raise FileNotFoundError("train.csv or test.csv not found in dataset/splits")

    df_train = pd.read_csv(TRAIN_CSV)
    df_test = pd.read_csv(TEST_CSV)

    train_col = find_path_col(df_train)
    test_col = find_path_col(df_test)

    train_paths = df_train[train_col].astype(str).apply(normalize_path).tolist()
    test_paths = df_test[test_col].astype(str).apply(normalize_path).tolist()

    print(f"Loaded {len(train_paths)} train paths, {len(test_paths)} test paths")

    # Build hash index for train images
    hash_to_train_paths = defaultdict(list)
    print("Hashing train images...")
    for p in train_paths:
        if not os.path.exists(p):
            continue
        h = compute_hash(p)
        if h is not None:
            hash_to_train_paths[str(h)].append(p)

    print("Hashing test images and checking for near-duplicates...")
    leaky_test_paths = set()

    for p in test_paths:
        if not os.path.exists(p):
            continue
        h_test = compute_hash(p)
        if h_test is None:
            continue

        # Compare against all train hashes
        for h_train_str, train_files in hash_to_train_paths.items():
            h_train = imagehash.hex_to_hash(h_train_str)
            dist = h_test - h_train
            if dist <= MAX_HAMMING_DISTANCE:
                # this test image is too similar to at least one train image
                leaky_test_paths.add(p)
                break   # no need to check more train hashes for this test image

    print(f"\nFound {len(leaky_test_paths)} leaky test images "
          f"(Hamming distance <= {MAX_HAMMING_DISTANCE})")

    if leaky_test_paths:
        print("Examples:")
        for i, p in enumerate(sorted(list(leaky_test_paths))[:20]):
            print(f"[{i}] {p}")

    # Make a cleaned test DataFrame
    norm_test_paths_series = df_test[test_col].astype(str).apply(normalize_path)
    keep_mask = ~norm_test_paths_series.isin(leaky_test_paths)
    cleaned_df_test = df_test[keep_mask].copy()

    print(f"\nOriginal test rows: {len(df_test)}")
    print(f"Clean test rows:    {len(cleaned_df_test)}")
    print(f"Removed rows:       {len(df_test) - len(cleaned_df_test)}")

    cleaned_df_test.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Saved cleaned test split to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
