import pandas as pd
from pathlib import Path
from PIL import Image
import imagehash
from collections import defaultdict
import os

# Adjust these if your path column has a different name
PATH_COL_CANDIDATES = ["filepath", "path", "image_path", "file", "img_path", "filename"]

def find_path_col(df):
    for c in PATH_COL_CANDIDATES:
        if c in df.columns:
            return c
    # fallback: guess
    for c in df.columns:
        if df[c].astype(str).str.contains(".jpg|.jpeg|.png", case=False, regex=True).any():
            return c
    raise ValueError(f"Could not find a path column in columns: {list(df.columns)}")

def load_paths(csv_path):
    df = pd.read_csv(csv_path)
    col = find_path_col(df)
    paths = df[col].astype(str).tolist()
    # Normalize paths to POSIX style
    paths = [p.replace("\\", "/") for p in paths]
    return paths

def compute_hash(image_path):
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            return imagehash.phash(img)
    except Exception as e:
        print(f"Error hashing {image_path}: {e}")
        return None

train_csv = Path("dataset/splits/train.csv")
test_csv = Path("dataset/splits/test.csv")

train_paths = load_paths(train_csv)
test_paths = load_paths(test_csv)

print(f"Loaded {len(train_paths)} train paths, {len(test_paths)} test paths")

# Build hash index for train images
train_hash_index = defaultdict(list)
print("Hashing train images...")
for p in train_paths:
    if not os.path.exists(p):
        continue
    h = compute_hash(p)
    if h is not None:
        train_hash_index[str(h)].append(p)

def find_near_duplicates(test_paths, max_distance=3):
    matches = []
    for p in test_paths:
        if not os.path.exists(p):
            continue
        h_test = compute_hash(p)
        if h_test is None:
            continue
        # Compare to all train hashes
        for h_train_str, train_files in train_hash_index.items():
            h_train = imagehash.hex_to_hash(h_train_str)
            if h_test - h_train <= max_distance:
                for tf in train_files:
                    matches.append((p, tf, h_test - h_train))
    return matches

print("Searching for near-duplicates between train and test...")
matches = find_near_duplicates(test_paths, max_distance=3)

print(f"\nFound {len(matches)} near-duplicate train/test pairs (Hamming distance <= 3)")
for i, (test_p, train_p, dist) in enumerate(matches[:30]):  # show first 30
    print(f"[{i}] TEST: {test_p}  |  TRAIN: {train_p}  |  distance={dist}")