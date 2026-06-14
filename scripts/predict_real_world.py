from pathlib import Path
import os
import json
import numpy as np
from PIL import Image
import tensorflow as tf
import pandas as pd

IMAGE_SIZE = 224
MODEL_PATH = "checkpoints_no_duplicates/final_model.h5"
CLASS_JSON_PATH = "checkpoints_no_duplicates/class_names.json"
INPUT_FOLDER = "real_world_test/images"
OUTPUT_CSV = "real_world_test/predictions.csv"

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def load_model():
    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model

def load_class_names():
    with open(CLASS_JSON_PATH, "r") as f:
        class_names = json.load(f)
    return class_names

def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img).astype("float32")  # NO /255.0 here
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_folder(model, class_names, top_k=3):
    results = []
    files = [p for p in Path(INPUT_FOLDER).iterdir()
             if p.suffix.lower() in VALID_EXTS]

    if not files:
        print("❌ No valid images found in real_world_test/images")
        return results

    print(f"Found {len(files)} images. Running predictions...")

    for i, file in enumerate(sorted(files)):
        try:
            arr = preprocess_image(file)
        except Exception as e:
            print(f"Skipping {file.name}: {e}")
            continue

        preds = model.predict(arr, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        pred_class = class_names[pred_idx]
        confidence = float(preds[pred_idx])

        # Show top-k probs for debugging
        top_indices = preds.argsort()[-top_k:][::-1]
        print(f"\n{file.name} → {pred_class} ({confidence:.3f})")
        print("Top classes:")
        for idx in top_indices:
            print(f"   {class_names[idx]}: {preds[idx]:.3f}")

        results.append({
            "filename": file.name,
            "predicted_class": pred_class,
            "confidence": confidence,
        })

    return results

def save_results(results):
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved predictions to: {OUTPUT_CSV}")

if __name__ == "__main__":
    model = load_model()
    class_names = load_class_names()
    results = predict_folder(model, class_names)
    if results:
        save_results(results)
