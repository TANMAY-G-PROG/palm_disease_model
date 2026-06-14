# src/evaluate.py
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from data_pipeline import make_dataset_from_csv, read_csv

def predict_on_dataset(model, ds):
    preds = []
    probs = []
    trues = []
    filepaths = []
    for batch in ds:
        # ds yields (images, labels); we don't have filepaths here, so dataset should be built from CSV below
        images, labels = batch
        p = model.predict(images, verbose=0)
        preds.extend(np.argmax(p, axis=1).tolist())
        probs.extend(p.tolist())
        trues.extend(tf.cast(labels, tf.int32).numpy().tolist())
    return np.array(preds), np.array(trues), np.array(probs)

def plot_and_save_confusion_matrix(cm, class_names, out_path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    # Load class names (if provided) else infer from train/test csv
    if args.class_json:
        with open(args.class_json, "r") as f:
            class_names = json.load(f)
    else:
        # infer class names from test csv
        df_tmp = read_csv(args.test_csv)
        class_names = sorted(df_tmp['label'].unique().tolist())

    print("Class names:", class_names)
    num_classes = len(class_names)

    # Build dataset (no augmentation)
    print("Building test dataset...")
    test_ds, lookup = make_dataset_from_csv(args.test_csv, class_names,
                                           batch_size=args.batch_size,
                                           image_size=args.image_size,
                                           backbone_name=args.backbone,
                                           training=False, shuffle=False)

    # Load model
    print("Loading model:", args.model)
    model = tf.keras.models.load_model(args.model)

    # Predict
    print("Running predictions on test dataset...")
    preds, trues, probs = predict_on_dataset(model, test_ds)

    # Sanity shapes
    assert preds.shape[0] == trues.shape[0], "Predictions and labels length mismatch"

    # Classification report
    report = classification_report(trues, preds, target_names=class_names, digits=4)
    print("Classification report:\n", report)
    with open(os.path.join(args.out_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(trues, preds)
    plot_and_save_confusion_matrix(cm, class_names, os.path.join(args.out_dir, "confusion_matrix.png"))
    print("Saved confusion matrix to", os.path.join(args.out_dir, "confusion_matrix.png"))

    # Save per-image predictions: we need filepaths from the CSV
    df_test = read_csv(args.test_csv)
    # Ensure ordering matches: make_dataset_from_csv uses the CSV order as-is (no shuffle)
    # Build DataFrame with predictions and top probabilities
    probs_arr = np.array(probs)  # shape (N, num_classes)
    top1_idx = preds
    top1_prob = probs_arr[np.arange(len(probs_arr)), top1_idx]
    top1_label = [class_names[i] for i in top1_idx]
    df_out = df_test.copy().reset_index(drop=True)
    df_out["pred_label_idx"] = top1_idx
    df_out["pred_label"] = top1_label
    df_out["pred_prob"] = top1_prob
    # Optionally save top-3 probabilities as columns
    top3_idx = np.argsort(-probs_arr, axis=1)[:, :3]
    top3_probs = np.sort(-probs_arr, axis=1)[:, :3] * -1
    for k in range(3):
        df_out[f"top{k+1}_pred"] = [class_names[i] for i in top3_idx[:, k]]
        df_out[f"top{k+1}_prob"] = top3_probs[:, k]

    out_csv = os.path.join(args.out_dir, "test_predictions.csv")
    df_out.to_csv(out_csv, index=False)
    print("Saved per-image predictions to", out_csv)
    print("Evaluation complete. Text report at", os.path.join(args.out_dir, "classification_report.txt"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test_csv", required=True, help="CSV with filepath,label for test set")
    p.add_argument("--model", required=True, help="Path to saved Keras model (.h5 or .keras)")
    p.add_argument("--class_json", default=None, help="Path to JSON file with class names list (optional)")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--backbone", default="EfficientNetB0", help="Backbone used at training time (for preprocess_input)")
    p.add_argument("--out_dir", default="evaluation", help="Directory to write report, confusion matrix, and CSV")
    args = p.parse_args()
    main(args)
