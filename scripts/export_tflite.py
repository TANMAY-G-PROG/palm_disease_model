# scripts/export_tflite.py
import tensorflow as tf
import argparse
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/final_model.h5")
    p.add_argument("--out", default="checkpoints/model_float16.tflite")
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # float16 quantization
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(tflite_model)
    print("Saved", args.out)

if __name__ == "__main__":
    main()
