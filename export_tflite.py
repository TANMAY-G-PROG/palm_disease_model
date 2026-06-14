import tensorflow as tf
import json

model_path = "checkpoints_no_duplicates/final_model.h5"
model = tf.keras.models.load_model(model_path, compile=False)

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

# 3. Save model
with open("export/model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Saved TFLite model to export/model.tflite")
