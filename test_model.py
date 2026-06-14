import numpy as np
import tensorflow as tf
from PIL import Image

interpreter = tf.lite.Interpreter(model_path="export/model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("Input details:", input_details)
print("Output details:", output_details)

# Example preprocessing: load image and prepare batch
img = Image.open("test.jpg").convert("RGB")
# Replace with the input size reported above, e.g. (224,224)
input_shape = input_details[0]['shape']  # e.g. [1,224,224,3]
H, W = input_shape[1], input_shape[2]
img = img.resize((W, H))
input_data = np.expand_dims(np.array(img), axis=0).astype(input_details[0]['dtype'])

# If model expects float in [0,1] or [-1,1], scale accordingly:
if input_details[0]['dtype'] == np.float32:
    input_data = input_data / 255.0

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
print("Raw model output:", output)
