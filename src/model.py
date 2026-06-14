# src/model.py
import tensorflow as tf
from tensorflow import keras
from keras import layers, models

def build_model(num_classes, image_size=224, backbone="EfficientNetB0",
                trainable_backbone=False, dropout=0.3):
    inp = layers.Input(shape=(image_size, image_size, 3))
    if backbone == "EfficientNetB0":
        base = tf.keras.applications.EfficientNetB0(include_top=False, input_tensor=inp, weights='imagenet', pooling='avg')
    elif backbone == "MobileNetV2":
        base = tf.keras.applications.MobileNetV2(include_top=False, input_tensor=inp, weights='imagenet', pooling='avg')
    elif backbone == "MobileNetV3Small":
        base = tf.keras.applications.MobileNetV3Small(include_top=False, input_tensor=inp, weights='imagenet', pooling='avg')
    else:
        raise ValueError("Unsupported backbone: " + backbone)
    base.trainable = trainable_backbone

    x = base.output
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout/2)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inp, outputs=out)
    return model
