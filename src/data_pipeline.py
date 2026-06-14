# src/data_pipeline.py
import tensorflow as tf
import pandas as pd
import os

AUTOTUNE = tf.data.AUTOTUNE

def read_csv(csv_path):
    df = pd.read_csv(csv_path)
    if 'filepath' not in df.columns or 'label' not in df.columns:
        raise ValueError("CSV must have 'filepath' and 'label' columns.")
    return df

def make_label_lookup(labels):
    lookup = tf.keras.layers.StringLookup(vocabulary=labels, mask_token=None, oov_token=None)
    return lookup

def get_preprocess_fn(backbone_name):
    # return preprocessing function from tf.keras.applications
    if backbone_name.startswith("EfficientNet"):
        return tf.keras.applications.efficientnet.preprocess_input
    if backbone_name.startswith("MobileNet"):
        return tf.keras.applications.mobilenet_v2.preprocess_input
    if backbone_name.startswith("ResNet"):
        return tf.keras.applications.resnet.preprocess_input
    # fallback: identity (we already scale earlier)
    return lambda x: x

def _decode_and_resize(path, image_size):
    image = tf.io.read_file(path)
    # decode_jpeg is explicit and faster for jpgs
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)  # 0..1
    image = tf.image.resize(image, [image_size, image_size])
    return image

def _safe_rotate(image, angle_rad):
    """
    Rotate using tensorflow_addons if available; otherwise return original image.
    angle_rad is a scalar tensor in radians.
    """
    try:
        # import inside function to avoid module-level import errors
        import tensorflow_addons as tfa
        return tfa.image.rotate(image, angle_rad)
    except Exception:
        # tensorflow_addons missing or incompatible -> skip rotation
        return image

def augment_image(image, image_size):
    # Conservative augmentations (input image in 0..1 float32)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.12)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)

    # small rotation if tfa available; otherwise skip rotation
    # angle in radians, small range ~ +/- 14 degrees
    angle = tf.random.uniform([], minval=-0.25, maxval=0.25)
    image = _safe_rotate(image, angle)

    # random crop + resize sometimes
    def _maybe_crop_and_resize(img):
        scale = tf.random.uniform([], 0.9, 1.0)
        h = tf.cast(tf.shape(img)[0], tf.float32)
        w = tf.cast(tf.shape(img)[1], tf.float32)
        nh = tf.cast(h * scale, tf.int32)
        nw = tf.cast(w * scale, tf.int32)
        cropped = tf.image.random_crop(img, size=[nh, nw, 3])
        return tf.image.resize(cropped, [image_size, image_size])
    image = tf.cond(tf.random.uniform([]) < 0.3, lambda: _maybe_crop_and_resize(image), lambda: image)
    return image

def make_dataset_from_csv(csv_path, class_names, batch_size=32, image_size=224,
                          backbone_name="EfficientNetB0", training=False, shuffle=True):
    df = read_csv(csv_path)
    filepaths = df['filepath'].astype(str).tolist()
    labels = df['label'].astype(str).tolist()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle and training:
        ds = ds.shuffle(buffer_size=max(2048, len(filepaths)), seed=42)

    lookup = make_label_lookup(class_names)   # StringLookup maps to 1..N by default
    preprocess_input = get_preprocess_fn(backbone_name)

    def _load(path, label):
        image = _decode_and_resize(path, image_size)
        if training:
            image = augment_image(image, image_size)
        if backbone_name.startswith("EfficientNet"):
            img_for_pre = image * 255.0
            image = preprocess_input(img_for_pre)
        else:
            image = preprocess_input(image)

        # IMPORTANT: StringLookup returns values in [1..num_classes], so subtract 1 to map to [0..num_classes-1]
        lbl = lookup(label)                           # scalar tensor, dtype=tf.int64 or int32
        lbl = tf.cast(lbl, tf.int32) - tf.constant(1, dtype=tf.int32)
        # Optionally ensure non-negative (if an unknown label existed, lbl could become -1)
        # but it's better to ensure your CSV labels match class_names.
        return image, lbl

    # Use py_function to call _load because path and label are Python strings coming from dataset
    ds = ds.map(lambda p, l: tf.py_function(func=_load, inp=[p, l], Tout=(tf.float32, tf.int32)),
                num_parallel_calls=AUTOTUNE)

    ds = ds.map(lambda x, y: (tf.ensure_shape(x, [image_size, image_size, 3]), tf.ensure_shape(y, [])),
                num_parallel_calls=AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds, lookup
