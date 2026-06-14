# src/train.py
import argparse, os, json
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from data_pipeline import make_dataset_from_csv, read_csv
from model import build_model

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default="dataset/splits/train.csv")
    p.add_argument("--val_csv", default="dataset/splits/val.csv")
    p.add_argument("--test_csv", default="dataset/splits/test.csv")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs_head", type=int, default=8)
    p.add_argument("--epochs_fine", type=int, default=8)
    p.add_argument("--backbone", default="EfficientNetB0")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--freeze_backbone", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Read train CSV to find classes
    train_df = read_csv(args.train_csv)
    class_names = sorted(train_df['label'].unique().tolist())
    num_classes = len(class_names)
    print("Classes:", class_names)

    # Datasets
    train_ds, lookup = make_dataset_from_csv(args.train_csv, class_names, batch_size=args.batch_size,
                                            image_size=args.image_size, backbone_name=args.backbone, training=True)
    val_ds, _ = make_dataset_from_csv(args.val_csv, class_names, batch_size=args.batch_size,
                                      image_size=args.image_size, backbone_name=args.backbone, training=False)
    test_ds, _ = make_dataset_from_csv(args.test_csv, class_names, batch_size=args.batch_size,
                                       image_size=args.image_size, backbone_name=args.backbone, training=False)

    # class weights
    y = train_df['label'].apply(lambda x: class_names.index(x)).values
    class_weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y)
    class_weights = dict(enumerate(class_weights))
    print("Class weights:", class_weights)

    # Build model (freeze backbone initially)
    model = build_model(num_classes=num_classes, image_size=args.image_size, backbone=args.backbone,
                        trainable_backbone=not args.freeze_backbone, dropout=0.3)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # callbacks
    ckpt = os.path.join(args.out_dir, "best.h5")
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, save_best_only=True, monitor='val_loss', verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(args.out_dir, "logs"))
    ]

    print("Training head...")
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=cbs, class_weight=class_weights)

    # Fine-tune: unfreeze backbone and lower LR
    print("Fine-tuning...")
    for layer in model.layers:
        layer.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr / 10),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history_f = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head + args.epochs_fine, initial_epoch=len(history.history['loss']), callbacks=cbs, class_weight=class_weights)

    # Save
    model.save(os.path.join(args.out_dir, "final_model.h5"), include_optimizer=False)
    with open(os.path.join(args.out_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    print("Saved final model and class names to", args.out_dir)

if __name__ == "__main__":
    main()
