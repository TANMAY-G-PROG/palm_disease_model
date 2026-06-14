import pandas as pd
import tensorflow as tf
from src.data_pipeline import make_label_lookup, read_csv

df = read_csv("dataset/splits/train.csv")
class_names = sorted(df['label'].unique().tolist())
lookup = make_label_lookup(class_names)

labels = df['label'].astype(str).tolist()
mapped = [int(tf.cast(lookup(tf.constant(l)), tf.int32).numpy()) - 1 for l in labels]

print("classes:", len(class_names))
print("min label_idx:", min(mapped), "max label_idx:", max(mapped))
print("expected max index:", len(class_names)-1)
