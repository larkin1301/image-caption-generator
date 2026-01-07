from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def build_feature_extractor(feature_layer: int = -2) -> Model:
    """DenseNet201 feature extractor (penultimate layer output)."""
    base = DenseNet201(weights="imagenet", include_top=True)
    fe = Model(inputs=base.input, outputs=base.layers[feature_layer].output)
    return fe

def read_image(path: Union[str, Path], img_size: int = 224) -> np.ndarray:
    img = load_img(str(path), color_mode="rgb", target_size=(img_size, img_size))
    arr = img_to_array(img).astype("float32") / 255.0
    return arr

def extract_features(
    fe: Model,
    images: Iterable[Union[str, Path]],
    img_size: int = 224,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Extract features for a set of image paths. Returns dict keyed by filename."""
    images = list(images)
    features: Dict[str, np.ndarray] = {}

    # Simple batching to be memory-safe
    for start in range(0, len(images), batch_size):
        batch_paths = images[start:start + batch_size]
        batch = np.stack([read_image(p, img_size) for p in batch_paths], axis=0)
        batch_feats = fe.predict(batch, verbose=0)

        for p, f in zip(batch_paths, batch_feats):
            key = Path(p).name
            features[key] = f
    return features

def ensure_gpu_memory_growth() -> None:
    """Optional helper to reduce GPU OOM from TF pre-allocation."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
