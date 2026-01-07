from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import Sequence, to_categorical

@dataclass
class Batch:
    x_img: np.ndarray
    x_seq: np.ndarray
    y: np.ndarray

class CustomDataGenerator(Sequence):
    """Yields ([image_features, padded_seq], one_hot_next_word) like the notebook."""

    def __init__(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        batch_size: int,
        tokenizer,
        vocab_size: int,
        max_length: int,
        features: Dict[str, np.ndarray],
        shuffle: bool = True,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.x_col = x_col
        self.y_col = y_col
        self.batch_size = batch_size
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.features = features
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.df))
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.df) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, idx: int) -> Tuple[list[np.ndarray], np.ndarray]:
        batch_indexes = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_df = self.df.iloc[batch_indexes]

        X1, X2, y = [], [], []

        for _, row in batch_df.iterrows():
            image_id = row[self.x_col]
            caption = row[self.y_col]

            # feature vector for image
            if image_id not in self.features:
                raise KeyError(
                    f"Missing features for image '{image_id}'. "
                    f"Did you extract features for all images?"
                )
            feature = self.features[image_id]

            # tokenize full caption once
            seq = self.tokenizer.texts_to_sequences([caption])[0]

            # teacher forcing: (in_seq -> next_word)
            for i in range(1, len(seq)):
                in_seq = seq[:i]
                out_word = seq[i]

                in_seq = pad_sequences([in_seq], maxlen=self.max_length, padding="post")[0]
                out_word = to_categorical([out_word], num_classes=self.vocab_size)[0]

                X1.append(feature)
                X2.append(in_seq)
                y.append(out_word)

        return [np.array(X1), np.array(X2)], np.array(y)
