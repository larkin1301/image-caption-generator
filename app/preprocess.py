from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer

def load_captions(captions_csv: Path) -> pd.DataFrame:
    """Load captions file with columns: image, caption."""
    df = pd.read_csv(captions_csv)
    if not set(["image", "caption"]).issubset(df.columns):
        raise ValueError(f"Expected columns ['image','caption'] in {captions_csv}, got {list(df.columns)}")
    return df

def text_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook-equivalent cleaning + start/end tokens."""
    out = df.copy()
    out["caption"] = out["caption"].astype(str).str.lower()

    # Keep letters and spaces only
    out["caption"] = out["caption"].apply(lambda x: re.sub(r"[^a-z\s]", "", x))
    out["caption"] = out["caption"].apply(lambda x: re.sub(r"\s+", " ", x).strip())
    out["caption"] = out["caption"].apply(lambda x: " ".join([w for w in x.split() if len(w) > 1]))

    out["caption"] = "startseq " + out["caption"] + " endseq"
    return out

def build_tokenizer(captions: list[str]) -> Tuple[Tokenizer, int, int]:
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(captions)
    vocab_size = len(tokenizer.word_index) + 1
    max_length = max(len(c.split()) for c in captions)
    return tokenizer, vocab_size, max_length

def train_val_split_by_image(df: pd.DataFrame, train_split: float, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by unique image id (so captions for the same image don't leak)."""
    images = df["image"].unique().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(images)

    split_index = int(round(train_split * len(images)))
    train_images = set(images[:split_index])
    val_images = set(images[split_index:])

    train_df = df[df["image"].isin(train_images)].reset_index(drop=True)
    val_df = df[df["image"].isin(val_images)].reset_index(drop=True)
    return train_df, val_df
