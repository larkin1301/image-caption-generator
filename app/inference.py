from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .features import build_feature_extractor, read_image

def idx_to_word(integer: int, tokenizer) -> Optional[str]:
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

@dataclass
class CaptionGenerator:
    model_path: Path = Path("artifacts/model.keras")
    tokenizer_path: Path = Path("artifacts/tokenizer.pkl")
    runtime_path: Path = Path("artifacts/config.json")

    def __post_init__(self):
        self.model = load_model(self.model_path)
        with open(self.tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)
        with open(self.runtime_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.max_length = int(cfg["max_length"])
        self.vocab_size = int(cfg["vocab_size"])
        self.img_size = int(cfg.get("img_size", 224))

        # Feature extractor for a single image at inference time
        self.fe = build_feature_extractor(feature_layer=int(cfg.get("feature_layer", -2)))
        # Determine feature dimension dynamically
        self.feature_dim = int(self.fe.output_shape[-1])

    def caption_image(self, image_path: Union[str, Path]) -> str:
        # Extract feature for this image
        img = read_image(image_path, img_size=self.img_size)
        feat = self.fe.predict(np.expand_dims(img, axis=0), verbose=0)[0]

        in_text = "startseq"
        for _ in range(self.max_length):
            seq = self.tokenizer.texts_to_sequences([in_text])[0]
            seq = pad_sequences([seq], maxlen=self.max_length, padding="post")

            yhat = self.model.predict([np.expand_dims(feat, 0), seq], verbose=0)
            yhat_idx = int(np.argmax(yhat, axis=1)[0])

            word = idx_to_word(yhat_idx, self.tokenizer)
            if word is None:
                break

            in_text += " " + word
            if word == "endseq":
                break

        # Clean up tokens
        out = in_text.replace("startseq", "").replace("endseq", "").strip()
        return out
