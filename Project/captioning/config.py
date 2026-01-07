from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    # Data
    captions_csv: Path = Path("Project/data/raw/captions.txt")
    images_dir: Path = Path("Project/data/raw/Images")

    # Image features
    img_size: int = 224  # DenseNet201 default input size
    feature_layer: int = -2  # penultimate layer (as in notebook)

    # Training split
    train_split: float = 0.85
    seed: int = 42

    # Training
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3

    # Artifacts
    artifacts_dir: Path = Path("artifacts")
    model_name: str = "model.keras"
    tokenizer_name: str = "tokenizer.pkl"
    runtime_name: str = "config.json"
