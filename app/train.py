from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from .config import Config
from .preprocess import load_captions, text_preprocessing, build_tokenizer, train_val_split_by_image
from .features import build_feature_extractor, extract_features, ensure_gpu_memory_growth
from .data import CustomDataGenerator
from .model import build_caption_model

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the image captioning model.")
    p.add_argument("--captions_csv", type=Path, default=Config.captions_csv)
    p.add_argument("--images_dir", type=Path, default=Config.images_dir)
    p.add_argument("--artifacts_dir", type=Path, default=Config.artifacts_dir)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--batch_size", type=int, default=Config.batch_size)
    p.add_argument("--train_split", type=float, default=Config.train_split)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--img_size", type=int, default=Config.img_size)
    p.add_argument("--learning_rate", type=float, default=Config.learning_rate)
    return p.parse_args()

def main() -> None:
    args = parse_args()
    ensure_gpu_memory_growth()

    # Load + preprocess captions
    df = load_captions(args.captions_csv)
    df = text_preprocessing(df)

    # Tokenizer + split
    captions = df["caption"].tolist()
    tokenizer, vocab_size, max_length = build_tokenizer(captions)
    train_df, val_df = train_val_split_by_image(df, train_split=args.train_split, seed=args.seed)

    # Feature extractor + feature extraction for all images in dataset
    fe = build_feature_extractor(feature_layer=-2)
    image_files = df["image"].unique().tolist()
    image_paths = [args.images_dir / name for name in image_files]

    features = extract_features(fe, image_paths, img_size=args.img_size, batch_size=32)

    # Determine feature_dim
    feature_dim = int(fe.output_shape[-1])

    # Generators
    train_gen = CustomDataGenerator(
        df=train_df, x_col="image", y_col="caption",
        batch_size=args.batch_size, tokenizer=tokenizer,
        vocab_size=vocab_size, max_length=max_length,
        features=features, shuffle=True
    )

    val_gen = CustomDataGenerator(
        df=val_df, x_col="image", y_col="caption",
        batch_size=args.batch_size, tokenizer=tokenizer,
        vocab_size=vocab_size, max_length=max_length,
        features=features, shuffle=False
    )

    # Model
    model = build_caption_model(
        vocab_size=vocab_size,
        max_length=max_length,
        feature_dim=feature_dim,
        lr=args.learning_rate,
    )

    # Callbacks (notebook-equivalent)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts_dir / "model.keras"

    checkpoint = ModelCheckpoint(
        str(model_path),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )
    earlystopping = EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=5,
        verbose=1,
        restore_best_weights=True,
    )
    learning_rate_reduction = ReduceLROnPlateau(
        monitor="val_loss",
        patience=3,
        verbose=1,
        factor=0.2,
        min_lr=1e-8,
    )

    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=[checkpoint, earlystopping, learning_rate_reduction],
    )

    # Save tokenizer + runtime config needed for inference/API
    with open(args.artifacts_dir / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    runtime = {
        "vocab_size": vocab_size,
        "max_length": max_length,
        "img_size": args.img_size,
        "feature_layer": -2,
    }
    with open(args.artifacts_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(runtime, f, indent=2)

    print("Saved:")
    print("-", model_path)
    print("-", args.artifacts_dir / "tokenizer.pkl")
    print("-", args.artifacts_dir / "config.json")

if __name__ == "__main__":
    main()
