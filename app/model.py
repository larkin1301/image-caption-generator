from __future__ import annotations

from typing import Tuple
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Reshape, Embedding, LSTM, Dropout, add, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

def build_caption_model(
    vocab_size: int,
    max_length: int,
    feature_dim: int,
    embedding_dim: int = 256,
    lstm_units: int = 256,
    lr: float = 1e-3,
) -> Model:
    # Two inputs: image feature vector + caption sequence
    input_img = Input(shape=(feature_dim,), name="image_features")
    input_seq = Input(shape=(max_length,), name="caption_sequence")

    # Image branch
    img_features = Dense(256, activation="relu")(input_img)
    img_features_reshaped = Reshape((1, 256))(img_features)

    # Text branch
    seq_features = Embedding(vocab_size, embedding_dim, mask_zero=False)(input_seq)

    # Merge image features into sequence then run LSTM
    merged = concatenate([img_features_reshaped, seq_features], axis=1)
    lstm_out = LSTM(lstm_units)(merged)

    # Fusion head (matches notebook logic)
    x = Dropout(0.5)(lstm_out)
    x = add([x, img_features])  # skip connection
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(vocab_size, activation="softmax")(x)

    model = Model(inputs=[input_img, input_seq], outputs=output, name="caption_model")
    model.compile(loss="categorical_crossentropy", optimizer=Adam(learning_rate=lr))
    return model
