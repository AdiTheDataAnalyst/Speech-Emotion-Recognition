"""Inference using the same preprocessing and scaling as training."""
import numpy as np
import config
from src.feature_extraction import extract_features

def best_name():
    path = config.MODEL_DIR / "best_model.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. First run "
            "`python -m src.feature_extraction` and `python -m src.train`. "
            "The dataset must contain RAVDESS speech clips from "
            "Audio_Speech_Actors_01-24.zip (filenames contain '03-01-'), "
            "not song clips ('03-02-')."
        )
    return path.read_text().strip()

def load_artifacts():
    import tensorflow as tf
    model = tf.keras.models.load_model(config.MODEL_DIR / f"{best_name()}_model.keras")
    s = np.load(config.MODEL_DIR / "scaler.npz")
    return model, s["mean"], s["std"]

def predict(y, artifacts):
    model, mean, std = artifacts
    x = (extract_features(y) - mean) / std
    probs = model.predict(x[None], verbose=0)[0]
    return dict(zip(config.EMOTIONS, map(float, probs)))
