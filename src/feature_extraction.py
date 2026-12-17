"""MFCC + delta + delta-delta features, shape (time, 120)."""
import librosa
import numpy as np
import config
from src.data_loader import load_metadata
from src.preprocessing import load_audio, fix_length

def extract_features(y):
    m = librosa.feature.mfcc(y=fix_length(y), sr=config.SR, n_mfcc=config.N_MFCC,
                             n_fft=config.N_FFT, hop_length=config.HOP)
    return np.vstack([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)]).T.astype("float32")

def build_dataset():
    X, labels, actors = [], [], []
    for row in load_metadata().itertuples():
        try:
            X.append(extract_features(load_audio(row.path)))
        except ValueError as exc:
            print(f"Skipped {row.path}: {exc}")
            continue
        labels.append(config.EMOTIONS.index(row.emotion))
        actors.append(row.actor)
    np.savez_compressed(config.FEATURES, X=np.stack(X), y=np.array(labels), actor=np.array(actors))
    print(f"Saved {len(X)} samples to {config.FEATURES}")

if __name__ == "__main__":
    build_dataset()
