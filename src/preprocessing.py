"""Audio loading shared by training and prediction."""
import librosa
import numpy as np
import soundfile as sf
import config

def load_audio(source):
    """Read a path or file object as mono audio at config.SR, silence-trimmed and peak-normalised."""
    try:
        y, sr = sf.read(source, dtype="float32", always_2d=True)
    except Exception as exc:
        raise ValueError("This file could not be read. Use a valid WAV file.") from exc
    y = y.mean(axis=1)
    if y.size == 0 or np.max(np.abs(y)) < 1e-4:
        raise ValueError("The recording is empty or silent.")
    if sr != config.SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SR)
    y, _ = librosa.effects.trim(y, top_db=30)
    return y / np.max(np.abs(y))

def fix_length(y):
    return librosa.util.fix_length(y, size=int(config.SR * config.DURATION))
