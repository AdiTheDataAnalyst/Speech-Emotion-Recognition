"""Central settings. All paths are relative to this file."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset" / "RAVDESS"
MODEL_DIR = ROOT / "models"
GRAPH_DIR = ROOT / "outputs" / "graphs"
CM_DIR = ROOT / "outputs" / "confusion_matrix"
REPORT_DIR = ROOT / "outputs" / "reports"
FEATURES = ROOT / "outputs" / "features.npz"
SR, DURATION, N_MFCC, HOP, N_FFT = 22050, 3.0, 40, 512, 2048
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
COLORS = dict(zip(EMOTIONS, ["#A9B4C9", "#5ED3C6", "#FFCF5C", "#6E9BFF",
                             "#FF6B6B", "#B98CFF", "#93C964", "#FF8FC7"]))
TRAIN_ACTORS, VAL_ACTORS, TEST_ACTORS = range(1, 17), range(17, 21), range(21, 25)
MODELS = ["cnn", "lstm", "cnn_lstm"]
SEED = 42
