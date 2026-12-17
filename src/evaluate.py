"""Score each model on the unseen test actors and save reports and graphs."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import config

def save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def main():
    d, s = np.load(config.FEATURES), np.load(config.MODEL_DIR / "scaler.npz")
    test = np.isin(d["actor"], config.TEST_ACTORS)
    X, y = (d["X"][test] - s["mean"]) / s["std"], d["y"][test]
    ids, results = range(len(config.EMOTIONS)), {}
    for name in config.MODELS:
        pred = tf.keras.models.load_model(config.MODEL_DIR / f"{name}_model.keras").predict(X).argmax(1)
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        results[name] = dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f)
        (config.REPORT_DIR / f"{name}_report.txt").write_text(classification_report(
            y, pred, labels=list(ids), target_names=config.EMOTIONS, zero_division=0))
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix(y, pred, labels=list(ids)), annot=True, fmt="d", cmap="mako",
                    xticklabels=config.EMOTIONS, yticklabels=config.EMOTIONS)
        plt.title(name); plt.xlabel("Predicted"); plt.ylabel("Actual")
        save(config.CM_DIR / f"{name}.png")
        h = json.loads((config.REPORT_DIR / f"{name}_history.json").read_text())
        for metric in ("accuracy", "loss"):
            plt.plot(h[metric], label="train"); plt.plot(h["val_" + metric], label="validation")
            plt.title(f"{name} {metric}"); plt.xlabel("Epoch"); plt.legend()
            save(config.GRAPH_DIR / f"{name}_{metric}.png")
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(results).T.plot.bar(rot=0, ylim=(0, 1), title="Test set comparison")
    save(config.GRAPH_DIR / "model_comparison.png")
    print(pd.DataFrame(results).T.round(3))

if __name__ == "__main__":
    main()
