"""Train all three models. The best one is chosen on VALIDATION macro F1, never on test data."""
import json
import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import config
from src import model_cnn, model_lstm, model_cnn_lstm

BUILDERS = {"cnn": model_cnn, "lstm": model_lstm, "cnn_lstm": model_cnn_lstm}

def main():
    tf.keras.utils.set_random_seed(config.SEED)
    d = np.load(config.FEATURES)
    X, y, actor = d["X"], d["y"], d["actor"]
    tr, va = np.isin(actor, config.TRAIN_ACTORS), np.isin(actor, config.VAL_ACTORS)
    mean, std = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-8  # train data only
    np.savez(config.MODEL_DIR / "scaler.npz", mean=mean, std=std)
    le = LabelEncoder()
    le.classes_ = np.array(config.EMOTIONS)  # keeps index order identical to EMOTIONS
    joblib.dump(le, config.MODEL_DIR / "label_encoder.pkl")
    X = (X - mean) / std
    hot = tf.keras.utils.to_categorical(y, len(config.EMOTIONS))
    scores = {}
    for name, module in BUILDERS.items():
        model = module.build(X.shape[1:], len(config.EMOTIONS))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        path = config.MODEL_DIR / f"{name}_model.keras"
        cb = tf.keras.callbacks
        hist = model.fit(X[tr], hot[tr], validation_data=(X[va], hot[va]), epochs=80, batch_size=32, callbacks=[
            cb.EarlyStopping(patience=12, restore_best_weights=True),
            cb.ReduceLROnPlateau(factor=0.5, patience=5),
            cb.ModelCheckpoint(path, save_best_only=True)])
        model.save(path)
        scores[name] = f1_score(y[va], model.predict(X[va]).argmax(1), average="macro")
        history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        (config.REPORT_DIR / f"{name}_history.json").write_text(json.dumps(history))
    best = max(scores, key=scores.get)
    (config.MODEL_DIR / "best_model.txt").write_text(best)
    print("Validation macro F1:", scores, "| best:", best)

if __name__ == "__main__":
    main()
