from tensorflow.keras import layers as L, models

def build(shape, n):
    return models.Sequential([
        L.Input(shape),
        L.Conv1D(64, 5, padding="same", activation="relu"), L.BatchNormalization(), L.MaxPooling1D(2), L.Dropout(0.3),
        L.Conv1D(128, 5, padding="same", activation="relu"), L.BatchNormalization(), L.MaxPooling1D(2), L.Dropout(0.3),
        L.LSTM(96), L.Dropout(0.4), L.Dense(96, activation="relu"),
        L.Dense(n, activation="softmax")], name="cnn_lstm")
