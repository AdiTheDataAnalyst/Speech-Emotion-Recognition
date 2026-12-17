from tensorflow.keras import layers as L, models

def build(shape, n):
    return models.Sequential([
        L.Input(shape), L.LSTM(128, return_sequences=True), L.Dropout(0.3),
        L.LSTM(64), L.Dropout(0.3), L.Dense(64, activation="relu"),
        L.Dense(n, activation="softmax")], name="lstm")
