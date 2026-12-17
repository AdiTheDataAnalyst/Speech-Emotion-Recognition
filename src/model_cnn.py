from tensorflow.keras import layers as L, models

def build(shape, n):
    m = models.Sequential([L.Input(shape)], name="cnn")
    for f in (64, 128, 128):
        for layer in (L.Conv1D(f, 5, padding="same", activation="relu"), L.BatchNormalization(),
                      L.MaxPooling1D(2), L.Dropout(0.3)):
            m.add(layer)
    for layer in (L.GlobalAveragePooling1D(), L.Dense(128, activation="relu"),
                  L.Dropout(0.4), L.Dense(n, activation="softmax")):
        m.add(layer)
    return m
