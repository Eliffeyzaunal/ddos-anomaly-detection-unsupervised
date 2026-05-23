from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from tensorflow import keras
from tensorflow.keras import layers


def train_isolation_forest(X_train: np.ndarray, contamination: float, random_state: int) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def isolation_predictions(model: IsolationForest, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # sklearn: -1 anomali, 1 normal
    raw_pred = model.predict(X_test)
    y_pred = (raw_pred == -1).astype(int)
    # Büyük skor = daha anomalik olsun diye ters çeviriyoruz.
    anomaly_score = -model.decision_function(X_test)
    return y_pred, anomaly_score


def build_autoencoder(input_dim: int, dropout: float = 0.10) -> keras.Model:
    encoding_dim_1 = max(16, input_dim // 2)
    encoding_dim_2 = max(8, input_dim // 4)
    bottleneck = max(4, input_dim // 8)

    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(encoding_dim_1, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(encoding_dim_2, activation="relu")(x)
    encoded = layers.Dense(bottleneck, activation="relu", name="bottleneck")(x)
    x = layers.Dense(encoding_dim_2, activation="relu")(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(encoding_dim_1, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear")(x)

    model = keras.Model(inputs, outputs, name="ddos_autoencoder_v2")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def train_autoencoder(
    X_train: np.ndarray,
    random_state: int,
    epochs: int = 80,
    batch_size: int = 256,
    patience: int = 10,
    dropout: float = 0.10,
) -> tuple[keras.Model, keras.callbacks.History]:
    keras.utils.set_random_seed(random_state)
    model = build_autoencoder(X_train.shape[1], dropout=dropout)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(3, patience // 2),
            min_lr=1e-5,
        ),
    ]
    history = model.fit(
        X_train,
        X_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )
    return model, history


def autoencoder_predictions(
    model: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    percentile: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    train_recon = model.predict(X_train, verbose=0)
    train_errors = np.mean(np.square(X_train - train_recon), axis=1)
    threshold = float(np.percentile(train_errors, percentile))

    test_recon = model.predict(X_test, verbose=0)
    test_errors = np.mean(np.square(X_test - test_recon), axis=1)
    y_pred = (test_errors > threshold).astype(int)
    return y_pred, test_errors, threshold
