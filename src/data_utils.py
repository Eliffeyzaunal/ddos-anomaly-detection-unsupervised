from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_table(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        if max_rows is not None:
            df = df.head(max_rows)
        return df
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False, nrows=max_rows)
    raise ValueError(f"Desteklenmeyen dosya türü: {path.name}")


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates()
    return df


def _load_many(files: list[Path], max_rows_per_file: int | None = None, max_rows: int | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    loaded_rows = 0
    for p in files:
        remaining = None if max_rows is None else max_rows - loaded_rows
        if remaining is not None and remaining <= 0:
            break
        nrows = max_rows_per_file
        if remaining is not None:
            nrows = min(nrows, remaining) if nrows is not None else remaining
        df = _read_table(p, max_rows=nrows)
        df["__source_file"] = p.name
        frames.append(df)
        loaded_rows += len(df)
    if not frames:
        raise FileNotFoundError("Okunacak veri dosyası bulunamadı.")
    return _clean_df(pd.concat(frames, ignore_index=True))


def load_train_test_datasets(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Öncelikli sistem:
      data/raw içindeki *-training.parquet dosyaları train,
      *-testing.parquet dosyaları test olarak okunur.

    Geriye dönük destek:
      csv_path verilirse tek CSV okunur ve stratified/random split yapılır.
    """
    data_path = Path(config.get("data_path", "data/raw"))
    train_glob = config.get("train_glob", "*-training.parquet")
    test_glob = config.get("test_glob", "*-testing.parquet")
    max_rows_per_file = config.get("max_rows_per_file")
    max_train_rows = config.get("max_train_rows", config.get("max_rows"))
    max_test_rows = config.get("max_test_rows", config.get("max_rows"))

    train_files = sorted(data_path.glob(train_glob))
    test_files = sorted(data_path.glob(test_glob))

    if train_files and test_files:
        train_df = _load_many(train_files, max_rows_per_file=max_rows_per_file, max_rows=max_train_rows)
        test_df = _load_many(test_files, max_rows_per_file=max_rows_per_file, max_rows=max_test_rows)
        return train_df, test_df

    csv_path = config.get("csv_path")
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV bulunamadı: {path}")
        df = _clean_df(_read_table(path, max_rows=config.get("max_rows")))
        from sklearn.model_selection import train_test_split
        label_column = config.get("label_column", "Label")
        if label_column in df.columns:
            y = make_binary_labels(df, label_column, config.get("normal_label_keywords", ["BENIGN", "benign", "Normal", "normal", "NORMAL"]))
            train_df, test_df = train_test_split(df, test_size=float(config.get("test_size", 0.3)), random_state=int(config.get("random_state", 42)), stratify=y if y is not None and len(np.unique(y)) > 1 else None)
        else:
            train_df, test_df = train_test_split(df, test_size=float(config.get("test_size", 0.3)), random_state=int(config.get("random_state", 42)))
        return train_df, test_df

    raise FileNotFoundError(
        f"Train/test dosyaları bulunamadı. Beklenen: {data_path / train_glob} ve {data_path / test_glob}"
    )


def make_binary_labels(df: pd.DataFrame, label_column: str, normal_keywords: list[str]) -> np.ndarray | None:
    if label_column not in df.columns:
        return None
    labels = df[label_column].astype(str).str.strip()
    normal_set = {str(x).strip().lower() for x in normal_keywords}
    normal_mask = labels.str.lower().isin(normal_set)
    return (~normal_mask).astype(int).to_numpy()  # 0 normal, 1 saldırı/anomali


def split_features_labels(df: pd.DataFrame, label_column: str) -> tuple[pd.DataFrame, pd.Series | None]:
    if label_column in df.columns:
        y_raw = df[label_column]
        X = df.drop(columns=[label_column])
    else:
        y_raw = None
        X = df.copy()

    # Kaynak dosya sadece izleme amaçlı, modele verilmez.
    if "__source_file" in X.columns:
        X = X.drop(columns=["__source_file"])

    # Tamamen boş sütunları at.
    X = X.dropna(axis=1, how="all")

    # ID/tarih/IP gibi çok yüksek kardinaliteli metinsel alanları azalt.
    for col in list(X.columns):
        if X[col].dtype == "object" and X[col].nunique(dropna=True) > 100:
            X = X.drop(columns=[col])

    return X, y_raw


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, ColumnTransformer]:
    label_column = config.get("label_column", "Label")
    normal_keywords = config.get("normal_label_keywords", ["BENIGN", "benign", "Normal", "normal", "NORMAL"])

    y_train = make_binary_labels(train_df, label_column, normal_keywords)
    y_test = make_binary_labels(test_df, label_column, normal_keywords)

    X_train_df, _ = split_features_labels(train_df, label_column)
    X_test_df, _ = split_features_labels(test_df, label_column)

    # Train ve test kolonlarını eşitle.
    common_cols = [c for c in X_train_df.columns if c in X_test_df.columns]
    X_train_df = X_train_df[common_cols]
    X_test_df = X_test_df[common_cols]

    # Unsupervised anomali tespitinde model sadece normal/benign trafikle eğitilir.
    if y_train is not None:
        normal_train_mask = y_train == 0
        X_train_normal_df = X_train_df.loc[normal_train_mask]
        y_train_normal = y_train[normal_train_mask]
        if len(X_train_normal_df) < int(config.get("min_normal_train_rows", 10)):
            print("UYARI: Training dosyalarında yeterli BENIGN bulunamadı; tüm training verisiyle eğitim yapılacak.")
            X_train_normal_df = X_train_df
            y_train_normal = y_train
    else:
        X_train_normal_df = X_train_df
        y_train_normal = None

    preprocessor = build_preprocessor(X_train_normal_df)
    X_train = preprocessor.fit_transform(X_train_normal_df)
    X_test = preprocessor.transform(X_test_df)
    return X_train, X_test, y_train_normal, y_test, preprocessor
