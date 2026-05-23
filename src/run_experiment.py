from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_utils import load_config, load_train_test_datasets, prepare_train_test
from evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_pr_comparison,
    plot_roc_comparison,
    plot_score_distribution,
    plot_threshold_sweep,
    plot_training_history,
    save_classification_report,
    save_per_group_metrics,
    save_threshold_sweep,
)
from models import (
    autoencoder_predictions,
    isolation_predictions,
    train_autoencoder,
    train_isolation_forest,
)


def ensure_dirs() -> None:
    for path in ["models", "outputs/figures", "outputs/reports", "data/processed"]:
        Path(path).mkdir(parents=True, exist_ok=True)


def _label_distribution(df: pd.DataFrame, label_column: str, name: str) -> pd.DataFrame:
    if label_column not in df.columns:
        return pd.DataFrame({"split": [name], "label": ["NO_LABEL_COLUMN"], "count": [len(df)]})
    out = df[label_column].astype(str).value_counts(dropna=False).rename_axis("label").reset_index(name="count")
    out.insert(0, "split", name)
    return out


def _file_distribution(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "__source_file" not in df.columns:
        return pd.DataFrame()
    out = df["__source_file"].astype(str).value_counts(dropna=False).rename_axis("source_file").reset_index(name="count")
    out.insert(0, "split", name)
    return out


def _save_data_reports(train_df: pd.DataFrame, test_df: pd.DataFrame, label_column: str) -> None:
    data_summary = pd.DataFrame([
        {"split": "train_raw", "rows": len(train_df), "columns": train_df.shape[1]},
        {"split": "test_raw", "rows": len(test_df), "columns": test_df.shape[1]},
    ])
    data_summary.to_csv("outputs/reports/data_summary.csv", index=False)

    label_dist = pd.concat([
        _label_distribution(train_df, label_column, "train"),
        _label_distribution(test_df, label_column, "test"),
    ], ignore_index=True)
    label_dist.to_csv("outputs/reports/label_distribution.csv", index=False)

    file_dist = pd.concat([
        _file_distribution(train_df, "train"),
        _file_distribution(test_df, "test"),
    ], ignore_index=True)
    if not file_dist.empty:
        file_dist.to_csv("outputs/reports/file_distribution.csv", index=False)


def _top_reconstruction_features(preprocessor, X_test: np.ndarray, ae_model, y_test: np.ndarray | None) -> pd.DataFrame:
    recon = ae_model.predict(X_test, verbose=0)
    sq_err = np.square(X_test - recon)
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array([f"feature_{i}" for i in range(X_test.shape[1])])

    rows = []
    if y_test is not None and len(np.unique(y_test)) > 1:
        normal_mean = sq_err[y_test == 0].mean(axis=0) if np.any(y_test == 0) else np.zeros(X_test.shape[1])
        attack_mean = sq_err[y_test == 1].mean(axis=0) if np.any(y_test == 1) else np.zeros(X_test.shape[1])
        diff = attack_mean - normal_mean
        order = np.argsort(diff)[::-1]
        for idx in order[:30]:
            rows.append({
                "feature": str(feature_names[idx]),
                "attack_mean_reconstruction_error": float(attack_mean[idx]),
                "normal_mean_reconstruction_error": float(normal_mean[idx]),
                "difference": float(diff[idx]),
            })
    else:
        mean_err = sq_err.mean(axis=0)
        order = np.argsort(mean_err)[::-1]
        for idx in order[:30]:
            rows.append({"feature": str(feature_names[idx]), "mean_reconstruction_error": float(mean_err[idx])})
    return pd.DataFrame(rows)


def _write_interpretation(metrics_df: pd.DataFrame) -> None:
    best = metrics_df.sort_values("f1_score", ascending=False).iloc[0]
    text = f"""DDoS Anomali Tespiti Deney Yorumu
=================================

Bu deneyde Isolation Forest ve Autoencoder modelleri etiketsiz anomali tespiti yaklaşımıyla karşılaştırılmıştır.
Eğitim aşamasında yalnızca normal/benign trafik kullanılmıştır; test aşamasında normal ve saldırı trafiği birlikte değerlendirilmiştir.

En yüksek F1-score değerini {best['model']} modeli üretmiştir.
F1-score: {best['f1_score']:.4f}
Recall: {best['recall']:.4f}
Precision: {best['precision']:.4f}
ROC-AUC: {best['roc_auc']:.4f}

DDoS tespitinde recall metriği önemlidir; çünkü saldırı trafiğinin normal olarak kaçırılması güvenlik açısından risklidir.
Precision değeri ise alarm üretilen örneklerin ne kadarının gerçekten saldırı olduğunu gösterir.
Bu nedenle nihai yorum yapılırken accuracy tek başına yeterli değildir; recall, F1-score, ROC-AUC ve Precision-Recall eğrileri birlikte incelenmelidir.
"""
    Path("outputs/reports/experiment_interpretation.txt").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="DDoS unsupervised anomaly detection experiment")
    parser.add_argument("--config", default="config.yaml", help="Config YAML path")
    args = parser.parse_args()

    ensure_dirs()
    config = load_config(args.config)
    random_state = int(config.get("random_state", 42))
    contamination = float(config.get("contamination", 0.10))
    label_column = config.get("label_column", "Label")

    print("[1/6] Train/test parquet dosyaları yükleniyor...")
    train_df, test_df = load_train_test_datasets(config)
    print(f"Ham train: {train_df.shape} | Ham test: {test_df.shape}")
    _save_data_reports(train_df, test_df, label_column)

    X_train, X_test, _, y_test, preprocessor = prepare_train_test(train_df, test_df, config)
    joblib.dump(preprocessor, "models/preprocessor.joblib")
    print(f"Model train boyutu: {X_train.shape} | Model test boyutu: {X_test.shape}")

    print("[2/6] Isolation Forest eğitiliyor...")
    iso_model = train_isolation_forest(X_train, contamination=contamination, random_state=random_state)
    iso_pred, iso_scores = isolation_predictions(iso_model, X_test)
    joblib.dump(iso_model, "models/isolation_forest.joblib")

    print("[3/6] Autoencoder eğitiliyor...")
    ae_model, ae_history = train_autoencoder(
        X_train,
        random_state=random_state,
        epochs=int(config.get("autoencoder_epochs", 80)),
        batch_size=int(config.get("autoencoder_batch_size", 256)),
        patience=int(config.get("autoencoder_patience", 10)),
        dropout=float(config.get("autoencoder_dropout", 0.10)),
    )
    ae_percentile = float(config.get("autoencoder_threshold_percentile", 95.0))
    ae_pred, ae_scores, ae_threshold = autoencoder_predictions(ae_model, X_train, X_test, percentile=ae_percentile)
    ae_model.save("models/autoencoder.keras")
    plot_training_history(ae_history, "outputs/figures/autoencoder_training_history.png")

    print("[4/6] Tahminler ve ek analizler kaydediliyor...")
    pred_df = pd.DataFrame({
        "source_file": test_df.get("__source_file", pd.Series([None] * len(test_df))).astype(str).to_numpy(),
        "raw_label": test_df[label_column].astype(str).to_numpy() if label_column in test_df.columns else None,
        "isolation_forest_pred": iso_pred,
        "isolation_forest_score": iso_scores,
        "autoencoder_pred": ae_pred,
        "autoencoder_reconstruction_error": ae_scores,
    })
    if y_test is not None:
        pred_df.insert(0, "true_label", y_test)
    pred_df.to_csv("outputs/reports/predictions.csv", index=False)

    top_features = _top_reconstruction_features(preprocessor, X_test, ae_model, y_test)
    top_features.to_csv("outputs/reports/top_reconstruction_error_features.csv", index=False)

    print("[5/6] Metrikler ve grafikler oluşturuluyor...")
    if y_test is not None:
        metrics = []
        iso_metrics = compute_metrics(y_test, iso_pred, iso_scores)
        iso_metrics["model"] = "Isolation Forest"
        metrics.append(iso_metrics)

        ae_metrics = compute_metrics(y_test, ae_pred, ae_scores)
        ae_metrics["model"] = "Autoencoder"
        metrics.append(ae_metrics)

        metrics_df = pd.DataFrame(metrics)[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "average_precision"]]
        metrics_df.to_csv("outputs/reports/metrics_comparison.csv", index=False)
        _write_interpretation(metrics_df)

        save_classification_report(y_test, iso_pred, "outputs/reports/classification_report_isolation_forest.txt")
        save_classification_report(y_test, ae_pred, "outputs/reports/classification_report_autoencoder.txt")

        if label_column in test_df.columns:
            save_per_group_metrics(
                y_test,
                {"Isolation Forest": iso_pred, "Autoencoder": ae_pred},
                test_df[label_column],
                "outputs/reports/per_attack_label_metrics.csv",
            )
        if "__source_file" in test_df.columns:
            save_per_group_metrics(
                y_test,
                {"Isolation Forest": iso_pred, "Autoencoder": ae_pred},
                test_df["__source_file"],
                "outputs/reports/per_source_file_metrics.csv",
            )

        sweep_percentiles = config.get("threshold_sweep_percentiles", [90, 92, 94, 95, 96, 97, 98, 99])
        save_threshold_sweep(y_test, ae_scores, [float(x) for x in sweep_percentiles], "outputs/reports/autoencoder_threshold_sweep.csv")
        plot_threshold_sweep("outputs/reports/autoencoder_threshold_sweep.csv", "outputs/figures/autoencoder_threshold_sweep.png")

        plot_confusion_matrix(y_test, iso_pred, "Confusion Matrix - Isolation Forest", "outputs/figures/confusion_matrix_isolation_forest.png")
        plot_confusion_matrix(y_test, ae_pred, "Confusion Matrix - Autoencoder", "outputs/figures/confusion_matrix_autoencoder.png")
        plot_roc_comparison(y_test, {"Isolation Forest": iso_scores, "Autoencoder": ae_scores}, "outputs/figures/roc_curve_comparison.png")
        plot_pr_comparison(y_test, {"Isolation Forest": iso_scores, "Autoencoder": ae_scores}, "outputs/figures/precision_recall_curve_comparison.png")
        plot_score_distribution(ae_scores, y_test, ae_threshold, "Autoencoder Reconstruction Error Distribution", "outputs/figures/score_distribution_autoencoder.png")

        print("\nKarşılaştırma sonuçları:")
        print(metrics_df.to_string(index=False))
    else:
        plot_score_distribution(ae_scores, None, ae_threshold, "Autoencoder Reconstruction Error Distribution", "outputs/figures/score_distribution_autoencoder.png")
        print("Etiket sütunu bulunamadı. Tahminler kaydedildi fakat metrik hesaplanmadı.")

    print("[6/6] Tamamlandı. Çıktılar outputs/ klasöründe.")


if __name__ == "__main__":
    main()
