from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        result["roc_auc"] = roc_auc_score(y_true, scores)
    except ValueError:
        result["roc_auc"] = np.nan
    try:
        result["average_precision"] = average_precision_score(y_true, scores)
    except ValueError:
        result["average_precision"] = np.nan
    return result


def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, path: str | Path) -> None:
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "DDoS/Attack"],
        zero_division=0,
    )
    Path(path).write_text(report, encoding="utf-8")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: str | Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"])
    disp.plot(values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_roc_comparison(
    y_true: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    path: str | Path,
) -> None:
    plt.figure(figsize=(7, 5))
    for name, scores in scores_dict.items():
        RocCurveDisplay.from_predictions(y_true, scores, name=name, ax=plt.gca())
    plt.title("ROC Curve Comparison")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_pr_comparison(
    y_true: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    path: str | Path,
) -> None:
    plt.figure(figsize=(7, 5))
    for name, scores in scores_dict.items():
        PrecisionRecallDisplay.from_predictions(y_true, scores, name=name, ax=plt.gca())
    plt.title("Precision-Recall Curve Comparison")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_score_distribution(scores: np.ndarray, y_true: np.ndarray | None, threshold: float, title: str, path: str | Path) -> None:
    plt.figure(figsize=(7, 5))
    if y_true is None:
        plt.hist(scores, bins=50, alpha=0.8)
    else:
        plt.hist(scores[y_true == 0], bins=50, alpha=0.7, label="Normal")
        plt.hist(scores[y_true == 1], bins=50, alpha=0.7, label="Attack")
        plt.legend()
    plt.axvline(threshold, linestyle="--", label="Threshold")
    plt.title(title)
    plt.xlabel("Anomaly Score / Reconstruction Error")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_training_history(history, path: str | Path) -> None:
    if history is None or not hasattr(history, "history"):
        return
    h = history.history
    if "loss" not in h:
        return
    plt.figure(figsize=(7, 5))
    plt.plot(h["loss"], label="train_loss")
    if "val_loss" in h:
        plt.plot(h["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Autoencoder Training History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_metrics_table(metrics: list[dict[str, float]], path: str | Path) -> None:
    df = pd.DataFrame(metrics)
    df.to_csv(path, index=False)


def save_per_group_metrics(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    groups: pd.Series,
    path: str | Path,
) -> None:
    """Label/source-file bazında başarı tablosu üretir."""
    rows = []
    group_values = pd.Series(groups).fillna("Unknown").astype(str)
    for group_name in sorted(group_values.unique()):
        mask = group_values.to_numpy() == group_name
        if mask.sum() == 0:
            continue
        for model_name, pred in predictions.items():
            rows.append({
                "group": group_name,
                "model": model_name,
                "n_samples": int(mask.sum()),
                "attack_ratio": float(np.mean(y_true[mask])),
                "accuracy": accuracy_score(y_true[mask], pred[mask]),
                "precision": precision_score(y_true[mask], pred[mask], zero_division=0),
                "recall": recall_score(y_true[mask], pred[mask], zero_division=0),
                "f1_score": f1_score(y_true[mask], pred[mask], zero_division=0),
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def save_threshold_sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    percentiles: list[float],
    path: str | Path,
) -> None:
    rows = []
    for p in percentiles:
        threshold = float(np.percentile(scores, p))
        pred = (scores > threshold).astype(int)
        rows.append({
            "percentile": p,
            "threshold": threshold,
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1_score": f1_score(y_true, pred, zero_division=0),
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_threshold_sweep(csv_path: str | Path, fig_path: str | Path) -> None:
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(7, 5))
    plt.plot(df["percentile"], df["precision"], marker="o", label="precision")
    plt.plot(df["percentile"], df["recall"], marker="o", label="recall")
    plt.plot(df["percentile"], df["f1_score"], marker="o", label="f1_score")
    plt.xlabel("Threshold Percentile")
    plt.ylabel("Metric")
    plt.title("Autoencoder Threshold Sensitivity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=160)
    plt.close()
