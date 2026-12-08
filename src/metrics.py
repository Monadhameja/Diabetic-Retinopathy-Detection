"""Torch-free evaluation: metrics, confusion matrices, classification reports.

Every number here is computed from the predictions passed in; nothing is hard-coded.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .utils import ensure_dir, save_json

DEFAULT_CLASS_NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


def _nan_to_none(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def compute_metrics(y_true, y_pred, probs=None, num_classes: int = 5, referable_threshold: int = 2) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(num_classes))
    present = [c for c in labels if (y_true == c).sum() > 0]

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {}
    for c in labels:
        has_support = int(s[c]) > 0
        per_class[str(c)] = {
            "precision": float(p[c]),
            "recall": float(r[c]) if has_support else None,  # undefined without ground-truth samples
            "f1": float(f[c]) if has_support else None,
            "support": int(s[c]),
            "n_predicted": int((y_pred == c).sum()),
        }

    # Macro averages over classes that actually occur in the ground truth.
    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="macro", zero_division=0
    )
    wp, wr, wf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="weighted", zero_division=0
    )

    try:
        qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)
        qwk = _nan_to_none(qwk)
    except Exception:
        qwk = None

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Extra: binary referable-DR view (grade >= threshold)
    yt_b = (y_true >= referable_threshold).astype(int)
    yp_b = (y_pred >= referable_threshold).astype(int)
    tp = int(((yt_b == 1) & (yp_b == 1)).sum())
    tn = int(((yt_b == 0) & (yp_b == 0)).sum())
    fp = int(((yt_b == 0) & (yp_b == 1)).sum())
    fn = int(((yt_b == 1) & (yp_b == 0)).sum())
    referable = {
        "threshold_grade": referable_threshold,
        "sensitivity": tp / (tp + fn) if (tp + fn) else None,
        "specificity": tn / (tn + fp) if (tn + fp) else None,
        "accuracy": (tp + tn) / len(y_true) if len(y_true) else None,
        "auc": None,
    }
    if probs is not None and len(np.unique(yt_b)) == 2:
        probs = np.asarray(probs)
        referable["auc"] = float(roc_auc_score(yt_b, probs[:, referable_threshold:].sum(axis=1)))

    return {
        "n_samples": int(len(y_true)),
        "class_distribution": {str(c): int((y_true == c).sum()) for c in labels},
        "prediction_distribution": {str(c): int((y_pred == c).sum()) for c in labels},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "quadratic_weighted_kappa": qwk,
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf),
        "classes_present": present,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "referable_dr": referable,
    }


def plot_confusion_matrix(cm, class_names, title, out_path) -> None:
    cm = np.asarray(cm)
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, data, fmt, sub in ((axes[0], cm, "d", "Counts"), (axes[1], norm, ".2f", "Row-normalised (recall)")):
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=None if fmt == "d" else 1)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=35, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted grade")
        ax.set_ylabel("True grade")
        ax.set_title(sub)
        thr = data.max() / 2 if data.max() > 0 else 0.5
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color="white" if data[i, j] > thr else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def per_class_table(metrics: dict, class_names) -> pd.DataFrame:
    rows = []
    for c, name in enumerate(class_names):
        d = metrics["per_class"][str(c)]
        rows.append({"grade": c, "class": name, **d})
    return pd.DataFrame(rows)


def save_evaluation(out_dir, title, y_true, y_pred, probs, image_ids, class_names=None, referable_threshold=2,
                    extra: dict | None = None) -> dict:
    """Compute metrics and write: metrics.json, per_class_metrics.csv, classification_report.txt,
    confusion_matrix.png, predictions.csv. Returns the metrics dict."""
    class_names = class_names or DEFAULT_CLASS_NAMES
    out = ensure_dir(out_dir)
    m = compute_metrics(y_true, y_pred, probs, len(class_names), referable_threshold)
    if extra:
        m["meta"] = extra
    save_json(m, out / "metrics.json")
    per_class_table(m, class_names).to_csv(out / "per_class_metrics.csv", index=False)

    present = m["classes_present"]
    report = classification_report(
        y_true, y_pred, labels=present, target_names=[class_names[c] for c in present],
        digits=4, zero_division=0,
    )
    qwk = m["quadratic_weighted_kappa"]
    header = (
        f"{title}\nSamples: {m['n_samples']}\n"
        f"Accuracy: {m['accuracy']:.4f}\n"
        f"Quadratic Weighted Kappa: {'n/a' if qwk is None else f'{qwk:.4f}'}\n"
        f"Classes with ground-truth samples: {present}\n\n"
    )
    (out / "classification_report.txt").write_text(header + report, encoding="utf-8")
    plot_confusion_matrix(m["confusion_matrix"], class_names, f"{title} (n={m['n_samples']})",
                          out / "confusion_matrix.png")

    pred_df = pd.DataFrame({"image_id": list(image_ids), "true": np.asarray(y_true), "pred": np.asarray(y_pred)})
    if probs is not None:
        probs = np.asarray(probs)
        for c in range(probs.shape[1]):
            pred_df[f"p_grade{c}"] = probs[:, c]
    pred_df.to_csv(out / "predictions.csv", index=False)
    return m


def plot_training_curves(history: list, out_dir) -> None:
    out = ensure_dir(out_dir)
    ep = [h["epoch"] for h in history]
    for key, ylabel, fname in (("loss", "Loss", "loss_curve.png"),
                               ("acc", "Accuracy", "accuracy_curve.png"),
                               ("qwk", "Quadratic weighted kappa", "qwk_curve.png")):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(ep, [h[f"train_{key}"] for h in history], marker="o", ms=3, label="Train")
        ax.plot(ep, [h[f"val_{key}"] for h in history], marker="o", ms=3, label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Training vs validation {ylabel.lower()}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
