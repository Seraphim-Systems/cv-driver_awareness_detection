"""
Evaluation metrics for the fatigue detection system.
"""
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true: list, y_pred: list, y_prob: list | None = None) -> dict:
    """
    Compute binary classification metrics.

    Parameters
    ----------
    y_true  : ground-truth labels (0 or 1)
    y_pred  : predicted labels (0 or 1)
    y_prob  : predicted probabilities for positive class (optional, for AUC)

    Returns
    -------
    dict with keys: precision, recall, f1, accuracy, far, mdr, auc, confusion_matrix
    """
    yt = np.array(y_true)
    yp = np.array(y_pred)

    precision = precision_score(yt, yp, zero_division=0)
    recall    = recall_score(yt, yp, zero_division=0)
    f1        = f1_score(yt, yp, zero_division=0)
    accuracy  = float((yt == yp).mean())

    cm = confusion_matrix(yt, yp)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    # False Alarm Rate (FPR) and Miss Detection Rate (FNR)
    far = fp / (fp + tn + 1e-9)
    mdr = fn / (fn + tp + 1e-9)

    auc = None
    if y_prob is not None:
        try:
            auc = roc_auc_score(yt, np.array(y_prob))
        except Exception:
            pass

    return {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "accuracy":  accuracy,
        "far":       far,
        "mdr":       mdr,
        "auc":       auc,
        "confusion_matrix": cm.tolist(),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def print_report(metrics: dict, label: str = "") -> None:
    header = f"── {label} ──" if label else "── Metrics ──"
    print(f"\n{header}")
    print(f"  Precision : {metrics['precision']:.3f}")
    print(f"  Recall    : {metrics['recall']:.3f}")
    print(f"  F1        : {metrics['f1']:.3f}")
    print(f"  Accuracy  : {metrics['accuracy']:.3f}")
    print(f"  FAR       : {metrics['far']:.3f}")
    print(f"  MDR       : {metrics['mdr']:.3f}")
    if metrics.get("auc") is not None:
        print(f"  AUC-ROC   : {metrics['auc']:.3f}")
    print(f"  CM        : {metrics['confusion_matrix']}")
