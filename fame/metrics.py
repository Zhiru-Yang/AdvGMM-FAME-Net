"""Five ROC metrics, including the historical 10-decimal rounding convention."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import auc, roc_curve
from .data import standard


def detection_scores(cosine):
    return standard(expit(10 * (np.asarray(cosine, dtype=np.float64) - 1))).astype(np.float32)


def evaluate_map(mask, scores):
    labels = np.asarray(mask).ravel()
    values = np.asarray(scores, dtype=np.float64).ravel()
    if labels.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("Labels and finite scores must have matching shapes")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both binary classes are required for ROC metrics")
    fpr, tpr, thresholds = roc_curve(labels, values, drop_intermediate=False)
    # Drop sklearn's leading sentinel (infinity on modern sklearn).
    fpr, tpr, thresholds = fpr[1:], tpr[1:], thresholds[1:]
    raw = ([0.5, 0.0, 0.0] if len(thresholds) < 2 else
           [float(auc(fpr, tpr)), float(auc(thresholds, fpr)), float(auc(thresholds, tpr))])
    first, second, third = [round(value, 10) for value in raw]
    historical = [first, second, third, round(first + third - second, 10),
                  round(third / second, 10) if second > 0 else None]
    return {"auc1": historical[0], "auc2": historical[1], "auc3": historical[2],
            "auc4": historical[3], "auc5": historical[4],
            "auc5_unrounded": raw[2] / raw[1] if raw[1] > 0 else None,
            "auc5_defined": second > 0, "raw_auc123": raw}
