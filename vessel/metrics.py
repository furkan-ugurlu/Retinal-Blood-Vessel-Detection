"""Metrics computed only on pixels inside the field of view."""
import numpy as np
from sklearn.metrics import roc_auc_score


def scores(truth, predicted, probability, fov):
    t, p = truth[fov].astype(bool), predicted[fov].astype(bool)
    tp, fp = np.sum(t & p), np.sum(~t & p)
    fn, tn = np.sum(t & ~p), np.sum(~t & ~p)

    def ratio(a, b):
        return float(a / b) if b else 0.0

    return {"Dice": ratio(2 * tp, 2 * tp + fp + fn),
            "Sensitivity": ratio(tp, tp + fn),
            "Specificity": ratio(tn, tn + fp),
            "Precision": ratio(tp, tp + fp),
            "Accuracy": ratio(tp + tn, t.size),
            "AUC": float(roc_auc_score(t, probability[fov]))}


def best_threshold(probabilities, samples):
    """Threshold with the highest mean Dice. Use validation images only, never test images."""
    def mean_dice(threshold):
        values = []
        for probability, sample in zip(probabilities, samples):
            t, p = sample.truth[sample.fov], probability[sample.fov] > threshold
            values.append(2 * np.sum(t & p) / max(np.sum(t) + np.sum(p), 1))
        return np.mean(values)

    return float(max(np.arange(0.05, 0.96, 0.05), key=mean_dice))
