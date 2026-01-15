from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import numpy as np


class ModelEvaluator:
    """
    Robust evaluator for binary hallucination detection

    Label convention:
        1 = Hallucination
        0 = Factual
    """

    def __init__(self):
        pass

    def evaluate(self, y_true, y_pred):
        """
        Compute evaluation metrics safely.

        Args:
            y_true: ground truth labels
            y_pred: predicted labels

        Returns:
            dict of metrics (paper + UI ready)
        """
        y_true = np.array(y_true, dtype=int)
        y_pred = np.array(y_pred, dtype=int)

        # ------------------------------
        # Core metrics (safe)
        # ------------------------------
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        # ------------------------------
        # Confusion matrix (force 2x2)
        # ------------------------------
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            # Absolute safety fallback (should never happen)
            tn = fp = fn = tp = 0

        # ------------------------------
        # Derived metrics (research-grade)
        # ------------------------------
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "specificity": float(specificity),
            "false_positive_rate": float(false_positive_rate),
            "false_negative_rate": float(false_negative_rate),
            "confusion_matrix": {
                "true_positives": int(tp),
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
            },
        }

    def compare_with_baseline(self, baseline_metrics, new_metrics):
        """
        Percentage improvement over baseline metrics.
        Safe against divide-by-zero.

        Returns:
            dict of % improvements
        """
        improvements = {}

        for key in ["accuracy", "precision", "recall", "f1_score"]:
            base = baseline_metrics.get(key)
            new = new_metrics.get(key)

            if base is None or new is None or base == 0:
                improvements[key] = None
            else:
                improvements[key] = round(((new - base) / base) * 100, 2)

        return improvements
