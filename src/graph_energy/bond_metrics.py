"""Categorical evaluation with explicit unsupported classes."""

import numpy as np
from sklearn.metrics import confusion_matrix


def categorical_metrics(logits, target, mask):
    scores, labels = logits[mask], target[mask]
    predicted = scores.argmax(axis=-1)
    classes = logits.shape[-1]
    matrix = confusion_matrix(labels, predicted, labels=np.arange(classes))
    support, calls = matrix.sum(1), matrix.sum(0)
    diag = matrix.diagonal()

    def ratio(a, b):
        return float(a / b) if b else None

    per_class = [
        {
            "support": int(s),
            "precision": ratio(d, p),
            "recall": ratio(d, s),
            "f1": ratio(2 * d, p + s) if s else None,
        }
        for d, s, p in zip(diag, support, calls, strict=True)
    ]

    def macro(field, start):
        values = [row[field] for row in per_class[start:] if row[field] is not None]
        return float(np.mean(values)) if values else None

    positive = labels > 0
    recovered = positive & (predicted > 0)
    correct = labels == predicted
    return {
        "categorical_ce": float(
            np.mean(np.logaddexp.reduce(scores, axis=-1) - scores[np.arange(len(labels)), labels])
        ),
        "categorical_accuracy": float(correct.mean()),
        "categorical_balanced_accuracy": macro("recall", 0),
        "categorical_balanced_accuracy_bonds": macro("recall", 1),
        "categorical_macro_f1": macro("f1", 0),
        "categorical_macro_f1_bonds": macro("f1", 1),
        "missing_bond_type_accuracy": ratio((correct & positive).sum(), positive.sum()),
        "recovered_bond_type_accuracy": ratio((correct & recovered).sum(), recovered.sum()),
        "exact_categorical_recovery": float(
            np.all((logits.argmax(-1) == target) | ~mask, 1).mean()
        ),
        "classes": per_class,
        "confusion_matrix": matrix.tolist(),
    }
