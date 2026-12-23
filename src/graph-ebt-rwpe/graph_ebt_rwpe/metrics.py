"""Micro edge metrics and graph-macro Hits@K."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def link_metrics(logits, targets, masks, k=5, *, threshold=0.0):
    y = targets[masks].astype(int)
    s = logits[masks]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, s >= 0, average="binary", zero_division=0
    )
    hits = []
    oracle_recovered = identical = 0
    for scores, labels, mask in zip(logits, targets, masks, strict=True):
        labels, scores = labels[mask], scores[mask]
        identical += int(not (scores >= 0).any())
        if labels.any():
            rank = np.argsort(-scores, kind="stable")
            hits.append(float(labels[rank[:k]].any()))
            oracle_recovered += int(labels[rank[: int(labels.sum())]].sum())
    calibrated = precision_recall_fscore_support(
        y, s >= threshold, average="binary", zero_division=0
    )
    oracle_recall = oracle_recovered / int(y.sum()) if y.any() else None
    result = {
        "bce": float(np.mean(np.logaddexp(0, s) - y * s)),
        "validation_logit_threshold": threshold,
        "validation_threshold_precision": float(calibrated[0]),
        "validation_threshold_recall": float(calibrated[1]),
        "validation_threshold_f1": float(calibrated[2]),
        "context_identical_percent": 100 * identical / len(logits),
        "oracle_topk_recovered": oracle_recovered,
        "oracle_topk_recall": oracle_recall,
        "oracle_topk_recall_micro": oracle_recall,
        "roc_auc": float(roc_auc_score(y, s)) if np.unique(y).size == 2 else None,
        "average_precision": float(average_precision_score(y, s)) if y.any() else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        f"hits@{k}": float(np.mean(hits)) if hits else None,
        "hits_graph_count": len(hits),
        "pair_count": len(y),
        "positive_count": int(y.sum()),
        "negative_count": int((y == 0).sum()),
        "recovered_edges": int(((s >= 0) & (y == 1)).sum()),
        "false_positives": int(((s >= 0) & (y == 0)).sum()),
    }
    probabilities = np.exp(-np.logaddexp(0, -s))
    for label, name in ((1, "positive"), (0, "negative")):
        selected = y == label
        group = s[selected]
        result[f"{name}_probability"] = (
            float(probabilities[selected].mean()) if len(group) else None
        )
        result[f"{name}_logit_mean"] = float(group.mean()) if len(group) else None
        for q in (10, 50, 90):
            result[f"{name}_logit_p{q}"] = float(np.percentile(group, q)) if len(group) else None
    return result
