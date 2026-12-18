"""Metriky: externé (V-measure, NMI, ARI), interné (silhouette), šum, stabilita naprieč seedmi."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    silhouette_score,
    v_measure_score,
)


def external(y_true, y_pred) -> dict:
    return {"v_measure": float(v_measure_score(y_true, y_pred)),
            "homogeneity": float(homogeneity_score(y_true, y_pred)),
            "completeness": float(completeness_score(y_true, y_pred)),
            "ari": float(adjusted_rand_score(y_true, y_pred))}


def evaluate_labels(y_true, y_pred, X_space: np.ndarray, seed: int, sample: int = 4000) -> dict:
    """Pri HDBSCAN dve verzie: šum ako samostatný zhluk (všetky dokumenty) a iba dokumenty mimo šumu."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    noise = y_pred == -1
    res = {"n_clusters": len(set(y_pred[~noise])), "noise_share": float(noise.mean())}
    res.update(external(y_true, y_pred))
    if noise.any():
        res.update({f"{k}_no_noise": v for k, v in external(y_true[~noise], y_pred[~noise]).items()})
    mask = ~noise
    if len(set(y_pred[mask])) > 1:
        res["silhouette_cos"] = float(silhouette_score(
            X_space[mask], y_pred[mask], metric="cosine",
            sample_size=min(sample, int(mask.sum())), random_state=seed))
        res["davies_bouldin"] = float(davies_bouldin_score(X_space[mask], y_pred[mask]))
    return res


def pairwise_ari(label_runs: list[np.ndarray]) -> list[float]:
    """Stabilita: ARI medzi všetkými pármi behov s rôznymi seedmi."""
    return [adjusted_rand_score(a, b) for a, b in combinations(label_runs, 2)]
