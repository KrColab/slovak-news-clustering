import numpy as np
import pytest

from src.evaluate import evaluate_labels, external, pairwise_ari


def test_external_metrics_perfect_clustering():
    y_true = np.array(["a", "a", "b", "b", "c", "c"])
    y_pred = np.array([1, 1, 2, 2, 0, 0])
    res = external(y_true, y_pred)
    assert res["v_measure"] == pytest.approx(1.0)
    assert res["homogeneity"] == pytest.approx(1.0)
    assert res["completeness"] == pytest.approx(1.0)
    assert res["ari"] == pytest.approx(1.0)


def test_evaluate_labels_without_noise():
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=[5.0, 0.0], scale=0.1, size=(10, 2)),
        rng.normal(loc=[0.0, 5.0], scale=0.1, size=(10, 2)),
    ])
    y_true = np.array(["ekonomika"] * 10 + ["sport"] * 10)
    y_pred = np.array([0] * 10 + [1] * 10)

    res = evaluate_labels(y_true, y_pred, X, seed=42)
    assert res["n_clusters"] == 2
    assert res["noise_share"] == pytest.approx(0.0)
    assert res["v_measure"] == pytest.approx(1.0)
    assert "v_measure_no_noise" not in res
    assert res["silhouette_cos"] > 0.9
    assert res["davies_bouldin"] < 0.2


def test_evaluate_labels_with_noise():
    X = np.array([
        [1.0, 0.0],
        [1.1, 0.1],
        [0.0, 1.0],
        [0.1, 1.1],
        [5.0, 5.0],
    ])
    y_true = np.array(["a", "a", "b", "b", "b"])
    y_pred = np.array([0, 0, 1, 1, -1])

    res = evaluate_labels(y_true, y_pred, X, seed=42)
    assert res["n_clusters"] == 2
    assert res["noise_share"] == pytest.approx(0.2)
    assert res["v_measure_no_noise"] == pytest.approx(1.0)
    assert res["ari_no_noise"] == pytest.approx(1.0)
    assert res["v_measure"] < 1.0


def test_pairwise_ari():
    r1 = np.array([0, 0, 1, 1])
    r2 = np.array([1, 1, 0, 0])
    r3 = np.array([0, 1, 0, 1])
    scores = pairwise_ari([r1, r2, r3])
    assert len(scores) == 3
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] < 0.1
