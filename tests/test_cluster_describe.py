import numpy as np
from sklearn.preprocessing import normalize

from src.cluster import best_k, fit_kmeans, silhouette_curve
from src.describe import ctfidf, describe_clusters, intruder_test, llm_name, representative_docs


def _make_synthetic_clusters():
    rng = np.random.default_rng(7)
    centers = np.eye(3, 6)
    X = np.vstack([c + rng.normal(scale=0.05, size=(12, 6)) for c in centers])
    X = normalize(X)
    y_true = np.array(["sport"] * 12 + ["ekonomika"] * 12 + ["tech"] * 12)
    texts = (
        ["liga zápas gól hráč tím"] * 12
        + ["banka percent ekonomika rast cena"] * 12
        + ["vesmír planéta sonda vedec internet"] * 12
    )
    titles = [f"Title {i}" for i in range(36)]
    return X, y_true, texts, titles


def test_kmeans_and_silhouette_curve():
    X, _, _, _ = _make_synthetic_clusters()
    cfg = {"kmeans": {"k_min": 2, "k_max": 5, "n_init": 5, "silhouette_sample": 100}}

    curve = silhouette_curve(X, cfg, seed=42)
    assert [row["k"] for row in curve] == [2, 3, 4, 5]
    assert best_k(curve) == 3

    km = fit_kmeans(X, 3, cfg, seed=42)
    assert len(set(km.labels_)) == 3


def test_ctfidf_and_describe_clusters():
    X, y_true, texts, titles = _make_synthetic_clusters()
    labels = np.array([0] * 12 + [1] * 12 + [2] * 12)
    labels[-1] = -1  # verify noise cluster (-1) handling

    words = ctfidf(texts, labels, top_n=4)
    assert set(words.keys()) == {0, 1, 2}
    assert "liga" in words[0] or "gól" in words[0]
    assert "banka" in words[1] or "ekonomika" in words[1]

    reps = representative_docs(X, labels, n=2)
    assert len(reps[0]) == 2
    assert all(0 <= idx < 12 for idx in reps[0])

    cfg = {"describe": {"top_n_words": 5, "n_representative": 2}}
    desc = describe_clusters(labels, y_true, texts, titles, X, cfg)
    assert desc["cluster"].tolist() == [0, 1, 2, -1]
    assert desc.loc[desc["cluster"] == -1, "top_words"].iloc[0] == "—"

    # Optional LLM naming hook
    assert llm_name(["liga"], ["Title 0"]) is None
    desc_named = describe_clusters(
        labels,
        y_true,
        texts,
        titles,
        X,
        cfg,
        namer=lambda ws, _ex: f"Topic: {ws[0]}",
    )
    assert desc_named.loc[desc_named["cluster"] == 0, "name"].iloc[0].startswith("Topic: ")

    sheet, key = intruder_test(desc, seed=42, n_words=3)
    assert len(sheet) == 3
    assert len(key) == 3
    for s_row, k_row in zip(sheet.itertuples(), key.itertuples(), strict=True):
        shown_words = s_row.words.split(", ")
        assert len(shown_words) == 4
        assert k_row.intruder in shown_words
