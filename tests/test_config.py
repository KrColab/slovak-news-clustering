from pathlib import Path

from src.config import ROOT, load_config, text_hash


def test_load_config_structure(tmp_path: Path):
    cfg = load_config(ROOT / "config.yaml")
    assert cfg["seed"] == 42
    assert "sme" in cfg["datasets"]
    assert "20ng" in cfg["datasets"]
    assert cfg["datasets"]["sme"]["hf_id"] == "NaiveNeuron/SMESum"
    assert cfg["datasets"]["sme"]["text_fields"] == ["title", "introduction"]
    for key in ("raw", "processed", "embeddings", "models", "outputs", "mlflow"):
        assert isinstance(cfg["paths"][key], Path)
    assert cfg["kmeans"]["k_min"] < cfg["kmeans"]["k_max"]
    assert cfg["umap"]["n_components"] == 5
    assert cfg["hdbscan"]["min_cluster_size"] == 15


def test_text_hash_deterministic_and_sensitive():
    texts = ["prvá správa", "druhá správa"]
    h1 = text_hash(texts)
    h2 = text_hash(list(texts))
    assert len(h1) == 12
    assert h1 == h2
    assert h1 != text_hash(list(reversed(texts)))
    assert h1 != text_hash(["prvá správa", "iná správa"])
