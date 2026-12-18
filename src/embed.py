"""Reprezentácia dokumentov: TF-IDF + SVD (LSA) a sentence embeddingy s cache na disku."""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from src.config import text_hash


def tfidf_lsa(texts: list[str], cfg: dict, seed: int):
    """Vráti (vektorizér, LSA pipeline, riedku TF-IDF maticu, husté normalizované LSA vektory)."""
    t = cfg["tfidf"]
    vec = TfidfVectorizer(max_features=t["max_features"], ngram_range=tuple(t["ngram_range"]),
                          min_df=t["min_df"], max_df=t["max_df"], sublinear_tf=True)
    X = vec.fit_transform(texts)
    lsa = make_pipeline(TruncatedSVD(n_components=t["svd_components"], random_state=seed),
                        Normalizer(copy=False))
    Z = lsa.fit_transform(X)
    return vec, lsa, X, Z


def resolve_device(cfg: dict) -> str:
    if cfg["device"] != "auto":
        return cfg["device"]
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(model_key: str, cfg: dict):
    from sentence_transformers import SentenceTransformer

    m = cfg["embedding_models"][model_key]
    model = SentenceTransformer(m["name"], revision=m["revision"], device=resolve_device(cfg))
    model.max_seq_length = m["max_seq_length"]
    return model


def encode(model, texts: list[str], model_key: str, cfg: dict) -> np.ndarray:
    m = cfg["embedding_models"][model_key]
    return model.encode([m["prefix"] + t for t in texts], batch_size=m["batch_size"],
                        normalize_embeddings=True, show_progress_bar=True,
                        convert_to_numpy=True).astype(np.float32)


def embed(texts: list[str], model_key: str, cfg: dict) -> tuple[np.ndarray, float]:
    """Embeddingy normalizované na jednotkovú dĺžku a čas výpočtu v sekundách.
    Cache: <model>_<revízia>_<verzia-dát>.npy, čas v rovnomennom .json."""
    m = cfg["embedding_models"][model_key]
    data_version = text_hash([m["prefix"]] + texts)
    path = cfg["paths"]["embeddings"] / f"{model_key}_{m['revision'][:8]}_{data_version}.npy"
    meta = path.with_suffix(".json")
    if path.exists():
        return np.load(path), json.loads(meta.read_text(encoding="utf-8"))["seconds"]
    t0 = time.perf_counter()
    E = encode(load_model(model_key, cfg), texts, model_key, cfg)
    seconds = time.perf_counter() - t0
    np.save(path, E)
    meta.write_text(
        json.dumps({"model": m["name"], "revision": m["revision"], "prefix": m["prefix"],
                    "n_docs": len(texts), "seconds": seconds}),
        encoding="utf-8",
    )
    return E, seconds
