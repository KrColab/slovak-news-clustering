"""Čistenie dokumentov. TF-IDF vetva dostane lemy bez stopwords, embeddingová vetva prirodzený text."""
from __future__ import annotations

import re

import pandas as pd

from src.config import text_hash

_WS = re.compile(r"\s+")
_NON_ALPHA = re.compile(r"[^\w\s]|\d|_")


def clean_common(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Spoločné kroky: normalizácia medzier, vyradenie prázdnych, krátkych a duplicitných dokumentov."""
    df = df.copy()
    df["text"] = df["text"].fillna("").map(lambda t: _WS.sub(" ", t).strip())
    df["title"] = df["title"].fillna("").map(lambda t: _WS.sub(" ", t).strip())
    n0 = len(df)
    df = df[df["text"] != ""]
    n_empty = n0 - len(df)
    df = df[df["text"].str.split().str.len() >= cfg["preprocess"]["min_words"]]
    n_short = n0 - n_empty - len(df)
    df = df.drop_duplicates(subset="text")
    n_dup = n0 - n_empty - n_short - len(df)
    report = {"n_before": n0, "removed_empty": n_empty, "removed_short": n_short,
              "removed_duplicates": n_dup, "n_after": len(df)}
    return df.reset_index(drop=True), report


def for_embedding(texts: list[str], cfg: dict) -> list[str]:
    """Embeddingový model chce prirodzený text, iba orezanie dĺžky."""
    m = cfg["preprocess"]["embed_max_chars"]
    return [t[:m] for t in texts]


def _lemmatize_stanza(texts: list[str], lang: str, cfg: dict) -> list[str]:
    import stanza

    stanza.download(lang, processors="tokenize,pos,lemma", verbose=False)
    nlp = stanza.Pipeline(lang, processors="tokenize,pos,lemma", verbose=False,
                          tokenize_batch_size=cfg["preprocess"]["stanza_batch_size"],
                          pos_batch_size=cfg["preprocess"]["stanza_batch_size"])
    keep = set(cfg["preprocess"]["keep_upos"])
    docs = nlp.bulk_process([stanza.Document([], text=t) for t in texts])
    out = []
    for d in docs:
        lemmas = [w.lemma.lower() for s in d.sentences for w in s.words
                  if w.upos in keep and w.lemma]
        lemmas = [_NON_ALPHA.sub("", lemma) for lemma in lemmas]
        out.append(" ".join(lemma for lemma in lemmas if len(lemma) > 1))
    return out


def _simple_en(texts: list[str]) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    out = []
    for t in texts:
        toks = _NON_ALPHA.sub(" ", t.lower()).split()
        out.append(" ".join(w for w in toks if w not in ENGLISH_STOP_WORDS and len(w) > 1))
    return out


def for_tfidf(texts: list[str], lang: str, cfg: dict) -> list[str]:
    """Malé písmená, bez interpunkcie a čísel, bez stopwords, lematizácia (sk: Stanza). Výsledok sa cachuje."""
    path = cfg["paths"]["processed"] / f"tfidf_{lang}_{text_hash(texts)}.parquet"
    if path.exists():
        return pd.read_parquet(path)["text"].tolist()
    if lang == "sk":
        out = _lemmatize_stanza(texts, lang, cfg)
    else:
        # 20NG je len kontrola pipeline, stačí anglický stopword list bez lematizácie
        out = _simple_en(texts)
    pd.DataFrame({"text": out}).to_parquet(path)
    return out
