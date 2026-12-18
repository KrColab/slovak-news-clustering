"""Popis zhlukov: c-TF-IDF kľúčové slová, reprezentatívne dokumenty, dominantná kategória, názov."""
from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

_DESC_STOPWORDS = sorted({
    "mať", "byť", "môcť", "chcieť", "ísť", "stať", "prísť", "dať", "musieť",
    "vedieť", "hovoriť", "tvrdiť", "dostať", "začať", "urobiť", "vyhlásiť",
    "rok", "nový", "ďalší", "prvý", "veľký", "dobrý", "posledný", "minulý",
    "celý", "iný", "svoj", "jeden", "dva", "tri", "bývalý",
})


def ctfidf(tfidf_texts: list[str], labels: np.ndarray, top_n: int) -> dict[int, list[str]]:
    """Class-based TF-IDF (Grootendorst, 2022): dokumenty zhluku sa spoja do jedného,
    váha slova = tf v zhluku × log(1 + priemerný počet slov na zhluk / frekvencia slova vo všetkých zhlukoch).
    Šum (-1) sa pred výpočtom odfiltruje, aby neskresľoval váhy reálnych zhlukov."""
    df = pd.DataFrame({"text": tfidf_texts, "label": labels})
    df = df[df["label"] != -1]
    if df.empty:
        return {}
    joined = df.groupby("label")["text"].apply(" ".join)
    cv = CountVectorizer(min_df=1, ngram_range=(1, 2), stop_words=_DESC_STOPWORDS)
    try:
        tf = cv.fit_transform(joined.values)
    except ValueError:
        cv = CountVectorizer(min_df=1, ngram_range=(1, 2))
        tf = cv.fit_transform(joined.values)
    words = np.asarray(cv.get_feature_names_out())
    f_t = np.asarray(tf.sum(axis=0)).ravel()
    avg = tf.sum() / tf.shape[0]
    idf = np.log(1 + avg / f_t)
    W = normalize(tf, norm="l1", axis=1).multiply(idf).tocsr()
    out = {}
    for i, lab in enumerate(joined.index):
        row = W.getrow(i).toarray().ravel()
        out[int(lab)] = words[np.argsort(-row)[:top_n]].tolist()
    return out


def representative_docs(X: np.ndarray, labels: np.ndarray, n: int) -> dict[int, list[int]]:
    """Indexy n dokumentov najbližších k stredu zhluku (kosínus na normalizovaných vektoroch)."""
    out = {}
    for lab in sorted(set(labels) - {-1}):
        idx = np.where(labels == lab)[0]
        c = X[idx].mean(axis=0)
        c /= np.linalg.norm(c) + 1e-12
        out[int(lab)] = idx[np.argsort(-(X[idx] @ c))[:n]].tolist()
    return out


def llm_name(
    top_words: list[str],
    examples: list[str],
    namer: Callable[[list[str], list[str]], str | None] | None = None,
) -> str | None:
    """Voliteľný rozširujúci hook na automatické pomenovanie zhluku (napr. cez LLM API)."""
    if namer is None:
        return None
    return namer(top_words, examples)


def describe_clusters(
    labels: np.ndarray,
    y_true,
    tfidf_texts: list[str],
    titles: list[str],
    X: np.ndarray,
    cfg: dict,
    namer: Callable[[list[str], list[str]], str | None] | None = None,
) -> pd.DataFrame:
    d = cfg["describe"]
    words = ctfidf(tfidf_texts, labels, d["top_n_words"])
    reps = representative_docs(X, labels, d["n_representative"])
    ct = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(np.asarray(y_true), name="label"))
    rows = []
    for lab in sorted(set(labels), key=lambda v: (v == -1, v)):
        size = int((labels == lab).sum())
        dom = ct.loc[lab].idxmax()
        rep_titles = [titles[i] for i in reps.get(int(lab), [])]
        cls_words = words.get(int(lab), [])
        rows.append({
            "cluster": int(lab),
            "size": size,
            "top_words": ", ".join(cls_words) if lab != -1 else "—",
            "name": (llm_name(cls_words, rep_titles, namer=namer) or "") if lab != -1 else "—",
            "dominant_category": f"{dom} ({ct.loc[lab, dom] / size:.0%})",
            "representative_titles": " | ".join(rep_titles),
        })
    return pd.DataFrame(rows)


def intruder_test(desc: pd.DataFrame, seed: int, n_words: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test vniknutého slova (VO3): 5 top slov + 1 top slovo iného zhluku, ktoré v tomto zhluku nie je.
    Vráti hárok pre hodnotiteľov (zamiešané slová) a kľúč so správnymi odpoveďami."""
    rng = random.Random(seed)
    d = desc[desc["cluster"] != -1]
    lists = {r.cluster: r.top_words.split(", ") for r in d.itertuples()}
    sheet, key = [], []
    for c, ws in lists.items():
        others = [w for oc, ow in lists.items() if oc != c for w in ow[:3] if w not in ws]
        if not others:
            continue
        intruder = rng.choice(others)
        shown = ws[:n_words] + [intruder]
        rng.shuffle(shown)
        sheet.append({"cluster": c, "words": ", ".join(shown), "rater_answer": ""})
        key.append({"cluster": c, "intruder": intruder})
    return pd.DataFrame(sheet), pd.DataFrame(key)
