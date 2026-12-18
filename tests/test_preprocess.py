from pathlib import Path

import pandas as pd

from src.preprocess import clean_common, for_embedding, for_tfidf


def test_clean_common_removes_empty_short_and_duplicates():
    cfg = {"preprocess": {"min_words": 3}}
    df = pd.DataFrame({
        "text": [
            "   Prvý   článok   o ekonomike  ",
            "",
            "Krátky text",
            "Prvý článok o ekonomike",
            "Druhý článok o športe a futbale",
        ],
        "title": ["Prvý  titulok", "Prázdny", "Krátky", "Duplikát", "Druhý titulok"],
        "label": ["ekonomika", "svet", "domov", "ekonomika", "sport"],
    })

    cleaned, report = clean_common(df, cfg)

    assert report == {
        "n_before": 5,
        "removed_empty": 1,
        "removed_short": 1,
        "removed_duplicates": 1,
        "n_after": 2,
    }
    assert cleaned["text"].tolist() == [
        "Prvý článok o ekonomike",
        "Druhý článok o športe a futbale",
    ]
    assert cleaned["title"].tolist() == ["Prvý titulok", "Druhý titulok"]


def test_for_embedding_truncates_natural_text():
    cfg = {"preprocess": {"embed_max_chars": 10}}
    texts = ["Krátky", "Tento text je určite dlhší ako limit"]
    out = for_embedding(texts, cfg)
    assert out == ["Krátky", "Tento text"]


def test_for_tfidf_english_and_caching(tmp_path: Path):
    cfg = {"paths": {"processed": tmp_path}}
    texts = ["The Government announced 5 new economic reforms in 2026!", "Football team wins match 3-1"]

    out1 = for_tfidf(texts, "en", cfg)
    assert out1 == ["government announced new economic reforms", "football team wins match"]

    parquet_files = list(tmp_path.glob("tfidf_en_*.parquet"))
    assert len(parquet_files) == 1

    # Second call reads from the parquet cache
    out2 = for_tfidf(texts, "en", cfg)
    assert out2 == out1
