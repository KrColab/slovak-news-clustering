"""Celý experiment pre jeden dataset: uv run python -m src.run --dataset sme

Postup: dáta → predspracovanie → reprezentácie (TF-IDF + SVD, embeddingy) → KMeans a UMAP + HDBSCAN
→ popis zhlukov → metriky, stabilita, nové dokumenty → grafy → MLflow a tabuľky v outputs/<dataset>/.
"""
from __future__ import annotations

import argparse
import json
import time

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import cluster, describe, embed, evaluate, preprocess, viz
from src.config import ROOT, load_config
from src.data import dataset_stats, load_dataset


def fit_method(kind: str, X: np.ndarray, cfg: dict, seed: int, k: int | None = None, **overrides):
    """Natrénuje jednu metódu a vráti (labels, modely, čas v s)."""
    t0 = time.perf_counter()
    if kind == "kmeans":
        km = cluster.fit_kmeans(X, k, cfg, seed)
        return km.labels_, {"kmeans": km}, time.perf_counter() - t0
    reducer, clusterer = cluster.fit_umap_hdbscan(X, cfg, seed, **overrides)
    return clusterer.labels_, {"umap": reducer, "hdbscan": clusterer}, time.perf_counter() - t0


def predict_method(kind: str, models: dict, X_new: np.ndarray) -> np.ndarray:
    if kind == "kmeans":
        return models["kmeans"].predict(X_new)
    labels, _ = cluster.predict_new(X_new, models["umap"], models["hdbscan"])
    return labels


def stability(kind: str, X: np.ndarray, y, cfg: dict, k: int | None, **overrides) -> tuple[dict, pd.DataFrame]:
    runs, rows = [], []
    for s in cfg["evaluation"]["seeds"]:
        labels, _, _ = fit_method(kind, X, cfg, s, k, **overrides)
        runs.append(labels)
        ext = evaluate.external(y, labels)
        rows += [{"seed": s, "metrika": "ARI voči kategóriám", "hodnota": ext["ari"]},
                 {"seed": s, "metrika": "V-measure", "hodnota": ext["v_measure"]}]
    pair = evaluate.pairwise_ari(runs)
    rows += [{"seed": None, "metrika": "ARI medzi seedmi", "hodnota": v} for v in pair]
    vm = [r["hodnota"] for r in rows if r["metrika"] == "V-measure"]
    return ({"stability_pairwise_ari_mean": float(np.mean(pair)),
             "stability_pairwise_ari_std": float(np.std(pair)),
             "v_measure_seeds_mean": float(np.mean(vm)), "v_measure_seeds_std": float(np.std(vm))},
            pd.DataFrame(rows))


def holdout(kind: str, X: np.ndarray, y, cfg: dict, k: int | None,
            tfidf_texts: list[str] | None = None, **overrides) -> dict:
    """Simulácia produkcie: natrénuj na 80 %, zvyšných 20 % priraď bez pretrénovania."""
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=cfg["evaluation"]["holdout"], random_state=cfg["seed"],
                              stratify=y)
    if tfidf_texts is not None:
        vec, lsa, _, X_tr = embed.tfidf_lsa([tfidf_texts[i] for i in tr], cfg, cfg["seed"])
        X_te = lsa.transform(vec.transform([tfidf_texts[i] for i in te]))
    else:
        X_tr, X_te = X[tr], X[te]
    _, models, _ = fit_method(kind, X_tr, cfg, cfg["seed"], k, **overrides)
    pred = predict_method(kind, models, X_te)
    y_te = np.asarray(y)[te]
    assigned = pred != -1
    res = {"holdout_assigned_share": float(assigned.mean()),
           "holdout_ari": evaluate.external(y_te, pred)["ari"],
           "holdout_v_measure": evaluate.external(y_te, pred)["v_measure"]}
    if (~assigned).any() and assigned.any():
        res["holdout_ari_no_noise"] = evaluate.external(y_te[assigned], pred[assigned])["ari"]
    return res


def sensitivity(X: np.ndarray, y, cfg: dict) -> pd.DataFrame:
    """Zmena n_neighbors, min_cluster_size a cluster_selection_method. UMAP sa počíta raz pre každé n_neighbors."""
    rows = []
    sens = cfg["evaluation"]["sensitivity"]
    for nn in sens["n_neighbors"]:
        U = cluster.fit_umap(X, cfg, cfg["seed"], n_neighbors=nn).embedding_
        for method in sens["cluster_selection_method"]:
            for mcs in sens["min_cluster_size"]:
                h_cfg = {**cfg, "hdbscan": {**cfg["hdbscan"], "cluster_selection_method": method}}
                labels = cluster.fit_hdbscan(U, h_cfg, mcs).labels_
                m = evaluate.evaluate_labels(y, labels, X, cfg["seed"])
                rows.append({"n_neighbors": nn, "selection": method, "min_cluster_size": mcs,
                             "n_clusters": m["n_clusters"], "noise_share": m["noise_share"],
                             "v_measure": m["v_measure"], "ari": m["ari"],
                             "v_measure_no_noise": m.get("v_measure_no_noise", m["v_measure"]),
                             "ari_no_noise": m.get("ari_no_noise", m["ari"])})
    return pd.DataFrame(rows)


def prefix_ablation(texts: list[str], y, k: int, cfg: dict) -> pd.DataFrame:
    rows = []
    for mk in cfg["prefix_ablation"]:
        E, _ = embed.embed(texts, mk, cfg)
        vms = [evaluate.external(y, cluster.fit_kmeans(E, k, cfg, s).labels_)["v_measure"]
               for s in cfg["evaluation"]["seeds"]]
        rows.append({"model": mk, "prefix": repr(cfg["embedding_models"][mk]["prefix"]),
                     "v_measure_mean": float(np.mean(vms)), "v_measure_std": float(np.std(vms))})
    return pd.DataFrame(rows)


def run(dataset: str, cfg: dict, models: list[str]) -> pd.DataFrame:
    seed = cfg["seed"]
    out = cfg["paths"]["outputs"] / dataset
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Dáta a predspracovanie
    df_raw = load_dataset(dataset, cfg)
    df, prep_report = preprocess.clean_common(df_raw, cfg)
    lang = cfg["datasets"][dataset]["language"]
    texts, titles, y = df["text"].tolist(), df["title"].tolist(), df["label"].to_numpy()
    tfidf_texts = preprocess.for_tfidf(texts, lang, cfg)
    emb_texts = preprocess.for_embedding(texts, cfg)
    stats = dataset_stats(df)
    k_true = stats["n_categories"]
    i_ex = int(np.argmax([len(t) for t in texts[:50]]))
    info = {"dataset": dataset, "stats": stats, "preprocess": prep_report,
            "license": cfg["datasets"][dataset]["license"],
            "example": {"raw": texts[i_ex], "tfidf": tfidf_texts[i_ex], "embedding": emb_texts[i_ex]}}

    # 2. Reprezentácie
    t0 = time.perf_counter()
    _, _, _, Z = embed.tfidf_lsa(tfidf_texts, cfg, seed)
    reps = {"tfidf": (Z, time.perf_counter() - t0)}
    for mk in models:
        reps[mk] = embed.embed(emb_texts, mk, cfg)

    # 2D UMAP iba na vizualizáciu, samostatný beh
    xy = {r: cluster.fit_umap(X, cfg, seed, n_components=2, min_dist=0.1).embedding_ for r, (X, _) in reps.items()}

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(f"zhlukovanie-{dataset}")
    results, stab_frames, cluster_tables, intruder_sheets = [], [], {}, {}

    with mlflow.start_run(run_name=f"{dataset}-{time.strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_params({"dataset": dataset, "n_docs": stats["n_docs"], "seed": seed})
        mlflow.log_dict(cfg_serializable(cfg), "config.json")

        for rep, (X, rep_sec) in reps.items():
            curve = cluster.silhouette_curve(X, cfg, seed)
            k_sil = cluster.best_k(curve)
            viz.save(
                viz.silhouette_line(curve, cfg, f"Silhouette pre KMeans · {rep}"),
                fig_dir,
                f"silhouette_{rep}",
                cfg,
            )

            variants = [
                ("kmeans", k_true, f"{rep} + KMeans (k={k_true}, známe)", {}, f"{rep}_kmeans_k{k_true}"),
                ("kmeans", k_sil, f"{rep} + KMeans (k={k_sil}, silhouette)", {}, f"{rep}_kmeans_k{k_sil}"),
            ]
            if rep != "tfidf":
                variants.extend([
                    ("hdbscan", None, f"{rep} + UMAP + HDBSCAN (eom)", {"cluster_selection_method": "eom"},
                     f"{rep}_hdbscan_eom"),
                    ("hdbscan", None, f"{rep} + UMAP + HDBSCAN (leaf)", {"cluster_selection_method": "leaf"},
                     f"{rep}_hdbscan_leaf"),
                ])

            for kind, k, name, overrides, slug in variants:
                print(f"→ {name}", flush=True)
                labels, fitted, sec = fit_method(kind, X, cfg, seed, k, **overrides)
                m = {"method": name, "representation": rep, "algorithm": kind, "k": k,
                     "seconds_representation": rep_sec, "seconds_clustering": sec}
                m.update(evaluate.evaluate_labels(y, labels, X, seed))
                st, st_df = stability(kind, X, y, cfg, k, **overrides)
                m.update(st)
                stab_frames.append(st_df.assign(metóda=name))
                m.update(holdout(kind, X, y, cfg, k, tfidf_texts=tfidf_texts if rep == "tfidf" else None, **overrides))
                results.append(m)
                cluster.save_models(cfg["paths"]["models"] / dataset / f"{slug}.joblib", **fitted)

                desc = describe.describe_clusters(labels, y, tfidf_texts, titles, X, cfg)
                cluster_tables[name] = desc
                desc.to_csv(out / f"clusters_{slug}.csv", index=False)
                sheet, key = describe.intruder_test(desc, seed)
                intruder_sheets[slug] = (sheet, key)
                words = {r.cluster: r.top_words.split(", ") for r in desc.itertuples() if r.cluster != -1}

                figs = {
                    f"mapa_{slug}": viz.umap_map(xy[rep], labels, titles, y, cfg, f"2D UMAP mapa · {name}"),
                    f"slova_{slug}": viz.top_words(words, cfg, f"Top slová (c-TF-IDF) · {name}"),
                    f"velkosti_{slug}": viz.cluster_sizes(labels, cfg, f"Veľkosti zhlukov · {name}"),
                    f"heatmapa_{slug}": viz.confusion_heatmap(labels, y, cfg, f"Zhluky × kategórie · {name}"),
                }
                with mlflow.start_run(run_name=name, nested=True):
                    mlflow.log_params({"representation": rep, "algorithm": kind, "k": k,
                                       **({"umap": json.dumps(cfg["umap"]),
                                           "hdbscan": json.dumps({**cfg["hdbscan"], **overrides})}
                                          if kind == "hdbscan" else {})})
                    mlflow.log_metrics({kk: float(v) for kk, v in m.items()
                                        if isinstance(v, (int, float)) and v is not None and kk != "k"})
                    for fname, fig in figs.items():
                        mlflow.log_artifact(str(viz.save(fig, fig_dir, fname, cfg)), "figures")
                    mlflow.log_artifact(str(out / f"clusters_{slug}.csv"))

        stab = pd.concat(stab_frames)
        viz.save(viz.stability_box(stab, cfg, "Stabilita naprieč 10 seedmi"), fig_dir, "stabilita", cfg)
        stab.to_csv(out / "stability.csv", index=False)

        sens_model = cfg["sensitivity_model"]
        sens = sensitivity(reps[sens_model][0], y, cfg) if sens_model in reps else pd.DataFrame()
        sens.to_csv(out / "sensitivity.csv", index=False)
        abl = prefix_ablation(emb_texts, y, k_true, cfg)
        abl.to_csv(out / "prefix_ablation.csv", index=False)

        metrics = pd.DataFrame(results)
        metrics.to_csv(out / "metrics.csv", index=False)
        (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "intruder").mkdir(exist_ok=True)
        for slug, (sheet, key) in intruder_sheets.items():
            sheet.to_csv(out / "intruder" / f"{slug}_hodnotitel.csv", index=False)
            key.to_csv(out / "intruder" / f"{slug}_kluc.csv", index=False)
        write_tables(out, info, metrics, cluster_tables, sens, abl)
        for f in ["metrics.csv", "sensitivity.csv", "prefix_ablation.csv", "report_tables.md"]:
            mlflow.log_artifact(str(out / f))
    return metrics


def cfg_serializable(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg, default=str))


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.1%}" if pct else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_tables(out, info, metrics: pd.DataFrame, cluster_tables: dict, sens: pd.DataFrame, abl: pd.DataFrame):
    s, p = info["stats"], info["preprocess"]
    L = [f"# Výsledky · {info['dataset']}", "", "## Dáta (Sekcia 3)", "",
         "| Vlastnosť | Hodnota |", "|---|---|",
         f"| Počet dokumentov | {s['n_docs']} |", f"| Počet skutočných kategórií | {s['n_categories']} |",
         f"| Priemerná dĺžka dokumentu (slová) | {s['mean_words']} |",
         f"| Medián dĺžky dokumentu (slová) | {s['median_words']:.0f} |",
         f"| Zdroj a licencia | {info['license']} |", "",
         "Rozdelenie kategórií: " + ", ".join(f"{k} {v}" for k, v in s["category_counts"].items()), "",
         "## Predspracovanie (Sekcia 3)", "",
         (
             f"Pred: {p['n_before']}, prázdne: {p['removed_empty']}, krátke: {p['removed_short']}, "
             f"duplicitné: {p['removed_duplicates']}, po: {p['n_after']}."
         ), "",
         f"- Pôvodný: {info['example']['raw'][:400]}",
         f"- TF-IDF vetva: {info['example']['tfidf'][:400]}",
         f"- Embeddingová vetva: {info['example']['embedding'][:400]}", "",
         "## Vyhodnotenie (Sekcia 4)", ""]
    rows = [("Počet zhlukov", "n_clusters", False), ("Podiel šumu", "noise_share", True),
            ("V-measure", "v_measure", False), ("V-measure bez šumu", "v_measure_no_noise", False),
            ("Homogeneity", "homogeneity", False), ("Homogeneity bez šumu", "homogeneity_no_noise", False),
            ("Completeness", "completeness", False), ("Completeness bez šumu", "completeness_no_noise", False),
            ("ARI", "ari", False), ("ARI bez šumu", "ari_no_noise", False),
            ("Silhouette (kosínus, vlastný priestor)", "silhouette_cos", False),
            ("Davies-Bouldin (vlastný priestor)", "davies_bouldin", False),
            ("V-measure, priemer 10 seedov", "v_measure_seeds_mean", False),
            ("Stabilita: priemerné ARI medzi seedmi", "stability_pairwise_ari_mean", False),
            ("Nové dokumenty: podiel priradených", "holdout_assigned_share", True),
            ("Nové dokumenty: ARI", "holdout_ari", False),
            ("Čas reprezentácie (s)", "seconds_representation", False),
            ("Čas zhlukovania (s)", "seconds_clustering", False)]
    L += ["| Metrika | " + " | ".join(metrics["method"]) + " |", "|---" * (len(metrics) + 1) + "|"]
    for label, col, pct in rows:
        vals = metrics[col] if col in metrics else [None] * len(metrics)
        L.append(f"| {label} | " + " | ".join(_fmt(v, pct) for v in vals) + " |")
    L += ["", "## Popis zhlukov (Sekcia 4)", ""]
    for name, d in cluster_tables.items():
        L += [
            f"### {name}",
            "",
            "| Zhluk | Veľkosť | Top slová | Názov | Dominantná kategória |",
            "|---|---|---|---|---|",
        ]
        L += [f"| {r.cluster} | {r.size} | {r.top_words} | {r.name or '[doplniť]'} | {r.dominant_category} |"
              for r in d.itertuples()]
        L.append("")
    if len(sens):
        L += ["## Citlivosť UMAP + HDBSCAN (Sekcia 4)", "", sens.to_markdown(index=False, floatfmt=".3f"), ""]
    L += ["## Prefix embeddingového modelu (Sekcia 4)", "", abl.to_markdown(index=False, floatfmt=".4f"), ""]
    (out / "report_tables.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sme", "20ng"])
    ap.add_argument("--models", nargs="*", help="embeddingové modely (predvolene main_models z configu)")
    args = ap.parse_args()
    cfg = load_config()
    metrics = run(args.dataset, cfg, args.models or cfg["main_models"])
    print(metrics[["method", "n_clusters", "noise_share", "v_measure", "ari"]].to_string())


if __name__ == "__main__":
    main()
