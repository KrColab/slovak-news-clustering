"""Všetky Plotly grafy. Jedna šablóna a pevná paleta zhlukov, šum vždy sivou."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def cluster_colors(labels, cfg: dict) -> dict[str, str]:
    pal = cfg["viz"]["palette"]
    return {str(lab): (cfg["viz"]["noise_color"] if lab == -1 else pal[int(lab) % len(pal)])
            for lab in sorted(set(labels))}


def _order(labels) -> list[str]:
    return [str(lab) for lab in sorted(set(labels), key=lambda v: (v == -1, v))]


def umap_map(xy: np.ndarray, labels, titles, true_labels, cfg: dict, title: str) -> go.Figure:
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "zhluk": [str(lab) for lab in labels],
                       "titulok": titles, "kategória": true_labels})
    fig = px.scatter(df, x="x", y="y", color="zhluk", hover_data=["titulok", "kategória"],
                     color_discrete_map=cluster_colors(labels, cfg),
                     category_orders={"zhluk": _order(labels)},
                     render_mode="svg", template=cfg["viz"]["template"], title=title)
    fig.update_traces(marker={"size": 3, "opacity": 0.7})
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False}, legend_itemsizing="constant")
    return fig


def top_words(words_scores: dict[int, list[str]], cfg: dict, title: str) -> go.Figure:
    rows = []
    for c, ws in words_scores.items():
        if c == -1:
            continue
        n = len(ws)
        rows += [{"zhluk": str(c), "slovo": w, "poradie": n - i} for i, w in enumerate(ws)]
    df = pd.DataFrame(rows)
    order = [str(c) for c in sorted(k for k in words_scores if k != -1)]
    nrows = max(1, int(np.ceil(len(order) / 4)))
    row_spacing = min(0.03, 0.5 / max(1, nrows - 1)) if nrows > 1 else 0.03
    fig = px.bar(df, x="poradie", y="slovo", color="zhluk", facet_col="zhluk", facet_col_wrap=4,
                 orientation="h", color_discrete_map=cluster_colors(list(words_scores), cfg),
                 category_orders={"zhluk": order}, template=cfg["viz"]["template"], title=title,
                 facet_row_spacing=row_spacing, facet_col_spacing=0.15,
                 width=1100, height=max(400, 260 * nrows))
    fig.update_yaxes(matches=None, showticklabels=True, title=None)
    fig.update_xaxes(showticklabels=False, title=None)
    fig.update_layout(showlegend=False, margin={"l": 110, "r": 30})
    return fig


def cluster_sizes(labels, cfg: dict, title: str) -> go.Figure:
    s = pd.Series([str(lab) for lab in labels]).value_counts().reindex(_order(labels)).reset_index()
    s.columns = ["zhluk", "počet"]
    return px.bar(s, x="zhluk", y="počet", color="zhluk", color_discrete_map=cluster_colors(labels, cfg),
                  template=cfg["viz"]["template"], title=title).update_layout(showlegend=False)


def confusion_heatmap(labels, true_labels, cfg: dict, title: str) -> go.Figure:
    ct = pd.crosstab(pd.Series([str(lab) for lab in labels], name="zhluk"),
                     pd.Series(true_labels, name="kategória")).reindex(_order(labels))
    return px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                     template=cfg["viz"]["template"], title=title,
                     height=max(400, 28 * len(ct) + 200))


def silhouette_line(curve: list[dict], cfg: dict, title: str) -> go.Figure:
    return px.line(pd.DataFrame(curve), x="k", y="silhouette", markers=True,
                   template=cfg["viz"]["template"], title=title)


def stability_box(df: pd.DataFrame, cfg: dict, title: str) -> go.Figure:
    """df: stĺpce metóda, metrika, hodnota (jeden riadok na seed alebo pár seedov)."""
    return px.box(df, x="metóda", y="hodnota", color="metrika", points="all",
                  template=cfg["viz"]["template"], title=title)


def save(fig: go.Figure, out_dir: Path, name: str, cfg: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    html = out_dir / f"{name}.html"
    fig.write_html(html, include_plotlyjs="cdn")
    if cfg["viz"]["export_pdf"]:
        fig.write_image(out_dir / f"{name}.pdf")
        fig.write_image(out_dir / f"{name}.png", scale=2)
    return html
