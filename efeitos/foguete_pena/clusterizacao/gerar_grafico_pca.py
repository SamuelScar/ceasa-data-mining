#!/usr/bin/env python3
"""Gera o gráfico PCA 2D das séries clusterizadas (colorido por cluster)."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_db", type=Path, help="SQLite da clusterização")
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path("resultados/efeitos/foguete_pena/clusterizacao_pca.png"),
        help="arquivo PNG de saída",
    )
    return parser


def main() -> int:
    args = criar_parser().parse_args()
    if not args.input_db.is_file():
        raise SystemExit(f"banco não encontrado: {args.input_db}")

    con = sqlite3.connect(f"file:{args.input_db.resolve()}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT produto, mercado, cluster, pca_1, pca_2 FROM series_clusterizadas",
        con,
    )
    con.close()
    if df.empty:
        raise SystemExit("banco sem séries clusterizadas")

    clusters = sorted(df["cluster"].unique())
    cores = plt.cm.tab10(np.linspace(0, 1, max(len(clusters), 1)))

    fig, ax = plt.subplots(figsize=(13, 9))
    for i, cluster in enumerate(clusters):
        sub = df[df["cluster"] == cluster]
        ax.scatter(
            sub["pca_1"],
            sub["pca_2"],
            color=cores[i],
            s=70,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.6,
            label=f"cluster {cluster} (n={len(sub)})",
        )
        for _, linha in sub.iterrows():
            ax.annotate(
                f"{linha['produto']}@{linha['mercado']}",
                (linha["pca_1"], linha["pca_2"]),
                fontsize=6,
                alpha=0.75,
                xytext=(4, 4),
                textcoords="offset points",
            )

    ax.set_xlabel(
        "Componente principal 1 (78,4% da variância)\n"
        "assimetria de magnitude  (foguete ← → contrário)"
    )
    ax.set_ylabel(
        "Componente principal 2 (7,5% da variância)\n"
        "duração/frequência vs volatilidade"
    )
    ax.set_title("Clusterização descritiva das séries de preço (K-Means + PCA)")
    ax.legend(title="Cluster", fontsize=9, loc="best")
    fig.tight_layout()

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.saida, dpi=150)
    print(f"gráfico salvo em: {args.saida.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
