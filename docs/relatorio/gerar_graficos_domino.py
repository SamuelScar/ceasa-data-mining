"""Gera figuras do relatório a partir de previsões salvas, sem ajustar modelos.

Na raiz do repositório, no ambiente Python do projeto:
    python docs/relatorio/gerar_graficos_domino.py

Com Docker, usando a imagem já construída:
    docker compose run --rm workspace python docs/relatorio/gerar_graficos_domino.py

As entradas SQLite são abertas somente para leitura. O resumo JSON conserva
os caminhos e hashes consultados para permitir a conferência das figuras.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


RAIZ = Path(__file__).resolve().parents[2]
DESENVOLVIMENTO = RAIZ / "resultados/versoes/execucao-final-b3d458b-20261201"
AVALIACAO = RAIZ / "resultados/avaliacoes-finais/avaliacao-final-b3d458b-20261201"
AZUL = "#2166ac"
LARANJA = "#b35806"
CINZA = "#666666"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(8 * 1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def conectar(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def registros(connection: sqlite3.Connection, sql: str, parametros=()) -> list[dict]:
    return [dict(row) for row in connection.execute(sql, parametros)]


def carregar(desenvolvimento: Path, avaliacao: Path) -> dict:
    manifesto = json.loads((avaliacao / "manifesto.json").read_text())
    manifesto_dev = json.loads((desenvolvimento / "manifesto.json").read_text())
    if manifesto["status"] != "concluida" or manifesto_dev["status"] != "concluida":
        raise ValueError("As duas execuções precisam estar concluídas")
    if manifesto_dev["inclui_teste_final"] is not False:
        raise ValueError("O desenvolvimento não pode incluir o teste final")
    if manifesto["entrada"]["sha256"] != manifesto_dev["entrada"]["sha256"]:
        raise ValueError("As duas execuções precisam usar o mesmo banco bruto")
    entradas = {}
    for nome, raiz, chave in (
        ("validacao", desenvolvimento, "validacao"),
        ("selecao", desenvolvimento, "configuracao_selecionada"),
        ("avaliacao", avaliacao, "avaliacao_final"),
    ):
        m = manifesto_dev if raiz == desenvolvimento else manifesto
        path = raiz / m["artefatos"][chave]["caminho"]
        hash_atual = sha256(path)
        if hash_atual != m["artefatos"][chave]["sha256"]:
            raise ValueError(f"Hash divergente: {path}")
        entradas[nome] = {"caminho": str(path.relative_to(RAIZ)), "sha256": hash_atual}
    selecao = json.loads((RAIZ / entradas["selecao"]["caminho"]).read_text())
    if entradas["selecao"]["sha256"] != manifesto["selecao_origem"]["sha256"]:
        raise ValueError("A avaliação usou uma seleção diferente")
    with closing(conectar(RAIZ / entradas["validacao"]["caminho"])) as db:
        selecionada = db.execute(
            "SELECT id FROM configuracoes_modelos WHERE selecionada=1"
        ).fetchone()[0]
        metricas_validacao = registros(db,
            "SELECT divisao,metrica,valor FROM metricas_validacao "
            "WHERE configuracao_id=?", (selecionada,))
        previsoes_validacao = registros(db,
            "SELECT divisao,alvo FROM previsoes_validacao WHERE configuracao_id=?",
            (selecionada,))
        ranking = registros(db,
            "SELECT c.codigo,c.selecionada,r.limiar,r.f1_medio,r.pr_auc_media,r.mcc_medio "
            "FROM configuracoes_modelos c JOIN resumo_configuracoes r "
            "ON c.id=r.configuracao_id ORDER BY r.f1_medio DESC,r.pr_auc_media DESC")
    with closing(conectar(RAIZ / entradas["avaliacao"]["caminho"])) as db:
        execucao = dict(db.execute("SELECT * FROM execucoes_avaliacao_final").fetchone())
        metricas = dict(db.execute("SELECT metrica,valor FROM metricas_teste_final"))
        previsoes = registros(db, "SELECT * FROM previsoes_teste_final ORDER BY id")
        cenarios = registros(db, "SELECT * FROM cenarios_sensibilidade_cobertura ORDER BY id")
        for cenario in cenarios:
            cenario["metricas"] = dict(db.execute(
                "SELECT metrica,valor FROM metricas_sensibilidade_cobertura WHERE cenario_id=?",
                (cenario["id"],)))
    y = np.array([row["alvo"] for row in previsoes])
    scores = np.array([row["probabilidade"] for row in previsoes])
    pred = np.array([row["previsao"] for row in previsoes])
    if not np.array_equal(pred, (scores >= selecao["modelo"]["limiar"]).astype(int)):
        raise ValueError("As previsões divergem do limiar congelado")
    if not math.isclose(average_precision_score(y, scores), metricas["pr_auc"], abs_tol=1e-12):
        raise ValueError("Average precision diverge da métrica registrada")
    temporal = []
    for divisao in ("validacao_1", "validacao_2"):
        rows = [row for row in previsoes_validacao if row["divisao"] == divisao]
        temporal.append({
            "divisao": divisao, "n": len(rows),
            "prevalencia": sum(row["alvo"] for row in rows) / len(rows),
            "metricas": {row["metrica"]: row["valor"] for row in metricas_validacao
                         if row["divisao"] == divisao},
        })
    temporal.append({"divisao": "teste_final", "n": len(y),
                     "prevalencia": float(y.mean()), "metricas": metricas})
    return {"entradas": entradas, "banco_bruto": manifesto["entrada"],
            "selecao": selecao["modelo"], "execucao_final": execucao,
            "temporal": temporal, "ranking_validacao": ranking,
            "sensibilidade_cobertura": cenarios, "previsoes": previsoes}


def salvar(fig, destino: Path, nome: str) -> None:
    fig.savefig(destino / f"{nome}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(destino / f"{nome}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def matriz(dados: dict, destino: Path) -> None:
    rows = dados["previsoes"]
    cm = confusion_matrix([r["alvo"] for r in rows], [r["previsao"] for r in rows])
    percentual = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.5), layout="constrained")
    ax.imshow(percentual, cmap="Blues", vmin=0, vmax=1)
    nomes = (("Verdadeiros negativos", "Falsos positivos"),
             ("Falsos negativos", "Verdadeiros positivos"))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{nomes[i][j]}\n{cm[i,j]}\n{100*percentual[i,j]:.1f}% da classe real".replace(".", ","),
                    ha="center", va="center", fontsize=10,
                    color="white" if percentual[i, j] > .65 else "#202020")
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=["Não propaga", "Propaga"],
           yticklabels=[f"Não propaga\n(n = {cm[0].sum()})", f"Propaga\n(n = {cm[1].sum()})"],
           xlabel="Previsão do modelo", ylabel="Classe observada",
           title=f"Teste final: {cm.sum()} eventos | limiar = {dados['selecao']['limiar']}".replace(".", ","))
    ax.tick_params(length=0)
    salvar(fig, destino, "matriz_confusao")


def curva_pr(dados: dict, destino: Path) -> None:
    rows = dados["previsoes"]
    y = np.array([r["alvo"] for r in rows])
    scores = np.array([r["probabilidade"] for r in rows])
    precision, recall, _ = precision_recall_curve(y, scores)
    m = dados["temporal"][-1]["metricas"]
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    ax.step(recall, precision, where="post", color=AZUL, linewidth=1.7,
            label=f"Modelo: AP = {m['pr_auc']:.4f}".replace(".", ","))
    ax.axhline(y.mean(), color=CINZA, linestyle="--",
               label=f"Prevalência do teste: {100*y.mean():.1f}%".replace(".", ","))
    ax.scatter([m["revocacao"]], [m["precisao"]], color=LARANJA, s=65,
               edgecolors="white", zorder=4,
               label=f"Limiar congelado = {dados['selecao']['limiar']}".replace(".", ","))
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Revocação: fração dos positivos detectados",
           ylabel="Precisão: fração de acertos entre os alertas",
           title="Precisão e revocação no teste final")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=.2)
    salvar(fig, destino, "precisao_revocacao")


def metricas_temporais(dados: dict, destino: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), layout="constrained")
    nomes = ["Val. 1\n2024", "Val. 2\njan.–out.\n2025", "Teste\nnov. 2025–\nout. 2026"]
    for ax, chave, titulo in zip(axes, ("f1", "pr_auc", "mcc"), ("F1", "PR-AUC (AP)", "MCC")):
        valores = [d["metricas"][chave] for d in dados["temporal"]]
        ax.bar(range(3), valores, color=[AZUL, AZUL, LARANJA], width=.55)
        for i, valor in enumerate(valores):
            ax.text(i, valor + .025, f"{valor:.4f}".replace(".", ","), ha="center", fontsize=10)
        ax.set(ylim=(0, 1), xticks=range(3), xticklabels=nomes, title=titulo)
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    salvar(fig, destino, "metricas_temporais")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desenvolvimento", type=Path, default=DESENVOLVIMENTO)
    parser.add_argument("--avaliacao-final", type=Path, default=AVALIACAO)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "figuras/domino")
    args = parser.parse_args()
    dados = carregar(args.desenvolvimento.resolve(), args.avaliacao_final.resolve())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matriz(dados, args.output_dir)
    curva_pr(dados, args.output_dir)
    metricas_temporais(dados, args.output_dir)
    dados.pop("previsoes")
    (args.output_dir / "resumo_graficos.json").write_text(
        json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Três figuras PDF/PNG e resumo gerados em {args.output_dir}")


if __name__ == "__main__":
    main()
