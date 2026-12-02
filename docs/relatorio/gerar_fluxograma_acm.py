"""Desenha o fluxo compacto do artigo em PDF, SVG e PNG.

Executar na raiz, no ambiente do projeto:
    docker compose run --rm workspace python docs/relatorio/gerar_fluxograma_acm.py

Figura original. A organização em painéis teve como referência visual Moon
et al., Nature Medicine (2023), https://doi.org/10.1038/s41591-023-02482-6.
A separação cronológica inspira-se nos esquemas das figuras 1 e 3 de Cerqueira,
Torgo e Mozetic, Machine Learning (2020), https://doi.org/10.1007/s10994-020-05910-7.
O desenho foi condensado horizontalmente para ocupar as duas colunas do formato
ACM. Ele distingue identificação estatística de avaliação preditiva, pois a
versão documentada do Foguete e Pena ainda não possui resultado preditivo.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


DESTINO = Path(__file__).resolve().parent / "figuras/domino"
TEXTO = "#20313d"
MUTED = "#51616d"
AZUL = "#24577a"
VERDE = "#226b65"
LARANJA = "#96552d"


def caixa(ax, x, y, w, h, titulo, detalhe="", cor=AZUL, fundo="white", tamanho=9.2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7",
        linewidth=.9, edgecolor=cor, facecolor=fundo, zorder=2))
    if detalhe:
        ax.text(x + w/2, y + h*.66, titulo, ha="center", va="center",
                fontsize=tamanho, weight="bold", color=cor, linespacing=1.2, zorder=3)
        ax.text(x + w/2, y + h*.27, detalhe, ha="center", va="center",
                fontsize=8.5, color=TEXTO, linespacing=1.25, zorder=3)
    else:
        ax.text(x + w/2, y + h/2, titulo, ha="center", va="center",
                fontsize=tamanho, color=cor, weight="bold", linespacing=1.25, zorder=3)


def seta(ax, inicio, fim, cor=MUTED):
    ax.add_patch(FancyArrowPatch(inicio, fim, arrowstyle="-|>",
                               mutation_scale=10, linewidth=1, color=cor,
                               shrinkA=1, shrinkB=1, zorder=1))


def painel(ax, x, y, w, h, letra, titulo, cor, fundo):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0,rounding_size=1.2",
                 facecolor=fundo, edgecolor="none", zorder=0))
    ax.text(x + 2, y + h - 3.4, letra, color=cor, fontsize=12,
            weight="bold", va="center")
    ax.text(x + 6, y + h - 3.4, titulo, color=cor, fontsize=10.5,
            weight="bold", va="center")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    fig.subplots_adjust(left=.01, right=.99, top=.985, bottom=.015)
    ax.set(xlim=(-1, 101), ylim=(-1, 48))
    ax.axis("off")

    painel(ax, 0, 34, 100, 14, "a", "Base experimental comum", AZUL, "#edf3f7")
    for x, titulo, detalhe in [
        (3, "Cotações", "originais preservadas"),
        (28, "Pré-processamento", "consolidação e R$/kg"),
        (53, "Séries temporais", "medianas e retornos"),
        (78, "Protocolo temporal", "treino antes da avaliação"),
    ]:
        caixa(ax, x, 37, 19, 7.5, titulo, detalhe, tamanho=8.5)
        if x < 78:
            seta(ax, (x + 19, 40.75), (x + 25, 40.75), AZUL)

    painel(ax, 0, 15, 100, 17, "b", "Três efeitos no mesmo recorte", VERDE, "#edf5f2")
    for x, titulo, detalhe in [
        (3, "Propagação (Dominó)", "Granger, choques e\nclassificação temporal"),
        (36, "Foguete e Pena", "assinaturas individuais e\nresposta entre mercados"),
        (69, "Volatilidade", "magnitude futura e\nclassificação temporal"),
    ]:
        caixa(ax, x, 19, 28, 9.5, titulo, detalhe, VERDE, tamanho=8.8)
    seta(ax, (87.5, 37), (87.5, 32), VERDE)
    seta(ax, (87.5, 32), (17, 32), VERDE)
    for centro in (17, 50, 83):
        seta(ax, (centro, 32), (centro, 28.5), VERDE)

    painel(ax, 0, 0, 100, 13, "c", "Evidência e interpretação", LARANJA, "#faf1e9")
    for x, titulo, detalhe in [
        (3, "Identificação", "três efeitos; testes e FDR"),
        (36, "Predição", "Dominó e volatilidade"),
        (69, "Limites", "falsos positivos e validade"),
    ]:
        caixa(ax, x, 3, 28, 7, titulo, detalhe, LARANJA, tamanho=8.7)
        if x < 69:
            seta(ax, (x + 28, 6.5), (x + 33, 6.5), LARANJA)

    DESTINO.mkdir(parents=True, exist_ok=True)
    fig.savefig(DESTINO / "fluxo_metodologico_acm.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(DESTINO / "fluxo_metodologico_acm.svg", bbox_inches="tight")
    fig.savefig(DESTINO / "fluxo_metodologico_acm.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Fluxograma gerado em PDF, SVG e PNG.")


if __name__ == "__main__":
    main()
