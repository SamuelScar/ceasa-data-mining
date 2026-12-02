"""Desenha o fluxo geral dos efeitos e da avaliação preditiva em PDF, SVG e PNG.

Executar na raiz, no ambiente do projeto:
    docker compose run --rm workspace python docs/relatorio/gerar_fluxograma.py

Figura original. A organização em painéis teve como referência visual Moon
et al., Nature Medicine (2023), https://doi.org/10.1038/s41591-023-02482-6.
A separação cronológica inspira-se nos esquemas das figuras 1 e 3 de Cerqueira,
Torgo e Mozetic, Machine Learning (2020), https://doi.org/10.1007/s10994-020-05910-7.
O desenho resume a lógica comum às análises preditivas do projeto, sem impor
datas, seleção de modelos, limiares ou teste final idênticos entre os efeitos.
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
    fig, ax = plt.subplots(figsize=(7.5, 9.5))
    fig.subplots_adjust(left=.015, right=.985, top=.985, bottom=.015)
    ax.set(xlim=(-1, 101), ylim=(-1, 153))
    ax.axis("off")

    ax.text(50, 150, "Cotações das CEASAs", ha="center", va="center",
            fontsize=12, weight="bold", color=TEXTO)
    ax.text(50, 146, "Dados originais preservados", ha="center", va="center",
            fontsize=9.3, color=MUTED)
    seta(ax, (50, 144), (50, 142.3))

    painel(ax, 0, 64, 100, 78, "a", "Preparação e análise dos efeitos", AZUL, "#edf3f7")
    caixa(ax, 33, 123, 34, 11, "Pré-processamento",
          "Seleção, consolidação e conversões", tamanho=10)
    caixa(ax, 33, 108, 34, 11, "Séries temporais",
          "Mediana diária e retornos", tamanho=10)
    seta(ax, (50, 123), (50, 119), AZUL)

    # As séries são comuns, mas somente as análises entre mercados dependem
    # das relações significativas de Granger. Cada ramo explicita esse uso.
    seta(ax, (50, 108), (50, 104), AZUL)
    ax.add_patch(FancyBboxPatch(
        (2, 83), 96, 21, boxstyle="round,pad=0,rounding_size=.8",
        facecolor="white", edgecolor=AZUL, linewidth=.7, zorder=0))
    for x, titulo, detalhe in [
        (4, "Dominó", "Granger → choques\ne respostas"),
        (36, "Foguete e Pena", "Individual: séries\nTransmissão: Granger"),
        (68, "Volatilidade", "Séries temporais\nOscilações futuras"),
    ]:
        caixa(ax, x, 91, 28, 11.5, titulo, detalhe, tamanho=9.3)
    ax.text(50, 87, "Caracterização e identificação dos efeitos",
            ha="center", va="center", fontsize=10, weight="bold", color=AZUL)

    # A sequência abaixo resume as análises preditivas. As rotinas apenas
    # descritivas e os agrupamentos não exigem esse treinamento supervisionado.
    caixa(ax, 17, 66, 66, 14, "Preparação dos dados para treinamento",
          "Informações históricas e resultado observado", tamanho=10)
    seta(ax, (50, 83), (50, 80), AZUL)
    seta(ax, (50, 66), (50, 58), VERDE)

    painel(ax, 0, 32, 100, 26, "b", "Treinamento e validação temporal", VERDE, "#edf5f2")
    caixa(ax, 6, 38, 38, 13, "Treinamento",
          "1ª divisão: 2022–2023\n2ª divisão: 2022–2024", VERDE, tamanho=10)
    caixa(ax, 56, 38, 38, 13, "Validação temporal",
          "1ª divisão: jan.–dez. 2024\n2ª divisão: jan.–out. 2025", VERDE, tamanho=10)
    seta(ax, (44, 44.5), (56, 44.5), VERDE)
    ax.text(50, 34.5, "Recortes do Dominó e da volatilidade; demais análises seguem seus protocolos",
            ha="center", va="center", fontsize=8.1, color=MUTED)
    seta(ax, (50, 32), (50, 27), LARANJA)

    painel(ax, 0, 0, 100, 27, "c", "Avaliação dos resultados", LARANJA, "#faf1e9")
    for x, titulo, detalhe in [
        (4, "Comparar previsões", "Valores previstos\ne observados"),
        (36, "Medir desempenho", "Métricas e modelos\nde referência"),
        (68, "Analisar resultados", "Limitações e diferenças\nentre os efeitos"),
    ]:
        caixa(ax, x, 7, 28, 12, titulo, detalhe, LARANJA, tamanho=9.1)
        if x < 68:
            seta(ax, (x + 28, 13), (x + 32, 13), LARANJA)
    ax.text(50, 3, "Avaliar em dados posteriores, sem usar o futuro para prever o passado\n"
            "Dominó: treino final em 2022–out. 2025; teste em nov. 2025–out. 2026",
            ha="center", va="center", fontsize=8.1, color=MUTED, linespacing=1.25)

    DESTINO.mkdir(parents=True, exist_ok=True)
    fig.savefig(DESTINO / "fluxo_metodologico.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(DESTINO / "fluxo_metodologico.svg", bbox_inches="tight")
    fig.savefig(DESTINO / "fluxo_metodologico.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Fluxograma gerado em PDF, SVG e PNG.")


if __name__ == "__main__":
    main()
