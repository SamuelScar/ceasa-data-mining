"""Desenha o fluxo conceitual do Dominó em PDF, SVG e PNG.

Executar na raiz, no ambiente do projeto:
    docker compose run --rm workspace python docs/relatorio/gerar_fluxograma.py

Figura original. Referência visual para a organização em painéis e a separação
do desenvolvimento e da avaliação: Moon et al., Nature Medicine (2023), fig. 1,
https://doi.org/10.1038/s41591-023-02482-6. Os passos e períodos abaixo descrevem
exclusivamente o protocolo deste projeto; não reproduzem o método do artigo.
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
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    fig.subplots_adjust(left=.015, right=.985, top=.985, bottom=.015)
    ax.set(xlim=(-1, 101), ylim=(-1, 101))
    ax.axis("off")

    ax.text(50, 98, "Cotações das CEASAs", ha="center", va="center",
            fontsize=12, weight="bold", color=TEXTO)
    ax.text(50, 94.2, "Dados originais preservados", ha="center", va="center",
            fontsize=9.3, color=MUTED)
    seta(ax, (50, 92), (50, 88.6))

    painel(ax, 0, 65, 100, 23, "a", "Preparação refeita em cada contexto temporal", AZUL, "#edf3f7")
    passos = [
        ("Pré-\nprocessamento", "Seleção e\nconsolidação"),
        ("Séries\ntemporais", "Mediana diária e\nretornos"),
        ("Granger", "Relações entre\nmercados"),
        ("Efeito\nDominó", "Choques e\nrespostas"),
        ("Base\nsupervisionada", "Atributos e\nrótulos"),
    ]
    for i, (titulo, detalhe) in enumerate(passos):
        x = 2 + i*19.5
        caixa(ax, x, 68, 17.8, 12, titulo, detalhe, tamanho=9.1)
        if i < 4:
            seta(ax, (x + 17.8, 74), (x + 19.5, 74), AZUL)
    ax.text(50, 61.6, "Referências e relações aprendidas somente no treino de cada contexto",
            ha="center", va="center", fontsize=9, color=MUTED)

    painel(ax, 0, 1, 55, 56, "b", "Desenvolvimento", VERDE, "#edf5f2")
    ax.text(3, 48, "Duas validações com janelas crescentes", fontsize=8.8, color=MUTED)
    for y, divisao, treino, validacao in [
        (34, "Divisão 1", "2022–2023", "2024"),
        (17, "Divisão 2", "2022–2024", "jan.–out. 2025"),
    ]:
        ax.text(3, y + 11.5, divisao, fontsize=8.8, color=VERDE, weight="bold")
        caixa(ax, 3, y, 20, 9.5, "Treino", treino, VERDE)
        caixa(ax, 29, y, 22, 9.5, "Validação", validacao, VERDE)
        seta(ax, (23, y + 4.75), (29, y + 4.75), VERDE)
    caixa(ax, 5, 3.5, 45, 9, "Seleção do modelo e do limiar", cor=VERDE, tamanho=9.4)
    # As duas validações alimentam a escolha. O traçado não retorna ao treino.
    ax.plot([51, 53, 53, 50], [38.75, 38.75, 10.5, 10.5], color=VERDE, linewidth=.9)
    ax.plot([51, 53], [21.75, 21.75], color=VERDE, linewidth=.9)
    seta(ax, (52, 10.5), (50, 10.5), VERDE)

    painel(ax, 65, 1, 35, 56, "c", "Avaliação final", LARANJA, "#faf1e9")
    caixa(ax, 68, 40, 29, 9.5, "Novo contexto", "Mesma preparação", LARANJA)
    caixa(ax, 68, 24, 29, 11, "Ajuste final", "Treino: 2022–\nout. 2025", LARANJA)
    caixa(ax, 68, 6, 29, 12, "Teste final", "nov. 2025–out. 2026\nMétricas e erros", LARANJA)
    seta(ax, (82.5, 40), (82.5, 35), LARANJA)
    seta(ax, (82.5, 24), (82.5, 18), LARANJA)
    # Apenas a escolha congelada segue do desenvolvimento ao ajuste final.
    ax.plot([50, 60, 60], [5.5, 5.5, 29.5], color=MUTED, linewidth=1)
    seta(ax, (60, 29.5), (68, 29.5))
    ax.text(60, 33, "Modelo e\nlimiar fixos", ha="center", va="bottom",
            fontsize=8, color=MUTED, linespacing=1.25)

    DESTINO.mkdir(parents=True, exist_ok=True)
    fig.savefig(DESTINO / "fluxo_metodologico.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(DESTINO / "fluxo_metodologico.svg", bbox_inches="tight")
    fig.savefig(DESTINO / "fluxo_metodologico.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Fluxograma gerado em PDF, SVG e PNG.")


if __name__ == "__main__":
    main()
