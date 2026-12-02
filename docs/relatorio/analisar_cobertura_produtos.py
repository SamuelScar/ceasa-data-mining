"""Audita a cobertura dos produtos no treino, sem executar modelos ou testes.

Usa somente a biblioteca padrão e abre os dois bancos em modo somente leitura.
O CSV inclui todas as chaves encontradas, inclusive as que não atingem o mínimo
de datas comuns. Os indicadores descrevem cobertura, não importância econômica.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path


def conectar(caminho: Path) -> sqlite3.Connection:
    conexao = sqlite3.connect(caminho.resolve().as_uri() + "?mode=ro", uri=True)
    conexao.execute("PRAGMA query_only=ON")
    return conexao


def auditar(banco_preprocessado: Path, banco_granger: Path) -> tuple[list[dict], dict]:
    with closing(conectar(banco_granger)) as conexao:
        registro = conexao.execute(
            "SELECT parametros_json, status FROM execucoes_granger ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if registro is None or registro[1] != "concluida":
            raise ValueError("O banco de Granger precisa conter uma execução concluída")
        parametros = json.loads(registro[0])
        mercados = dict(conexao.execute("SELECT mercado, uf FROM mercados_recorte"))

    produtos_cesta = set(parametros["produtos"])
    tipos = parametros["tipos_conversao"]
    minimo = parametros["min_dias_comuns_observados"]
    datas = defaultdict(lambda: defaultdict(set))
    contagens = defaultdict(lambda: {"cotacoes": 0, "cotacoes_exatas": 0})
    consulta = f"""
        SELECT produto_chave_textual, entreposto_slug, data_cotacao,
               COUNT(*), SUM(CASE WHEN tipo_conversao = 'exata' THEN 1 ELSE 0 END)
        FROM cotacoes_convertidas_kg
        WHERE outlier_suspeito = 0
          AND preco_comum_kg IS NOT NULL AND preco_comum_kg > 0
          AND data_cotacao BETWEEN ? AND ?
          AND strftime('%w', data_cotacao) NOT IN ('0', '6')
          AND entreposto_slug IN ({','.join('?' for _ in mercados)})
          AND tipo_conversao IN ({','.join('?' for _ in tipos)})
        GROUP BY produto_chave_textual, entreposto_slug, data_cotacao
    """
    with closing(conectar(banco_preprocessado)) as conexao:
        argumentos = (
            parametros["data_inicio"], parametros["data_corte_treino"],
            *mercados, *tipos,
        )
        for produto, mercado, data, quantidade, exatas in conexao.execute(consulta, argumentos):
            datas[produto][mercado].add(data)
            contagens[produto]["cotacoes"] += quantidade
            contagens[produto]["cotacoes_exatas"] += exatas

    linhas = []
    for produto, series in sorted(datas.items()):
        pares = []
        for a, b in combinations(sorted(series), 2):
            comuns = len(series[a] & series[b])
            if comuns >= minimo:
                pares.append((a, b, comuns))
        datas_produto = set().union(*series.values())
        quantidade = contagens[produto]["cotacoes"]
        linhas.append({
            "produto": produto,
            "na_cesta_existente": int(produto in produtos_cesta),
            "cotacoes_validas_treino": quantidade,
            "cotacoes_conversao_exata": contagens[produto]["cotacoes_exatas"],
            "fracao_conversao_exata": round(contagens[produto]["cotacoes_exatas"] / quantidade, 8),
            "dias_produto_mercado_observados": sum(map(len, series.values())),
            "datas_distintas": len(datas_produto),
            "primeira_data": min(datas_produto),
            "ultima_data": max(datas_produto),
            "mercados_observados": len(series),
            "mercados_em_pares_elegiveis": len({m for a, b, _ in pares for m in (a, b)}),
            "pares_elegiveis": len(pares),
            "pares_intraestado": sum(mercados[a] == mercados[b] for a, b, _ in pares),
            "pares_interestaduais": sum(mercados[a] != mercados[b] for a, b, _ in pares),
            "menor_cobertura_par_elegivel": min((n for _, _, n in pares), default=0),
            "maior_cobertura_par_elegivel": max((n for _, _, n in pares), default=0),
        })

    cesta = [linha for linha in linhas if linha["na_cesta_existente"]]
    elegiveis = [linha for linha in linhas if linha["pares_elegiveis"]]
    resumo = {
        "natureza": "auditoria descritiva retrospectiva; não é seleção de produtos",
        "banco_preprocessado": str(banco_preprocessado),
        "banco_granger": str(banco_granger),
        "inicio": parametros["data_inicio"],
        "fim_treino": parametros["data_corte_treino"],
        "minimo_datas_comuns_observadas": minimo,
        "mercados": mercados,
        "tipos_conversao_aceitos": tipos,
        "chaves_com_dados_filtrados": len(linhas),
        "chaves_com_par_elegivel": len(elegiveis),
        "chaves_fora_da_cesta_com_par_elegivel": sum(not l["na_cesta_existente"] for l in elegiveis),
        "cesta": cesta,
        "limites": [
            "A classificação de chave textual não garante identificação comercial inequívoca.",
            "Número de cotações não equivale a volume comercializado.",
            "Elegibilidade não é evidência de significância ou transmissão econômica.",
            "A presença na cesta é informada pela execução existente, não decidida nesta auditoria.",
            "Não são consultados previsões, métricas de desempenho ou dados posteriores ao treino.",
        ],
    }
    return linhas, resumo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banco-preprocessado", required=True, type=Path)
    parser.add_argument("--banco-granger", required=True, type=Path)
    parser.add_argument("--saida", required=True, type=Path)
    args = parser.parse_args()
    linhas, resumo = auditar(args.banco_preprocessado, args.banco_granger)
    args.saida.mkdir(parents=True, exist_ok=True)
    with (args.saida / "cobertura_produtos.csv").open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    (args.saida / "resumo_cobertura.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "chaves_com_dados_filtrados": resumo["chaves_com_dados_filtrados"],
        "chaves_com_par_elegivel": resumo["chaves_com_par_elegivel"],
        "produtos_da_cesta": len(resumo["cesta"]),
        "saida": str(args.saida),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
