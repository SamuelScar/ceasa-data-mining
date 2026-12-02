#!/usr/bin/env python3
"""Event study da transmissão assimétrica (Foguete e Pena, descritiva).

Para cada relação significativa de Granger `origem -> destino`, mede a resposta
acumulada do destino a altas/baixas fortes da origem e testa se a **alta
transmite mais** que a baixa (Foguete e Pena).

Diferente da previsão, isto é puramente descritivo: caracteriza a reação média
do destino a choques passados da origem.

Exemplo:
    python executar_event_study.py \
        resultados/granger/granger.sqlite \
        --output-db resultados/efeitos/foguete_pena/event_study.sqlite
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


SCHEMA_VERSION = 1
PERCENTIL_ALTA = 90.0
PERCENTIL_BAIXA = 10.0
HORIZONTES = (1, 3, 5, 10)
MIN_EVENTOS = 5
ALPHA = 0.05


@dataclass(frozen=True)
class Configuracao:
    percentil_alta: float
    percentil_baixa: float
    horizontes: tuple[int, ...]
    min_eventos: int
    alpha: float


def agora_iso() -> str:
    return datetime.now(UTC).isoformat()


def valor_ambiente(nome: str, padrao: str) -> str:
    valor = os.getenv(nome)
    return valor if valor not in (None, "") else padrao


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_db", type=Path, help="Banco gerado pela etapa de Granger")
    parser.add_argument(
        "--output-db",
        type=Path,
        default=Path("resultados/efeitos/foguete_pena/event_study.sqlite"),
        help="SQLite que receberá as respostas de transmissão",
    )
    parser.add_argument(
        "--percentil-alta",
        type=float,
        default=float(valor_ambiente("FOGUETE_PENA_PERC_ALTA", str(PERCENTIL_ALTA))),
        help="percentil que define 'alta forte' da origem",
    )
    parser.add_argument(
        "--percentil-baixa",
        type=float,
        default=float(valor_ambiente("FOGUETE_PENA_PERC_BAIXA", str(PERCENTIL_BAIXA))),
        help="percentil que define 'baixa forte' da origem",
    )
    parser.add_argument(
        "--min-eventos",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_MIN_EVENTOS", str(MIN_EVENTOS))),
        help="mínimo de eventos por tipo (alta/baixa) para avaliar",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=float(valor_ambiente("FOGUETE_PENA_ALPHA", str(ALPHA))),
        help="nível de significância dos testes",
    )
    return parser


def abrir_origem(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"banco de Granger não encontrado: {path}")
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def carregar_relacoes(connection: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT par_id, produto, origem, destino
        FROM relacoes_granger_significativas
        ORDER BY produto, origem, destino
    """
    return pd.read_sql_query(query, connection)


def carregar_pares(connection: sqlite3.Connection, par_ids: list[int]) -> pd.DataFrame:
    if not par_ids:
        return pd.DataFrame()
    placeholders = ",".join("?" for _ in par_ids)
    query = f"""
        SELECT par_id, data_cotacao, mercado_a, mercado_b, retorno_a, retorno_b
        FROM series_pares
        WHERE par_id IN ({placeholders})
        ORDER BY par_id, data_cotacao
    """
    frame = pd.read_sql_query(query, connection, params=par_ids)
    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    frame["retorno_a"] = pd.to_numeric(frame["retorno_a"], errors="coerce")
    frame["retorno_b"] = pd.to_numeric(frame["retorno_b"], errors="coerce")
    return frame


def resposta_acumulada(destino: np.ndarray, posicao: int, h: int) -> float | None:
    """Soma os retornos do destino nas h observações seguintes à `posicao`."""
    janela = destino[posicao + 1 : posicao + 1 + h]
    janela = janela[np.isfinite(janela)]
    if len(janela) == 0:
        return None
    return float(janela.sum())


def avaliar_relacao(
    r_origem: pd.Series, r_destino: pd.Series, config: Configuracao
) -> dict | None:
    origem = r_origem.to_numpy(dtype=float)
    destino = r_destino.to_numpy(dtype=float)
    limiar_alta = float(np.nanpercentile(origem, config.percentil_alta))
    limiar_baixa = float(np.nanpercentile(origem, config.percentil_baixa))

    resultados: dict[int, dict] = {}
    for h in config.horizontes:
        # baseline: resposta acumulada em TODOS os dias com origem finita
        todas = [
            resposta_acumulada(destino, i, h)
            for i in range(len(origem))
            if np.isfinite(origem[i])
        ]
        todas = [r for r in todas if r is not None]
        baseline = float(np.mean(todas)) if todas else float("nan")

        # eventos NÃO SOBREPOSTOS (gap mínimo de h observações entre eventos),
        # para não inflar a significância em h=10
        resp_alta: list[float] = []
        resp_baixa: list[float] = []
        ultimo_alta = -10**9
        ultimo_baixa = -10**9
        for i in range(len(origem)):
            if not np.isfinite(origem[i]):
                continue
            resposta = resposta_acumulada(destino, i, h)
            if resposta is None:
                continue
            if origem[i] >= limiar_alta and i - ultimo_alta >= h:
                resp_alta.append(resposta)
                ultimo_alta = i
            elif origem[i] <= limiar_baixa and i - ultimo_baixa >= h:
                resp_baixa.append(resposta)
                ultimo_baixa = i

        if len(resp_alta) < config.min_eventos or len(resp_baixa) < config.min_eventos:
            resultados[h] = {"avaliavel": False}
            continue

        media_alta = float(np.mean(resp_alta))
        media_baixa = float(np.mean(resp_baixa))
        # resposta "anormal" (descontando o baseline)
        anormal_alta = media_alta - baseline
        anormal_baixa = media_baixa - baseline

        # Teste COM SINAL: a resposta à alta (positiva) é maior que a resposta
        # à baixa NA DIREÇÃO DO CHOQUE (-resposta à baixa, que é positiva)?
        resp_baixa_dir = -np.array(resp_baixa)
        _, p = stats.mannwhitneyu(
            np.array(resp_alta), resp_baixa_dir, alternative="greater"
        )
        if anormal_alta > -anormal_baixa:
            direcao = "foguete"
        else:
            direcao = "contrario"
        resultados[h] = {
            "avaliavel": True,
            "n_alta": int(len(resp_alta)),
            "n_baixa": int(len(resp_baixa)),
            "media_resp_alta": media_alta,
            "media_resp_baixa": media_baixa,
            "baseline": baseline,
            "anormal_alta": anormal_alta,
            "anormal_baixa": anormal_baixa,
            "p": float(p),
            "direcao": direcao,
        }
    return resultados


def criar_esquema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE execucoes_event_study (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT,
            banco_origem TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE respostas_transmissao (
            produto TEXT NOT NULL,
            origem TEXT NOT NULL,
            destino TEXT NOT NULL,
            horizonte INTEGER NOT NULL,
            avaliavel INTEGER NOT NULL,
            n_alta INTEGER,
            n_baixa INTEGER,
            media_resp_alta REAL,
            media_resp_baixa REAL,
            baseline REAL,
            anormal_alta REAL,
            anormal_baixa REAL,
            p_valor REAL,
            q_valor_fdr REAL,
            direcao TEXT,
            significativa INTEGER,
            PRIMARY KEY (produto, origem, destino, horizonte)
        );

        CREATE TABLE resumo_event_study (
            indicador TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        );
        """
    )


def inserir_linha(
    connection: sqlite3.Connection,
    produto: str,
    origem: str,
    destino: str,
    h: int,
    registro: dict,
    q_fdr: float,
) -> None:
    connection.execute(
        """
        INSERT INTO respostas_transmissao (
            produto, origem, destino, horizonte, avaliavel,
            n_alta, n_baixa, media_resp_alta, media_resp_baixa,
            baseline, anormal_alta, anormal_baixa,
            p_valor, q_valor_fdr, direcao, significativa
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            produto, origem, destino, h, int(registro.get("avaliavel", False)),
            registro.get("n_alta"), registro.get("n_baixa"),
            registro.get("media_resp_alta"), registro.get("media_resp_baixa"),
            registro.get("baseline"), registro.get("anormal_alta"),
            registro.get("anormal_baixa"),
            registro.get("p"), q_fdr,
            registro.get("direcao"),
            int(registro.get("significativa", False))
            if registro.get("avaliavel")
            else None,
        ),
    )


def construir_banco(args: argparse.Namespace) -> dict:
    source_path = Path(args.input_db)
    output = Path(args.output_db)
    output.parent.mkdir(parents=True, exist_ok=True)

    config = Configuracao(
        percentil_alta=args.percentil_alta,
        percentil_baixa=args.percentil_baixa,
        horizontes=HORIZONTES,
        min_eventos=args.min_eventos,
        alpha=args.alpha,
    )

    source = abrir_origem(source_path)
    relacoes = carregar_relacoes(source)
    if relacoes.empty:
        raise ValueError("nenhuma relação significativa de Granger encontrada")
    par_ids = sorted(set(relacoes["par_id"].tolist()))
    pares = carregar_pares(source, par_ids)
    if pares.empty:
        raise ValueError("nenhum par encontrado")

    # avalia tudo primeiro, para aplicar FDR globalmente depois
    avaliacoes: list[dict] = []
    for relacao in relacoes.itertuples(index=False):
        par_id = int(relacao.par_id)
        origem = str(relacao.origem)
        destino = str(relacao.destino)
        produto = str(relacao.produto)
        par = pares[pares["par_id"] == par_id].sort_values("data_cotacao")
        if par.empty:
            continue
        primeira = par.iloc[0]
        if primeira["mercado_a"] == origem:
            r_origem = par.set_index("data_cotacao")["retorno_a"]
            r_destino = par.set_index("data_cotacao")["retorno_b"]
        else:
            r_origem = par.set_index("data_cotacao")["retorno_b"]
            r_destino = par.set_index("data_cotacao")["retorno_a"]
        resultado = avaliar_relacao(r_origem, r_destino, config)
        if resultado is None:
            continue
        for h, reg in resultado.items():
            if reg.get("avaliavel"):
                avaliacoes.append(
                    {
                        "produto": produto,
                        "origem": origem,
                        "destino": destino,
                        "horizonte": h,
                        "registro": reg,
                    }
                )

    # correção FDR global (Benjamini–Hochberg) sobre os p-valores avaliáveis
    p_vals = np.array([a["registro"]["p"] for a in avaliacoes], dtype=float)
    if len(p_vals) > 0:
        from statsmodels.stats.multitest import multipletests

        _, q_vals, _, _ = multipletests(p_vals, method="fdr_bh")
        for a, q in zip(avaliacoes, q_vals):
            a["q_fdr"] = float(q)
    else:
        for a in avaliacoes:
            a["q_fdr"] = float("nan")

    # a significância decide pelo q (FDR), não pelo p bruto
    for a in avaliacoes:
        a["registro"]["significativa"] = bool(
            np.isfinite(a["q_fdr"]) and a["q_fdr"] < config.alpha
        )

    handle = tempfile.NamedTemporaryFile(
        prefix=".event-study-", suffix=".tmp.sqlite", dir=output.parent, delete=False
    )
    temporary = Path(handle.name)
    handle.close()

    target: sqlite3.Connection | None = None
    parametros = {
        "percentil_alta": config.percentil_alta,
        "percentil_baixa": config.percentil_baixa,
        "horizontes": list(config.horizontes),
        "min_eventos": config.min_eventos,
        "alpha": config.alpha,
    }
    try:
        target = sqlite3.connect(temporary)
        target.execute("PRAGMA journal_mode = DELETE")
        criar_esquema(target)
        target.execute(
            """
            INSERT INTO execucoes_event_study (
                schema_version, iniciada_em, banco_origem, parametros_json, status
            ) VALUES (?, ?, ?, ?, 'executando')
            """,
            (
                SCHEMA_VERSION,
                agora_iso(),
                str(source_path),
                json.dumps(parametros, ensure_ascii=False, sort_keys=True),
            ),
        )

        for a in avaliacoes:
            inserir_linha(
                target,
                a["produto"],
                a["origem"],
                a["destino"],
                a["horizonte"],
                a["registro"],
                a["q_fdr"],
            )

        n_foguete = sum(
            1
            for a in avaliacoes
            if a["registro"]["direcao"] == "foguete"
            and a["registro"]["significativa"]
        )
        resumo = {
            "relacoes_x_horizontes_avaliados": len(avaliacoes),
            "foguete_significativos": n_foguete,
        }
        target.executemany(
            "INSERT INTO resumo_event_study(indicador, valor) VALUES (?, ?)",
            [(k, str(v)) for k, v in resumo.items()],
        )
        target.execute(
            """
            UPDATE execucoes_event_study
            SET concluida_em = ?, status = 'concluida'
            WHERE id = 1
            """,
            (agora_iso(),),
        )
        target.commit()
        target.close()
        target = None
        source.close()
        os.replace(temporary, output)
        return {"saida": output, "resumo": resumo, "avaliacoes": avaliacoes}
    except Exception:
        if target is not None:
            target.close()
        source.close()
        temporary.unlink(missing_ok=True)
        raise


def imprimir_resumo(resultado: dict) -> None:
    saida = resultado["saida"]
    resumo = resultado["resumo"]
    avaliacoes = resultado["avaliacoes"]

    print(json.dumps({"saida": str(saida.resolve())}, ensure_ascii=False))
    print()
    print("=== Resumo do event study (transmissão assimétrica) ===")
    print(f"  relações×horizontes avaliados : {resumo['relacoes_x_horizontes_avaliados']}")
    print(f"  foguete significativos         : {resumo['foguete_significativos']}")
    print()

    # lista os casos "foguete" (resposta anormal à alta > à baixa)
    foguetes = [
        a
        for a in avaliacoes
        if a["registro"]["direcao"] == "foguete"
    ]
    foguetes.sort(
        key=lambda a: (
            -abs(a["registro"]["anormal_alta"] - a["registro"]["anormal_baixa"]),
            a["horizonte"],
        )
    )
    print("=== Relações onde a alta transmite mais que a baixa ===")
    print(
        f"{'produto':<14}{'origem -> destino':<28}{'h':>3}  "
        f"{'anorm. alta':>11}{'anorm. baixa':>13}{'n':>4}{'p':>7}{'q(FDR)':>8}{'*':>2}"
    )
    for a in foguetes[:30]:
        r = a["registro"]
        estrela = "*" if r["significativa"] else ""
        print(
            f"{a['produto']:<14}{a['origem'] + ' -> ' + a['destino']:<28}{a['horizonte']:>3}  "
            f"{r['anormal_alta']:>11.4f}{r['anormal_baixa']:>13.4f}"
            f"{r['n_alta']:>4.0f}{r['p']:>7.3f}{a['q_fdr']:>8.3f}{estrela:>2}"
        )
    print()
    print("Legenda: 'anorm.' = resposta do destino ao choque menos a linha de base")
    print("(dias sem evento). Comparação COM SINAL, janelas não sobrepostas.")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
