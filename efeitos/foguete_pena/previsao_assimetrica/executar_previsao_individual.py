#!/usr/bin/env python3
"""Previsão assimétrica individual com modelos de árvore (Fase 2, simplificada).

Para cada produto dos melhores entrepostos, um modelo de árvore prevê o retorno
do próximo dia útil a partir da própria série, separando a informação de alta
(`r⁺`) da de baixa (`r⁻`). A assimetria é provada por:

1. ablação — o modelo "só r⁺" prevê melhor que o "só r⁻"? (R²_OS fora da amostra);
2. importância — `r⁺` importa mais que `r⁻` no modelo completo?

Validação temporal: treino e teste são períodos distintos no tempo (sem
vazamento). O teste final permanece protegido e não é consultado.

Exemplo:
    python executar_previsao_individual.py \
        resultados/granger/granger.sqlite \
        --output-db resultados/efeitos/foguete_pena/previsao_individual.sqlite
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance


SCHEMA_VERSION = 1
PERIODO_PADRAO = "treino"
TESTE_INICIO_PADRAO = "2024-11-01"
MIN_OBS_TREINO = 100
MIN_OBS_TESTE = 30
FREQUENCIA_PADRAO = "semanal"
MIN_DIAS_SEMANA_PADRAO = 3

# Entrepostos com cobertura relevante de preço por kg (sem a CEASA-ES).
MELHORES_ENTREPOSTOS = (
    "recife",
    "curitiba",
    "maringa",
    "londrina",
    "foz-do-iguacu",
    "cascavel",
)

LAGS = (1, 2, 3, 5, 7)


@dataclass(frozen=True)
class Configuracao:
    periodo: str
    teste_inicio: str
    min_obs_treino: int
    min_obs_teste: int
    frequencia: str
    min_dias_semana: int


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
        default=Path(
            "resultados/efeitos/foguete_pena/previsao_individual.sqlite"
        ),
        help="SQLite que receberá os resultados da previsão",
    )
    parser.add_argument(
        "--periodo",
        default=valor_ambiente("FOGUETE_PENA_PERIODO", PERIODO_PADRAO),
        help="período das séries consultado (treino por padrão)",
    )
    parser.add_argument(
        "--teste-inicio",
        default=valor_ambiente("FOGUETE_PENA_TESTE_INICIO", TESTE_INICIO_PADRAO),
        help="início do período de teste (dentro do treino do Granger)",
    )
    parser.add_argument(
        "--min-obs-treino",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_MIN_OBS_TREINO", str(MIN_OBS_TREINO))),
    )
    parser.add_argument(
        "--min-obs-teste",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_MIN_OBS_TESTE", str(MIN_OBS_TESTE))),
    )
    parser.add_argument(
        "--frequencia",
        choices=("diaria", "semanal"),
        default=valor_ambiente("FOGUETE_PENA_FREQUENCIA", FREQUENCIA_PADRAO),
        help="frequência das séries usadas na previsão",
    )
    parser.add_argument(
        "--min-dias-semana",
        type=int,
        default=int(
            valor_ambiente("FOGUETE_PENA_MIN_DIAS_SEMANA", str(MIN_DIAS_SEMANA_PADRAO))
        ),
        help="mínimo de dias observados para compor uma semana",
    )
    return parser


def abrir_origem(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"banco de Granger não encontrado: {path}")
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def carregar_retornos(
    connection: sqlite3.Connection, periodo: str
) -> pd.DataFrame:
    query = """
        SELECT produto, mercado, data_cotacao, retorno_log
        FROM series_temporais
        WHERE periodo = ? AND retorno_log IS NOT NULL
        ORDER BY produto, mercado, data_cotacao
    """
    frame = pd.read_sql_query(query, connection, params=(periodo,))
    if frame.empty:
        raise ValueError("nenhum retorno encontrado no período informado")
    frame["retorno_log"] = pd.to_numeric(frame["retorno_log"], errors="coerce")
    frame = frame.dropna(subset=["retorno_log"])
    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    return frame


def resample_semanal(frame: pd.DataFrame, min_dias: int) -> pd.DataFrame:
    """Agrega retornos diários em retornos semanais (soma dos log-retornos).

    Cada semana termina na sexta-feira. Semanas com menos de `min_dias`
    observações são descartadas.
    """
    saidas: list[pd.DataFrame] = []
    for (produto, mercado), grupo in frame.groupby(["produto", "mercado"], sort=False):
        serie = grupo.set_index("data_cotacao")["retorno_log"].sort_index()
        por_semana = serie.resample("W-FRI").agg(["sum", "count"])
        por_semana = por_semana[por_semana["count"] >= min_dias].rename(
            columns={"sum": "retorno_log", "count": "n_dias"}
        )
        if por_semana.empty:
            continue
        por_semana["produto"] = produto
        por_semana["mercado"] = mercado
        saidas.append(por_semana.reset_index())
    if not saidas:
        return pd.DataFrame(
            columns=["data_cotacao", "retorno_log", "n_dias", "produto", "mercado"]
        )
    return pd.concat(saidas, ignore_index=True)


def construir_features(retornos: pd.Series) -> pd.DataFrame:
    """Constrói features causais e o alvo r(t+1) de uma série de retornos.

    Não remove retornos zero aqui: a agregação semanal já soma os retornos
    diários e absorve os dias "grudentos" (zero). Manter os zeros preserva as
    semanas sem variação como alvo legítimo de previsão.
    """
    r = retornos.astype(float)
    dados = pd.DataFrame(index=r.index)
    dados["r"] = r
    dados["r_pos"] = r.clip(lower=0)
    dados["r_neg"] = r.clip(upper=0)
    dados["abs_r"] = r.abs()
    for lag in LAGS:
        dados[f"r_lag{lag}"] = r.shift(lag)
        dados[f"r_pos_lag{lag}"] = dados["r_pos"].shift(lag)
        dados[f"r_neg_lag{lag}"] = dados["r_neg"].shift(lag)
    dados["vol7"] = r.rolling(7).std()
    dados["vol21"] = r.rolling(21).std()
    dados["media7"] = r.rolling(7).mean()
    dados["dia_semana"] = r.index.day_of_week
    dados["mes"] = r.index.month
    dados["alvo"] = r.shift(-1)
    return dados


FEATURES_POS = ["r_pos"] + [f"r_pos_lag{lag}" for lag in LAGS]
FEATURES_NEG = ["r_neg"] + [f"r_neg_lag{lag}" for lag in LAGS]
FEATURES_BASE = (
    ["r", "abs_r"]
    + [f"r_lag{lag}" for lag in LAGS]
    + ["vol7", "vol21", "media7", "dia_semana", "mes"]
)
FEATURES_COMPLETO = FEATURES_BASE + FEATURES_POS + FEATURES_NEG


def dividir_temporal(
    dados: pd.DataFrame, teste_inicio: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    corte = pd.Timestamp(teste_inicio)
    treino = dados[dados.index < corte].dropna()
    teste = dados[dados.index >= corte].dropna()
    return treino, teste


def treinar_e_prever(
    modelo, treino_x: pd.DataFrame, treino_y: pd.Series, teste_x: pd.DataFrame
) -> np.ndarray:
    modelo.fit(treino_x, treino_y)
    return modelo.predict(teste_x)


def avaliar_regressao(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse_modelo = float(np.mean((y_true - y_pred) ** 2))
    mse_bench = float(np.mean(y_true**2))  # benchmark no-change (r̂ = 0)
    r2_os = 1.0 - mse_modelo / mse_bench if mse_bench > 0 else float("nan")
    f = 2.0 * y_true * y_pred
    cw = float(f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))) if len(f) > 1 else float("nan")
    # acerto de direção (sinal da previsão igual ao sinal do retorno real)
    mascara = y_true != 0
    acerto = (
        float(np.mean(np.sign(y_pred[mascara]) == np.sign(y_true[mascara])))
        if mascara.any()
        else float("nan")
    )
    return {
        "r2_os": r2_os,
        "cw": cw,
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(mse_modelo)),
        "acerto_direcao": acerto,
    }


def avaliar_serie(
    dados: pd.DataFrame, config: Configuracao
) -> dict | None:
    treino, teste = dividir_temporal(dados, config.teste_inicio)
    if len(treino) < config.min_obs_treino or len(teste) < config.min_obs_teste:
        return None

    ytre = treino["alvo"]
    yte = teste["alvo"]

    # persistência: prever o retorno de hoje
    pred_persistencia = teste["r"].to_numpy()
    persistencia = avaliar_regressao(yte, pred_persistencia)

    def rodar(features: list[str], regressor) -> dict:
        modelo = regressor(random_state=42)
        pred = treinar_e_prever(modelo, treino[features], ytre, teste[features])
        return avaliar_regressao(yte, pred)

    so_pos = rodar(FEATURES_POS, GradientBoostingRegressor)
    so_neg = rodar(FEATURES_NEG, GradientBoostingRegressor)
    completo = rodar(FEATURES_COMPLETO, GradientBoostingRegressor)
    floresta = rodar(FEATURES_COMPLETO, RandomForestRegressor)

    # importância (permutation) das features r⁺ vs r⁻ no modelo completo,
    # avaliada fora da amostra (teste)
    modelo_completo = GradientBoostingRegressor(random_state=42).fit(
        treino[FEATURES_COMPLETO], ytre
    )
    perm = permutation_importance(
        modelo_completo,
        teste[FEATURES_COMPLETO],
        yte,
        scoring="neg_mean_squared_error",
        n_repeats=10,
        random_state=42,
    )
    importancias = dict(zip(FEATURES_COMPLETO, perm.importances_mean))
    imp_pos = float(sum(importancias[c] for c in FEATURES_POS))
    imp_neg = float(sum(importancias[c] for c in FEATURES_NEG))

    return {
        "n_treino": int(len(treino)),
        "n_teste": int(len(teste)),
        "persistencia": persistencia,
        "so_pos": so_pos,
        "so_neg": so_neg,
        "completo": completo,
        "floresta": floresta,
        "imp_pos": imp_pos,
        "imp_neg": imp_neg,
        "assimetrico": bool(so_pos["r2_os"] > so_neg["r2_os"]),
    }


def criar_esquema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE execucoes_previsao_individual (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT,
            banco_origem TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE previsoes_series (
            produto TEXT NOT NULL,
            mercado TEXT NOT NULL,
            n_treino INTEGER NOT NULL,
            n_teste INTEGER NOT NULL,
            r2_os_persistencia REAL,
            r2_os_so_pos REAL,
            r2_os_so_neg REAL,
            r2_os_completo REAL,
            r2_os_floresta REAL,
            cw_so_pos REAL,
            cw_so_neg REAL,
            cw_completo REAL,
            acerto_direcao_completo REAL,
            imp_pos REAL,
            imp_neg REAL,
            assimetrico INTEGER NOT NULL,
            PRIMARY KEY (produto, mercado)
        );

        CREATE TABLE resumo_previsao_individual (
            indicador TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        );
        """
    )


def inserir_serie(
    connection: sqlite3.Connection, produto: str, mercado: str, registro: dict
) -> None:
    connection.execute(
        """
        INSERT INTO previsoes_series (
            produto, mercado, n_treino, n_teste,
            r2_os_persistencia, r2_os_so_pos, r2_os_so_neg,
            r2_os_completo, r2_os_floresta,
            cw_so_pos, cw_so_neg, cw_completo,
            acerto_direcao_completo, imp_pos, imp_neg, assimetrico
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            produto, mercado, registro["n_treino"], registro["n_teste"],
            registro["persistencia"]["r2_os"],
            registro["so_pos"]["r2_os"],
            registro["so_neg"]["r2_os"],
            registro["completo"]["r2_os"],
            registro["floresta"]["r2_os"],
            registro["so_pos"]["cw"],
            registro["so_neg"]["cw"],
            registro["completo"]["cw"],
            registro["completo"]["acerto_direcao"],
            registro["imp_pos"],
            registro["imp_neg"],
            int(registro["assimetrico"]),
        ),
    )


def construir_banco(args: argparse.Namespace) -> dict:
    source_path = Path(args.input_db)
    output = Path(args.output_db)
    output.parent.mkdir(parents=True, exist_ok=True)

    config = Configuracao(
        periodo=args.periodo,
        teste_inicio=args.teste_inicio,
        min_obs_treino=args.min_obs_treino,
        min_obs_teste=args.min_obs_teste,
        frequencia=args.frequencia,
        min_dias_semana=args.min_dias_semana,
    )

    source = abrir_origem(source_path)
    retornos = carregar_retornos(source, config.periodo)
    if config.frequencia == "semanal":
        retornos = resample_semanal(retornos, config.min_dias_semana)

    handle = tempfile.NamedTemporaryFile(
        prefix=".previsao-individual-",
        suffix=".tmp.sqlite",
        dir=output.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()

    target: sqlite3.Connection | None = None
    parametros = {
        "periodo": config.periodo,
        "teste_inicio": config.teste_inicio,
        "min_obs_treino": config.min_obs_treino,
        "min_obs_teste": config.min_obs_teste,
        "frequencia": config.frequencia,
        "min_dias_semana": config.min_dias_semana,
    }
    try:
        target = sqlite3.connect(temporary)
        target.execute("PRAGMA journal_mode = DELETE")
        criar_esquema(target)
        target.execute(
            """
            INSERT INTO execucoes_previsao_individual (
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

        resultados: list[dict] = []
        for (produto, mercado), grupo in retornos.groupby(
            ["produto", "mercado"], sort=True
        ):
            if mercado not in MELHORES_ENTREPOSTOS:
                continue
            grupo = grupo.sort_values("data_cotacao")
            serie = grupo.set_index("data_cotacao")["retorno_log"]
            dados = construir_features(serie)
            registro = avaliar_serie(dados, config)
            if registro is None:
                continue
            inserir_serie(target, produto, mercado, registro)
            resultados.append(
                {
                    "produto": produto,
                    "mercado": mercado,
                    **registro,
                }
            )

        n_assimetricos = sum(1 for r in resultados if r["assimetrico"])
        resumo = {
            "series_avaliadas": len(resultados),
            "assimetricos": n_assimetricos,
            "nao_assimetricos": len(resultados) - n_assimetricos,
        }
        target.executemany(
            "INSERT INTO resumo_previsao_individual(indicador, valor) VALUES (?, ?)",
            [(k, str(v)) for k, v in resumo.items()],
        )
        target.execute(
            """
            UPDATE execucoes_previsao_individual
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
        return {"saida": output, "resumo": resumo, "resultados": resultados}
    except Exception:
        if target is not None:
            target.close()
        source.close()
        temporary.unlink(missing_ok=True)
        raise


def imprimir_resumo(resultado: dict) -> None:
    saida = resultado["saida"]
    resumo = resultado["resumo"]
    resultados = resultado["resultados"]

    print(json.dumps({"saida": str(saida.resolve())}, ensure_ascii=False))
    print()
    print("=== Resumo da previsão individual ===")
    print(f"  séries avaliadas : {resumo['series_avaliadas']}")
    print(f"  assimétricas     : {resumo['assimetricos']} (r⁺ prevê melhor que r⁻)")
    print(f"  não assimétricas : {resumo['nao_assimetricos']}")
    print()

    if not resultados:
        print("Nenhuma série com dados suficientes.")
        return

    # séries onde o modelo "só r⁺" vence o "só r⁻" (fora da amostra)
    assimetricas = [r for r in resultados if r["assimetrico"]]
    assimetricas.sort(
        key=lambda r: (-(r["so_pos"]["r2_os"] - r["so_neg"]["r2_os"]), -r["n_teste"])
    )

    print("=== Séries onde a alta prevê melhor que a baixa (assimétricas) ===")
    print(
        f"{'produto':<16}{'mercado':<18}{'n_test':>7}  "
        f"{'R²_OS r⁺':>10}{'R²_OS r⁻':>10}{'R²_OS compl.':>12}{'imp r⁺':>10}{'imp r⁻':>10}"
    )
    for r in assimetricas[:20]:
        print(
            f"{r['produto']:<16}{r['mercado']:<18}{r['n_teste']:>7}  "
            f"{r['so_pos']['r2_os']:>10.3f}{r['so_neg']['r2_os']:>10.3f}"
            f"{r['completo']['r2_os']:>12.3f}"
            f"{r['imp_pos']:>10.2g}{r['imp_neg']:>10.2g}"
        )
    print()
    print("Legenda: R²_OS > 0 = melhor que o benchmark 'no-change'. 'imp r⁺' e")
    print("'imp r⁻' são a permutation importance (fora da amostra) somada das")
    print("features de alta e de baixa, respectivamente.")
    print("(a lista mostra no máximo as 20 mais assimétricas)")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
