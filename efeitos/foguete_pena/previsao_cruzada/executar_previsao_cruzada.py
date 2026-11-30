#!/usr/bin/env python3
"""Previsão cruzada do Efeito Foguete e Pena (árvores, walk-forward).

Para cada relação significativa de Granger `origem -> destino`, um modelo de
árvore prevê o retorno do destino usando as features da origem, separando a
informação de alta (`r⁺_origem`) da de baixa (`r⁻_origem`).

Validação **walk-forward** (janela expansiva): cada ano de teste usa como
treino TODO o passado. Assim os dados de 2022 a 2026 são aproveitados sem
vazamento temporal.

Exemplo:
    python executar_previsao_cruzada.py \
        resultados/granger/granger.sqlite \
        --output-db resultados/efeitos/foguete_pena/previsao_cruzada.sqlite
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance


SCHEMA_VERSION = 2
FREQUENCIA_PADRAO = "semanal"
MIN_DIAS_SEMANA_PADRAO = 3
MIN_OBS_TREINO = 60
MIN_OBS_TESTE = 15

LAGS = (1, 2, 3, 5, 7)


@dataclass(frozen=True)
class Configuracao:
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
        default=Path("resultados/efeitos/foguete_pena/previsao_cruzada.sqlite"),
        help="SQLite que receberá os resultados da previsão cruzada",
    )
    parser.add_argument(
        "--min-obs-treino",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_MIN_OBS_TREINO", str(MIN_OBS_TREINO))),
        help="mínimo de observações no treino de cada janela",
    )
    parser.add_argument(
        "--min-obs-teste",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_MIN_OBS_TESTE", str(MIN_OBS_TESTE))),
        help="mínimo de observações no teste de cada janela",
    )
    parser.add_argument(
        "--frequencia",
        default=valor_ambiente("FOGUETE_PENA_FREQUENCIA", FREQUENCIA_PADRAO),
        help="diaria, semanal ou 'Nd' para agregar a cada N dias úteis (ex.: 2d, 10d)",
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


def carregar_relacoes(connection: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT par_id, produto, origem, destino, lag_selecionado
        FROM relacoes_granger_significativas
        ORDER BY produto, origem, destino
    """
    return pd.read_sql_query(query, connection)


def carregar_pares(connection: sqlite3.Connection, par_ids: list[int]) -> pd.DataFrame:
    if not par_ids:
        return pd.DataFrame()
    placeholders = ",".join("?" for _ in par_ids)
    query = f"""
        SELECT par_id, produto, data_cotacao, periodo,
               mercado_a, mercado_b, retorno_a, retorno_b, segmento_par
        FROM series_pares
        WHERE par_id IN ({placeholders})
        ORDER BY par_id, data_cotacao
    """
    frame = pd.read_sql_query(query, connection, params=par_ids)
    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    frame["retorno_a"] = pd.to_numeric(frame["retorno_a"], errors="coerce")
    frame["retorno_b"] = pd.to_numeric(frame["retorno_b"], errors="coerce")
    return frame


def agregar_par(
    serie_o: pd.Series, serie_d: pd.Series, frequencia: str, min_obs: int
) -> tuple[pd.Series, pd.Series]:
    """Agrega os retornos de origem e destino na granularidade pedida.

    - `diaria`: mantém os retornos diários;
    - `semanal`: soma por semana (fechando na sexta), exigindo `min_obs` dias;
    - `Nd` (ex.: `2d`, `10d`): soma janelas não sobrepostas de N observações
      consecutivas, mantendo apenas janelas completas.
    """
    frame = pd.DataFrame({"origem": serie_o, "destino": serie_d}).sort_index()
    if frequencia == "diaria":
        return frame["origem"], frame["destino"]
    if frequencia == "semanal":
        soma = frame.resample("W-FRI").sum()
        contagem = frame["origem"].resample("W-FRI").count()
        soma = soma[contagem >= min_obs]
        return soma["origem"], soma["destino"]
    n = int(frequencia[:-1])
    limpo = frame.dropna(subset=["origem", "destino"])
    chaves = np.arange(len(limpo)) // n
    soma = limpo.groupby(chaves).sum()
    contagem = limpo.groupby(chaves).size()
    datas_fim = limpo.groupby(chaves)["origem"].apply(lambda s: s.index[-1])
    soma = soma[contagem == n]
    soma.index = pd.DatetimeIndex(datas_fim.loc[soma.index].to_numpy())
    return soma["origem"], soma["destino"]


def construir_features(r_origem: pd.Series, r_destino: pd.Series) -> pd.DataFrame:
    origem = r_origem.astype(float)
    destino = r_destino.astype(float)
    dados = pd.DataFrame(index=origem.index)
    dados["r_origem"] = origem
    dados["r_pos"] = origem.clip(lower=0)
    dados["r_neg"] = origem.clip(upper=0)
    dados["abs_r_origem"] = origem.abs()
    dados["r_destino"] = destino
    for lag in LAGS:
        dados[f"r_origem_lag{lag}"] = origem.shift(lag)
        dados[f"r_pos_lag{lag}"] = dados["r_pos"].shift(lag)
        dados[f"r_neg_lag{lag}"] = dados["r_neg"].shift(lag)
        dados[f"r_destino_lag{lag}"] = destino.shift(lag)
    dados["vol7"] = origem.rolling(7).std()
    dados["vol21"] = origem.rolling(21).std()
    dados["dia_semana"] = origem.index.day_of_week
    dados["mes"] = origem.index.month
    dados["alvo"] = destino.shift(-1)
    return dados


FEATURES_POS = ["r_pos"] + [f"r_pos_lag{lag}" for lag in LAGS]
FEATURES_NEG = ["r_neg"] + [f"r_neg_lag{lag}" for lag in LAGS]
FEATURES_BASE = (
    ["r_origem", "abs_r_origem"]
    + [f"r_origem_lag{lag}" for lag in LAGS]
    + ["r_destino"]
    + [f"r_destino_lag{lag}" for lag in LAGS]
    + ["vol7", "vol21", "dia_semana", "mes"]
)
FEATURES_COMPLETO = FEATURES_BASE + FEATURES_POS + FEATURES_NEG


def avaliar_regressao(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse_modelo = float(np.mean((y_true - y_pred) ** 2))
    mse_bench = float(np.mean(y_true**2))
    r2_os = 1.0 - mse_modelo / mse_bench if mse_bench > 0 else float("nan")
    f = 2.0 * y_true * y_pred
    cw = float(f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))) if len(f) > 1 and f.std(ddof=1) > 0 else float("nan")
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


def diebold_mariano(
    y_true: pd.Series, pred1: np.ndarray, pred2: np.ndarray
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p1 = np.asarray(pred1, dtype=float)
    p2 = np.asarray(pred2, dtype=float)
    d = (y - p1) ** 2 - (y - p2) ** 2
    d = d[np.isfinite(d)]
    if len(d) < 2 or d.std(ddof=1) == 0:
        return {"dm": float("nan"), "p": float("nan")}
    dm = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    p = float(2 * stats.norm.sf(abs(dm)))
    return {"dm": dm, "p": p}


def avaliar_fold(treino: pd.DataFrame, teste: pd.DataFrame) -> dict:
    ytre = treino["alvo"]
    yte = teste["alvo"]

    pred_persistencia = teste["r_destino"].to_numpy()
    persistencia = avaliar_regressao(yte, pred_persistencia)

    def rodar(features: list[str], regressor) -> np.ndarray:
        modelo = regressor(random_state=42)
        modelo.fit(treino[features], ytre)
        return modelo.predict(teste[features])

    pred_pos = rodar(FEATURES_POS, GradientBoostingRegressor)
    pred_neg = rodar(FEATURES_NEG, GradientBoostingRegressor)
    pred_completo = rodar(FEATURES_COMPLETO, GradientBoostingRegressor)
    pred_floresta = rodar(FEATURES_COMPLETO, RandomForestRegressor)

    so_pos = avaliar_regressao(yte, pred_pos)
    so_neg = avaliar_regressao(yte, pred_neg)
    completo = avaliar_regressao(yte, pred_completo)
    floresta = avaliar_regressao(yte, pred_floresta)
    dm = diebold_mariano(yte, pred_pos, pred_neg)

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

    assimetrico = bool(so_pos["r2_os"] > so_neg["r2_os"])
    return {
        "n_treino": int(len(treino)),
        "n_teste": int(len(teste)),
        "persistencia": persistencia,
        "so_pos": so_pos,
        "so_neg": so_neg,
        "completo": completo,
        "floresta": floresta,
        "dm": dm["dm"],
        "dm_p": dm["p"],
        "imp_pos": imp_pos,
        "imp_neg": imp_neg,
        "assimetrico": assimetrico,
        "confirmado": bool(
            assimetrico
            and so_pos["r2_os"] > 0
            and so_neg["r2_os"] <= 0
            and dm["dm"] < -1.96
            and imp_pos > imp_neg
        ),
    }


def avaliar_relacao_walkforward(
    r_origem: pd.Series, r_destino: pd.Series, config: Configuracao
) -> dict | None:
    dados = construir_features(r_origem, r_destino)
    anos = sorted({int(a) for a in dados.index.year})
    folds: list[dict] = []
    for ano in anos:
        treino = dados[dados.index.year < ano].dropna()
        teste = dados[dados.index.year == ano].dropna()
        if len(treino) < config.min_obs_treino or len(teste) < config.min_obs_teste:
            continue
        fold = avaliar_fold(treino, teste)
        fold["ano_teste"] = ano
        folds.append(fold)
    if not folds:
        return None

    # médias simples sobre os folds
    r2_pos_medio = float(np.mean([f["so_pos"]["r2_os"] for f in folds]))
    r2_neg_medio = float(np.mean([f["so_neg"]["r2_os"] for f in folds]))
    r2_comp_medio = float(np.mean([f["completo"]["r2_os"] for f in folds]))
    r2_floresta_medio = float(np.mean([f["floresta"]["r2_os"] for f in folds]))
    r2_pers_medio = float(np.mean([f["persistencia"]["r2_os"] for f in folds]))
    dm_medio = float(np.mean([f["dm"] for f in folds]))
    imp_pos_medio = float(np.mean([f["imp_pos"] for f in folds]))
    imp_neg_medio = float(np.mean([f["imp_neg"] for f in folds]))

    return {
        "n_folds": len(folds),
        "anos_teste": [f["ano_teste"] for f in folds],
        "n_treino": int(np.mean([f["n_treino"] for f in folds])),
        "n_teste": int(np.mean([f["n_teste"] for f in folds])),
        "r2_os_persistencia": r2_pers_medio,
        "r2_os_so_pos": r2_pos_medio,
        "r2_os_so_neg": r2_neg_medio,
        "r2_os_completo": r2_comp_medio,
        "r2_os_floresta": r2_floresta_medio,
        "dm": dm_medio,
        "imp_pos": imp_pos_medio,
        "imp_neg": imp_neg_medio,
        "assimetrico": bool(r2_pos_medio > r2_neg_medio),
        "folds_assimetricos": int(sum(1 for f in folds if f["assimetrico"])),
        "folds_confirmados": int(sum(1 for f in folds if f["confirmado"])),
        "confirmado": any(f["confirmado"] for f in folds),
    }


def criar_esquema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE execucoes_previsao_cruzada (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT,
            banco_origem TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE previsoes_relacoes (
            produto TEXT NOT NULL,
            origem TEXT NOT NULL,
            destino TEXT NOT NULL,
            lag_granger INTEGER,
            n_folds INTEGER NOT NULL,
            anos_teste TEXT NOT NULL,
            n_treino INTEGER NOT NULL,
            n_teste INTEGER NOT NULL,
            r2_os_persistencia REAL,
            r2_os_so_pos REAL,
            r2_os_so_neg REAL,
            r2_os_completo REAL,
            r2_os_floresta REAL,
            dm_medio REAL,
            imp_pos REAL,
            imp_neg REAL,
            folds_assimetricos INTEGER NOT NULL,
            folds_confirmados INTEGER NOT NULL,
            assimetrico INTEGER NOT NULL,
            confirmado INTEGER NOT NULL,
            PRIMARY KEY (produto, origem, destino)
        );

        CREATE TABLE resumo_previsao_cruzada (
            indicador TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        );
        """
    )


def inserir_relacao(
    connection: sqlite3.Connection,
    produto: str,
    origem: str,
    destino: str,
    lag: int | None,
    registro: dict,
) -> None:
    connection.execute(
        """
        INSERT INTO previsoes_relacoes (
            produto, origem, destino, lag_granger, n_folds, anos_teste,
            n_treino, n_teste, r2_os_persistencia, r2_os_so_pos, r2_os_so_neg,
            r2_os_completo, r2_os_floresta, dm_medio, imp_pos, imp_neg,
            folds_assimetricos, folds_confirmados, assimetrico, confirmado
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            produto, origem, destino, lag, registro["n_folds"],
            json.dumps(registro["anos_teste"]),
            registro["n_treino"], registro["n_teste"],
            registro["r2_os_persistencia"], registro["r2_os_so_pos"],
            registro["r2_os_so_neg"], registro["r2_os_completo"],
            registro["r2_os_floresta"], registro["dm"],
            registro["imp_pos"], registro["imp_neg"],
            registro["folds_assimetricos"], registro["folds_confirmados"],
            int(registro["assimetrico"]), int(registro["confirmado"]),
        ),
    )


def construir_banco(args: argparse.Namespace) -> dict:
    source_path = Path(args.input_db)
    output = Path(args.output_db)
    output.parent.mkdir(parents=True, exist_ok=True)

    config = Configuracao(
        min_obs_treino=args.min_obs_treino,
        min_obs_teste=args.min_obs_teste,
        frequencia=args.frequencia,
        min_dias_semana=args.min_dias_semana,
    )
    if config.frequencia not in ("diaria", "semanal") and not re.fullmatch(
        r"\d+d", config.frequencia
    ):
        raise ValueError(
            "frequência deve ser 'diaria', 'semanal' ou 'Nd' (ex.: '2d', '10d')"
        )

    source = abrir_origem(source_path)
    relacoes = carregar_relacoes(source)
    if relacoes.empty:
        raise ValueError("nenhuma relação significativa de Granger encontrada")
    par_ids = sorted(set(relacoes["par_id"].tolist()))
    pares = carregar_pares(source, par_ids)
    if pares.empty:
        raise ValueError("nenhum par encontrado no período informado")

    handle = tempfile.NamedTemporaryFile(
        prefix=".previsao-cruzada-",
        suffix=".tmp.sqlite",
        dir=output.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()

    target: sqlite3.Connection | None = None
    parametros = {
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
            INSERT INTO execucoes_previsao_cruzada (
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
        for relacao in relacoes.itertuples(index=False):
            par_id = int(relacao.par_id)
            origem = str(relacao.origem)
            destino = str(relacao.destino)
            produto = str(relacao.produto)
            lag = relacao.lag_selecionado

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

            r_origem, r_destino = agregar_par(
                r_origem, r_destino, config.frequencia, config.min_dias_semana
            )

            registro = avaliar_relacao_walkforward(r_origem, r_destino, config)
            if registro is None:
                continue
            inserir_relacao(target, produto, origem, destino, lag, registro)
            resultados.append(
                {
                    "produto": produto,
                    "origem": origem,
                    "destino": destino,
                    "lag_granger": lag,
                    **registro,
                }
            )

        n_assimetricos = sum(1 for r in resultados if r["assimetrico"])
        n_confirmados = sum(1 for r in resultados if r["confirmado"])
        resumo = {
            "relacoes_avaliadas": len(resultados),
            "assimetricas": n_assimetricos,
            "confirmadas": n_confirmados,
        }
        target.executemany(
            "INSERT INTO resumo_previsao_cruzada(indicador, valor) VALUES (?, ?)",
            [(k, str(v)) for k, v in resumo.items()],
        )
        target.execute(
            """
            UPDATE execucoes_previsao_cruzada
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
    print("=== Resumo da previsão cruzada (walk-forward) ===")
    print(f"  relações avaliadas : {resumo['relacoes_avaliadas']}")
    print(f"  assimétricas       : {resumo['assimetricas']} (média r⁺ > média r⁻)")
    print(f"  confirmadas        : {resumo['confirmadas']} (≥1 janela confirma)")
    print()

    if not resultados:
        print("Nenhuma relação com dados suficientes.")
        return

    assimetricas = [r for r in resultados if r["assimetrico"]]
    assimetricas.sort(
        key=lambda r: (-(r["r2_os_so_pos"] - r["r2_os_so_neg"]), -r["n_folds"])
    )

    print("=== Relações onde a alta da origem prevê melhor que a baixa ===")
    print(
        f"{'produto':<14}{'origem -> destino':<28}{'folds':>6}  "
        f"{'R²_OS r⁺':>9}{'R²_OS r⁻':>9}{'R²_OS compl.':>11}{'conf':>6}"
    )
    for r in assimetricas[:25]:
        print(
            f"{r['produto']:<14}{r['origem'] + ' -> ' + r['destino']:<28}{r['n_folds']:>6}  "
            f"{r['r2_os_so_pos']:>9.3f}{r['r2_os_so_neg']:>9.3f}"
            f"{r['r2_os_completo']:>11.3f}"
            f"{str(r['folds_confirmados']) + '/' + str(r['n_folds']):>6}"
        )
    print()
    print("Legenda: médias dos R²_OS sobre as janelas walk-forward (2024, 2025, 2026).")
    print("'conf' = nº de janelas confirmadas / nº de janelas testadas.")
    print("(a lista mostra no máximo as 25 mais assimétricas)")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
