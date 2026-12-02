#!/usr/bin/env python3
"""Previsão cruzada do Efeito Foguete e Pena (árvores, walk-forward).

Para cada relação significativa de Granger `origem -> destino`, compara um
modelo **simétrico** (usa apenas o retorno `r` da origem) com um modelo
**assimétrico** (separa `r⁺` e `r⁻`). Se o assimétrico prever melhor fora da
amostra (teste de Diebold–Mariano por fold, combinado e com FDR), a assimetria
é preditiva — o "Foguete e Pena".

Validação **walk-forward** somente sobre o período de treino (o teste final
permanece protegido e não é consultado).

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
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression


SCHEMA_VERSION = 3
FREQUENCIA_PADRAO = "semanal"
MIN_DIAS_SEMANA_PADRAO = 3
MIN_OBS_TREINO = 50
MIN_OBS_TESTE = 12

LAGS = (1, 3, 7)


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
        help="SQLite que receberá os resultados",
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
        default=valor_ambiente("FOGUETE_PENA_FREQUENCIA", FREQUENCIA_PADRAO),
        help="diaria, semanal ou 'Nd' (ex.: 2d, 10d)",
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
    """Carrega SOMENTE o período de treino (o teste final fica protegido)."""
    if not par_ids:
        return pd.DataFrame()
    placeholders = ",".join("?" for _ in par_ids)
    query = f"""
        SELECT par_id, produto, data_cotacao, mercado_a, mercado_b,
               retorno_a, retorno_b, segmento_par
        FROM series_pares
        WHERE periodo = 'treino' AND par_id IN ({placeholders})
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
    frame = pd.DataFrame({"origem": serie_o, "destino": serie_d}).sort_index()
    if frequencia == "diaria":
        return frame["origem"], frame["destino"]
    if frequencia == "semanal":
        soma = frame.resample("W-FRI").sum(min_count=1)
        contagem = frame["origem"].resample("W-FRI").count()
        soma = soma[contagem >= min_obs]
        return soma["origem"], soma["destino"]
    n = int(frequencia[:-1])
    limpo = frame.dropna(subset=["origem", "destino"])
    chaves = np.arange(len(limpo)) // n
    soma = limpo.groupby(chaves).sum(min_count=1)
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
    dados["dia_semana"] = origem.index.day_of_week
    dados["mes"] = origem.index.month
    dados["alvo"] = destino.shift(-1)
    return dados


# Modelo SIMÉTRICO: só o retorno bruto (sem separar alta/baixa)
FEATURES_SIMETRICO = (
    ["r_origem", "abs_r_origem"]
    + [f"r_origem_lag{lag}" for lag in LAGS]
    + ["r_destino"]
    + [f"r_destino_lag{lag}" for lag in LAGS]
    + ["vol7", "dia_semana", "mes"]
)
# Modelo ASSIMÉTRICO: acrescenta a separação r⁺ / r⁻
FEATURES_ASSIMETRICO = (
    FEATURES_SIMETRICO
    + ["r_pos", "r_neg"]
    + [f"r_pos_lag{lag}" for lag in LAGS]
    + [f"r_neg_lag{lag}" for lag in LAGS]
)

# Baseline "só destino" (autorregressão + calendário): isola o sinal de
# transmissão da origem.
FEATURES_DESTINO_ONLY = (
    ["r_destino"]
    + [f"r_destino_lag{lag}" for lag in LAGS]
    + ["dia_semana", "mes"]
)

# Para o teste linear de assimetria da ORIGEM (sem colinearidade).
LINEAR_FEATURES = (
    ["r_pos", "r_neg"]
    + [f"r_origem_lag{lag}" for lag in LAGS]
    + ["r_destino"]
    + [f"r_destino_lag{lag}" for lag in LAGS]
    + ["vol7", "dia_semana", "mes"]
)


def teste_wald_assimetria(treino: pd.DataFrame) -> dict:
    """OLS da transmissão com r⁺ e r⁻ da origem separados + Wald β⁺ = β⁻."""
    dados = treino.copy()
    X = sm.add_constant(dados[LINEAR_FEATURES].astype(float))
    modelo = sm.OLS(dados["alvo"].astype(float), X).fit()
    beta_pos = float(modelo.params["r_pos"])
    beta_neg = float(modelo.params["r_neg"])
    cov = modelo.cov_params()
    var_diff = (
        cov.loc["r_pos", "r_pos"]
        + cov.loc["r_neg", "r_neg"]
        - 2 * cov.loc["r_pos", "r_neg"]
    )
    wald = (beta_pos - beta_neg) / np.sqrt(var_diff) if var_diff > 0 else float("nan")
    p = 2 * stats.norm.sf(abs(wald))
    return {"beta_pos": beta_pos, "beta_neg": beta_neg, "wald": wald, "p": p}


def avaliar_regressao(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse_modelo = float(np.mean((y_true - y_pred) ** 2))
    mse_bench = float(np.mean(y_true**2))
    r2_os = 1.0 - mse_modelo / mse_bench if mse_bench > 0 else float("nan")
    mascara = y_true != 0
    acerto = (
        float(np.mean(np.sign(y_pred[mascara]) == np.sign(y_true[mascara])))
        if mascara.any()
        else float("nan")
    )
    return {
        "r2_os": r2_os,
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(mse_modelo)),
        "acerto_direcao": acerto,
    }


def diebold_mariano(
    y_true: pd.Series, pred_simetrico: np.ndarray, pred_assimetrico: np.ndarray
) -> tuple[float, float]:
    """DM unilateral: d = erro²(simétrico) − erro²(assimétrico).

    Se d > 0, o assimétrico erra menos (é melhor). Retorna (estatística, p).
    """
    y = np.asarray(y_true, dtype=float)
    p1 = np.asarray(pred_simetrico, dtype=float)
    p2 = np.asarray(pred_assimetrico, dtype=float)
    d = (y - p1) ** 2 - (y - p2) ** 2
    d = d[np.isfinite(d)]
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan"), float("nan")
    dm = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    p = float(stats.norm.sf(dm))  # unilateral: P(DM > dm)
    return dm, p


def combinar_p_valores(p_vals: list[float]) -> float:
    """Combina p-valores de múltiplos folds pelo método de Stouffer."""
    validos = [p for p in p_vals if np.isfinite(p) and 0 < p <= 1]
    if not validos:
        return float("nan")
    z = stats.norm.ppf(1.0 - np.array(validos))
    z_comb = float(z.sum() / np.sqrt(len(validos)))
    return float(stats.norm.sf(z_comb))


def avaliar_fold(treino: pd.DataFrame, teste: pd.DataFrame) -> dict:
    ytre = treino["alvo"]
    yte = teste["alvo"]

    # Random Forest (base, regularizada)
    rf_sim = RandomForestRegressor(
        n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42
    ).fit(treino[FEATURES_SIMETRICO], ytre)
    pred_rf_sim = rf_sim.predict(teste[FEATURES_SIMETRICO])

    rf_asim = RandomForestRegressor(
        n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42
    ).fit(treino[FEATURES_ASSIMETRICO], ytre)
    pred_rf_asim = rf_asim.predict(teste[FEATURES_ASSIMETRICO])

    # Gradient Boosting (raso)
    gbm_sim = GradientBoostingRegressor(
        n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
    ).fit(treino[FEATURES_SIMETRICO], ytre)
    pred_gbm_sim = gbm_sim.predict(teste[FEATURES_SIMETRICO])

    gbm_asim = GradientBoostingRegressor(
        n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
    ).fit(treino[FEATURES_ASSIMETRICO], ytre)
    pred_gbm_asim = gbm_asim.predict(teste[FEATURES_ASSIMETRICO])

    # persistência (baseline)
    pred_pers = teste["r_destino"].to_numpy()

    # baseline "só destino" (autorregressão + calendário), sem a origem
    lr_destino = LinearRegression().fit(treino[FEATURES_DESTINO_ONLY], ytre)
    pred_destino = lr_destino.predict(teste[FEATURES_DESTINO_ONLY])

    # teste linear de assimetria da origem (Wald β⁺ = β⁻)
    wald = teste_wald_assimetria(treino)

    sim_rf = avaliar_regressao(yte, pred_rf_sim)
    asim_rf = avaliar_regressao(yte, pred_rf_asim)
    sim_gbm = avaliar_regressao(yte, pred_gbm_sim)
    asim_gbm = avaliar_regressao(yte, pred_gbm_asim)
    pers = avaliar_regressao(yte, pred_pers)
    destino_only = avaliar_regressao(yte, pred_destino)

    # DM: assimétrico vs simétrico (RF)
    dm_rf, p_rf = diebold_mariano(yte, pred_rf_sim, pred_rf_asim)
    dm_gbm, p_gbm = diebold_mariano(yte, pred_gbm_sim, pred_gbm_asim)

    return {
        "n_treino": int(len(treino)),
        "n_teste": int(len(teste)),
        "persistencia": pers,
        "destino_only": destino_only,
        "simetrico_rf": sim_rf,
        "assimetrico_rf": asim_rf,
        "simetrico_gbm": sim_gbm,
        "assimetrico_gbm": asim_gbm,
        "dm_rf": dm_rf,
        "p_rf": p_rf,
        "dm_gbm": dm_gbm,
        "p_gbm": p_gbm,
        "wald": wald,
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

    def media(campo: str) -> float:
        return float(np.mean([f[campo]["r2_os"] for f in folds]))

    # p combinado (Stouffer) dos DMs por fold
    p_rf_comb = combinar_p_valores([f["p_rf"] for f in folds])
    p_gbm_comb = combinar_p_valores([f["p_gbm"] for f in folds])

    # Wald do último fold (maior treino) — teste de assimetria da origem
    wald_final = folds[-1]["wald"]

    return {
        "n_folds": len(folds),
        "anos_teste": [f["ano_teste"] for f in folds],
        "n_treino": int(np.mean([f["n_treino"] for f in folds])),
        "n_teste": int(np.mean([f["n_teste"] for f in folds])),
        "r2_os_persistencia": media("persistencia"),
        "r2_os_destino_only": media("destino_only"),
        "r2_os_simetrico_rf": media("simetrico_rf"),
        "r2_os_assimetrico_rf": media("assimetrico_rf"),
        "r2_os_simetrico_gbm": media("simetrico_gbm"),
        "r2_os_assimetrico_gbm": media("assimetrico_gbm"),
        "dm_rf": float(np.mean([f["dm_rf"] for f in folds])),
        "p_rf_combinado": p_rf_comb,
        "p_gbm_combinado": p_gbm_comb,
        "wald_beta_pos": wald_final["beta_pos"],
        "wald_beta_neg": wald_final["beta_neg"],
        "wald_estatistica": wald_final["wald"],
        "wald_p": wald_final["p"],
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
            r2_os_destino_only REAL,
            r2_os_simetrico_rf REAL,
            r2_os_assimetrico_rf REAL,
            r2_os_simetrico_gbm REAL,
            r2_os_assimetrico_gbm REAL,
            dm_rf REAL,
            p_rf_combinado REAL,
            p_gbm_combinado REAL,
            wald_beta_pos REAL,
            wald_beta_neg REAL,
            wald_estatistica REAL,
            wald_p REAL,
            q_valor_fdr REAL,
            significativo INTEGER NOT NULL,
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
    q_fdr: float,
    significativo: int,
) -> None:
    connection.execute(
        """
        INSERT INTO previsoes_relacoes (
            produto, origem, destino, lag_granger, n_folds, anos_teste,
            n_treino, n_teste, r2_os_persistencia, r2_os_destino_only,
            r2_os_simetrico_rf, r2_os_assimetrico_rf,
            r2_os_simetrico_gbm, r2_os_assimetrico_gbm, dm_rf,
            p_rf_combinado, p_gbm_combinado,
            wald_beta_pos, wald_beta_neg, wald_estatistica, wald_p,
            q_valor_fdr, significativo
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            produto, origem, destino, lag, registro["n_folds"],
            json.dumps(registro["anos_teste"]),
            registro["n_treino"], registro["n_teste"],
            registro["r2_os_persistencia"], registro["r2_os_destino_only"],
            registro["r2_os_simetrico_rf"], registro["r2_os_assimetrico_rf"],
            registro["r2_os_simetrico_gbm"], registro["r2_os_assimetrico_gbm"],
            registro["dm_rf"], registro["p_rf_combinado"],
            registro["p_gbm_combinado"],
            registro["wald_beta_pos"], registro["wald_beta_neg"],
            registro["wald_estatistica"], registro["wald_p"],
            q_fdr, significativo,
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
        raise ValueError("frequência deve ser 'diaria', 'semanal' ou 'Nd'")

    source = abrir_origem(source_path)
    relacoes = carregar_relacoes(source)
    if relacoes.empty:
        raise ValueError("nenhuma relação significativa de Granger encontrada")
    par_ids = sorted(set(relacoes["par_id"].tolist()))
    pares = carregar_pares(source, par_ids)
    if pares.empty:
        raise ValueError("nenhum par no período de treino")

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
        resultados.append(
            {"produto": produto, "origem": origem, "destino": destino,
             "lag_granger": lag, **registro}
        )

    # FDR (Benjamini–Hochberg) sobre o p do Wald (teste de assimetria)
    p_vals = [r["wald_p"] for r in resultados]
    q_vals: list[float] = []
    if p_vals:
        from statsmodels.stats.multitest import multipletests

        _, qs, _, _ = multipletests(
            [p if np.isfinite(p) else 1.0 for p in p_vals], method="fdr_bh"
        )
        q_vals = [float(q) for q in qs]
    else:
        q_vals = []

    significativos = [
        int(np.isfinite(q) and q < 0.05) for q in q_vals
    ]

    handle = tempfile.NamedTemporaryFile(
        prefix=".previsao-cruzada-", suffix=".tmp.sqlite", dir=output.parent, delete=False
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

        for r, q, sig in zip(resultados, q_vals, significativos):
            inserir_relacao(
                target, r["produto"], r["origem"], r["destino"],
                r["lag_granger"], r, q, sig,
            )

        n_sig = sum(significativos)
        resumo = {
            "relacoes_avaliadas": len(resultados),
            "assimetria_significativa": n_sig,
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
        return {"saida": output, "resumo": resumo, "resultados": resultados,
                "q_vals": q_vals, "significativos": significativos}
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
    q_vals = resultado["q_vals"]
    significativos = resultado["significativos"]

    print(json.dumps({"saida": str(saida.resolve())}, ensure_ascii=False))
    print()
    print("=== Resumo da previsão cruzada (transmissão origem -> destino) ===")
    print(f"  relações avaliadas          : {resumo['relacoes_avaliadas']}")
    print(f"  assimetria signif. (FDR 5%) : {resumo['assimetria_significativa']}")
    print()

    if not resultados:
        print("Nenhuma relação com dados suficientes.")
        return

    ordem = sorted(
        range(len(resultados)),
        key=lambda i: (resultados[i]["wald_p"]
                       if np.isfinite(resultados[i]["wald_p"]) else 1.0),
    )
    print("=== Relações (ordenadas por p do Wald de assimetria) ===")
    print(
        f"{'produto':<13}{'origem -> destino':<27}{'β⁺':>8}{'β⁻':>8}"
        f"{'Wald':>7}{'p':>7}{'q(FDR)':>8}{'*':>2}"
    )
    for i in ordem[:25]:
        r = resultados[i]
        p = r["wald_p"]
        q = q_vals[i]
        estrela = "*" if significativos[i] else ""
        print(
            f"{r['produto']:<13}{r['origem'] + ' -> ' + r['destino']:<27}"
            f"{r['wald_beta_pos']:>8.3f}{r['wald_beta_neg']:>8.3f}"
            f"{r['wald_estatistica']:>7.2f}{p:>7.3f}{q:>8.3f}{estrela:>2}"
        )
    print()
    print("Legenda: β⁺/β⁻ = resposta do destino à alta/baixa da origem (Wald linear).")
    print("Wald testa β⁺ = β⁻; p < 0,05 = assimetria na transmissão. * = FDR 5%.")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
