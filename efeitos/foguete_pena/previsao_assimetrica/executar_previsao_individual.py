#!/usr/bin/env python3
"""Previsão individual em PAINEL (simétrico vs assimétrico, self-prediction).

Em vez de um modelo por série (amostra minúscula), junta todas as séries
(produto × entreposto) em um único conjunto, com `produto` e `mercado` como
variáveis categóricas. Compara um modelo **simétrico** (usa só o retorno `r`)
com um **assimétrico** (`r⁺` e `r⁻` separados) e testa, por Diebold–Mariano,
se a separação da assimetria ajuda a prever.

Validação walk-forward por ano, somente sobre o período de treino (o teste
final permanece protegido).

Exemplo:
    python executar_previsao_individual.py \
        resultados/granger/granger.sqlite \
        --output-db resultados/efeitos/foguete_pena/previsao_individual.sqlite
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
MIN_OBS_TREINO = 200
MIN_OBS_TESTE = 50

LAGS = (1, 3, 7)

MELHORES_ENTREPOSTOS = (
    "recife",
    "curitiba",
    "maringa",
    "londrina",
    "foz-do-iguacu",
    "cascavel",
)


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
        default=Path("resultados/efeitos/foguete_pena/previsao_individual.sqlite"),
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


def carregar_retornos(connection: sqlite3.Connection, periodo: str) -> pd.DataFrame:
    query = """
        SELECT produto, mercado, data_cotacao, retorno_log
        FROM series_temporais
        WHERE periodo = ? AND retorno_log IS NOT NULL
        ORDER BY produto, mercado, data_cotacao
    """
    frame = pd.read_sql_query(query, connection, params=(periodo,))
    frame["retorno_log"] = pd.to_numeric(frame["retorno_log"], errors="coerce")
    frame = frame.dropna(subset=["retorno_log"])
    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    return frame


def agregar_serie(serie: pd.Series, frequencia: str, min_obs: int) -> pd.Series:
    if frequencia == "diaria":
        return serie
    if frequencia == "semanal":
        soma = serie.resample("W-FRI").sum(min_count=1)
        contagem = serie.resample("W-FRI").count()
        return soma[contagem >= min_obs]
    n = int(frequencia[:-1])
    limpo = serie.dropna()
    chaves = np.arange(len(limpo)) // n
    soma = limpo.groupby(chaves).sum(min_count=1)
    contagem = limpo.groupby(chaves).size()
    datas_fim = limpo.groupby(chaves).apply(lambda s: s.index[-1])
    soma = soma[contagem == n]
    soma.index = pd.DatetimeIndex(datas_fim.loc[soma.index].to_numpy())
    return soma


def construir_features_serie(serie: pd.Series) -> pd.DataFrame:
    r = serie.astype(float)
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
    dados["dia_semana"] = r.index.day_of_week
    dados["mes"] = r.index.month
    dados["alvo"] = r.shift(-1)
    return dados


NUMERICAS_SIMETRICO = (
    ["r", "abs_r"] + [f"r_lag{lag}" for lag in LAGS] + ["vol7", "dia_semana", "mes"]
)
NUMERICAS_ASSIMETRICO = (
    NUMERICAS_SIMETRICO
    + ["r_pos", "r_neg"]
    + [f"r_pos_lag{lag}" for lag in LAGS]
    + [f"r_neg_lag{lag}" for lag in LAGS]
)

# Para o teste linear de assimetria (sem "r" nem "abs_r", que são combinações
# lineares de r⁺ e r⁻ e causariam colinearidade).
LINEAR_FEATURES = [
    "r_pos", "r_neg", "r_lag1", "r_lag3", "r_lag7", "vol7", "dia_semana", "mes"
]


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


def combinar_p_valores(p_vals: list[float]) -> float:
    validos = [p for p in p_vals if np.isfinite(p) and 0 < p <= 1]
    if not validos:
        return float("nan")
    z = stats.norm.ppf(1.0 - np.array(validos))
    z_comb = float(z.sum() / np.sqrt(len(validos)))
    return float(stats.norm.sf(z_comb))


def construir_painel(retornos: pd.DataFrame, config: Configuracao) -> pd.DataFrame:
    partes: list[pd.DataFrame] = []
    for (produto, mercado), grupo in retornos.groupby(
        ["produto", "mercado"], sort=True
    ):
        if mercado not in MELHORES_ENTREPOSTOS:
            continue
        grupo = grupo.sort_values("data_cotacao")
        serie = grupo.set_index("data_cotacao")["retorno_log"]
        serie = agregar_serie(serie, config.frequencia, config.min_dias_semana)
        if serie.empty:
            continue
        feats = construir_features_serie(serie)
        feats["produto"] = produto
        feats["mercado"] = mercado
        partes.append(feats)
    if not partes:
        return pd.DataFrame()
    return pd.concat(partes)


def dm_semanal(
    y_true: pd.Series, pred_sim: np.ndarray, pred_asim: np.ndarray, datas
) -> tuple[float, float]:
    """Diebold–Mariano com agregação por semana (erros correlacionados)."""
    df = pd.DataFrame(
        {
            "y": np.asarray(y_true, dtype=float),
            "sim": np.asarray(pred_sim, dtype=float),
            "asim": np.asarray(pred_asim, dtype=float),
            "semana": pd.Series(datas).dt.to_period("W").astype(str).to_numpy(),
        }
    )
    df["d_sim"] = (df["y"] - df["sim"]) ** 2
    df["d_asim"] = (df["y"] - df["asim"]) ** 2
    sem = df.groupby("semana")[["d_sim", "d_asim"]].mean()
    d = sem["d_sim"] - sem["d_asim"]
    d = d[np.isfinite(d)]
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan"), float("nan")
    dm = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    p = float(stats.norm.sf(dm))
    return dm, p


def teste_wald_assimetria(treino: pd.DataFrame) -> dict:
    """OLS com r⁺ e r⁻ separados + teste de Wald H0: β⁺ = β⁻.

    Este é o teste que detecta assimetria em modelo linear (o desenho do
    Wen et al.), ao contrário das árvores, que já separam alta/baixa sozinhas.
    """
    dados = treino.copy()
    dummies = pd.get_dummies(dados[["produto", "mercado"]], drop_first=True)
    X = pd.concat([dados[LINEAR_FEATURES].astype(float), dummies.astype(float)], axis=1)
    X = sm.add_constant(X)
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


def avaliar(config: Configuracao, painel: pd.DataFrame) -> dict | None:
    # one-hot de produto e mercado (categorias conhecidas, sem vazamento)
    painel = pd.concat(
        [painel, pd.get_dummies(painel["produto"], prefix="prod"),
         pd.get_dummies(painel["mercado"], prefix="merc")],
        axis=1,
    )
    col_cat = [c for c in painel.columns if c.startswith(("prod_", "merc_"))]
    feats_sim = NUMERICAS_SIMETRICO + col_cat
    feats_asim = NUMERICAS_ASSIMETRICO + col_cat

    anos = sorted({int(a) for a in painel.index.year})
    folds: list[dict] = []
    for ano in anos:
        treino = painel[painel.index.year < ano].dropna()
        teste = painel[painel.index.year == ano].dropna()
        if len(treino) < config.min_obs_treino or len(teste) < config.min_obs_teste:
            continue
        ytre = treino["alvo"]
        yte = teste["alvo"]

        # benchmarks
        pred_pers = teste["r"].to_numpy()
        pred_media = np.full(len(yte), float(ytre.mean()))
        cal = LinearRegression().fit(treino[["mes", "dia_semana"]], ytre)
        pred_cal = cal.predict(teste[["mes", "dia_semana"]])

        rf_sim = RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42
        ).fit(treino[feats_sim], ytre)
        rf_asim = RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42
        ).fit(treino[feats_asim], ytre)
        gbm_sim = GradientBoostingRegressor(
            n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
        ).fit(treino[feats_sim], ytre)
        gbm_asim = GradientBoostingRegressor(
            n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42
        ).fit(treino[feats_asim], ytre)

        pred_rf_sim = rf_sim.predict(teste[feats_sim])
        pred_rf_asim = rf_asim.predict(teste[feats_asim])
        pred_gbm_sim = gbm_sim.predict(teste[feats_sim])
        pred_gbm_asim = gbm_asim.predict(teste[feats_asim])

        dm_rf, p_rf = dm_semanal(yte, pred_rf_sim, pred_rf_asim, teste.index)
        dm_gbm, p_gbm = dm_semanal(yte, pred_gbm_sim, pred_gbm_asim, teste.index)
        wald = teste_wald_assimetria(treino)

        folds.append(
            {
                "ano_teste": ano,
                "n_treino": int(len(treino)),
                "n_teste": int(len(teste)),
                "persistencia": avaliar_regressao(yte, pred_pers),
                "media_historica": avaliar_regressao(yte, pred_media),
                "so_calendario": avaliar_regressao(yte, pred_cal),
                "simetrico_rf": avaliar_regressao(yte, pred_rf_sim),
                "assimetrico_rf": avaliar_regressao(yte, pred_rf_asim),
                "simetrico_gbm": avaliar_regressao(yte, pred_gbm_sim),
                "assimetrico_gbm": avaliar_regressao(yte, pred_gbm_asim),
                "dm_rf": dm_rf,
                "p_rf": p_rf,
                "dm_gbm": dm_gbm,
                "p_gbm": p_gbm,
                "wald": wald,
            }
        )
    if not folds:
        return None

    def media(campo: str) -> float:
        return float(np.mean([f[campo]["r2_os"] for f in folds]))

    p_rf_comb = combinar_p_valores([f["p_rf"] for f in folds])
    p_gbm_comb = combinar_p_valores([f["p_gbm"] for f in folds])
    wald_final = folds[-1]["wald"]  # último fold = maior treino

    return {
        "n_folds": len(folds),
        "anos_teste": [f["ano_teste"] for f in folds],
        "n_treino": int(np.mean([f["n_treino"] for f in folds])),
        "n_teste": int(np.mean([f["n_teste"] for f in folds])),
        "r2_os_persistencia": media("persistencia"),
        "r2_os_media_historica": media("media_historica"),
        "r2_os_so_calendario": media("so_calendario"),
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

        CREATE TABLE execucoes_previsao_individual (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT,
            banco_origem TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE resultado_painel (
            id INTEGER PRIMARY KEY,
            n_folds INTEGER NOT NULL,
            anos_teste TEXT NOT NULL,
            n_treino INTEGER NOT NULL,
            n_teste INTEGER NOT NULL,
            r2_os_persistencia REAL,
            r2_os_media_historica REAL,
            r2_os_so_calendario REAL,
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
            wald_p REAL
        );

        CREATE TABLE resumo_previsao_individual (
            indicador TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        );
        """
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
    retornos = carregar_retornos(source, "treino")
    painel = construir_painel(retornos, config)
    if painel.empty:
        raise ValueError("nenhuma série no painel")

    registro = avaliar(config, painel)
    if registro is None:
        raise ValueError("nenhum fold com dados suficientes no painel")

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
        target.execute(
            """
            INSERT INTO resultado_painel (
                n_folds, anos_teste, n_treino, n_teste,
                r2_os_persistencia, r2_os_media_historica, r2_os_so_calendario,
                r2_os_simetrico_rf, r2_os_assimetrico_rf,
                r2_os_simetrico_gbm, r2_os_assimetrico_gbm, dm_rf,
                p_rf_combinado, p_gbm_combinado,
                wald_beta_pos, wald_beta_neg, wald_estatistica, wald_p
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                registro["n_folds"], json.dumps(registro["anos_teste"]),
                registro["n_treino"], registro["n_teste"],
                registro["r2_os_persistencia"], registro["r2_os_media_historica"],
                registro["r2_os_so_calendario"], registro["r2_os_simetrico_rf"],
                registro["r2_os_assimetrico_rf"], registro["r2_os_simetrico_gbm"],
                registro["r2_os_assimetrico_gbm"], registro["dm_rf"],
                registro["p_rf_combinado"], registro["p_gbm_combinado"],
                registro["wald_beta_pos"], registro["wald_beta_neg"],
                registro["wald_estatistica"], registro["wald_p"],
            ),
        )
        target.executemany(
            "INSERT INTO resumo_previsao_individual(indicador, valor) VALUES (?, ?)",
            [
                ("folds", str(registro["n_folds"])),
                ("p_rf_combinado", str(registro["p_rf_combinado"])),
                ("p_gbm_combinado", str(registro["p_gbm_combinado"])),
                ("wald_p", str(registro["wald_p"])),
            ],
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
        return {"saida": output, "registro": registro}
    except Exception:
        if target is not None:
            target.close()
        source.close()
        temporary.unlink(missing_ok=True)
        raise


def imprimir_resumo(resultado: dict) -> None:
    saida = resultado["saida"]
    r = resultado["registro"]

    print(json.dumps({"saida": str(saida.resolve())}, ensure_ascii=False))
    print()
    print("=== Previsão individual em painel (simétrico vs assimétrico) ===")
    print(f"  folds (anos de teste)     : {r['n_folds']} {r['anos_teste']}")
    print(f"  observações (treino/teste): {r['n_treino']} / {r['n_teste']}")
    print()
    print(f"  {'modelo':<22}{'R²_OS':>10}")
    print(f"  {'persistência':<22}{r['r2_os_persistencia']:>10.3f}")
    print(f"  {'média histórica':<22}{r['r2_os_media_historica']:>10.3f}")
    print(f"  {'só calendário':<22}{r['r2_os_so_calendario']:>10.3f}")
    print(f"  {'simétrico (RF)':<22}{r['r2_os_simetrico_rf']:>10.3f}")
    print(f"  {'assimétrico (RF)':<22}{r['r2_os_assimetrico_rf']:>10.3f}")
    print(f"  {'simétrico (GBM)':<22}{r['r2_os_simetrico_gbm']:>10.3f}")
    print(f"  {'assimétrico (GBM)':<22}{r['r2_os_assimetrico_gbm']:>10.3f}")
    print()
    print("  Teste de Diebold–Mariano (assimétrico vs simétrico, agrupado por semana):")
    print(f"    RF : DM={r['dm_rf']:+.2f}  p combinado={r['p_rf_combinado']:.3f}")
    print(f"    GBM: p combinado={r['p_gbm_combinado']:.3f}")
    print()
    print("  Teste de assimetria (modelo LINEAR + Wald, β⁺ = β⁻):")
    print(f"    β(r⁺) = {r['wald_beta_pos']:+.4f}   β(r⁻) = {r['wald_beta_neg']:+.4f}")
    print(f"    Wald = {r['wald_estatistica']:+.2f}   p = {r['wald_p']:.3f}")
    print()
    print("Legenda: R²_OS > 0 = melhor que 'não muda'. Wald: p < 0,05 = assimetria.")
    print("(o teste de assimetria correto é o linear+Wald; árvores não detectam)")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
