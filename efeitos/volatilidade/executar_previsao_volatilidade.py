#!/usr/bin/env python3
"""Prevê volatilidade alta nos próximos dias para cada produto e entreposto.

O programa usa retornos diários observados do banco de Granger. O limite de
volatilidade alta é aprendido separadamente por série, somente nos alvos
completos do treino. O teste final oficial não é aceito; uma análise
suplementar explicitamente identificada pode reutilizar esse período.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SCHEMA_VERSION = 1
HORIZON_PADRAO = 5
QUANTIL_PADRAO = 0.90
MIN_ALVOS_TREINO_PADRAO = 100
JANELAS = (5, 10, 20)
LAGS = (1, 2, 3, 5)
CONTEXTO_SECUNDARIO_REUTILIZADO = "secundaria_reutilizada"


@dataclass(frozen=True)
class Contexto:
    inicio: date
    corte_treino: date
    fim_validacao: date


CONTEXTOS = {
    "validacao_1": Contexto(
        inicio=date(2022, 1, 4),
        corte_treino=date(2023, 12, 31),
        fim_validacao=date(2024, 12, 31),
    ),
    "validacao_2": Contexto(
        inicio=date(2022, 1, 4),
        corte_treino=date(2024, 12, 31),
        fim_validacao=date(2025, 10, 31),
    ),
    CONTEXTO_SECUNDARIO_REUTILIZADO: Contexto(
        inicio=date(2022, 1, 4),
        corte_treino=date(2025, 10, 31),
        fim_validacao=date(2026, 10, 31),
    ),
}

COLUNAS_CATEGORICAS = ["produto", "mercado", "mes", "dia_semana"]
COLUNAS_NUMERICAS = [
    "ano",
    "retorno_atual",
    "retorno_absoluto_atual",
    *[f"retorno_lag_{lag}" for lag in LAGS],
    *[
        coluna
        for janela in JANELAS
        for coluna in (
            f"volatilidade_historica_{janela}",
            f"media_retorno_{janela}",
            f"cobertura_observada_{janela}",
        )
    ],
]


def agora_iso() -> str:
    return datetime.now(UTC).isoformat()


def sha256_arquivo(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(8 * 1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_db",
        type=Path,
        help="Banco de séries temporais do Granger",
    )
    parser.add_argument(
        "--contexto",
        choices=tuple(CONTEXTOS),
        required=True,
        help=(
            "Contexto a avaliar; secundaria_reutilizada é suplementar e "
            "reutiliza o período final já usado por Efeito Dominó"
        ),
    )
    parser.add_argument(
        "--confirmar-reuso-periodo-final",
        action="store_true",
        help=(
            "confirma explicitamente que a análise secundária reutiliza o "
            "período final e não é um teste independente"
        ),
    )
    parser.add_argument(
        "--output-db",
        type=Path,
        help="SQLite de saída (por padrão, um arquivo por validação)",
    )
    parser.add_argument(
        "--horizonte",
        type=int,
        default=HORIZON_PADRAO,
        help="número de retornos observados futuros usados no alvo",
    )
    parser.add_argument(
        "--quantil",
        type=float,
        default=QUANTIL_PADRAO,
        help="quantil de treino usado como limite de volatilidade alta",
    )
    parser.add_argument(
        "--min-alvos-treino",
        type=int,
        default=MIN_ALVOS_TREINO_PADRAO,
        help="mínimo de alvos completos de treino para estimar cada limite",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="substitui uma saída existente somente após uma execução válida",
    )
    return parser


def validar_confirmacao_reuso(contexto: str, confirmar: bool) -> None:
    if contexto == CONTEXTO_SECUNDARIO_REUTILIZADO and not confirmar:
        raise ValueError(
            "a análise secundaria_reutilizada exige "
            "--confirmar-reuso-periodo-final"
        )
    if contexto != CONTEXTO_SECUNDARIO_REUTILIZADO and confirmar:
        raise ValueError(
            "--confirmar-reuso-periodo-final só se aplica a "
            "secundaria_reutilizada"
        )


def abrir_origem(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"banco de Granger não encontrado: {path}")
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    colunas = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(series_temporais)")
    }
    necessarias = {
        "produto",
        "mercado",
        "data_cotacao",
        "periodo",
        "observado",
        "segmento_serie",
        "retorno_log",
    }
    if not necessarias.issubset(colunas):
        connection.close()
        raise ValueError(
            "series_temporais não contém as colunas necessárias: "
            f"{sorted(necessarias - colunas)}"
        )
    return connection


def carregar_series(
    connection: sqlite3.Connection, contexto: Contexto
) -> pd.DataFrame:
    frame = pd.read_sql_query(
        """
        SELECT produto, mercado, data_cotacao, periodo, observado,
               segmento_serie, retorno_log
        FROM series_temporais
        ORDER BY produto, mercado, data_cotacao
        """,
        connection,
    )
    if frame.empty:
        raise ValueError("o banco não contém séries temporais")

    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    frame["retorno_log"] = pd.to_numeric(frame["retorno_log"], errors="coerce")
    frame["observado"] = pd.to_numeric(frame["observado"], errors="raise").astype(int)
    frame = frame[
        frame["data_cotacao"].dt.date.between(contexto.inicio, contexto.fim_validacao)
    ].copy()
    if frame.empty:
        raise ValueError("não há séries no intervalo do contexto escolhido")

    periodo_esperado = np.where(
        frame["data_cotacao"].dt.date <= contexto.corte_treino,
        "treino",
        "teste",
    )
    divergentes = frame["periodo"].to_numpy() != periodo_esperado
    if divergentes.any():
        raise ValueError(
            "o campo periodo do banco de Granger não corresponde ao contexto "
            "temporal informado"
        )
    if frame.duplicated(["produto", "mercado", "data_cotacao"]).any():
        raise ValueError("há datas duplicadas em uma série produto-mercado")
    return frame


def retornos_observados(frame: pd.DataFrame) -> pd.Series:
    observado = frame["observado"].eq(1)
    anterior_observado = frame["observado"].shift(1).eq(1)
    mesmo_segmento = frame["segmento_serie"].eq(frame["segmento_serie"].shift(1))
    valido = observado & anterior_observado & mesmo_segmento
    return frame["retorno_log"].where(valido)


def construir_amostras_serie(
    frame: pd.DataFrame,
    contexto: Contexto,
    horizonte: int,
) -> pd.DataFrame:
    """Cria alvos futuros completos e atributos disponíveis na data de previsão."""
    frame = frame.sort_values("data_cotacao").copy()
    frame = frame.set_index("data_cotacao", drop=False)
    frame["retorno_observado"] = retornos_observados(frame)
    saidas: list[pd.DataFrame] = []

    for _, segmento in frame.dropna(subset=["segmento_serie"]).groupby(
        "segmento_serie", sort=False
    ):
        retornos = segmento["retorno_observado"]
        atributos = pd.DataFrame(index=segmento.index)
        atributos["retorno_atual"] = retornos
        atributos["retorno_absoluto_atual"] = retornos.abs()
        for lag in LAGS:
            atributos[f"retorno_lag_{lag}"] = retornos.shift(lag)
        for janela in JANELAS:
            janela_retornos = retornos.rolling(janela, min_periods=1)
            atributos[f"volatilidade_historica_{janela}"] = janela_retornos.std(
                ddof=0
            )
            atributos[f"media_retorno_{janela}"] = janela_retornos.mean()
            atributos[f"cobertura_observada_{janela}"] = (
                janela_retornos.count() / janela
            )

        datas_futuras = pd.concat(
            {
                f"retorno_{passo}": retornos.shift(-passo)
                for passo in range(1, horizonte + 1)
            },
            axis=1,
        )
        data_fim_alvo = pd.Series(
            segmento.index, index=segmento.index
        ).shift(-horizonte)
        alvo_completo = datas_futuras.notna().all(axis=1)
        volatilidade_futura = np.sqrt((datas_futuras**2).sum(axis=1))

        atributos["produto"] = segmento["produto"].astype(str)
        atributos["mercado"] = segmento["mercado"].astype(str)
        atributos["ano"] = segmento.index.year
        atributos["mes"] = segmento.index.month.astype(str)
        atributos["dia_semana"] = segmento.index.day_of_week.astype(str)
        atributos["data_fim_alvo"] = data_fim_alvo
        atributos["volatilidade_futura"] = volatilidade_futura
        atributos["split"] = np.where(
            segmento.index.date <= contexto.corte_treino,
            "treino",
            "validacao",
        )

        inicio = pd.Timestamp(contexto.inicio)
        corte = pd.Timestamp(contexto.corte_treino)
        fim = pd.Timestamp(contexto.fim_validacao)
        data_inicio_alvo = segmento.index
        treino_valido = (
            (atributos["split"] == "treino")
            & (data_inicio_alvo >= inicio)
            & (data_fim_alvo <= corte)
        )
        validacao_valida = (
            (atributos["split"] == "validacao")
            & (data_inicio_alvo > corte)
            & (data_fim_alvo <= fim)
        )
        mascara = alvo_completo & (treino_valido | validacao_valida)
        if mascara.any():
            atributos["data_cotacao"] = segmento.index
            saidas.append(atributos.loc[mascara].reset_index(drop=True))

    if not saidas:
        return pd.DataFrame()
    return pd.concat(saidas, ignore_index=True)


def aplicar_limites_de_treino(
    amostras: pd.DataFrame,
    quantil: float,
    minimo_alvos: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aprende um limite por série usando exclusivamente alvos do treino."""
    conjuntos: list[pd.DataFrame] = []
    limites: list[dict[str, object]] = []

    for (produto, mercado), grupo in amostras.groupby(
        ["produto", "mercado"], sort=True
    ):
        treino = grupo[grupo["split"] == "treino"]
        limite: float | None = None
        motivo: str | None = None
        taxa_positiva: float | None = None
        if len(treino) < minimo_alvos:
            motivo = "alvos_de_treino_insuficientes"
        else:
            limite = float(treino["volatilidade_futura"].quantile(quantil))
            y_treino = (treino["volatilidade_futura"] > limite).astype(int)
            taxa_positiva = float(y_treino.mean())
            if y_treino.nunique() < 2:
                motivo = "treino_sem_duas_classes"

        limites.append(
            {
                "produto": produto,
                "mercado": mercado,
                "quantil": quantil,
                "limite": limite,
                "n_alvos_treino": len(treino),
                "taxa_positiva_treino": taxa_positiva,
                "status": "incluida" if motivo is None else "excluida",
                "motivo_exclusao": motivo,
            }
        )
        if motivo is not None:
            continue

        grupo = grupo.copy()
        grupo["limite_volatilidade"] = limite
        grupo["alvo_alto"] = (
            grupo["volatilidade_futura"] > limite
        ).astype(int)
        conjuntos.append(grupo)

    if not conjuntos:
        raise ValueError(
            "nenhuma série tem alvos de treino suficientes e ambas as classes; "
            "reveja --min-alvos-treino e --quantil"
        )
    resultado = pd.concat(conjuntos, ignore_index=True)
    treino_global = resultado[resultado["split"] == "treino"]["alvo_alto"]
    if treino_global.nunique() < 2:
        raise ValueError("o conjunto global de treino não contém ambas as classes")
    return resultado, pd.DataFrame(limites)


def criar_preprocessador() -> ColumnTransformer:
    numerico = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="median", add_indicator=True)),
            ("escala", StandardScaler()),
        ]
    )
    categorico = Pipeline(
        steps=[
            (
                "imputacao",
                SimpleImputer(strategy="constant", fill_value="<ausente>"),
            ),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numericos", numerico, COLUNAS_NUMERICAS),
            ("categoricos", categorico, COLUNAS_CATEGORICAS),
        ],
        remainder="drop",
    )


def construir_modelos() -> dict[str, Pipeline]:
    return {
        "regressao_logistica": Pipeline(
            [
                ("preprocessador", criar_preprocessador()),
                (
                    "modelo",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=2_000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocessador", criar_preprocessador()),
                (
                    "modelo",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("preprocessador", criar_preprocessador()),
                (
                    "modelo",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.05,
                        max_depth=2,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def calcular_metricas(y: np.ndarray, probabilidades: np.ndarray) -> dict[str, object]:
    previsoes = (probabilidades >= 0.5).astype(int)
    duas_classes = np.unique(y).size == 2
    return {
        "n_amostras": int(len(y)),
        "positivos": int(y.sum()),
        "taxa_positiva": float(y.mean()),
        "limiar_decisao": 0.5,
        "f1": float(f1_score(y, previsoes, zero_division=0)),
        "precisao": float(precision_score(y, previsoes, zero_division=0)),
        "revocacao": float(recall_score(y, previsoes, zero_division=0)),
        "acuracia_balanceada": float(balanced_accuracy_score(y, previsoes)),
        "mcc": float(matthews_corrcoef(y, previsoes)),
        "pr_auc": (
            float(average_precision_score(y, probabilidades))
            if duas_classes
            else None
        ),
        "roc_auc": (
            float(roc_auc_score(y, probabilidades)) if duas_classes else None
        ),
        "brier": float(brier_score_loss(y, probabilidades)),
        "verdadeiros_positivos": int(((y == 1) & (previsoes == 1)).sum()),
        "falsos_positivos": int(((y == 0) & (previsoes == 1)).sum()),
        "verdadeiros_negativos": int(((y == 0) & (previsoes == 0)).sum()),
        "falsos_negativos": int(((y == 1) & (previsoes == 0)).sum()),
    }


def avaliar_modelos(
    amostras: pd.DataFrame,
    nomes_modelos: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    treino = amostras[amostras["split"] == "treino"].copy()
    validacao = amostras[amostras["split"] == "validacao"].copy()
    if treino.empty or validacao.empty:
        raise ValueError("o contexto não produziu amostras para treino e validação")

    y_treino = treino["alvo_alto"].to_numpy(dtype=int)
    y_validacao = validacao["alvo_alto"].to_numpy(dtype=int)
    if np.unique(y_treino).size < 2:
        raise ValueError("o treino global precisa conter ambas as classes")

    X_treino = treino[COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS]
    X_validacao = validacao[COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS]
    saidas: list[pd.DataFrame] = []
    metricas: list[dict[str, object]] = []

    probabilidades_por_modelo: dict[str, np.ndarray] = {
        "baseline_prior": np.full(len(validacao), float(y_treino.mean())),
        "baseline_persistencia": (
            validacao["volatilidade_historica_5"].to_numpy(dtype=float)
            > validacao["limite_volatilidade"].to_numpy(dtype=float)
        ).astype(float),
    }

    catalogo_modelos = construir_modelos()
    if nomes_modelos is None:
        modelos = catalogo_modelos
    else:
        desconhecidos = set(nomes_modelos) - set(catalogo_modelos)
        if desconhecidos or not nomes_modelos or len(set(nomes_modelos)) != len(
            nomes_modelos
        ):
            raise ValueError(
                "selecione modelos conhecidos, sem duplicatas: "
                f"{sorted(desconhecidos)}"
            )
        modelos = {nome: catalogo_modelos[nome] for nome in nomes_modelos}

    for nome, modelo in modelos.items():
        modelo.fit(X_treino, y_treino)
        probabilidades_por_modelo[nome] = modelo.predict_proba(X_validacao)[:, 1]

    for nome, probabilidades in probabilidades_por_modelo.items():
        metricas.append(
            {"modelo": nome, **calcular_metricas(y_validacao, probabilidades)}
        )
        previsoes = (probabilidades >= 0.5).astype(int)
        resultado = validacao[
            [
                "produto",
                "mercado",
                "data_cotacao",
                "data_fim_alvo",
                "volatilidade_futura",
                "limite_volatilidade",
                "alvo_alto",
            ]
        ].copy()
        resultado["modelo"] = nome
        resultado["probabilidade_alta"] = probabilidades
        resultado["previsao_alta"] = previsoes
        saidas.append(resultado)

    return pd.concat(saidas, ignore_index=True), pd.DataFrame(metricas)


def criar_esquema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE execucoes_volatilidade (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            contexto TEXT NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT NOT NULL,
            banco_origem TEXT NOT NULL,
            banco_origem_sha256 TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status = 'concluida')
        );

        CREATE TABLE limites_volatilidade (
            produto TEXT NOT NULL,
            mercado TEXT NOT NULL,
            quantil REAL NOT NULL,
            limite REAL,
            n_alvos_treino INTEGER NOT NULL,
            taxa_positiva_treino REAL,
            status TEXT NOT NULL,
            motivo_exclusao TEXT,
            PRIMARY KEY (produto, mercado)
        );

        CREATE TABLE metricas_volatilidade (
            modelo TEXT PRIMARY KEY,
            n_amostras INTEGER NOT NULL,
            positivos INTEGER NOT NULL,
            taxa_positiva REAL NOT NULL,
            limiar_decisao REAL NOT NULL,
            f1 REAL NOT NULL,
            precisao REAL NOT NULL,
            revocacao REAL NOT NULL,
            acuracia_balanceada REAL NOT NULL,
            mcc REAL NOT NULL,
            pr_auc REAL,
            roc_auc REAL,
            brier REAL NOT NULL,
            verdadeiros_positivos INTEGER NOT NULL,
            falsos_positivos INTEGER NOT NULL,
            verdadeiros_negativos INTEGER NOT NULL,
            falsos_negativos INTEGER NOT NULL
        );

        CREATE TABLE previsoes_volatilidade (
            id INTEGER PRIMARY KEY,
            produto TEXT NOT NULL,
            mercado TEXT NOT NULL,
            data_cotacao TEXT NOT NULL,
            data_fim_alvo TEXT NOT NULL,
            volatilidade_futura REAL NOT NULL,
            limite_volatilidade REAL NOT NULL,
            alvo_alto INTEGER NOT NULL CHECK (alvo_alto IN (0, 1)),
            modelo TEXT NOT NULL,
            probabilidade_alta REAL NOT NULL,
            previsao_alta INTEGER NOT NULL CHECK (previsao_alta IN (0, 1)),
            UNIQUE (produto, mercado, data_cotacao, modelo)
        );
        """
    )


def gravar_saida(
    output: Path,
    input_db: Path,
    contexto: str,
    parametros: dict[str, object],
    limites: pd.DataFrame,
    previsoes: pd.DataFrame,
    metricas: pd.DataFrame,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=".volatilidade-",
        suffix=".tmp.sqlite",
        dir=output.parent,
        delete=False,
    )
    temporario = Path(handle.name)
    handle.close()
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(temporario)
        criar_esquema(connection)
        connection.execute(
            """
            INSERT INTO execucoes_volatilidade (
                schema_version, contexto, iniciada_em, concluida_em,
                banco_origem, banco_origem_sha256, parametros_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'concluida')
            """,
            (
                SCHEMA_VERSION,
                contexto,
                parametros["iniciada_em"],
                agora_iso(),
                str(input_db.resolve()),
                sha256_arquivo(input_db),
                json.dumps(parametros, ensure_ascii=False, sort_keys=True),
            ),
        )
        limites.to_sql(
            "limites_volatilidade", connection, if_exists="append", index=False
        )
        metricas.to_sql(
            "metricas_volatilidade", connection, if_exists="append", index=False
        )
        previsoes.assign(
            data_cotacao=previsoes["data_cotacao"].dt.strftime("%Y-%m-%d"),
            data_fim_alvo=previsoes["data_fim_alvo"].dt.strftime("%Y-%m-%d"),
        ).to_sql(
            "previsoes_volatilidade",
            connection,
            if_exists="append",
            index=False,
        )
        connection.commit()
        verificacao = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if verificacao != "ok":
            raise RuntimeError(f"saída SQLite inválida: {verificacao}")
        connection.close()
        connection = None
        os.replace(temporario, output)
    except Exception:
        if connection is not None:
            connection.close()
        temporario.unlink(missing_ok=True)
        raise


def executar(args: argparse.Namespace) -> Path:
    validar_confirmacao_reuso(
        args.contexto, args.confirmar_reuso_periodo_final
    )
    input_db = args.input_db.resolve()
    contexto = CONTEXTOS[args.contexto]
    output = args.output_db or Path(
        f"resultados/efeitos/volatilidade/{args.contexto}.sqlite"
    )
    output = output.resolve()
    if output == input_db:
        raise ValueError("o banco de saída não pode ser o banco de entrada")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"a saída já existe; use --overwrite: {output}")
    if args.horizonte < 1:
        raise ValueError("--horizonte deve ser pelo menos 1")
    if not 0 < args.quantil < 1:
        raise ValueError("--quantil deve estar entre 0 e 1")
    if args.min_alvos_treino < 2:
        raise ValueError("--min-alvos-treino deve ser pelo menos 2")

    inicio = agora_iso()
    parametros: dict[str, object] = {
        "contexto": args.contexto,
        "tipo_avaliacao": (
            "secundaria_nao_independente"
            if args.contexto == CONTEXTO_SECUNDARIO_REUTILIZADO
            else "validacao_temporal"
        ),
        "periodo_final_reutilizado": (
            args.contexto == CONTEXTO_SECUNDARIO_REUTILIZADO
        ),
        "inicio": contexto.inicio.isoformat(),
        "corte_treino": contexto.corte_treino.isoformat(),
        "fim_validacao": contexto.fim_validacao.isoformat(),
        "horizonte": args.horizonte,
        "quantil": args.quantil,
        "min_alvos_treino": args.min_alvos_treino,
        "janelas_historicas": list(JANELAS),
        "lags": list(LAGS),
        "iniciada_em": inicio,
    }

    source = abrir_origem(input_db)
    try:
        series = carregar_series(source, contexto)
    finally:
        source.close()

    amostras: list[pd.DataFrame] = []
    for _, grupo in series.groupby(["produto", "mercado"], sort=True):
        resultado = construir_amostras_serie(grupo, contexto, args.horizonte)
        if not resultado.empty:
            amostras.append(resultado)
    if not amostras:
        raise ValueError("nenhuma amostra completa foi formada")

    todas = pd.concat(amostras, ignore_index=True)
    rotuladas, limites = aplicar_limites_de_treino(
        todas, args.quantil, args.min_alvos_treino
    )
    modelos_congelados = (
        ("regressao_logistica",)
        if args.contexto == CONTEXTO_SECUNDARIO_REUTILIZADO
        else None
    )
    previsoes, metricas = avaliar_modelos(rotuladas, modelos_congelados)
    gravar_saida(
        output,
        input_db,
        args.contexto,
        parametros,
        limites,
        previsoes,
        metricas,
    )
    print(
        json.dumps(
            {
                "saida": str(output),
                "contexto": args.contexto,
                "series_incluidas": int((limites["status"] == "incluida").sum()),
                "series_excluidas": int((limites["status"] == "excluida").sum()),
                "amostras_validacao": int(
                    rotuladas["split"].eq("validacao").sum()
                ),
            },
            ensure_ascii=False,
        )
    )
    print(metricas.to_string(index=False))
    return output


def main(argv: list[str] | None = None) -> int:
    parser = criar_parser()
    args = parser.parse_args(argv)
    try:
        executar(args)
    except (FileNotFoundError, FileExistsError, ValueError) as erro:
        parser.error(str(erro))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
