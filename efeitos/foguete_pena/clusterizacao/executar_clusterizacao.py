#!/usr/bin/env python3
"""Clusterização descritiva das séries de preços (produto × entreposto).

Extrai características descritivas de cada série (tendência, volatilidade,
forma da distribuição e as três assinaturas de assimetria do Foguete e Pena) e
agrupa as séries com K-Means, para descobrir os "tipos" naturais de
comportamento.

Exemplo:
    python executar_clusterizacao.py \
        resultados/granger/granger.sqlite \
        --output-db resultados/efeitos/foguete_pena/clusterizacao.sqlite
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler


SCHEMA_VERSION = 1
K_PADRAO = 4
MIN_OBS = 50

FEATURES = [
    "vol",
    "skew",
    "log_razao_magnitude",
    "log_razao_frequencia",
    "autocorr_1",
]

# As assinaturas do Foguete e Pena (agora em escala log, simétricas em torno de 0)
ASSINATURAS_FOGUETE = {
    "log_razao_magnitude": "> 0 (alta maior que baixa)",
    "log_razao_frequencia": "< 0 (mais baixas que altas)",
}


@dataclass(frozen=True)
class Configuracao:
    k: int
    min_obs: int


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
        default=Path("resultados/efeitos/foguete_pena/clusterizacao.sqlite"),
        help="SQLite que receberá as séries clusterizadas",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_K", str(K_PADRAO))),
        help="número de clusters (K-Means)",
    )
    parser.add_argument(
        "--min-obs",
        type=int,
        default=int(valor_ambiente("FOGUETE_PENA_MIN_OBS", str(MIN_OBS))),
        help="mínimo de observações para avaliar uma série",
    )
    return parser


def abrir_origem(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"banco de Granger não encontrado: {path}")
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def carregar_retornos(connection: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT produto, mercado, data_cotacao, retorno_log
        FROM series_temporais
        WHERE retorno_log IS NOT NULL
        ORDER BY produto, mercado, data_cotacao
    """
    frame = pd.read_sql_query(query, connection)
    frame["retorno_log"] = pd.to_numeric(frame["retorno_log"], errors="coerce")
    frame = frame.dropna(subset=["retorno_log"])
    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    return frame


def comprimentos_runs(sinais: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    altas: list[int] = []
    baixas: list[int] = []
    atual = 0
    comprimento = 0
    for s in sinais:
        if s == 0 or s != atual:
            if atual == 1 and comprimento > 0:
                altas.append(comprimento)
            elif atual == -1 and comprimento > 0:
                baixas.append(comprimento)
            atual = s if s != 0 else 0
            comprimento = 1 if s != 0 else 0
        else:
            comprimento += 1
    if atual == 1 and comprimento > 0:
        altas.append(comprimento)
    elif atual == -1 and comprimento > 0:
        baixas.append(comprimento)
    return np.array(altas, dtype=float), np.array(baixas, dtype=float)


def extrair_features(retornos: pd.Series) -> dict[str, float] | None:
    r = retornos.astype(float).dropna()
    # remove dias sem mudança de preço (retorno ~0): o preço é "grudento" e os
    # zeros inflariam skew/magnitude artificialmente
    r = r[r.abs() > 1e-12]
    if len(r) < 50:
        return None
    # winsoriza os retornos (corta os dias extremos) para reduzir o ruído
    lim_inf = float(r.quantile(0.01))
    lim_sup = float(r.quantile(0.99))
    r = r.clip(lim_inf, lim_sup)

    up = r[r > 0]
    down = r[r < 0]
    if len(up) == 0 or len(down) == 0:
        return None

    mediana_up = float(up.median())
    mediana_down_abs = float(down.abs().median())
    razao_mag = mediana_up / mediana_down_abs if mediana_down_abs > 0 else float("nan")
    razao_freq = float(len(up)) / float(len(down))
    return {
        "vol": float(r.std()),
        "skew": float(r.skew()),
        "log_razao_magnitude": float(np.log(razao_mag)) if razao_mag > 0 else float("nan"),
        "log_razao_frequencia": float(np.log(razao_freq)) if razao_freq > 0 else float("nan"),
        "autocorr_1": float(r.autocorr(lag=1)),
    }


def criar_esquema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE execucoes_clusterizacao (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT,
            banco_origem TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE series_clusterizadas (
            produto TEXT NOT NULL,
            mercado TEXT NOT NULL,
            vol REAL, skew REAL,
            log_razao_magnitude REAL, log_razao_frequencia REAL,
            autocorr_1 REAL,
            cluster INTEGER NOT NULL,
            pca_1 REAL, pca_2 REAL,
            PRIMARY KEY (produto, mercado)
        );

        CREATE TABLE perfis_clusters (
            cluster INTEGER PRIMARY KEY,
            tamanho INTEGER NOT NULL,
            vol REAL, skew REAL,
            log_razao_magnitude REAL, log_razao_frequencia REAL,
            autocorr_1 REAL
        );

        CREATE TABLE resumo_clusterizacao (
            indicador TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        );
        """
    )


def construir_banco(args: argparse.Namespace) -> dict:
    source_path = Path(args.input_db)
    output = Path(args.output_db)
    output.parent.mkdir(parents=True, exist_ok=True)

    config = Configuracao(k=args.k, min_obs=args.min_obs)

    source = abrir_origem(source_path)
    retornos = carregar_retornos(source)

    # extrai features por série
    registros: list[dict] = []
    for (produto, mercado), grupo in retornos.groupby(["produto", "mercado"], sort=True):
        grupo = grupo.sort_values("data_cotacao")
        serie = grupo.set_index("data_cotacao")["retorno_log"]
        if serie.notna().sum() < config.min_obs:
            continue
        feats = extrair_features(serie)
        if feats is None:
            continue
        registros.append({"produto": produto, "mercado": mercado, **feats})

    if len(registros) < config.k:
        raise ValueError("poucas séries para o número de clusters informado")

    frame = pd.DataFrame(registros)
    X = frame[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    # winsoriza as próprias features (corta outliers como a banana prata@foz)
    for col in FEATURES:
        lo = float(X[col].quantile(0.01))
        hi = float(X[col].quantile(0.99))
        X[col] = X[col].clip(lo, hi)
    X_std = RobustScaler().fit_transform(X)

    kmeans = KMeans(n_clusters=config.k, n_init=10, random_state=42).fit(X_std)
    frame["cluster"] = kmeans.labels_
    pca = PCA(n_components=2, random_state=42).fit(X_std)
    coord = pca.transform(X_std)
    frame["pca_1"] = coord[:, 0]
    frame["pca_2"] = coord[:, 1]

    silhueta = (
        float(silhouette_score(X_std, kmeans.labels_))
        if config.k > 1
        else float("nan")
    )

    perfis = (
        frame.groupby("cluster")[FEATURES]
        .mean()
        .reset_index()
        .rename(columns={"cluster": "cluster"})
    )
    perfis["tamanho"] = frame.groupby("cluster").size().to_numpy()

    handle = tempfile.NamedTemporaryFile(
        prefix=".clusterizacao-", suffix=".tmp.sqlite", dir=output.parent, delete=False
    )
    temporary = Path(handle.name)
    handle.close()

    target: sqlite3.Connection | None = None
    parametros = {"k": config.k, "min_obs": config.min_obs}
    try:
        target = sqlite3.connect(temporary)
        target.execute("PRAGMA journal_mode = DELETE")
        criar_esquema(target)
        target.execute(
            """
            INSERT INTO execucoes_clusterizacao (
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

        colunas = ["produto", "mercado", *FEATURES, "cluster", "pca_1", "pca_2"]
        frame[colunas].to_sql(
            "series_clusterizadas",
            target,
            if_exists="append",
            index=False,
        )
        perfis.to_sql("perfis_clusters", target, if_exists="append", index=False)

        resumo = {
            "series_clusterizadas": len(frame),
            "k": config.k,
            "silhueta": silhueta,
        }
        target.executemany(
            "INSERT INTO resumo_clusterizacao(indicador, valor) VALUES (?, ?)",
            [(k, str(v)) for k, v in resumo.items()],
        )
        target.execute(
            """
            UPDATE execucoes_clusterizacao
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
        return {
            "saida": output,
            "resumo": resumo,
            "perfis": perfis,
            "frame": frame,
        }
    except Exception:
        if target is not None:
            target.close()
        source.close()
        temporary.unlink(missing_ok=True)
        raise


def imprimir_resumo(resultado: dict) -> None:
    saida = resultado["saida"]
    resumo = resultado["resumo"]
    perfis = resultado["perfis"]
    frame = resultado["frame"]

    print(json.dumps({"saida": str(saida.resolve())}, ensure_ascii=False))
    print()
    print("=== Clusterização descritiva das séries ===")
    print(f"  séries clusterizadas : {resumo['series_clusterizadas']}")
    print(f"  clusters (k)         : {resumo['k']}")
    print(f"  silhueta             : {resumo['silhueta']:.3f}")
    print()
    print("=== Perfil de cada cluster (médias das features) ===")
    colunas = ["cluster", "tamanho", "vol", "skew", "log_razao_magnitude",
               "log_razao_frequencia", "autocorr_1"]
    print(perfis[colunas].round(3).to_string(index=False))
    print()
    print("Assinaturas do Foguete e Pena:")
    for f, d in ASSINATURAS_FOGUETE.items():
        print(f"  {f}: {d}")
    print()
    print("=== Exemplos por cluster (até 5 séries cada) ===")
    for cluster in sorted(frame["cluster"].unique()):
        amostra = frame[frame["cluster"] == cluster].head(5)
        linhas = " | ".join(
            f"{r.produto}@{r.mercado}" for r in amostra.itertuples()
        )
        print(f"  cluster {cluster}: {linhas}")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
