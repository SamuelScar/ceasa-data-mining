#!/usr/bin/env python3
"""Verifica a assimetria individual (Foguete e Pena) de cada série de preços.

Esta etapa lê os retornos diários da tabela `series_temporais` do banco de
Granger e, para cada produto e entreposto isoladamente, compara a forma como o
preço sobe com a forma como ele desce. Não há comparação entre mercados nem uso
das relações de Granger.

Para cada série são medidas três assinaturas:

1. magnitude   — a média das altas é maior que a média (absoluta) das baixas?
                 (teste de Mann-Whitney sobre |retorno| por sinal);
2. frequência  — há mais dias de baixa do que de alta?
                 (teste binomial);
3. duração     — as sequências consecutivas de baixa são mais longas que as de
                 alta? (teste de Mann-Whitney sobre o comprimento das runs).

Uma série confirma o efeito "foguete" quando as três assinaturas apontam na
direção esperada e ao menos uma é estatisticamente significativa.

Exemplo:
    python executar_assimetria_individual.py \
        resultados/granger/granger.sqlite \
        --output-db resultados/efeitos/foguete_pena/assimetria_individual.sqlite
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
PERIODO_PADRAO = "treino"
ALPHA_PADRAO = 0.05
MIN_OBS_GRUPO = 10
MIN_RUNS_GRUPO = 5


@dataclass(frozen=True)
class Configuracao:
    alpha: float
    min_obs_grupo: int
    min_runs_grupo: int
    periodo: str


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
            "resultados/efeitos/foguete_pena/assimetria_individual.sqlite"
        ),
        help="SQLite que receberá a caracterização da assimetria individual",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=float(valor_ambiente("FOGUETE_PENA_ALPHA", str(ALPHA_PADRAO))),
        help="nível de significância dos testes",
    )
    parser.add_argument(
        "--min-obs-grupo",
        type=int,
        default=int(
            valor_ambiente("FOGUETE_PENA_MIN_OBS_GRUPO", str(MIN_OBS_GRUPO))
        ),
        help="mínimo de observações em cada grupo (altas e baixas)",
    )
    parser.add_argument(
        "--min-runs-grupo",
        type=int,
        default=int(
            valor_ambiente("FOGUETE_PENA_MIN_RUNS_GRUPO", str(MIN_RUNS_GRUPO))
        ),
        help="mínimo de sequências consecutivas em cada sentido",
    )
    parser.add_argument(
        "--periodo",
        default=valor_ambiente("FOGUETE_PENA_PERIODO", PERIODO_PADRAO),
        help="período das séries consultado (treino por padrão)",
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
    """Lê os retornos do período de treino, agrupados por produto e mercado."""
    query = """
        SELECT
            produto,
            mercado,
            data_cotacao,
            segmento_serie,
            retorno_log
        FROM series_temporais
        WHERE periodo = ?
          AND retorno_log IS NOT NULL
        ORDER BY produto, mercado, data_cotacao
    """
    frame = pd.read_sql_query(query, connection, params=(periodo,))
    if frame.empty:
        raise ValueError("nenhum retorno encontrado no período informado")
    frame["retorno_log"] = pd.to_numeric(frame["retorno_log"], errors="coerce")
    frame = frame.dropna(subset=["retorno_log"])
    frame["data_cotacao"] = pd.to_datetime(frame["data_cotacao"], errors="raise")
    return frame


def comprimentos_runs(
    sinais: np.ndarray, segmentos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula os comprimentos das sequências consecutivas de alta e de baixa.

    `sinais` vale +1 para alta, -1 para baixa e 0 para retorno nulo. Uma
    sequência termina quando o sinal muda, quando o retorno é nulo ou quando o
    segmento da série muda.
    """
    altas: list[int] = []
    baixas: list[int] = []

    atual = 0
    comprimento = 0
    segmento_atual: int | None = None
    for sinal, segmento in zip(sinais, segmentos):
        fim_de_sequencia = (
            sinal == 0
            or sinal != atual
            or (atual != 0 and segmento != segmento_atual)
        )
        if fim_de_sequencia:
            if atual == 1 and comprimento > 0:
                altas.append(comprimento)
            elif atual == -1 and comprimento > 0:
                baixas.append(comprimento)
            if sinal == 0:
                atual = 0
                comprimento = 0
                segmento_atual = None
            else:
                atual = sinal
                comprimento = 1
                segmento_atual = segmento
        else:
            comprimento += 1

    if atual == 1 and comprimento > 0:
        altas.append(comprimento)
    elif atual == -1 and comprimento > 0:
        baixas.append(comprimento)
    return np.array(altas, dtype=float), np.array(baixas, dtype=float)


def assinatura_magnitude(retornos: pd.Series, alpha: float, min_obs: int) -> dict:
    altas = retornos[retornos > 0]
    baixas = retornos[retornos < 0]
    if len(altas) < min_obs or len(baixas) < min_obs:
        return {"avaliavel": False}
    u, p = stats.mannwhitneyu(
        altas.abs(), baixas.abs(), alternative="two-sided"
    )
    media_alta = float(altas.mean())
    media_baixa = float(baixas.abs().mean())
    direcao = "alta_maior" if media_alta > media_baixa else "baixa_maior"
    return {
        "avaliavel": True,
        "media_alta": media_alta,
        "media_baixa_abs": media_baixa,
        "mediana_alta": float(altas.median()),
        "mediana_baixa_abs": float(baixas.abs().median()),
        "p": float(p),
        "direcao": direcao,
        "significativa": bool(p < alpha),
    }


def assinatura_frequencia(retornos: pd.Series, alpha: float, min_obs: int) -> dict:
    altas = int((retornos > 0).sum())
    baixas = int((retornos < 0).sum())
    total = altas + baixas
    if altas < min_obs or baixas < min_obs:
        return {"avaliavel": False}
    resultado = stats.binomtest(altas, total, p=0.5)
    direcao = "mais_baixas" if baixas > altas else "mais_altas"
    return {
        "avaliavel": True,
        "n_altas": altas,
        "n_baixas": baixas,
        "p": float(resultado.pvalue),
        "direcao": direcao,
        "significativa": bool(resultado.pvalue < alpha),
    }


def assinatura_duracao(
    sinais: np.ndarray, segmentos: np.ndarray, alpha: float, min_runs: int
) -> dict:
    altas, baixas = comprimentos_runs(sinais, segmentos)
    if len(altas) < min_runs or len(baixas) < min_runs:
        return {"avaliavel": False}
    u, p = stats.mannwhitneyu(altas, baixas, alternative="two-sided")
    media_alta = float(altas.mean())
    media_baixa = float(baixas.mean())
    direcao = "baixa_mais_longa" if media_baixa > media_alta else "alta_mais_longa"
    return {
        "avaliavel": True,
        "n_runs_alta": int(len(altas)),
        "n_runs_baixa": int(len(baixas)),
        "media_run_alta": media_alta,
        "media_run_baixa": media_baixa,
        "p": float(p),
        "direcao": direcao,
        "significativa": bool(p < alpha),
    }


def classificar(assinaturas: dict[str, dict]) -> dict:
    direcoes_foguete = {
        "magnitude": "alta_maior",
        "frequencia": "mais_baixas",
        "duracao": "baixa_mais_longa",
    }
    if not all(v.get("avaliavel") for v in assinaturas.values()):
        return {
            "veredito": "insuficiente",
            "foguete": 0,
            "significativas": 0,
            "significativas_contrario": 0,
        }

    foguete = 0
    contrario = 0
    significativas_foguete = 0
    significativas_contrario = 0
    for nome, esperado in direcoes_foguete.items():
        item = assinaturas[nome]
        if item["direcao"] == esperado:
            foguete += 1
            if item["significativa"]:
                significativas_foguete += 1
        else:
            contrario += 1
            if item["significativa"]:
                significativas_contrario += 1

    if foguete == 3 and significativas_foguete >= 1:
        veredito = "foguete"
    elif contrario == 3 and significativas_contrario >= 1:
        veredito = "contrario"
    else:
        veredito = "simetrico"
    return {
        "veredito": veredito,
        "foguete": foguete,
        "significativas": significativas_foguete,
        "significativas_contrario": significativas_contrario,
    }


def criar_esquema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE execucoes_assimetria_individual (
            id INTEGER PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            iniciada_em TEXT NOT NULL,
            concluida_em TEXT,
            banco_origem TEXT NOT NULL,
            parametros_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE series_avaliadas (
            produto TEXT NOT NULL,
            mercado TEXT NOT NULL,
            n_observacoes INTEGER NOT NULL,
            n_altas INTEGER NOT NULL,
            n_baixas INTEGER NOT NULL,
            magnitude_avaliavel INTEGER NOT NULL,
            media_alta REAL,
            media_baixa_abs REAL,
            mediana_alta REAL,
            mediana_baixa_abs REAL,
            p_magnitude REAL,
            direcao_magnitude TEXT,
            significativa_magnitude INTEGER,
            frequencia_avaliavel INTEGER NOT NULL,
            p_frequencia REAL,
            direcao_frequencia TEXT,
            significativa_frequencia INTEGER,
            duracao_avaliavel INTEGER NOT NULL,
            n_runs_alta INTEGER,
            n_runs_baixa INTEGER,
            media_run_alta REAL,
            media_run_baixa REAL,
            p_duracao REAL,
            direcao_duracao TEXT,
            significativa_duracao INTEGER,
            assinaturas_foguete INTEGER NOT NULL,
            assinaturas_significativas INTEGER NOT NULL,
            veredito TEXT NOT NULL,
            PRIMARY KEY (produto, mercado)
        );

        CREATE TABLE resumo_assimetria_individual (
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
        INSERT INTO series_avaliadas (
            produto, mercado, n_observacoes, n_altas, n_baixas,
            magnitude_avaliavel, media_alta, media_baixa_abs,
            mediana_alta, mediana_baixa_abs, p_magnitude,
            direcao_magnitude, significativa_magnitude,
            frequencia_avaliavel, p_frequencia, direcao_frequencia,
            significativa_frequencia,
            duracao_avaliavel, n_runs_alta, n_runs_baixa,
            media_run_alta, media_run_baixa, p_duracao,
            direcao_duracao, significativa_duracao,
            assinaturas_foguete, assinaturas_significativas, veredito
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            produto, mercado, registro["n_observacoes"],
            registro["n_altas"], registro["n_baixas"],
            registro["magnitude_avaliavel"],
            registro.get("media_alta"), registro.get("media_baixa_abs"),
            registro.get("mediana_alta"), registro.get("mediana_baixa_abs"),
            registro.get("p_magnitude"), registro.get("direcao_magnitude"),
            registro.get("significativa_magnitude"),
            registro["frequencia_avaliavel"],
            registro.get("p_frequencia"), registro.get("direcao_frequencia"),
            registro.get("significativa_frequencia"),
            registro["duracao_avaliavel"],
            registro.get("n_runs_alta"), registro.get("n_runs_baixa"),
            registro.get("media_run_alta"), registro.get("media_run_baixa"),
            registro.get("p_duracao"), registro.get("direcao_duracao"),
            registro.get("significativa_duracao"),
            registro["assinaturas_foguete"], registro["assinaturas_significativas"],
            registro["veredito"],
        ),
    )


def construir_banco(args: argparse.Namespace) -> Path:
    source_path = Path(args.input_db)
    source = abrir_origem(source_path)
    output = Path(args.output_db)
    output.parent.mkdir(parents=True, exist_ok=True)

    config = Configuracao(
        alpha=args.alpha,
        min_obs_grupo=args.min_obs_grupo,
        min_runs_grupo=args.min_runs_grupo,
        periodo=args.periodo,
    )

    retornos = carregar_retornos(source, config.periodo)
    iniciada = agora_iso()
    parametros = {
        "alpha": config.alpha,
        "min_obs_grupo": config.min_obs_grupo,
        "min_runs_grupo": config.min_runs_grupo,
        "periodo": config.periodo,
    }

    handle = tempfile.NamedTemporaryFile(
        prefix=".assimetria-individual-",
        suffix=".tmp.sqlite",
        dir=output.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()

    target: sqlite3.Connection | None = None
    try:
        target = sqlite3.connect(temporary)
        target.execute("PRAGMA journal_mode = DELETE")
        criar_esquema(target)
        target.execute(
            """
            INSERT INTO execucoes_assimetria_individual (
                schema_version, iniciada_em, banco_origem, parametros_json, status
            ) VALUES (?, ?, ?, ?, 'executando')
            """,
            (
                SCHEMA_VERSION,
                iniciada,
                str(source_path),
                json.dumps(parametros, ensure_ascii=False, sort_keys=True),
            ),
        )

        contagem: dict[str, int] = {}
        todas: list[dict[str, object]] = []
        for (produto, mercado), grupo in retornos.groupby(
            ["produto", "mercado"], sort=True
        ):
            grupo = grupo.sort_values("data_cotacao")
            # remove dias sem mudança de preço (retorno ~0): o preço é "grudento"
            # e os zeros quebrariam as sequências de alta/baixa artificialmente
            grupo = grupo[grupo["retorno_log"].abs() > 1e-12]
            retornos_serie = grupo["retorno_log"]
            segmentos = grupo["segmento_serie"].to_numpy()

            n_altas = int((retornos_serie > 0).sum())
            n_baixas = int((retornos_serie < 0).sum())

            magnitude = assinatura_magnitude(
                retornos_serie, config.alpha, config.min_obs_grupo
            )
            frequencia = assinatura_frequencia(
                retornos_serie, config.alpha, config.min_obs_grupo
            )
            sinais = np.sign(retornos_serie.to_numpy(dtype=float))
            duracao = assinatura_duracao(
                sinais, segmentos, config.alpha, config.min_runs_grupo
            )

            assinaturas = {
                "magnitude": magnitude,
                "frequencia": frequencia,
                "duracao": duracao,
            }
            veredito = classificar(assinaturas)

            registro = {
                "n_observacoes": int(len(retornos_serie)),
                "n_altas": n_altas,
                "n_baixas": n_baixas,
                "magnitude_avaliavel": int(magnitude.get("avaliavel", False)),
                "media_alta": magnitude.get("media_alta"),
                "media_baixa_abs": magnitude.get("media_baixa_abs"),
                "mediana_alta": magnitude.get("mediana_alta"),
                "mediana_baixa_abs": magnitude.get("mediana_baixa_abs"),
                "p_magnitude": magnitude.get("p"),
                "direcao_magnitude": magnitude.get("direcao"),
                "significativa_magnitude": int(magnitude.get("significativa", False))
                if magnitude.get("avaliavel")
                else None,
                "frequencia_avaliavel": int(frequencia.get("avaliavel", False)),
                "p_frequencia": frequencia.get("p"),
                "direcao_frequencia": frequencia.get("direcao"),
                "significativa_frequencia": int(frequencia.get("significativa", False))
                if frequencia.get("avaliavel")
                else None,
                "duracao_avaliavel": int(duracao.get("avaliavel", False)),
                "n_runs_alta": duracao.get("n_runs_alta"),
                "n_runs_baixa": duracao.get("n_runs_baixa"),
                "media_run_alta": duracao.get("media_run_alta"),
                "media_run_baixa": duracao.get("media_run_baixa"),
                "p_duracao": duracao.get("p"),
                "direcao_duracao": duracao.get("direcao"),
                "significativa_duracao": int(duracao.get("significativa", False))
                if duracao.get("avaliavel")
                else None,
                "assinaturas_foguete": int(veredito["foguete"]),
                "assinaturas_significativas": int(veredito["significativas"]),
                "veredito": veredito["veredito"],
            }
            inserir_serie(target, produto, mercado, registro)
            contagem[veredito["veredito"]] = contagem.get(veredito["veredito"], 0) + 1
            todas.append(
                {
                    "produto": produto,
                    "mercado": mercado,
                    "n_observacoes": registro["n_observacoes"],
                    "magnitude": {
                        "direcao": magnitude.get("direcao"),
                        "p": magnitude.get("p"),
                        "significativa": magnitude.get("significativa", False),
                    },
                    "frequencia": {
                        "direcao": frequencia.get("direcao"),
                        "p": frequencia.get("p"),
                        "significativa": frequencia.get("significativa", False),
                    },
                    "duracao": {
                        "direcao": duracao.get("direcao"),
                        "p": duracao.get("p"),
                        "significativa": duracao.get("significativa", False),
                    },
                    "significativas": veredito["significativas"],
                    "significativas_contrario": veredito["significativas_contrario"],
                    "assinaturas_foguete": veredito["foguete"],
                    "veredito": veredito["veredito"],
                }
            )

        total = sum(contagem.values())
        resumo = {
            "series_avaliadas": total,
            "veredito_foguete": contagem.get("foguete", 0),
            "veredito_simetrico": contagem.get("simetrico", 0),
            "veredito_contrario": contagem.get("contrario", 0),
            "veredito_insuficiente": contagem.get("insuficiente", 0),
        }
        target.executemany(
            "INSERT INTO resumo_assimetria_individual(indicador, valor) VALUES (?, ?)",
            [(k, str(v)) for k, v in resumo.items()],
        )
        target.execute(
            """
            UPDATE execucoes_assimetria_individual
            SET concluida_em = ?, status = 'concluida'
            WHERE id = 1
            """,
            (agora_iso(),),
        )
        target.commit()
        target.close()
        source.close()
        os.replace(temporary, output)

        def ordenar(lista: list[dict[str, object]], chave_sig: str) -> None:
            lista.sort(
                key=lambda d: (
                    -int(d[chave_sig]),
                    -int(d["n_observacoes"]),
                    str(d["produto"]),
                    str(d["mercado"]),
                )
            )

        foguete = [s for s in todas if s["veredito"] == "foguete"]
        contrarios = [s for s in todas if s["veredito"] == "contrario"]
        quase = [
            s
            for s in todas
            if s["veredito"] == "simetrico" and int(s["assinaturas_foguete"]) >= 2
        ]
        ordenar(foguete, "significativas")
        ordenar(contrarios, "significativas_contrario")
        ordenar(quase, "significativas")
        return {
            "saida": output,
            "resumo": resumo,
            "foguete": foguete,
            "contrarios": contrarios,
            "quase": quase,
        }
    except Exception:
        if target is not None:
            target.close()
        source.close()
        temporary.unlink(missing_ok=True)
        raise


def formatar_assinatura(assinatura: dict) -> str:
    if assinatura.get("p") is None:
        return "-"
    estrela = "*" if assinatura.get("significativa") else ""
    return f"{assinatura['direcao']}{estrela}({assinatura['p']:.3g})"


def imprimir_tabela(titulo: str, linhas: list[dict], chave_sig: str) -> None:
    print(titulo)
    if not linhas:
        print("  (nenhuma)")
        print()
        return
    print(
        f"{'produto':<16}{'mercado':<22}{'n':>6}  "
        f"{'magnitude':<24}{'frequência':<24}{'duração':<26}{'sig':>3}"
    )
    for d in linhas:
        print(
            f"{d['produto']:<16}{d['mercado']:<22}{d['n_observacoes']:>6}  "
            f"{formatar_assinatura(d['magnitude']):<24}"
            f"{formatar_assinatura(d['frequencia']):<24}"
            f"{formatar_assinatura(d['duracao']):<26}"
            f"{d[chave_sig]:>3}"
        )
    print()


def imprimir_resumo(resultado: dict) -> None:
    saida = resultado["saida"]
    resumo = resultado["resumo"]

    print(json.dumps({"saida": str(saida.resolve())}, ensure_ascii=False))
    print()
    print("=== Resumo da assimetria individual ===")
    print(f"  séries avaliadas : {resumo['series_avaliadas']}")
    print(f"  foguete          : {resumo['veredito_foguete']}")
    print(f"  simétrico        : {resumo['veredito_simetrico']}")
    print(f"  contrário        : {resumo['veredito_contrario']}")
    print(f"  insuficiente     : {resumo['veredito_insuficiente']}")
    print()

    imprimir_tabela(
        "=== Séries que confirmam o efeito (foguete, mais significantes primeiro) ===",
        resultado["foguete"],
        "significativas",
    )
    imprimir_tabela(
        "=== Séries quase-foguete (simétricas, com 2 de 3 assinaturas apontando) ===",
        resultado["quase"],
        "significativas",
    )
    imprimir_tabela(
        "=== Séries com efeito contrário (desce mais forte que sobe) ===",
        resultado["contrarios"],
        "significativas_contrario",
    )

    print("Legenda: * = assinatura significativa (p < alpha); sig = nº de")
    print("assinaturas significativas na direção do veredito.")


def main() -> int:
    parser = criar_parser()
    args = parser.parse_args()
    resultado = construir_banco(args)
    imprimir_resumo(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
