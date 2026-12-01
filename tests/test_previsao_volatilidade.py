from __future__ import annotations

import unittest
from datetime import date

import numpy as np
import pandas as pd

from efeitos.volatilidade.executar_previsao_volatilidade import (
    COLUNAS_CATEGORICAS,
    COLUNAS_NUMERICAS,
    CONTEXTO_SECUNDARIO_REUTILIZADO,
    Contexto,
    aplicar_limites_de_treino,
    avaliar_modelos,
    construir_amostras_serie,
    retornos_observados,
    validar_confirmacao_reuso,
)


def serie_sintetica(
    retornos: list[float],
    observados: list[int] | None = None,
) -> pd.DataFrame:
    datas = pd.bdate_range("2023-01-02", periods=len(retornos))
    if observados is None:
        observados = [1] * len(retornos)
    return pd.DataFrame(
        {
            "produto": "batata",
            "mercado": "curitiba",
            "data_cotacao": datas,
            "periodo": np.where(
                datas <= pd.Timestamp("2023-01-13"), "treino", "teste"
            ),
            "observado": observados,
            "segmento_serie": 1,
            "retorno_log": retornos,
        }
    )


class RetornosObservadosTest(unittest.TestCase):
    def test_descarta_preenchimento_e_retorno_que_cruza_lacuna(self) -> None:
        frame = serie_sintetica(
            [np.nan, 0.1, 0.2, 0.3],
            [1, 1, 0, 1],
        )

        retornos = retornos_observados(frame)

        self.assertTrue(pd.isna(retornos.iloc[0]))
        self.assertAlmostEqual(retornos.iloc[1], 0.1)
        self.assertTrue(pd.isna(retornos.iloc[2]))
        self.assertTrue(pd.isna(retornos.iloc[3]))


class ConstruirAmostrasTest(unittest.TestCase):
    def setUp(self) -> None:
        self.contexto = Contexto(
            inicio=date(2023, 1, 2),
            corte_treino=date(2023, 1, 13),
            fim_validacao=date(2023, 1, 31),
        )

    def test_alvo_usa_as_proximas_observacoes_e_purga_corte(self) -> None:
        retornos = [np.nan] + [0.0] * 19
        retornos[7] = 0.2
        frame = serie_sintetica(retornos)

        amostras = construir_amostras_serie(frame, self.contexto, horizonte=5)

        data_choque = pd.Timestamp("2023-01-04")
        amostra = amostras.loc[amostras["data_cotacao"] == data_choque].iloc[0]
        self.assertAlmostEqual(amostra["volatilidade_futura"], 0.2)
        self.assertEqual(amostra["data_fim_alvo"], pd.Timestamp("2023-01-11"))
        self.assertFalse(
            (
                (amostras["split"] == "treino")
                & (amostras["data_fim_alvo"] > pd.Timestamp("2023-01-13"))
            ).any()
        )
        self.assertFalse(
            (
                (amostras["split"] == "validacao")
                & (amostras["data_cotacao"] <= pd.Timestamp("2023-01-13"))
            ).any()
        )

    def test_janela_futura_incompleta_nao_recebe_alvo(self) -> None:
        observados = [1] * 20
        observados[9] = 0
        frame = serie_sintetica([np.nan] + [0.01] * 19, observados)

        amostras = construir_amostras_serie(frame, self.contexto, horizonte=5)

        data_antes_da_lacuna = pd.Timestamp("2023-01-06")
        self.assertFalse((amostras["data_cotacao"] == data_antes_da_lacuna).any())


class LimiteTreinoTest(unittest.TestCase):
    def test_limite_usa_treino_e_nao_valores_de_validacao(self) -> None:
        amostras = pd.DataFrame(
            {
                "produto": ["batata"] * 5,
                "mercado": ["curitiba"] * 5,
                "split": ["treino"] * 4 + ["validacao"],
                "volatilidade_futura": [0.0, 1.0, 2.0, 3.0, 1000.0],
            }
        )

        rotuladas, limites = aplicar_limites_de_treino(
            amostras, quantil=0.5, minimo_alvos=4
        )

        self.assertEqual(limites.iloc[0]["limite"], 1.5)
        self.assertEqual(rotuladas.iloc[-1]["alvo_alto"], 1)


class AvaliacaoModelosTest(unittest.TestCase):
    def test_compara_baselines_e_classificadores(self) -> None:
        linhas = []
        for split, quantidade in (("treino", 40), ("validacao", 10)):
            for indice in range(quantidade):
                alvo = indice % 2
                linha = {
                    "produto": "batata",
                    "mercado": "curitiba",
                    "mes": str(indice % 12 + 1),
                    "dia_semana": str(indice % 5),
                    "ano": 2023,
                    "retorno_atual": float(alvo),
                    "retorno_absoluto_atual": float(alvo),
                    "split": split,
                    "alvo_alto": alvo,
                    "volatilidade_historica_5": 0.3 if alvo else 0.0,
                    "limite_volatilidade": 0.2,
                    "data_cotacao": pd.Timestamp("2023-01-02")
                    + pd.Timedelta(days=indice),
                    "data_fim_alvo": pd.Timestamp("2023-01-02")
                    + pd.Timedelta(days=indice + 5),
                    "volatilidade_futura": float(alvo),
                }
                for coluna in COLUNAS_NUMERICAS:
                    linha.setdefault(coluna, 0.0)
                for coluna in COLUNAS_CATEGORICAS:
                    linha.setdefault(coluna, "categoria")
                linhas.append(linha)

        previsoes, metricas = avaliar_modelos(pd.DataFrame(linhas))

        self.assertEqual(
            set(metricas["modelo"]),
            {
                "baseline_prior",
                "baseline_persistencia",
                "regressao_logistica",
                "random_forest",
                "gradient_boosting",
            },
        )
        self.assertEqual(len(previsoes), 50)
        self.assertTrue(previsoes["probabilidade_alta"].between(0, 1).all())

    def test_pode_avaliar_modelo_congelado_com_baselines(self) -> None:
        linhas = []
        for split, quantidade in (("treino", 40), ("validacao", 10)):
            for indice in range(quantidade):
                alvo = indice % 2
                linha = {
                    "produto": "batata",
                    "mercado": "curitiba",
                    "mes": str(indice % 12 + 1),
                    "dia_semana": str(indice % 5),
                    "ano": 2023,
                    "retorno_atual": float(alvo),
                    "retorno_absoluto_atual": float(alvo),
                    "split": split,
                    "alvo_alto": alvo,
                    "volatilidade_historica_5": 0.3 if alvo else 0.0,
                    "limite_volatilidade": 0.2,
                    "data_cotacao": pd.Timestamp("2023-01-02")
                    + pd.Timedelta(days=indice),
                    "data_fim_alvo": pd.Timestamp("2023-01-02")
                    + pd.Timedelta(days=indice + 5),
                    "volatilidade_futura": float(alvo),
                }
                for coluna in COLUNAS_NUMERICAS:
                    linha.setdefault(coluna, 0.0)
                for coluna in COLUNAS_CATEGORICAS:
                    linha.setdefault(coluna, "categoria")
                linhas.append(linha)

        previsoes, metricas = avaliar_modelos(
            pd.DataFrame(linhas), ("regressao_logistica",)
        )

        self.assertEqual(
            set(metricas["modelo"]),
            {
                "baseline_prior",
                "baseline_persistencia",
                "regressao_logistica",
            },
        )
        self.assertEqual(len(previsoes), 30)


class ProtecaoReusoPeriodoFinalTest(unittest.TestCase):
    def test_analise_secundaria_exige_confirmacao_explicita(self) -> None:
        with self.assertRaisesRegex(ValueError, "exige"):
            validar_confirmacao_reuso(CONTEXTO_SECUNDARIO_REUTILIZADO, False)

        validar_confirmacao_reuso(CONTEXTO_SECUNDARIO_REUTILIZADO, True)

    def test_confirmacao_nao_se_aplica_as_validacoes(self) -> None:
        with self.assertRaisesRegex(ValueError, "só se aplica"):
            validar_confirmacao_reuso("validacao_1", True)


if __name__ == "__main__":
    unittest.main()
