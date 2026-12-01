# Previsão de períodos de alta volatilidade

Este experimento prevê, para cada produto e entreposto, se a volatilidade dos
próximos cinco retornos diários observados será alta. Ele consome a tabela
`series_temporais` do banco gerado pelo Granger e grava resultados separados
em `resultados/efeitos/volatilidade/`. Não integra o `pipeline-completo` e não
consulta o teste final oficial.

## Definição do alvo

Para a data `t`, a volatilidade futura é a raiz da soma dos quadrados dos
próximos cinco retornos logarítmicos observados:

```text
volatilidade_futura(t) = sqrt(sum(retorno(t+1:t+5) ** 2))
```

Uma amostra só recebe rótulo se todos os cinco retornos futuros forem
observados, pertencerem ao mesmo segmento e terminarem antes do fim da
partição. Retornos de dias sem cotação observada e retornos que cruzam lacunas
não entram no alvo. Retornos iguais a zero permanecem válidos quando os preços
correspondentes foram observados.

O limite de alta é o quantil 90% da volatilidade futura no treino de cada série
produto-mercado. O limite é congelado para classificar a validação. Séries com
menos de 100 alvos completos no treino ou sem as duas classes são excluídas e
registradas no banco de saída. O quantil e o mínimo podem ser alterados pela
linha de comando.

## Validações

As datas seguem os contextos definidos para o projeto:

- `validacao_1`: treino até `2023-12-31`, validação até `2024-12-31`;
- `validacao_2`: treino até `2024-12-31`, validação até `2025-10-31`.

Cada execução ajusta imputação, padronização e classificadores somente no
treino. As previsões da validação são comparadas com dois baselines
(`baseline_prior` e `baseline_persistencia`), regressão logística, Random
Forest e Gradient Boosting. As métricas usam limiar de decisão fixo em 0,5;
esta primeira versão não seleciona um modelo nem otimiza o limiar.

## Execução

Use o banco Granger da validação correspondente:

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/volatilidade/executar_previsao_volatilidade.py \
  resultados/versoes/EXECUCAO/contextos/validacao_1/granger/resultados_granger.sqlite \
  --contexto validacao_1

docker compose run --rm --no-deps -T workspace \
  python efeitos/volatilidade/executar_previsao_volatilidade.py \
  resultados/versoes/EXECUCAO/contextos/validacao_2/granger/resultados_granger.sqlite \
  --contexto validacao_2
```

As saídas padrão são `resultados/efeitos/volatilidade/validacao_1.sqlite` e
`validacao_2.sqlite`. Para substituir uma saída existente, informe
`--overwrite`.

O contexto `final` não é aceito. A avaliação oficial só deve ser implementada
depois de congelar a definição do alvo, os atributos e o modelo com as duas
validações, usando um executor e uma seleção explicitamente protegidos.

## Saídas

Cada SQLite registra o hash do banco de entrada e os parâmetros da execução,
os limites por produto-mercado, as previsões por modelo e métricas como
PR-AUC, F1, MCC, revocação, Brier e matriz de confusão.
