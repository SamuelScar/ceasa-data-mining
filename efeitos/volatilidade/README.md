# Previsão de períodos de alta volatilidade

Este experimento prevê, para cada produto e entreposto, se a volatilidade dos
próximos cinco retornos diários observados será alta. Ele consome a tabela
`series_temporais` do banco gerado pelo Granger e grava resultados separados
em `resultados/efeitos/volatilidade/`. Não integra o `pipeline-completo`.
O contexto suplementar reutiliza explicitamente a janela final e não é uma
avaliação independente.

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

## Análise suplementar no período reutilizado

O teste oficial de Efeito Dominó usou o período de `2025-11-01` a `2026-10-31`.
Para produzir apenas um resultado suplementar de volatilidade nesse período,
use um banco Granger existente ou gere entradas isoladas. Não execute novamente
o pipeline oficial do Efeito Dominó para obter esses arquivos.

Se o banco Granger da execução oficial estiver disponível, confirme
explicitamente o reuso:

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/volatilidade/executar_previsao_volatilidade.py \
  resultados/avaliacoes-finais/avaliacao-final-20261126-140147/contexto-final/granger/resultados_granger.sqlite \
  --contexto secundaria_reutilizada \
  --confirmar-reuso-periodo-final
```

Esse contexto treina até `2025-10-31` e avalia de `2025-11-01` a `2026-10-31`.
Avalia somente a regressão logística, escolhida pelas duas validações segundo
PR-AUC, junto dos dois baselines; não compara nem escolhe modelos com base nesse
período. A saída é `resultados/efeitos/volatilidade/secundaria_reutilizada.sqlite`.
O banco registra que o período foi reutilizado. Esse resultado é secundário e
não independente; não deve ser apresentado como um novo teste final oficial.

Se esse banco Granger não estiver disponível, pode-se preparar uma entrada
separada a partir do banco bruto, mantendo o mesmo corte de treino. Exemplo:

```bash
docker compose run --rm --no-deps -T workspace \
  python preprocessamento/tratar_ceasa.py data/cotacoes.sqlite \
  --output-db resultados/volatilidade-20261201/secundaria_reutilizada/preprocessamento.sqlite \
  --data-corte-treino 2025-10-31

docker compose run --rm --no-deps -T workspace \
  python granger/executar_granger.py \
  resultados/volatilidade-20261201/secundaria_reutilizada/preprocessamento.sqlite \
  --output-db resultados/volatilidade-20261201/secundaria_reutilizada/granger.sqlite \
  --data-inicio 2022-01-04 \
  --data-corte-treino 2025-10-31 \
  --data-fim-teste 2026-10-31

docker compose run --rm --no-deps -T workspace \
  python efeitos/volatilidade/executar_previsao_volatilidade.py \
  resultados/volatilidade-20261201/secundaria_reutilizada/granger.sqlite \
  --contexto secundaria_reutilizada \
  --confirmar-reuso-periodo-final \
  --output-db resultados/volatilidade-20261201/secundaria_reutilizada/volatilidade.sqlite
```

Essa reconstrução usa uma saída separada e não altera as bases originais nem os
resultados oficiais do Efeito Dominó. Como pode não reproduzir byte a byte a
entrada da execução oficial, registre essa diferença ao interpretar os
resultados.

## Saídas

Cada SQLite registra o hash do banco de entrada e os parâmetros da execução,
os limites por produto-mercado, as previsões por modelo e métricas como
PR-AUC, F1, MCC, revocação, Brier e matriz de confusão.
