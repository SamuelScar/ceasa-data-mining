# Clusterização descritiva das séries

Agrupa as séries de preços (produto × entreposto) por características
descritivas usando **K-Means**, para descobrir os "tipos" naturais de
comportamento — em especial o grupo com assinatura de **Foguete e Pena** e o
grupo "contrário".

## O que o código faz

1. Carrega os retornos diários da tabela `series_temporais` do
   `granger.sqlite`.
2. Extrai 9 características descritivas por série.
3. Padroniza as features (`StandardScaler`) para que nenhuma domine pela escala.
4. Aplica **K-Means** (número de clusters `k` configurável).
5. Avalia a qualidade da separação pela **silhueta** e projeta em **PCA (2D)**
   para visualização.
6. Grava o resultado em SQLite e imprime os perfis no terminal.

## Features descritivas

| Feature | Significado |
|---|---|
| `media` | retorno médio diário (tendência) |
| `vol` | volatilidade (desvio-padrão dos retornos) |
| `skew` | assimetria da distribuição (`> 0` = cauda à direita/saltos de alta; `< 0` = cauda à esquerda/saltos de baixa) |
| `kurt` | curtose (caudas gordas) |
| `razao_magnitude` | média das altas ÷ média (absoluta) das baixas |
| `razao_frequencia` | nº de altas ÷ nº de baixas |
| `razao_duracao` | duração média das sequências de alta ÷ sequências de baixa |
| `autocorr_1` | autocorrelação de ordem 1 (positiva = momentum; negativa = reversão à média) |
| `n_obs` | nº de observações da série |

As três assinaturas do Foguete e Pena são:

- `razao_magnitude > 1` → a alta é maior que a baixa;
- `razao_frequencia < 1` → há mais dias de baixa que de alta;
- `razao_duracao < 1` → as sequências de baixa são mais longas que as de alta.

## Algoritmo de mineração: K-Means

O K-Means particiona as séries em `k` grupos minimizando a distância de cada
ponto ao **centroide** do seu grupo:

1. escolhe `k` centroides iniciais;
2. atribui cada série ao centroide mais próximo;
3. recalcula cada centroide como a média das séries do grupo;
4. repete até a atribuição estabilizar.

É um algoritmo **não-supervisionado**: os grupos não são definidos por rótulos,
mas descobertos a partir da estrutura dos dados.

## Métrica estatística: Silhueta

A **silhueta** mede o quão "bem separados" estão os clusters, variando de **−1
a +1**:

- **próximo de +1**: a série está bem dentro do seu cluster e longe dos demais
  (separação boa);
- **próximo de 0**: a série está na fronteira entre dois clusters (sobreposição);
- **negativo**: a série provavelmente foi atribuída ao cluster errado.

Para cada ponto, `silhueta = (b − a) / max(a, b)`, onde `a` é a distância média
ao próprio cluster e `b` é a distância média ao cluster vizinho mais próximo.
O valor reportado é a **média** sobre todas as séries.

## PCA (para o gráfico)

O PCA (Análise de Componentes Principais) reduz as 9 features a **2 dimensões**
que preservam o máximo de variância, permitindo visualizar os clusters em um
gráfico 2D. As coordenadas (`pca_1`, `pca_2`) são salvas no SQLite.

## Execução

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/clusterizacao/executar_clusterizacao.py \
  resultados/granger/granger.sqlite \
  --k 5
```

Parâmetros: `--k` (número de clusters) e `--min-obs` (mínimo de observações
por série).

## Como interpretar

Procure, na tabela de perfis, o cluster com as três assinaturas apontando para
"foguete" (`razao_magnitude > 1`, `razao_frequencia < 1`, `razao_duracao < 1`),
geralmente acompanhado de `skew` positivo. No `k=5`, esse é o **cluster 4**
(dominado por batata), enquanto o **cluster 2** é o "contrário" (banana prata,
com `skew` negativo).

## Gráfico

Para gerar o gráfico PCA 2D colorido por cluster a partir do SQLite:

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/clusterizacao/gerar_grafico_pca.py \
  resultados/efeitos/foguete_pena/clusterizacao.sqlite \
  --saida resultados/efeitos/foguete_pena/clusterizacao_pca.png
```
