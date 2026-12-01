# Efeito Foguete e Pena

Estudo da assimetria entre a velocidade de aumento e de redução dos preços
agrícolas, com foco na transmissão entre CEASAs.

## Estrutura

- `assimetria_individual/`: caracterização descritiva da assimetria de cada
  série isoladamente (magnitude, frequência e duração das altas/baixas);
- `previsao_assimetrica/`: previsão com modelos de árvore (versão simplificada,
  cada série prevê o próprio retorno);
- `previsao_cruzada/`: previsão da transmissão `origem -> destino` usando as
  relações de Granger, com validação walk-forward, e o event study descritivo
  da resposta do destino a choques da origem;
- `clusterizacao/`: agrupamento das séries por características descritivas
  (K-Means + PCA).

Todos os scripts leem `resultados/granger/granger.sqlite` (gerado pela etapa de
Granger) e gravam em `resultados/efeitos/foguete_pena/`.

## Comandos de execução

### 1. Assimetria individual (descritiva)

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/assimetria_individual/executar_assimetria_individual.py \
  resultados/granger/granger.sqlite
```

### 2. Previsão individual (árvores, self-prediction)

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/previsao_assimetrica/executar_previsao_individual.py \
  resultados/granger/granger.sqlite
```

### 3. Previsão cruzada (walk-forward, origem -> destino)

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/previsao_cruzada/executar_previsao_cruzada.py \
  resultados/granger/granger.sqlite
```

Outras granularidades (o padrão é `semanal`):

```bash
# diária, 2 em 2 e 10 em 10 dias úteis
... --frequencia diaria --output-db resultados/efeitos/foguete_pena/previsao_cruzada_diaria.sqlite
... --frequencia 2d     --output-db resultados/efeitos/foguete_pena/previsao_cruzada_2d.sqlite
... --frequencia 10d    --output-db resultados/efeitos/foguete_pena/previsao_cruzada_10d.sqlite
```

### 4. Event study (transmissão descritiva)

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/previsao_cruzada/executar_event_study.py \
  resultados/granger/granger.sqlite
```

### 5. Clusterização das séries (K-Means + PCA)

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/clusterizacao/executar_clusterizacao.py \
  resultados/granger/granger.sqlite \
  --k 5
```

Para testar outros números de clusters: `--k 3`, `--k 4`, etc.

### 6. Gráfico PCA (colorido por cluster)

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/clusterizacao/gerar_grafico_pca.py \
  resultados/efeitos/foguete_pena/clusterizacao_final.sqlite \
  --saida resultados/efeitos/foguete_pena/clusterizacao_pca_final.png
```

## Tratamento do preço "grudento"

As cotações CEASA são "grudentas": a maioria dos dias tem retorno zero (o preço
não muda). Por isso, todos os scripts **removem os dias de retorno zero antes
de calcular as features/assinaturas** — caso contrário, a assimetria, a
volatilidade e as sequências ficam distorcidas.
