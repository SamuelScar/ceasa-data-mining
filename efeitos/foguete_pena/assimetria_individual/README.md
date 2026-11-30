# Assimetria individual (Foguete e Pena — Fase 1)

Esta etapa verifica, para **cada produto e entreposto isoladamente**, se o preço
sobe de forma diferente de como desce. Ela não compara mercados nem usa as
relações de Granger: avalia apenas a assimetria entre altas e quedas dentro de
cada série.

## Pergunta

O preço deste produto neste entreposto **sobe** de forma diferente de como
**desce**?

## Efeito esperado (Foguete e Pena)

| Assinatura | "Foguete" (sobe) | "Pena" (desce) |
|---|---|---|
| Magnitude | altas **grandes** | baixas **pequenas** |
| Frequência | **poucos** dias de alta | **muitos** dias de baixa |
| Duração (sequências) | sequências de alta **curtas** | sequências de baixa **longas** |

Ou seja: o preço sobe em **poucos saltos grandes** e desce **devagar, em muitos
passos pequenos**.

## Dados

- Retornos logarítmicos diários da tabela `series_temporais` de
  `resultados/granger/granger.sqlite`.
- Período de treino: `2022-01-04` a `2025-10-31`. O período de teste final
  permanece protegido e não é consultado.
- Recorte: os 7 entrepostos e 12 produtos já fixados na etapa de Granger.
- Somente dias úteis, dentro de cada segmento contínuo (sem atravessar falhas).

## Métricas e testes

Para cada produto e entreposto, sobre os retornos diários:

1. **Magnitude** — compara a média dos retornos positivos `r⁺` com a média dos
   valores absolutos dos negativos `|r⁻|`.

   - H₀: as duas médias são iguais (simetria).
   - Teste: Mann–Whitney U (ou t de Welch).
   - Efeito: `média(r⁺) > média(|r⁻|)` significativa.

2. **Frequência** — compara o número de dias de alta com o de baixa.

   - H₀: alta e baixa têm a mesma probabilidade (50%).
   - Teste: binomial / do sinal.
   - Efeito: mais dias de baixa do que de alta.

3. **Duração (runs)** — compara o comprimento médio das sequências consecutivas
   de alta com o das sequências de baixa.

   - Teste: comparação das distribuições (Mann–Whitney U).
   - Efeito: sequências de baixa mais longas que as de alta.

## Regra de confirmação

Uma série **confirma** o Foguete e Pena quando as três assinaturas apontam na
direção esperada, com ao menos uma delas estatisticamente significativa.

> Critério inicial a ser validado na primeira execução; pode ser ajustado
> conforme os resultados observados.

## Execução

A saída é um SQLite em
`resultados/efeitos/foguete_pena/assimetria_individual.sqlite`, construído em
arquivo temporário e substituído somente após validação.

```bash
docker compose run --rm --no-deps -T workspace \
  python efeitos/foguete_pena/assimetria_individual/executar_assimetria_individual.py \
  resultados/granger/granger.sqlite
```

## Saída do terminal

Além do SQLite, o script imprime um resumo no terminal com **três tabelas**:

1. **Séries que confirmam o efeito (foguete)** — as que têm as três assinaturas
   apontando na direção esperada e ao menos uma significativa;
2. **Séries quase-foguete** — simétricas, mas com 2 de 3 assinaturas apontando
   na direção "foguete" (as mais próximas de confirmar);
3. **Séries com efeito contrário** — as que descem mais forte do que sobem.

As colunas de cada tabela são:

| Coluna | Significado |
|---|---|
| `produto` | Nome normalizado do produto (ex.: `cebola`). |
| `mercado` | Entreposto (slug, ex.: `recife`, `curitiba`). |
| `n` | Dias úteis com retorno observado no período de treino. Quanto maior, mais confiável a estimativa. |
| `magnitude` | Direção da assinatura de magnitude seguida do p-valor entre parênteses. `alta_maior` significa que a média das altas supera a média absoluta das baixas (sobe em saltos maiores). O `*` marca significância estatística. |
| `frequência` | Direção da assinatura de frequência seguida do p-valor. `mais_baixas` significa mais dias de baixa do que de alta (desce em mais dias). O `*` marca significância. |
| `duração` | Direção da assinatura de duração seguida do p-valor. `baixa_mais_longa` significa sequências consecutivas de baixa mais longas que as de alta (desce devagar). O `*` marca significância. |
| `sig` | Quantas das três assinaturas apontam na direção do veredito **e** são significativas (0 a 3). Quanto maior, mais forte a evidência. |

As linhas são ordenadas da evidência mais forte para a mais fraca: primeiro
pelo maior `sig`, depois pelo maior `n`.

## Estruturas geradas

- `execucoes_assimetria_individual`: parâmetros, origem e estado da execução;
- `series_avaliadas`: uma linha por produto e entreposto com as três métricas,
  os testes e o veredito;
- `resumo_assimetria_individual`: contagens agregadas (foguete, simétrico,
  contrário).

## Decisões em aberto

- Incluir ou descartar os outliers sinalizados no pré-processamento (recomendado
  testar com e sem);
- nível de significância dos testes;
- se a confirmação exige as três assinaturas ou duas de três.
