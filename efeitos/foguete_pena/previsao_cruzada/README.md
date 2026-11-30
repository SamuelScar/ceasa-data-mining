# Previsão cruzada do Efeito Foguete e Pena

Esta etapa aplica **modelos de árvore** para prever o preço de um mercado
**destino** a partir do preço de um mercado **origem**, e demonstra que a
transmissão é **assimétrica**: a **alta da origem** ajuda a prever o destino, a
**baixa** não (ou ajuda menos). É a contraparte de mineração de dados do teste
do artigo de Wen et al. (2025), trocando o OLS por Gradient Boosting.

## Motivação (por que cruzada e não individual)

A versão individual (cada série prevê o próprio retorno) não produziu sinal
preditivo: os R² fora da amostra ficaram negativos, indicando que o preço,
sozinho, é imprevisível a partir do próprio passado. O sinal do Foguete e Pena
— se existir — está na **transmissão entre mercados**, coerente com as relações
de causalidade de Granger já validadas. Por isso a previsão usa pares
`origem -> destino`.

## Pergunta

Usando os pares `origem -> destino` significativos no teste de Granger, um
modelo de árvore prevê o retorno do destino? E essa previsão é **assimétrica**
— `r⁺_origem` importa mais que `r⁻_origem`?

## Dados e pares

- Pares: relações `origem -> destino` significativas após a correção FDR
  (`relacoes_granger_significativas` em `resultados/granger/granger.sqlite`).
- Séries: retornos logarítmicos semanais alinhados por dia útil/semana
  (a frequência semanal reduz o ruído; diária não teve sinal).
- Período: treino até `2025-10-31`; teste final `2025-11-01` a `2026-10-31`
  permanece protegido.

## Tarefa de previsão

- **Alvo:** retorno do **destino** no próximo período, `r_destino(t+1)`
  (regressão). Alternativa: a direção alta/baixa (classificação).
- **Unidade:** cada par `(produto, origem, destino)`.

## Features (todas causais, só passado)

- `r⁺_origem(t) = max(r_origem(t), 0)` e defasagens;
- `r⁻_origem(t) = min(r_origem(t), 0)` e defasagens;
- `r_origem(t)` e defasagens;
- `r_destino(t)` e defasagens (parte autorregressiva);
- `|r_origem(t)|` e volatilidade rolante;
- dia da semana e mês (sazonalidade).

Nenhuma transformação é aprendida com dados futuros; imputação e padronização
são ajustadas somente no treino de cada divisão.

## Modelos

- **Gradient Boosting** (principal);
- **Random Forest** (comparação);
- **Baselines:** persistência (`r_destino(t+1) = r_destino(t)`) e o OLS
  assimétrico do artigo (referência direta).

## Como provar a assimetria (três frentes)

1. **Ablação** — três versões do modelo: só `r⁺_origem`, só `r⁻_origem` e
   completo. Se "só `r⁺`" prever **melhor** que "só `r⁻`" fora da amostra, a
   alta transmite e a baixa não.
2. **Importância** — `r⁺_origem` deve ter importância maior que `r⁻_origem`
   (Permutation Importance / SHAP).
3. **Teste de Diebold–Mariano** — a diferença entre "só `r⁺`" e "só `r⁻`" é
   estatisticamente significativa?

## Métricas

### R² fora da amostra (R²_OS)

Mede quanto o modelo reduz o erro em relação ao benchmark "no-change"
(prever retorno zero).

```
R²_OS = 1 − (erro_quadrático_do_modelo / erro_quadrático_do_benchmark)
```

- `> 0`: modelo erra menos que "não muda nada" (prevê algo);
- `= 0`: igual ao benchmark;
- `< 0`: pior que "não muda nada".

### Teste de Clark–West (CW)

Testa se o `R²_OS > 0` é significativo ou sorte, corrigindo o viés da
comparação entre modelos aninhados (o benchmark "no-change" é um caso
particular do modelo). Com benchmark "no-change", a estatística se reduz a
`f = 2·r_real·r_previsto` e o CW é `média(f) / erro_padrão(f)`.

- **H₀:** o modelo não é melhor que o benchmark (R²_OS ≤ 0);
- **H₁:** o modelo é melhor (R²_OS > 0);
- rejeita H₀ quando CW é grande (p < 0,05 ou 0,10).

### Teste de Diebold–Mariano (DM)

Compara o erro de previsão de **dois modelos não aninhados** (ex.: "só `r⁺`"
vs "só `r⁻`") para saber se um é **significativamente melhor** que o outro.

- **H₀:** os dois modelos têm a mesma precisão;
- **H₁:** um dos modelos é melhor;
- usado na ablação para dizer se "só `r⁺`" vence "só `r⁻`" de verdade.

### Erros de magnitude

- **MAE** (erro médio absoluto): erro médio em unidades do retorno;
- **RMSE** (raiz do erro quadrático médio): penaliza erros grandes;
- **MAPE** (erro percentual absoluto médio): erro relativo (útil quando as
  escalas variam).

### Acerto de direção

Fração de vezes em que o **sinal** da previsão coincide com o sinal do retorno
real (o modelo acerta "sobe/desce"?). Relevante porque o Foguete e Pena é
sobre **direção**, não apenas magnitude.

### Importância (Permutation Importance / SHAP)

Mede quanto cada feature contribui para a previsão. A **permutation
importance** embaralha uma feature e mede a queda de desempenho fora da
amostra; o **SHAP** atribui a contribuição de cada feature em cada previsão.
Aqui, `r⁺_origem` deve ter importância maior que `r⁻_origem`.

## Validação temporal (sem vazamento)

- **Walk-forward** com janela expansiva;
- treino e teste são períodos disjuntos no tempo;
- desenvolvimento nas validações 1 e 2; o teste final permanece protegido;
- limiares, imputações e padronizações aprendidos somente no treino.

## Critério de confirmação do efeito

Uma relação `origem -> destino` **confirma** o Foguete e Pena quando, fora da
amostra:

1. "só `r⁺`" supera o benchmark (R²_OS > 0 e Clark–West significativo);
2. "só `r⁻`" **não** supera o benchmark;
3. "só `r⁺`" vence "só `r⁻`" de forma significativa (Diebold–Mariano);
4. `r⁺_origem` tem importância maior que `r⁻_origem`.

## Saídas planejadas

- `resultados/efeitos/foguete_pena/previsao_cruzada.sqlite`: uma linha por
  relação com as métricas dos três modelos, os testes e o veredito;
- resumo agregado (quantas relações confirmam a assimetria).

## Decisões em aberto

- Alvo: **regressão** (retorno) ou **classificação** (direção)? Recomendado
  começar por regressão para manter R²_OS e Clark–West análogos ao artigo.
- Pares: todas as relações significativas após FDR, ou somente as "robustas"?
- Frequência: **semanal** (recomendada); diária não teve sinal.
- Defasagem máxima da origem.
