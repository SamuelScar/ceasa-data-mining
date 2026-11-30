# Previsão do Efeito Foguete e Pena (Fase 2)

Esta etapa aplica **modelos de árvore** para prever a propagação assimétrica de
preço entre CEASAs e demonstrar que o modelo "aprende" o Foguete e Pena: a
**alta da origem** transmite para o destino, a **baixa** não (ou transmite
menos). Ela é a contraparte de mineração de dados do teste econométrico do
artigo de Wen et al. (2025), trocando a regressão OLS por Gradient Boosting.

## Versão simplificada (melhores entrepostos) — ponto de partida

Antes da versão cruzada completa, aplica-se o modelo aos **melhores
entrepostos** (os com cobertura relevante de R$/kg: `recife`, `curitiba`,
`maringa`, `londrina`, `foz-do-iguacu` e `cascavel`), sem usar as relações de
Granger. Cada produto prevê **o próprio** retorno com um modelo de árvore:

- **Alvo:** `r(t+1)` do produto no entreposto (próximo retorno **semanal**).
- **Frequência:** retornos **semanais** (soma dos log-retornos diários da
  semana, exigindo ao menos 3 dias observados) — diária é ruidosa demais.
- **Features:** `r⁺(t)`, `r⁻(t)`, `r(t)`, defasagens 1..7, `|r|`, volatilidade
  rolante (7 e 21) e calendário — tudo da própria série.
- **Prova da assimetria:** ablação ("só `r⁺`" vs "só `r⁻`") e **permutation
  importance** fora da amostra. Se `r⁺` prever melhor que `r⁻` (e importar
  mais), a série "aprende" que altas importam mais que baixas.
- **Validação:** treino antes de `2024-11-01`, teste `2024-11-01` a
  `2025-10-31`; o teste final permanece protegido.
- **Métricas:** R²_OS + Clark–West + acerto de direção.

Essa versão **não** testa a transmissão entre mercados (o objetivo final da
pergunta 2), mas funciona como prova de conceito do modelo e da prova de
assimetria antes de montar a versão cruzada.

## Pergunta

Usando os pares `origem -> destino` já validados por Granger, um modelo de
árvore prevê o retorno do destino? E essa previsão é **assimétrica** — a
informação de alta da origem importa mais que a de baixa?

## Tarefa de previsão

- **Alvo:** retorno do destino no próximo dia útil, `r_destino(t+1)`
  (regressão). Como alternativa, a direção alta/baixa (classificação).
- **Unidade:** cada relação significativa de Granger `origem -> destino`
  (produto, origem, destino).
- **Alvo do efeito:** demonstrar que `r⁺_origem` ajuda a prever o destino e
  `r⁻_origem` não.

## Features (todas causais, só passado)

Sobre cada par alinhado por dia útil:

- `r_origem(t)` e defasagens 1..7 dias úteis;
- `r⁺_origem(t) = max(r_origem(t), 0)` e defasagens;
- `r⁻_origem(t) = min(r_origem(t), 0)` e defasagens;
- `r_destino(t)` e defasagens (parte autorregressiva);
- `|r_origem(t)|` e volatilidade rolante (7 e 21 dias);
- dia da semana e mês (sazonalidade).

Nenhuma transformação é aprendida com dados futuros; imputação e padronização
são ajustadas somente no treino de cada divisão.

## Modelos

- **Gradient Boosting** (principal);
- **Random Forest** (comparação);
- **Baselines:** persistência (`r_destino(t+1) = r_destino(t)`) e o OLS
  assimétrico do artigo (para referência direta).

## Como provar a assimetria no modelo (o coração da etapa)

Como a árvore não tem um coeficiente β⁺/β⁻, a prova usa três frentes:

1. **Ablação** — treinar três versões: só `r⁺`, só `r⁻` e completo. Se o modelo
   "só `r⁺`" prever **melhor** que o "só `r⁻`" (fora da amostra), a alta
   transmite e a baixa não.
2. **Importância (Permutation Importance / SHAP)** — a feature `r⁺_origem`
   deve ter importância **muito maior** que `r⁻_origem`.
3. **Diebold–Mariano** — testar se a diferença entre "só `r⁺`" e "só `r⁻`" é
   estatisticamente significativa.

## Validação temporal (sem vazamento)

- **Walk-forward** com janela expansiva, ano a ano;
- treino até `2025-10-31`; teste reservado `2025-11-01` a `2026-10-31`;
- desenvolvimento nas **validações 1 e 2**; o teste final permanece protegido;
- limiares, imputações e padronizações são aprendidos somente no treino de cada
  divisão.

## Métricas

- **R² fora da amostra (R²_OS)** e **teste de Clark–West** (significância da
  melhora sobre o benchmark "no-change");
- **MAE / RMSE** (erro em R$/retorno);
- **Acerto de direção** (o modelo acerta sobe/desce?);
- **Importância / SHAP** (evidência da assimetria);
- **Diebold–Mariano** (comparação "só r⁺" vs "só r⁻").

## Critério de confirmação

Uma relação `origem -> destino` **confirma** o Foguete e Pena quando, fora da
amostra:

1. o modelo "só `r⁺`" supera o benchmark (R²_OS > 0, Clark–West significativo);
2. o modelo "só `r⁻`" **não** supera o benchmark;
3. a diferença entre eles é significativa (Diebold–Mariano);
4. `r⁺_origem` aparece com importância maior que `r⁻_origem`.

## Saídas planejadas

- `resultados/efeitos/foguete_pena/previsao_assimetrica.sqlite`: uma linha por
  relação com as métricas dos três modelos, os testes e o veredito;
- resumo agregado (quantas relações confirmam a assimetria).

## Decisões em aberto

- Alvo: **regressão** (retorno) ou **classificação** (direção)? Recomendado
  começar por regressão para manter R²_OS e Clark–West análogos ao artigo.
- Pares: todas as relações significativas após FDR, ou somente as "robustas"?
- Janela de defasagem máxima e frequência (diária, como o resto do projeto).
