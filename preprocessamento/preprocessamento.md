# Pré-processamento das cotações CEASA

O pré-processamento lê `data/cotacoes.sqlite` sem alterá-lo e gera
`resultados/preprocessamento/cotacoes_preprocessadas.sqlite`. A saída reúne as
cotações consolidadas aptas à análise em R$/kg. Registros sem conversão
utilizável, inválidos ou sinalizados como outliers não permanecem na tabela
principal; os motivos e identificadores ficam em auditoria separada.

Este arquivo é um apoio operacional. A descrição metodológica principal está
no relatório do projeto.

## Execução

Na raiz do repositório:

```bash
docker compose run --build --rm preprocessamento
```

O arquivo existente somente é substituído depois que o novo SQLite é concluído
e validado. Se a execução falhar, o banco anterior é preservado.

O `.env` pode definir `CEASA_DATA_CORTE_TREINO` no formato `AAAA-MM-DD`. O
corte limita os dados usados tanto para aprender as regras de conversão quanto
para calcular medianas, tamanhos de grupo e recorrência dos outliers. A opção
anterior `CEASA_DATA_LIMITE_INFERENCIA` continua aceita como compatibilidade.
Quando nenhum corte está definido, o processamento continua normalmente, as
regras inferidas permanecem apenas como candidatas e a detecção exploratória de
outliers usa a base completa.

## Transformações realizadas

- Seleciona a coleta mais recente de cada cotação lógica.
- Consolida versões simultâneas pela mediana separada dos preços mínimo, comum
  e máximo.
- Normaliza diferenças textuais de produto, preservando a descrição original.
- Mapeia apresentações para massa, volume, contagem ou unidade nativa.
- Calcula preço por kg, unidade-base e item somente quando existe informação
  suficiente.
- Interpreta dúzia como 12 itens e cento como 100 itens, sem inventar peso.
- Identifica intervalos de massa e quantidade sem inventar um valor único;
  quando não há preço/kg utilizável, exclui a cotação da saída analítica.
- Reconhece intervalos com hífen antes da unidade, como `Cx.17a18-Kg`, sem
  reduzir o intervalo a um único peso.
- Preserva pesos totais explícitos mesmo quando o texto também contém um
  intervalo de itens, como em bandejas de 750 g com 3 a 4 unidades.
- Reconhece contagens explícitas de unidades e vasos mesmo quando a fonte não
  fornece uma unidade estruturada.
- Corrige apresentações com `kg` concatenado ao sufixo `PE`, como
  `Cx.20 KgPE`.
- Identifica a origem das cotações, incluindo o complemento PROHORT.
- Aprende as referências dos outliers somente no período de treino e as aplica
  às demais datas, sem corrigir nem remover os valores originais.

## Decisões adotadas

- O banco bruto permanece como fonte de auditoria e nunca é sobrescrito.
- Cada identidade lógica gera uma cotação consolidada, posteriormente mantida
  na tabela principal ou contabilizada como exclusão.
- Durante o tratamento, conversões podem ser `exata`, `calculada`,
  `padronizada`, `inferida_alta_confianca` ou `incerta`. A saída analítica
  publicada não mantém conversões incertas.
- Pesos não são estimados quando a apresentação não fornece evidência
  suficiente.
- Cotações classificadas como `sem_unidade`, `sem_quantidade_exata` ou
  `ambigua` não são gravadas na tabela final. As quantidades excluídas são
  registradas no resumo e as linhas permanecem auditáveis em
  `cotacoes_excluidas_mapeamento`.
- Depois de todas as tentativas de conversão, registros ainda sem preço
  positivo em R$/kg são excluídos da tabela principal. Isso inclui contagens
  sem peso, litros sem massa, intervalos sem peso único e apresentação ausente.
- Produto inválido, preço comum não positivo e dimensões incompletas também
  são excluídos da tabela principal, não apenas ocultados por uma view.
- Quando `mínimo <= comum <= máximo` não é respeitado, o preço comum é mantido
  e os limites mínimo e máximo tratados ficam nulos.
- Regras inferidas exigem concordância do peso explícito, suporte mínimo de
  registros e presença em datas suficientes. O preço não é usado para escolher
  o peso.
- A mediana, o tamanho do grupo e a recorrência usados na detecção de outliers
  são calculados somente até `CEASA_DATA_CORTE_TREINO`. A referência fica
  congelada e é aplicada também às cotações posteriores. Outliers com preço
  comum igual a R$ 0,01, razão inferior a 0,01 ou superior a 20 vezes a mediana
  são classificados como `erro_provavel`. Grupos com pelo menos cinco
  ocorrências suspeitas no treino recebem `inconsistencia_recorrente`; as demais
  recebem `extremo_isolado`. Os limites ficam registrados nos parâmetros da
  execução.
- Todos os outliers suspeitos são retirados da tabela principal depois de
  calcular as referências e classificações. A auditoria conserva os preços,
  identificadores e motivos necessários, sem manter a linha analítica completa.
- O corte não restringe produtos, entrepostos ou datas ao recorte de Granger.
  Conversões calculadas e inferidas continuam aceitas quando produzem preços
  utilizáveis. As referências são aprendidas antes do descarte para não mudar
  a amostra usada na detecção de outliers.
- O novo banco temporário é reorganizado com `VACUUM` antes de finalizar a
  saída, para recuperar o espaço dos registros retirados. Ele continua sendo
  um SQLite, sem compressão em ZIP ou outro arquivo. Essa etapa também ocorre
  no pipeline completo, antes de avançar para Granger. O descarte não modifica
  o banco bruto nem bancos de execuções anteriormente arquivadas.

## Banco gerado

As principais estruturas são:

- `cotacoes_preprocessadas`: somente cotações válidas em R$/kg e sem outliers;
- `cotacoes_analiticas`: registros com produto, preço comum e dimensões válidas;
- `cotacoes_analiticas_principais`: camada analítica sem erros prováveis e sem
  os demais outliers suspeitos;
- `cotacoes_excluidas_mapeamento`: registros que ficaram fora da tabela final,
  com valores originais e motivo da exclusão;
- `cotacoes_excluidas_analise`: auditoria mínima das exclusões após as
  tentativas de conversão e a detecção de outliers; não é entrada para modelos;
- `catalogo_apresentacoes`: regras e evidências usadas nas apresentações;
- `regras_conversao_inferida`: regras candidatas ou aplicadas;
- `outliers_suspeitos`: valores classificados e preservados para auditoria;
- `outliers_erros_provaveis`: casos desconsiderados da visão principal;
- `outliers_desconsiderados_analise`: consulta à auditoria das cotações
  retiradas da tabela principal por suspeita de outlier;
- `resumo_preprocessamento`: contagens da entrada, saída e exclusões;
- `execucoes_preprocessamento`: parâmetros e estado da execução.

Ao final, o script verifica a integridade do SQLite, a unicidade das cotações,
as contagens de consolidação e exclusão, as referências da auditoria e a
ausência de registros incompatíveis com a política da saída analítica.
As views de conversão pendente continuam disponíveis por compatibilidade,
mas a saída publicada não contém linhas pendentes na tabela principal.

## Execução de conferência concluída

A política de corte foi executada sobre o mesmo retrato de 2.415.612 cotações
usado na reprodução final de 1º de dezembro de 2026. A saída de conferência foi
gerada separadamente em
`resultados/conferencias/corte-analitico/cotacoes_preprocessadas.sqlite`, com
corte de treino em 31 de outubro de 2025. O processamento concluiu as
verificações internas de integridade, contagens, marcadores, referências da
auditoria e ausência de registros incompatíveis com a saída analítica. O banco
bruto e os artefatos finais anteriores foram preservados.

O parâmetro `politica_saida` e a versão do esquema distinguem os novos
artefatos. Embora os dados utilizados por Granger tenham sido preservados,
a assinatura metodológica dos modelos muda; os novos bancos não devem ser
misturados com seleções congeladas anteriores.

## Indicadores da conferência

| Etapa | Cotações |
| --- | ---: |
| Banco bruto | 2.415.612 |
| Associadas às últimas coletas | 2.414.757 |
| Identidades consolidadas | 2.407.452 |
| Excluídas por mapeamento insuficiente | 86.338 |
| Preparadas antes do corte analítico | 2.321.114 |
| Excluídas pelo corte analítico | 465.528 |
| Mantidas na tabela principal e nas visões analíticas | 1.855.586 |

As 86.338 exclusões de mapeamento correspondem a 86.319 registros sem unidade,
18 sem quantidade exata e um ambíguo. O corte analítico posterior separou:

| Motivo da exclusão analítica | Cotações |
| --- | ---: |
| Produto inválido | 22 |
| Preço comum inválido | 204.330 |
| Sem preço utilizável em R$/kg | 260.552 |
| Outlier suspeito | 624 |
| **Total** | **465.528** |

Os motivos são exclusivos: cada cotação retirada recebe um único motivo.
A reconciliação foi `1.855.586 + 86.338 + 465.528 = 2.407.452`. Os 551.866
registros excluídos permanecem auditáveis fora da tabela principal; isso não
significa que sejam entradas dos modelos.

Todas as 1.855.586 cotações mantidas possuem preço comum positivo em R$/kg,
produto e dimensões válidos, conversão aceita e ausência de sinalização de
outlier. São 1.850.056 conversões exatas, 2.281 calculadas e 3.249 inferidas
com alta confiança, sem conversões incertas na saída principal.

As 13 regras de inferência aplicadas produziram 3.250 conversões antes do
corte; uma delas foi retirada como outlier, restando 3.249. Outras 11 regras
continuam no catálogo como candidatas, sem gerar cotações pendentes na saída
principal. Dos 624 outliers preservados somente para auditoria, 171 são erros
prováveis, 357 inconsistências recorrentes e 96 extremos isolados.

Permaneceram 2.999 cotações com ordem inconsistente entre os preços mínimo,
comum e máximo: os limites mínimo e máximo tratados foram anulados, enquanto
o preço comum utilizável foi mantido. A existência desse marcador não indica
que a cotação deixou de ser aproveitada pela análise.

## Comparação com a execução anterior

Granger foi executado novamente com o banco de conferência, em saída separada
`resultados/conferencias/corte-analitico/granger.sqlite`, mantendo o período de
4 de janeiro de 2022 a 31 de outubro de 2026 e o corte de treino em
31 de outubro de 2025. Também foram mantidos os demais parâmetros: 400 dias
observados em comum, preenchimento limitado a três datas de segunda a sexta,
lag máximo e amostra fixa de 10 lags, nível de 0,05 e correção FDR global.

A comparação somente para leitura com o Granger da reprodução final encontrou
igualdade exata em todas as linhas das 12 tabelas de dados e resultados.
Foram comparados as séries, os pares, os diagnósticos, os coeficientes, as
estatísticas, os valores-p, os valores-q, as avaliações preditivas e os resumos,
não apenas suas contagens. Diferiram somente os metadados da execução e da
origem, como datas, caminho, hash, tamanho e versão do pré-processamento.

| Indicador | Quantidade antes e depois |
| --- | ---: |
| Cotações utilizadas, após retirar fins de semana | 175.160 |
| Cotações de fim de semana desconsideradas | 320 |
| Linhas das séries temporais | 105.756 |
| Linhas das séries de pares | 140.132 |
| Pares candidatos | 252 |
| Pares elegíveis | 134 |
| Direções testadas | 268 |
| Relações significativas após FDR | 62 |
| Relações classificadas como robustas | 4 |

Nenhuma cotação inferida participou desse recorte de Granger. A conferência
comprovou que, nesse contexto, a limpeza retirou registros que já não
contribuíam para as séries ou os resultados. Não houve novo treinamento,
caracterização do Efeito Dominó ou avaliação final dos classificadores nessa
conferência. Os resultados finais anteriores foram mantidos; essa comparação
não é uma nova avaliação preditiva independente nem comprova, por si só, a
execução dos demais contextos de validação com a nova política.
