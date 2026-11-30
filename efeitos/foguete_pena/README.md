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
  da resposta do destino a choques da origem.

## Execução

Cada subdiretório possui o próprio `README.md` com a metodologia e o comando de
execução. Os scripts leem `resultados/granger/granger.sqlite` e gravam em
`resultados/efeitos/foguete_pena/`.
