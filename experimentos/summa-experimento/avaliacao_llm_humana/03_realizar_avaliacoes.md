# Simula GPT5 como Humano
lbds-avaliar --grupos saida_nemo:llm saida_gpth:humano saida_gpt:llm saida_glm:llm saida_mmm3:llm saida_sabia:llm --bayes

# Simula Sabiá como Humano
lbds-avaliar --grupos saida_nemo:llm saida_gpt:llm saida_glm:llm saida_mmm3:llm saida_sabia:humano --bayes

# Avaliação Humana
lbds-avaliar --grupos saida_nemo:llm saida_gpt:llm saida_glm:llm saida_mmm3:llm  saida_sabia:llm saida_humana:humano --bayes

## Teste com um avaliador (simulado)
lbds-avaliar \
  --grupos saida_nemo:llm saida_gpt:llm saida_glm:llm saida_mmm3:llm saida_sabia5:llm saida_humana:humano \
  --bayes --bayes-rope 0.1579 --bayes-rope-decisao 0.0832 \
  --saida analise_parcial_1humano

## Teste com dois avaliadores (parcial)
lbds-avaliar \
  --grupos saida_nemo:llm saida_gpt:llm saida_glm:llm saida_mmm3:llm saida_sabia5:llm saida_humana:humano \
  --bayes --saida analise_parcial_2humanos

## Teste com dois avaliadores (parcial)
lbds-avaliar \
  --grupos saida_nemo:llm saida_gpt:llm saida_mmm3:llm saida_glmr:llm saida_glmsr:llm\
    saida_sabia5:llm saida_glm53f:llm saida_humana:humano \
  --bayes --saida analise_parcial_2humanos  

## Teste com dois avaliadores (parcial - resumido)
lbds-avaliar \
  --grupos saida_nemo:llm saida_gpt:llm \
    saida_sabia5:llm saida_glm53f:llm saida_humana:humano \
  --bayes --saida analise_parcial_2humanos    