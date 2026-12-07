# Playground do CKAN: datasets do STJ do simples ao summa-experimento

Esta pasta é um roteiro prático do [`util_ckan.py`](../util_ckan.py), o coletor do
[Portal de Dados Abertos do STJ](https://dadosabertos.web.stj.jus.br). Cada nível tem um YAML
pronto e pode ser executado aqui mesmo, sem tocar nas pastas dos experimentos. O guia de
referência (classes, parâmetros e uso em código) está em [`util_ckan.md`](../util_ckan.md).

Dois notebooks fazem o mesmo percurso em Python, com as saídas de uma execução real:

| Notebook | | Conteúdo |
| :-- | :-- | :-- |
| [`01_reconstrucao_summa.ipynb`](01_reconstrucao_summa.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src/ckan_playground/01_reconstrucao_summa.ipynb) | Refaz o dataset do summa-experimento a partir das listas versionadas e compara com o parquet do experimento |
| [`02_exploracao_filtros.ipynb`](02_exploracao_filtros.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src/ckan_playground/02_exploracao_filtros.ipynb) | Filtros do `util_ckan.py` com exemplos pequenos, espelhos de acórdão e exploração do dataset do summa |

No Colab, os notebooks clonam o repositório e não precisam de GPU.

- [0. Antes de começar](#0-antes-de-começar)
- [1. Conceitos em dois minutos](#1-conceitos-em-dois-minutos)
- [2. Nível 1 — íntegras de um processo](#2-nível-1--íntegras-de-um-processo)
- [3. Nível 2 — consultas rápidas sem gerar arquivo](#3-nível-2--consultas-rápidas-sem-gerar-arquivo)
- [4. Nível 3 — acórdãos de um dia, com colunas escolhidas](#4-nível-3--acórdãos-de-um-dia-com-colunas-escolhidas)
- [5. Nível 4 — espelhos com a íntegra](#5-nível-4--espelhos-com-a-íntegra)
- [6. Nível 5 — dataset de experimento: lista de documentos + corte temporal](#6-nível-5--dataset-de-experimento-lista-de-documentos--corte-temporal)
- [7. Nível 6 — seu próprio YAML com o assistente](#7-nível-6--seu-próprio-yaml-com-o-assistente)
- [8. Reconstruindo o dataset do summa-experimento](#8-reconstruindo-o-dataset-do-summa-experimento)
- [9. Referência rápida do YAML](#9-referência-rápida-do-yaml)
- [10. Testes](#10-testes)

---

## 0. Antes de começar

```bash
pip install -r src/requirements_mini.txt   # pandas, pyarrow, requests, PyYAML, tqdm
cd src/ckan_playground                     # todos os comandos abaixo partem daqui
python ../util_ckan.py                     # ajuda e exemplos
```

| Comando | O que faz |
| :-- | :-- |
| `python ../util_ckan.py --config X.yaml --contar` | Conta o que seria extraído (não lê textos nem grava a saída) |
| `python ../util_ckan.py --config X.yaml` | Extrai e grava o arquivo de saída (+ resumo `.md`) |
| `python ../util_ckan.py --config X.yaml --view` | Mostra uma amostra do arquivo já gerado |
| `python ../util_ckan.py --assistente [X.yaml]` | Cria um YAML respondendo perguntas e oferece executá-lo |
| `python ../util_ckan.py --info` | Estado da cache: registros por ano e tipo, arquivos e tamanhos |
| `python ../util_ckan.py --consultar TERMO... [--texto] [--baixar] [--espelhos]` | Busca processos, registros ou documentos na cache |

Os exemplos compartilham a cache `./downloads_stj/` e gravam em `./saidas/` (as duas pastas
estão no `.gitignore`). **Caminhos relativos no YAML partem da pasta onde o comando é executado.**

Volume medido nesta pasta, com todos os exemplos de 2024:

| Conteúdo | Tamanho | Observação |
| :-- | --: | :-- |
| Metadados das íntegras de 2024 (238 JSONs diários) | 327 MB | ~8 min na primeira vez; indexados em `mapa_integras.json` (266 MB, 631.815 registros) |
| ZIPs das íntegras | 5–30 MB por dia | só os dias que contêm os documentos pedidos |
| Espelhos da 2ª Turma (todos os meses) | 71 MB | 20.136 espelhos de 2005 a 2026 |

---

## 1. Conceitos em dois minutos

O STJ publica no CKAN dois conjuntos usados aqui:

| | Íntegras (`tipo: "integras"`) | Espelhos (`tipo: "espelhos"`) |
| :-- | :-- | :-- |
| Conteúdo | Texto integral de **acórdãos e decisões monocráticas** + metadados (processo, ministro, tipo) | Metadados ricos de **acórdãos**: ementa, decisão, tese, referências legislativas, jurisprudência citada |
| Organização | Um JSON de metadados e um ZIP de textos por dia de publicação | Um JSON por mês e por órgão julgador (CE, S1–S3, T1–T6) |
| Classe | `UtilCkanIntegra` | `UtilCkan` (pode trazer a íntegra junto) |

- **`id_mapa`** liga espelhos e íntegras: `{numero_registro}.{AAAAMMDD da publicação}.{tipo}`,
  por exemplo `202302829818.20240822.ACÓRDÃO` (o tipo mantém o acento, como no CKAN).
- **Duplicatas**: se o mesmo registro tem dois documentos do mesmo tipo publicados no mesmo dia
  (por exemplo, um agravo interno e os embargos de declaração), os dois geram o mesmo `id_mapa` e
  o mapa guarda só o primeiro. As ocorrências ficam em `downloads_stj/mapa_*_duplicados.json`, e
  um documento pedido pelo filtro `documentos` que ficou de fora por isso aparece no relatório
  `<saida>_nao_encontrados.csv` (nível 5).
- **O que é baixado e quando**:
  - metadados das íntegras: na primeira execução, apenas os anos de `anos`/`datas`, quando
    informados; sem esses filtros, todos os anos (necessários para localizar processos e documentos);
  - ZIPs: só os que contêm os documentos selecionados, no momento de ler os textos (`--contar` não
    baixa ZIPs);
  - espelhos: todos os meses dos órgãos escolhidos. Os arquivos de espelhos são organizados pelo
    mês de **inclusão**, não de publicação (cerca de um terço cai no mês seguinte, e há atrasos de
    mais de um ano), por isso não são filtrados por ano.
- **`atualizar_cache_e_mapas`**: `true` confere o CKAN e baixa o que mudou; `false` usa só a
  cache local (exceto se um mapa ainda não existir); um número `N` atualiza se os mapas tiverem
  mais de `N` minutos ou se faltar no mapa algum ano pedido, e permite baixar os ZIPs que faltarem.

---

## 2. Nível 1 — íntegras de um processo

[`01_um_processo.yaml`](01_um_processo.yaml) busca o AREsp 2457016 em 2024:

```yaml
extracoes:
  - tipo: "integras"
    incluir_texto: true
    filtros:
      anos: [2024]                     # limita o download dos metadados
      processos: ["AREsp 2457016"]
```

```bash
python ../util_ckan.py --config 01_um_processo.yaml --contar   # 2 registros, 2 ZIPs necessários
python ../util_ckan.py --config 01_um_processo.yaml            # baixa os 2 ZIPs e grava saidas/01_um_processo.parquet
python ../util_ckan.py --config 01_um_processo.yaml --view
```

O processo tem dois documentos em 2024: uma `DECISÃO` monocrática (19/04/2024) e um `ACÓRDÃO`
(22/08/2024). Formas equivalentes de pedir o mesmo processo em `processos`:

```yaml
processos:
  - "AREsp 2457016"                            # classe e número (maiúsculas e espaços não importam)
  - "202302829818"                             # número de registro (12 dígitos)
  - ["202302829818", "2024-08-22"]             # registro + data: só a publicação desse dia
  - ["202302829818", "22/08/2024", "ACÓRDÃO"]  # registro + data + tipo
```

Para ficar só com acórdãos, acrescente `tipo_decisao: "acordao"` (ou `"decisao"`) aos filtros.

---

## 3. Nível 2 — consultas rápidas sem gerar arquivo

Depois do nível 1 a cache já tem o mapa de 2024:

```bash
python ../util_ckan.py --info
python ../util_ckan.py --consultar "AREsp 2555661" 266263589 --texto
python ../util_ckan.py --consultar "AgInt no AREsp 2340841" --espelhos   # depois do nível 4
```

`--consultar` aceita classe e número, número de registro (12 dígitos) ou `seq_documento`
(outros números). A coluna `zip` mostra ✓ quando o texto já está na cache; `--texto` imprime o
início e o fim de cada íntegra disponível e `--baixar` busca os ZIPs que faltarem.

```text
🔎 5 registro(s) para: AREsp 2555661, 266263589
  id_mapa                                processo              seq_doc  zip            ministro
  202304202403.20240822.ACÓRDÃO          HC 870666           266263589  20240822.zip ✓ JESUÍNO RISSATO (...)
  202400195511.20240415.DECISÃO          AREsp 2555661       239536715  20240415.zip ✗ HUMBERTO MARTINS
  202400195511.20240619.ACÓRDÃO          AREsp 2555661       251141582  20240619.zip ✗ HUMBERTO MARTINS
  202400195511.20240822.ACÓRDÃO          AREsp 2555661       266249281  20240822.zip ✓ HUMBERTO MARTINS
  202400195511.20241001.DECISÃO          AREsp 2555661       272835454  20241001.zip ✗ LUIS FELIPE SALOMÃO
```

O AREsp 2555661 teve **dois** acórdãos publicados em 22/08/2024 (266249281 e 266249015); como
compartilham o `id_mapa`, só o primeiro aparece. O nível 5 mostra como isso é reportado.

---

## 4. Nível 3 — acórdãos de um dia, com colunas escolhidas

[`02_uma_data.yaml`](02_uma_data.yaml) extrai os acórdãos de HC e RHC publicados em 22/08/2024
(327 registros) e escolhe e renomeia as colunas da saída:

```yaml
saida:
  arquivo: "./saidas/02_uma_data.parquet"
  colunas_ckan:                 # nome no CKAN: nome na saída (sem esta chave, todas são mantidas)
    seq_documento_acordao: id
    processo: processo
    sg_classe: classe
    ministro: ministro
    dt_publicacao: dt_publicacao
    integra: texto

extracoes:
  - tipo: "integras"
    descartar_sem_integra: true # remove os registros cujo texto não foi publicado
    filtros:
      datas: ["2024-08-22"]     # também 22/08/2024 ou 20240822
      classes: ["HC", "RHC"]
      tipo_decisao: "acordao"
```

- `classes` casa a palavra inteira em qualquer posição: `HC` não pega `RHC`, e `REsp` pega
  `EDcl no REsp`, mas não `AREsp`.
- Filtros diferentes se combinam com **E**; `processos` e `documentos` se combinam com **OU**
  entre si (basta casar um dos dois).
- Além do `.parquet`, toda saída ganha um `.md` com contagens por ministro, classe e órgão e o
  histograma do tamanho dos textos. `.csv` e `.feather` também são aceitos na extensão.

---

## 5. Nível 4 — espelhos com a íntegra

[`03_espelhos_com_integras.yaml`](03_espelhos_com_integras.yaml) traz os espelhos da 2ª Turma
publicados em 22/08/2024, com ementa e texto integral:

```yaml
extracoes:
  - tipo: "espelhos"
    incluir_integras: true
    incluir_ementas: true
    incluir_decisoes: false
    filtros:
      orgaos: ["T2"]
      datas: ["2024-08-22"]
```

Resultado: 232 espelhos, 226 com íntegra. A saída tem as colunas originais do espelho
(`siglaClasse`, `ementa`, `teseJuridica`, `referenciasLegislativas`, ...), `tem_integra`, `integra` e
as mesmas colunas padronizadas da extração de íntegras (`processo`, `num_registro`, `sg_classe`,
`ministro`, `orgao_julgador`, `dt_publicacao`, `ano`, `seq_documento_acordao`), o que permite
misturar extrações de espelhos e de íntegras no mesmo arquivo.

No espelho a classe vem completa (`AgInt no AREsp`); o filtro `processos` aceita tanto
`"AREsp 2340841"` quanto `"AgInt no AREsp 2340841"`, e `sg_classe` fica com a classe principal.

---

## 6. Nível 5 — dataset de experimento: lista de documentos + corte temporal

[`04_lista_de_documentos.yaml`](04_lista_de_documentos.yaml) tem a mesma estrutura do YAML do
summa-experimento: um grupo vem de uma lista de documentos com colunas próprias
([`documentos_exemplo.csv`](documentos_exemplo.csv): `seq_documento_acordao`, `grupo`, `fold`), e
outro é um corte temporal com valores fixos.

```yaml
saida:
  arquivo: "./saidas/04_lista_de_documentos.parquet"
  colunas_ckan: {...}
  colunas_origem:             # colunas trazidas do arquivo_origem (left join por documento)
    grupo: grupo
    fold: fold

extracoes:
  - tipo: "integras"            # grupo 1: documentos do CSV
    descartar_sem_integra: true
    filtros:
      arquivo_origem: "./documentos_exemplo.csv"   # .csv, .parquet ou .feather
      coluna_documentos: "seq_documento_acordao"
      anos: [2024]              # opcional: evita baixar metadados de todos os anos
    colunas_fixas:
      - extracao: "$hoje"       # $hoje/$data → AAAA-MM-DD; $agora → data e hora
  - tipo: "integras"            # grupo 2: corte temporal
    descartar_sem_integra: true
    filtros: {datas: ["2024-08-22"], classes: ["RHC"], tipo_decisao: "acordao"}
    colunas_fixas:
      - grupo: "novos"
      - fold: 3
      - extracao: "$hoje"
```

Resultado: 46 registros (3 do CSV + 43 RHC) e o relatório
`saidas/04_lista_de_documentos_nao_encontrados.csv` com os documentos pedidos que ficaram de fora:

```text
extracao,seq_documento,id_mapa,motivo
1,266249015,202400195511.20240822.ACÓRDÃO,id_mapa duplicado; o mapa mantém o documento 266249281
1,999999999,,ausente no mapa de íntegras (metadados não baixados ou documento inexistente)
```

Outros motivos possíveis: `sem texto na íntegra (descartado)` e `no mapa de íntegras, mas
excluído pelos demais filtros`. Em vez de `coluna_documentos`, a lista pode ser de processos
(`coluna_processos`: números de registro ou "classe número"); o join usa a mesma coluna. Registros
repetidos entre extrações são removidos pelo `id_mapa`.

---

## 7. Nível 6 — seu próprio YAML com o assistente

```bash
python ../util_ckan.py --assistente minha_extracao.yaml
```

O assistente pergunta o tipo (íntegras ou espelhos), os filtros, a pasta da cache e o arquivo de
saída, grava o YAML comentado e oferece contar ou extrair em seguida. Sem nenhum filtro de ano,
data, processo ou documento, ele avisa que a extração cobriria todo o acervo.

---

## 8. Reconstruindo o dataset do summa-experimento

O experimento lê `experimentos/summa-experimento/dados/integras_experimento_summa_novos.parquet`
(campos `seq_documento_acordao` e `integra`, conforme `02_summa_*.yaml`). Esse parquet não é
publicado. Ele tem 22.471 linhas, e as listas de documentos estão versionadas em
`experimentos/summa-experimento/dados/` (colunas `seq_documento_acordao`, `dt_publicacao`, `fold`, `pasta`):

- **folds 1–11**: 22.000 acórdãos selecionados de 2022–2025, em `filtro_documentos_experimento_summa.csv`;
- **fold 12**: 471 acórdãos publicados em 25/05/2026, posteriores ao treino de todos os modelos, em
  `filtro_documentos_experimento_summa_fold12.csv`.

**Reconstrução exata: notebook.** O [`01_reconstrucao_summa.ipynb`](01_reconstrucao_summa.ipynb)
extrai os textos dos 22.471 documentos das duas listas, explica os que não saem pelo mapa e, se o
parquet do experimento existir localmente, confere documento a documento. Grava só no playground
(`saidas/summa_integras.parquet`).

**Pelo YAML do experimento.** O YAML da extração é [`01_extracao.yaml`](../../experimentos/summa-experimento/01_extracao.yaml)
(grupo 1 = lista do CSV; grupo 2 = 25/05/2026, classes AREsp, REsp, HC e RHC, só acórdãos). Ele
usa caminhos relativos à pasta do experimento:

```bash
cd experimentos/summa-experimento
python ../../src/util_ckan.py --config 01_extracao.yaml --contar
python ../../src/util_ckan.py --config 01_extracao.yaml        # grava dados/teste_integras_experimento_summa.parquet
python analise_ckan.py                                         # compara com o parquet usado no experimento
```

O grupo 1 não informa `anos`, então são baixados os metadados de todos os anos; dos ZIPs, só os
349 dias que contêm os documentos (cerca de 3,6 GB).

**Diferenças esperadas** entre a saída do YAML e o parquet usado no experimento (conferidas com o
`analise_ckan.py` e com a cache de junho de 2026):

| | Parquet do experimento | Saída do `01_extracao.yaml` |
| :-- | :-- | :-- |
| Folds 1–11 | 22.000 linhas, 202 com `integra` vazia | 21.798 linhas, 1 sem texto |
| Fold 12 | 471 linhas | 1.557 linhas, 1.089 sem texto |
| Textos e metadados dos 22.266 documentos em comum | — | idênticos (`integra`, `pasta`, `fold`, `dt_publicacao`, `num_registro`, `ano`), exceto a `integra` de 1 documento |

- As 202 linhas vazias dos folds 1–11 são **colisões de `id_mapa`**: acórdãos publicados no mesmo
  dia que outro acórdão do mesmo registro. O mapa guarda um deles, e o outro aparece em
  `dados/teste_integras_experimento_summa_nao_encontrados.csv` com o motivo `id_mapa duplicado`.
  No experimento essas linhas estão sem texto e não contribuem para treino nem teste.
- Um acórdão do fold 7 (`seq_documento_acordao` 184283670) tem no ZIP publicado o marcador
  `#ERRO_CARGA_ITEOR#` no lugar do texto. No parquet do experimento, o marcador ficou gravado como
  `integra`; o `util_ckan.py` descarta o marcador e deixa a `integra` vazia.
- No fold 12, 1.089 acórdãos de 25/05/2026 não têm texto no ZIP publicado (a maioria agravos
  internos e embargos de declaração). Das 471 linhas do experimento, 468 são os acórdãos com texto
  desse grupo, e 3 são de classes fora do filtro (TutAntAnt, CC e TutCautAnt). Para obter só os
  registros com texto em uma nova extração, use `descartar_sem_integra: true`.
- O parquet do experimento tem colunas do processo anterior de preparação (`num_ministro`,
  `sg_ramo_direito`, `index`); a saída do YAML tem `ministro`, `processo`, `tipo_decisao` e
  `extracao`. O pipeline usa apenas `seq_documento_acordao` e `integra`.
- O texto de cada documento vem do ZIP publicado pelo STJ. Se o tribunal republicar um arquivo,
  `atualizar_cache_e_mapas: true` baixa a nova versão; para reindexar tudo do zero, use
  `UtilCkan(...).atualizar_mapas(forcar=True)` em código.

---

## 9. Referência rápida do YAML

```yaml
config:
  download_dir: "./downloads_stj"     # cache (padrão: ./downloads_stj)
  atualizar_cache_e_mapas: true       # true | false | minutos

saida:
  arquivo: "./saidas/dataset.parquet" # .parquet, .csv (separador ;) ou .feather; obrigatório
  colunas_ckan: {origem: destino}     # opcional: seleciona e renomeia colunas do CKAN
  colunas_origem: {origem: destino}   # opcional: colunas do arquivo_origem (left join)

extracoes:                            # uma ou mais; resultados concatenados e sem id_mapa repetido
  - tipo: "integras"                  # ou "espelhos"
    incluir_texto: true               # integras: lê o texto dos ZIPs
    incluir_integras: false           # espelhos: cruza com a íntegra
    incluir_ementas: true             # espelhos
    incluir_decisoes: true            # espelhos
    descartar_sem_integra: false      # remove registros sem texto
    filtros:
      anos: [2024]
      datas: ["2024-08-22"]           # AAAA-MM-DD, DD/MM/AAAA ou AAAAMMDD
      classes: ["REsp", "AREsp"]
      orgaos: ["T1", "T2"]            # espelhos: CE, S1–S3, T1–T6
      tipo_decisao: "acordao"         # acordao | decisao
      processos: ["REsp 2045705", "202302829818", ["202302829818", "2024-08-22"]]
      documentos: [266239985]
      arquivo_origem: "./lista.csv"   # filtros vindos de um arquivo
      coluna_documentos: "seq_documento_acordao"
      coluna_processos: "processo"
      coluna_anos: "ano"
    colunas_fixas:                    # lista de {coluna: valor} ou um dict
      - extracao: "$hoje"
```

Colunas padronizadas na saída, nas duas extrações: `num_registro`, `seq_documento_acordao` (Int64),
`processo`, `sg_classe`, `ano` (Int64), `dt_publicacao` (AAAA-MM-DD), `ministro`, `tipo_decisao`,
`integra`. Chaves desconhecidas no YAML geram um aviso (por exemplo, `ano` em vez de `anos`).

---

## 10. Testes

```bash
python src/util_ckan_teste.py                         # offline: cache sintética em ckan_playground/_teste_*/
CKAN_TESTE_REDE=1 python src/util_ckan_teste.py       # inclui integração com dados reais (~3 GB, cerca de 40 min)
```

Os testes offline não usam a rede e removem a pasta temporária ao final. Os de integração usam
`ckan_playground/downloads_stj` e são pulados quando essa cache não tem os mapas.
