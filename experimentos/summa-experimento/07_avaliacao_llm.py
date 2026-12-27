#!/usr/bin/env python3
'''
Autor: Luiz Anísio

Avaliação LLM-as-a-judge das extrações de teste: grava a nota Likert (1-4) do juiz
na coluna 'avaliacao' do parquet de saída de cada protocolo.

O juiz é escolhido por perfil (--juiz, ver JUIZES). O perfil padrão (gpt5) grava nos
parquets de ./saida; perfis isolados (sabia4) gravam em cópias na própria pasta e
nunca escrevem em ./saida nem nos artefatos de outro juiz.

Com --fold12, avalia o fold 12 (teste final): 471 acórdãos de 25/05/2026, posteriores ao cutoff
dos modelos, todos de teste. Lê as extrações de ./saida12 (geradas por 08_avalia_fold12.py) e grava
só em ./avaliacao_llm_fold12/<juiz>/, com qualquer juiz. A ROPE é a do teste principal, sem recalibrar.

Documentação (parâmetros, juízes, o que usar em cada situação, arquivos e cuidados): 07_avaliacao_llm.md

Exemplos:
  python 07_avaliacao_llm.py --protocolos d1 d7              # avalia o que estiver pendente
  python 07_avaliacao_llm.py --protocolos d1 --tokens        # estima os tokens antes de rodar
  python 07_avaliacao_llm.py --protocolos d1 --refazer       # descarta as notas e reavalia tudo
  python 07_avaliacao_llm.py --protocolos d1 --continuar     # retoma uma execução interrompida
  python 07_avaliacao_llm.py --protocolos d1 --reconstruir   # refaz a coluna a partir da saída do juiz
  python 07_avaliacao_llm.py --resumo                        # relatório, ROPE calibrada por ROPE_PROTOCOLOS
  python 07_avaliacao_llm.py --resumo --rope-protocolos d1 d1a d1b   # calibra com outras réplicas
  python 07_avaliacao_llm.py --resumo --rope 0.15            # ROPE fixa, sem calibração
  python 07_avaliacao_llm.py --juiz sabia4 --protocolos d1   # mesmo fluxo com o juiz sabia4 (isolado)
  python 07_avaliacao_llm.py --juiz sabia5 --protocolos base prof d1 d1a d1b d9 d22 a   # mesmo fluxo com o juiz sabia4 (isolado)
  python 07_avaliacao_llm.py --juiz glm52 --protocolos base prof d1 d1a d1b d9 d22 a   # mesmo fluxo com o juiz sabia4 (isolado)
  python 07_avaliacao_llm.py --juiz sabia4 --resumo          # resumo das notas do sabia4

Exemplos do fold 12 (os mesmos parâmetros, com --fold12):
  python 07_avaliacao_llm.py --fold12 --tokens                          # estima os tokens antes de decidir
  python 07_avaliacao_llm.py --fold12 --protocolos b b16 c d16 d17 d18 d19 d20 d1 d1a d1b a prof base
  python 07_avaliacao_llm.py --fold12 --juiz sabia5 --protocolos b b16 c d16 d17 d18 d19 d20
  python 07_avaliacao_llm.py --fold12 --resumo --recorte Q2a_cl_controlado --protocolos b16 d16 d18 d17
  python 07_avaliacao_llm.py --fold12 --resumo --recorte Q4b_unfreeze      --protocolos b c d20 d19
  python 07_avaliacao_llm.py --fold12 --resumo --recorte Controle_replicas --protocolos d1 d1a d1b

Exemplos por questão de pesquisa (--recorte):
  Mesmos recortes de estatistica.protocolos do 06_compara_todos.yaml, na mesma ordem
  (a ordem do --protocolos é a das linhas/colunas do heatmap). Cada recorte grava o resumo
  em <pasta do juiz>/recortes/<nome>/; com --juiz sabia5 (etc.) vai para a pasta daquele juiz.
  O Panorama_Geral é o --resumo sem recorte. Q2a e Q6a usam b16: avalie-o antes (--protocolos b16).
  python 07_avaliacao_llm.py --resumo --recorte Q1_ajuste_fino        --protocolos a b c
  python 07_avaliacao_llm.py --resumo --recorte Q2a_cl_controlado     --protocolos b16 d16 d18 d17
  python 07_avaliacao_llm.py --resumo --recorte Q2b_cl_puro           --protocolos b d7 d8 d13 d14
  python 07_avaliacao_llm.py --resumo --recorte Q2c_granularidade     --protocolos d3 d4 d11 d12
  python 07_avaliacao_llm.py --resumo --recorte Q3a_direcao_com_cl    --protocolos d1 d2 d3 d4
  python 07_avaliacao_llm.py --resumo --recorte Q3b_direcao_sem_cl    --protocolos b c d5 d6
  python 07_avaliacao_llm.py --resumo --recorte Q4a_decomposicao      --protocolos b c d1 d5 d7
  python 07_avaliacao_llm.py --resumo --recorte Q4b_unfreeze          --protocolos b c d20 d19
  python 07_avaliacao_llm.py --resumo --recorte Q5_anti_curriculo     --protocolos b d7 d8 d9 d10
  python 07_avaliacao_llm.py --resumo --recorte Q6a_fusao             --protocolos b c b16 d17 d21 d22 d23
  python 07_avaliacao_llm.py --resumo --recorte Q6b_fusao_granular    --protocolos b c d12 d24 d25
  python 07_avaliacao_llm.py --resumo --recorte Q6c_transicao_regime  --protocolos b c d13 d14 d15

  python 07_avaliacao_llm.py --juiz sabia5 --resumo --recorte Melhores_D9_D16_D22 --protocolos base prof a d9 d22 d16
  python 07_avaliacao_llm.py --juiz glm52 --resumo --recorte Melhores_D9_D16_D22 --protocolos base prof a d9 d22 d16
  python 07_avaliacao_llm.py --juiz gpt5 --resumo --recorte Melhores_D9_D16_D22 --protocolos base prof a d9 d22 d16

  python 07_avaliacao_llm.py --resumo --recorte prof-equivalentes --protocolos base prof a d9 d22
'''

import os
import re
import sys
import json
import shutil
import logging
import argparse
import subprocess
import statistics
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PASTA_SAIDA_EXTRACAO = './saida'
PROTOCOLOS = ['base', 'prof', 'a','b', 'c', 'd1', 'd2','d3','d4','d5','d6','d7', 'd8', 'd9', 'd10','d11','d12','d13','d14','d15','d16','d17','d18','d19','d20', 'd21','d22', 'd23','d24','d25']

# Fold 12 (--fold12): extrações, notas e lista padrão de protocolos próprias, para que
# nada do teste principal seja lido por engano nem alterado.
PASTA_EXTRACAO_FOLD12 = './saida12'
PASTA_AVALIACAO_FOLD12 = './avaliacao_llm_fold12'
PROTOCOLOS_FOLD12 = PROTOCOLOS + ['b16', 'd1a', 'd1b']

# ---------------------------------------------------------------------------
# Perfis de juiz (--juiz)
# ---------------------------------------------------------------------------
# Cada perfil amarra o modelo juiz à pasta dos artefatos dele, para que notas de
# juízes diferentes nunca se misturem. Para incluir um juiz, acrescente um perfil
# aqui: o restante do script lê apenas as variáveis definidas por aplicar_juiz().
#
#   modelo                 modelo.caminho passado ao lbds-extrair
#   pasta                  artefatos do juiz: entrada/saida/config_juiz_{p}, logs e RESUMO
#   isolado                False → grava a coluna 'avaliacao' nos parquets de PASTA_SAIDA_EXTRACAO
#                                  e sincroniza o parquet completo dos protocolos especiais;
#                          True  → grava em cópias desses parquets em <pasta>/saida/ (mesmo nome
#                                  de arquivo, mesma coluna 'avaliacao'); PASTA_SAIDA_EXTRACAO e
#                                  os parquets completos são apenas lidos
#   workers                batch_size do YAML (requisições simultâneas ao provedor)
#   tentativas             tentativas por instância no lbds-extrair
#   tokens_saida_estimado  tokens de saída por instância; usado só pelo --tokens
#   protocolos             lista usada sem --protocolos (None → PROTOCOLOS)
#   rope_fold12            ROPE Likert do teste principal para este juiz (calibrada em D1/D1a/D1b),
#                          usada só com --fold12; None → resumo sem análise bayesiana
#   modelo_fold12          (opcional) modelo usado com --fold12 no lugar de 'modelo'
#
# Com --fold12 todo perfil é isolado e a pasta passa a ser PASTA_AVALIACAO_FOLD12/<juiz>.
#
# A coluna se chama 'avaliacao' em todos os perfis: o juiz é identificado pela pasta,
# não pelo nome da coluna. Assim lbds-comparar e lbds-avaliar leem
# qualquer juiz com o mesmo campos_parquet.avaliacao: "avaliacao".
JUIZES = {
    # Juiz principal. gpt5 e gpt5-chat são o mesmo modelo, em implementações diferentes
    # (alternativa: 'oa:gpt5-chat:m:l').
    'gpt5': {
        'modelo': 'oa:gpt5:m:l',
        'pasta': './avaliacao_llm',
        'isolado': False,
        'workers': 5,
        'tentativas': 20,
        'tokens_saida_estimado': 800,   # reasoning: high ~2000 | medium ~800 | low ~400
        'protocolos': None,
        'rope_fold12': 0.0307,
    },
    # Segundo juiz, já comparado aos avaliadores humanos em avaliacao_llm_humana/saida_sabia_0*
    # com 'mt:sabia-4'. O sufixo ':flex' ('mt:sabia-4:flex') muda só o service tier
    # (mais barato e mais lento), não o modelo. Custo aproximado: R$ 85 por protocolo.
    'sabia4': {
        'modelo': 'mt:sabia-4',
        'pasta': './avaliacao_llm/sabia4',
        'isolado': True,
        'workers': 10,
        'tentativas': 20,
        'tokens_saida_estimado': 20,    # sem reasoning: ~18 tokens/instância na avaliação humana
        'protocolos': None,
        'rope_fold12': None,
    },
    # Terceiro juiz, já comparado aos avaliadores humanos em avaliacao_llm_humana/saida_sabia5_0*
    # com 'mt:sabia-5'.
    'sabia5': {
        'modelo': 'mt:S5-free:m:l',     # usado no teste principal; desativado pela Maritaca em 18/11/2026
        'modelo_fold12': 'mt:S5:m:l',
        'pasta': './avaliacao_llm/sabia5',
        'isolado': True,
        'workers': 10,
        'tentativas': 20,
        'tokens_saida_estimado': 4000,  # reasoning médio: ~4.000 tokens/instância no teste principal
        'protocolos': None,
        'rope_fold12': 0.0492,
    },
    'sabia5p': {
        'modelo': 'mt:S5:m:l',
        'pasta': './avaliacao_llm/sabia5',
        'isolado': True,
        'workers': 5,
        'tentativas': 20,
        'tokens_saida_estimado': 4000,  # reasoning médio: ~4.000 tokens/instância no teste principal
        'protocolos': None,
        'rope_fold12': 0.0492,
    },
    # Reasoning explícito (':m:l' → effort medium): sem ele vale o padrão do provedor, e o
    # ':floor' (provedor mais barato) trocou no meio do protocolo 'a' (12/11/2026) para um
    # que não raciocina — respostas de ~29 tokens em vez de ~1700.
    'glm52': {
        'modelo': 'or:z-ai/glm-5.2:floor:m:l',
        'pasta': './avaliacao_llm/glm52',
        'isolado': True,
        'workers': 10,
        'tentativas': 20,
        'tokens_saida_estimado': 1800,  # com reasoning: mediana ~1300-2000 nos protocolos já avaliados
        'protocolos': None,
        'rope_fold12': 0.0398,
    },
}
JUIZ_PADRAO = 'gpt5'

# Variáveis do juiz ativo: definidas SOMENTE por aplicar_juiz() (no import, com o
# JUIZ_PADRAO, e no main(), com o --juiz). As funções leem estas variáveis.
JUIZ = None                                 # nome do perfil ativo
MODELO_JUIZ = None                          # modelo.caminho do YAML
PASTA_SAIDA_AVALIACAO = None                # pasta dos artefatos do juiz
PASTA_DESTINO_AVALIACAO = None              # juiz isolado: <pasta>/saida; None = PASTA_SAIDA_EXTRACAO
WORKERS_YAML = None
QTD_TENTATIVAS = None
TOKENS_SAIDA_ESTIMADO_POR_INSTANCIA = None
FOLD12 = False                              # True com --fold12 (definido por aplicar_juiz)


def aplicar_juiz(nome, fold12=False):
    """Ativa o perfil de juiz `nome` de JUIZES, redefinindo as variáveis do juiz ativo.

    fold12: lê as extrações de PASTA_EXTRACAO_FOLD12 e isola o juiz em PASTA_AVALIACAO_FOLD12.
    """
    global FOLD12, PASTA_SAIDA_EXTRACAO
    global JUIZ, MODELO_JUIZ, PASTA_SAIDA_AVALIACAO, PASTA_DESTINO_AVALIACAO
    global WORKERS_YAML, QTD_TENTATIVAS, TOKENS_SAIDA_ESTIMADO_POR_INSTANCIA
    perfil = JUIZES[nome]
    JUIZ = nome
    MODELO_JUIZ = perfil['modelo']
    PASTA_SAIDA_AVALIACAO = perfil['pasta']
    PASTA_DESTINO_AVALIACAO = os.path.join(perfil['pasta'], 'saida') if perfil['isolado'] else None
    WORKERS_YAML = perfil['workers']
    QTD_TENTATIVAS = perfil['tentativas']
    TOKENS_SAIDA_ESTIMADO_POR_INSTANCIA = perfil['tokens_saida_estimado']
    FOLD12 = fold12
    if fold12:
        MODELO_JUIZ = perfil.get('modelo_fold12', perfil['modelo'])
        PASTA_SAIDA_EXTRACAO = PASTA_EXTRACAO_FOLD12
        # Mantém juntos os perfis que já dividem a pasta (sabia5 e sabia5p)
        subpasta = os.path.basename(perfil['pasta']) if perfil['isolado'] else nome
        PASTA_SAIDA_AVALIACAO = f'{PASTA_AVALIACAO_FOLD12}/{subpasta}'
        PASTA_DESTINO_AVALIACAO = os.path.join(PASTA_SAIDA_AVALIACAO, 'saida')


def _cli_juiz():
    """Trecho ' --juiz <nome>' e ' --fold12' para os comandos sugeridos nas mensagens ('' no padrão)."""
    return ('' if JUIZ == JUIZ_PADRAO else f' --juiz {JUIZ}') + (' --fold12' if FOLD12 else '')


def _imprimir_juiz():
    """Linhas do cabeçalho dos modos interativos: perfil, modelo e onde as notas são gravadas."""
    destino = PASTA_DESTINO_AVALIACAO or PASTA_SAIDA_EXTRACAO
    print(f"  Juiz:           {JUIZ} ({MODELO_JUIZ})")
    print(f"  Conjunto:       {'fold 12 (teste final)' if FOLD12 else 'teste principal'}")
    print(f"  Artefatos:      {PASTA_SAIDA_AVALIACAO}  |  notas gravadas em {destino}")


aplicar_juiz(JUIZ_PADRAO)

# Caminhos derivados
ARQUIVO_INTEGRAS = os.path.join(SCRIPT_DIR, 'dados', 'integras_experimento_summa_novos.parquet')
ARQUIVO_IDS_FOLD12 = os.path.join(SCRIPT_DIR, 'dados', 'filtro_documentos_experimento_summa_fold12.csv')
ARQUIVO_DIVISAO = os.path.join(SCRIPT_DIR, 'dados', 'divisao_Qwen235b_Qwen7b.csv')
PROMPT_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, 'avaliacao_llm_humana', 'prompt_juiz_llm.txt')
# Extração em lote do pacote lb-ds (mesmo interpretador deste script)
CMD_LBDS_EXTRAIR = [sys.executable, '-m', 'lbds', 'extrair']
# Código de saída do lbds-extrair quando a API recusa por falta de crédito (HTTP 402).
from lbds.extracao.batch import CODIGO_SAIDA_PAGAMENTO


def _relatar_falha_batch(protocolo, returncode):
    """Registra a falha do lbds-extrair, destacando a falta de crédito."""
    if returncode == CODIGO_SAIDA_PAGAMENTO:
        logging.error(f"  ⛔ [{protocolo}] API do juiz sem crédito — juiz interrompido, notas NÃO aplicadas. "
                      f"Os itens recusados seguem pendentes: reponha o crédito e rode "
                      f"python 07_avaliacao_llm.py{_cli_juiz()} --protocolos {protocolo} --continuar")
    else:
        logging.error(f"  ✗ lbds-extrair retornou código {returncode}")

# Padrão de nome dos parquets de saída
PADRAO_PARQUET = 'saida_qwen7b({protocolo})_teste.parquet'

# Protocolos especiais que partem de extrações completas (22k) e precisam ser
# filtrados para o conjunto de teste canônico (3.948 instâncias):
PROTOCOLOS_ESPECIAIS = {
    'a': {
        'arquivo_origem': 'saida_qwen7b.parquet',
        'arquivo_teste': 'saida_qwen7b(a)_teste.parquet',
        'rotulo': 'Qwen7B (Zero-Shot)',
        'aliases': ['a', 'zero-shot', 'zeroshot'],
    },
    'prof': {
        'arquivo_origem': 'saida_or_235b.parquet',
        'arquivo_teste': 'saida_or_235b(prof)_teste.parquet',
        'rotulo': 'Qwen235B (Professor)',
        'aliases': ['prof', 'professor', 'or_235b', '235b', 'qwen235b'],
    },
    'base': {
        'arquivo_origem': 'saida_oa_gpt5.parquet',
        'arquivo_teste': 'saida_oa_gpt5(base)_teste.parquet',
        'rotulo': 'GPT5 (Base)',
        'aliases': ['base', 'gpt5', 'oa_gpt5'],
    },
}

# Placeholders do template do juiz
PH_ACORDAO = '<<--TEXTO_ACORDAO-->>'
PH_EXTRACAO = '<<--TEXTO_EXTRACAO-->>'

# Avaliação atribuída a extrações com JSON inválido (nota 1 = Inaceitável)
AVALIACAO_INVALIDA = json.dumps(
    {"nota": 1, "problemas": ["json_invalido"]}, ensure_ascii=False
)

# Teto de tokens de saída por instância (o estimado vem do perfil do juiz: tokens_saida_estimado)
MAX_TOKENS_SAIDA = 8192

# ROPE da análise bayesiana Likert (margem de equivalência prática sobre as notas 1-4).
# Prioridade: --rope > calibração pelas réplicas (--rope-protocolos ou ROPE_PROTOCOLOS) > ROPE_LIKERT.
# Sem nenhuma das três, o resumo é gerado sem a análise bayesiana.
#ROPE_LIKERT = 0.1579  # calibrada pela divergência média entre os 3 avaliadores do grupo
ROPE_LIKERT = None
# Réplicas do mesmo protocolo (controle negativo): a ROPE é calibrada pela divergência
# entre as notas do juiz nelas, com o calibrar_rope() do lbds.avaliacao.pipeline.
# None ou [] desliga a calibração.
ROPE_PROTOCOLOS = ['d1', 'd1a', 'd1b']

# ---------------------------------------------------------------------------
# Formatação: JSON da extração → texto plano estruturado
# (reutilizado de avaliacao_llm_humana/01_gerar_entrada_juiz_llm.py)
# ---------------------------------------------------------------------------

def _formatar_lista(itens, rotulo_vazio="Não consta"):
    """Formata uma lista como itens de texto plano (um por linha com '- ')."""
    if not itens:
        return rotulo_vazio
    if isinstance(itens, str):
        return itens.strip() if itens.strip() else rotulo_vazio
    return "\n".join(f"- {item}" for item in itens)


def formatar_extracao_texto_plano(dados, chave_debug):
    """Converte o dict de extração SUMMA em texto plano para o prompt do juiz.

    Campos formatados (na ordem do prompt do juiz):
        MATÉRIA, TEMAS (PONTO, ARGUMENTOS, DOUTRINA, CONCEITOS), RESUMO.

    Raises:
        ValueError: se faltar campos obrigatórios.
    """
    if not isinstance(dados, dict):
        raise ValueError(f"[{chave_debug}] Extração não é um dicionário.")

    # --- Matéria ---
    materia = dados.get("Materia") or dados.get("Matéria", "")
    if not materia or not str(materia).strip():
        materia = "Não consta"

    # --- Temas ---
    temas = dados.get("Temas", [])
    if not isinstance(temas, list):
        raise ValueError(f"[{chave_debug}] Campo 'Temas' não é uma lista.")
    if len(temas) == 0:
        raise ValueError(f"[{chave_debug}] Campo 'Temas' é uma lista vazia.")

    # --- Resumo ---
    resumo = dados.get("Resumo", "")
    if not resumo or not str(resumo).strip():
        resumo = dados.get("Dispositivo", "")
    if not resumo or not str(resumo).strip():
        resumo = "Não consta"

    # --- Montar texto plano ---
    partes = [f"MATÉRIA:\n{materia}"]

    for i, tema in enumerate(temas, 1):
        if not isinstance(tema, dict):
            raise ValueError(f"[{chave_debug}] Tema {i} não é um dicionário.")

        partes.append(f"\n--- Tema {i} ---")
        partes.append(f"PONTO: {tema.get('Ponto', 'Não consta')}")
        partes.append(f"ARGUMENTOS:\n{_formatar_lista(tema.get('Argumentos', []))}")
        partes.append(f"DOUTRINA:\n{_formatar_lista(tema.get('Doutrina', []))}")
        partes.append(f"CONCEITOS:\n{_formatar_lista(tema.get('Conceitos', []))}")

    partes.append(f"\nRESUMO:\n{resumo}")
    return "\n".join(partes)


# ---------------------------------------------------------------------------
# Utilitários e Tratamento de Protocolos
# ---------------------------------------------------------------------------

def normalizar_protocolo(protocolo):
    """Normaliza o identificador do protocolo (ex: 'A' -> 'a', 'professor' -> 'prof')."""
    p = str(protocolo).strip().lower()
    for proto_key, cfg in PROTOCOLOS_ESPECIAIS.items():
        if p == proto_key or p in cfg.get('aliases', []):
            return proto_key
    return p


def eh_protocolo_especial(protocolo):
    """Retorna a configuração se o protocolo for especial ('a', 'prof', 'base'), ou None."""
    p = normalizar_protocolo(protocolo)
    return PROTOCOLOS_ESPECIAIS.get(p)


def _caminho_extracao(nome_arquivo):
    """Caminho absoluto de um arquivo em PASTA_SAIDA_EXTRACAO."""
    return os.path.abspath(os.path.join(SCRIPT_DIR, PASTA_SAIDA_EXTRACAO, nome_arquivo))


def _nome_parquet_teste(protocolo):
    """Nome do parquet de teste do protocolo (o mesmo na extração e na cópia do juiz isolado)."""
    cfg = eh_protocolo_especial(protocolo)
    nome = cfg['arquivo_teste'] if cfg else PADRAO_PARQUET.format(protocolo=protocolo)
    return nome.replace('_teste.parquet', '_fold12.parquet') if FOLD12 else nome


def caminho_parquet_leitura(protocolo):
    """Retorna o caminho do parquet para leitura do protocolo.

    1. Se o parquet de destino do juiz ativo já existir, prioriza ele (permite retomada).
       No juiz padrão é o próprio _teste de PASTA_SAIDA_EXTRACAO; no juiz isolado é a cópia
       em PASTA_DESTINO_AVALIACAO.
    2. Senão, lê de PASTA_SAIDA_EXTRACAO:
       - protocolos especiais: o _teste, se existir; senão o completo de origem (para filtrar);
       - protocolos normais: saida_qwen7b({protocolo})_teste.parquet.
       Com --fold12, todos vêm de saida12/ com o sufixo _fold12, já só com o fold 12.
    Quando a leitura não é o destino de um juiz isolado, carregar_dataframe_protocolo()
    descarta a coluna 'avaliacao' herdada (pertence a outro juiz).
    """
    p = normalizar_protocolo(protocolo)
    destino = caminho_parquet_destino(p)
    if os.path.isfile(destino):
        return destino
    cfg = eh_protocolo_especial(p)
    if cfg and not FOLD12:
        caminho_teste = _caminho_extracao(cfg['arquivo_teste'])
        if os.path.isfile(caminho_teste):
            return caminho_teste
        return _caminho_extracao(cfg['arquivo_origem'])
    return _caminho_extracao(_nome_parquet_teste(p))


def caminho_parquet_destino(protocolo):
    """Retorna o caminho do parquet onde a avaliação deste protocolo deve ser salva.

    Nome do arquivo (o mesmo para todos os juízes):
      'a': saida_qwen7b(a)_teste.parquet | 'prof': saida_or_235b(prof)_teste.parquet
      'base': saida_oa_gpt5(base)_teste.parquet | demais: saida_qwen7b({protocolo})_teste.parquet
    Pasta: PASTA_SAIDA_EXTRACAO no juiz padrão; PASTA_DESTINO_AVALIACAO no juiz isolado.
    """
    nome = _nome_parquet_teste(normalizar_protocolo(protocolo))
    if PASTA_DESTINO_AVALIACAO:
        return os.path.abspath(os.path.join(SCRIPT_DIR, PASTA_DESTINO_AVALIACAO, nome))
    return _caminho_extracao(nome)


def caminho_parquet_origem(protocolo):
    """Retorna o arquivo completo de origem a sincronizar (protocolo especial), ou None.

    Juiz isolado retorna None: não escreve fora da própria pasta, então o parquet
    completo (22k) não recebe as notas dele.
    """
    if PASTA_DESTINO_AVALIACAO:
        return None
    cfg = eh_protocolo_especial(normalizar_protocolo(protocolo))
    if cfg:
        return _caminho_extracao(cfg['arquivo_origem'])
    return None


def caminho_parquet_protocolo(protocolo):
    """Retorna o caminho do parquet para o protocolo (compatibilidade)."""
    return caminho_parquet_leitura(protocolo)


_CHAVES_TESTE_CACHE = None

def obter_chaves_teste():
    """Retorna o conjunto de chaves (strings) do split de teste canônico (3.948 instâncias).

    Estratégia:
      1. Tenta extrair diretamente da coluna 'chave' de qualquer parquet de teste
         já existente no diretório (ex: 'b', 'c', 'd24', 'd1'). Isso garante
         alinhamento 1:1 exato com os outros modelos.
      2. Fallback: lê ARQUIVO_DIVISAO ('alvo' == 'teste') cruzado com
         ARQUIVO_INTEGRAS ('fold' <= 10).
    """
    global _CHAVES_TESTE_CACHE
    if _CHAVES_TESTE_CACHE is not None:
        return _CHAVES_TESTE_CACHE

    # 1. Tentar ler de qualquer _teste.parquet existente
    for proto_ref in ['b', 'c', 'd24', 'd25', 'd1', 'd2', 'd7', 'd8']:
        nome_ref = PADRAO_PARQUET.format(protocolo=proto_ref)
        caminho_ref = os.path.abspath(os.path.join(SCRIPT_DIR, PASTA_SAIDA_EXTRACAO, nome_ref))
        if os.path.isfile(caminho_ref):
            try:
                df_ref = pd.read_parquet(caminho_ref, columns=['chave'])
                chaves = set(df_ref['chave'].astype(str).str.strip())
                logging.info(f"  → Chaves de teste obtidas de {nome_ref}: {len(chaves)} itens")
                _CHAVES_TESTE_CACHE = chaves
                return chaves
            except Exception as e:
                logging.warning(f"Falha ao ler chaves de {caminho_ref}: {e}")

    # 2. Fallback via ARQUIVO_DIVISAO + fold <= 10
    if os.path.isfile(ARQUIVO_DIVISAO) and os.path.isfile(ARQUIVO_INTEGRAS):
        try:
            df_div = pd.read_csv(ARQUIVO_DIVISAO, usecols=['id', 'alvo'])
            ids_teste = set(df_div[df_div['alvo'] == 'teste']['id'].astype(str).str.strip())
            df_int = pd.read_parquet(ARQUIVO_INTEGRAS, columns=['seq_documento_acordao', 'fold'])
            ids_fold = set(df_int[df_int['fold'] <= 10]['seq_documento_acordao'].astype(str).str.strip())
            chaves = ids_teste & ids_fold
            logging.info(f"  → Chaves de teste obtidas via split CSV + fold<=10: {len(chaves)} itens")
            _CHAVES_TESTE_CACHE = chaves
            return chaves
        except Exception as e:
            logging.warning(f"Falha no fallback de chaves de teste: {e}")

    raise RuntimeError("Não foi possível determinar as chaves de teste para filtrar o protocolo.")


def _conferir_fold12(protocolo, df):
    """True se o parquet tem exatamente os 471 documentos do fold 12.

    Uma extração parcial não pode ser avaliada: a cópia do juiz passaria a ser lida no lugar
    dela e os documentos extraídos depois ficariam de fora.
    """
    ids = set(pd.read_csv(ARQUIVO_IDS_FOLD12)['seq_documento_acordao'].astype(str).str.strip())
    chaves = df['chave'].astype(str).str.strip()
    if set(chaves) == ids and not chaves.duplicated().any():
        return True
    logging.error(f"[{protocolo}] a extração não corresponde ao fold 12: {len(df)} linhas, "
                  f"{len(ids - set(chaves))} documentos faltam e {len(set(chaves) - ids)} são de fora. "
                  f"Conclua com: python 08_avalia_fold12.py --protocolos {protocolo}")
    return False


def carregar_dataframe_protocolo(protocolo):
    """Carrega o DataFrame do protocolo, aplicando o filtro de teste se necessário.

    Todos os modos (avaliar, --tokens, --continuar, --reconstruir, --resumo e a
    validação das réplicas da ROPE) leem por aqui, então a coluna 'avaliacao'
    devolvida é sempre a do juiz ativo.

    Retorna (df, caminho_leitura, caminho_destino, foi_filtrado).
    """
    p = normalizar_protocolo(protocolo)
    caminho_leitura = caminho_parquet_leitura(p)
    caminho_destino = caminho_parquet_destino(p)

    if not os.path.isfile(caminho_leitura):
        return None, caminho_leitura, caminho_destino, False

    df = pd.read_parquet(caminho_leitura)
    foi_filtrado = False
    if FOLD12 and not _conferir_fold12(p, df):
        return None, caminho_leitura, caminho_destino, False

    # Juiz isolado ainda sem cópia própria: a leitura veio de PASTA_SAIDA_EXTRACAO e a
    # coluna 'avaliacao' herdada é de outro juiz. Sem descartá-la, essas notas contariam
    # como "já avaliadas" e seriam gravadas na cópia como se fossem deste juiz.
    if PASTA_DESTINO_AVALIACAO and caminho_leitura != caminho_destino and 'avaliacao' in df.columns:
        df = df.drop(columns=['avaliacao'])

    # Se for protocolo especial e estiver lendo o arquivo completo (> 5000 linhas)
    cfg = eh_protocolo_especial(p)
    if cfg and len(df) > 5000:
        chaves_teste = obter_chaves_teste()
        antes = len(df)
        df = df[df['chave'].astype(str).str.strip().isin(chaves_teste)].copy()
        foi_filtrado = True
        logging.info(f"  [{cfg['rotulo']}] Filtrado de {antes} para {len(df)} instâncias de teste.")

    return df, caminho_leitura, caminho_destino, foi_filtrado


def sincronizar_parquet_origem(protocolo, df_avaliado):
    """Se for protocolo especial, sincroniza a coluna 'avaliacao' de volta no parquet completo original.

    Não faz nada no juiz isolado (caminho_parquet_origem() retorna None).
    """
    caminho_orig = caminho_parquet_origem(protocolo)
    caminho_dest = caminho_parquet_destino(protocolo)
    if not caminho_orig or not os.path.isfile(caminho_orig) or caminho_orig == caminho_dest:
        return

    try:
        logging.info(f"  → Sincronizando avaliações com o arquivo completo: {os.path.basename(caminho_orig)}...")
        df_orig = pd.read_parquet(caminho_orig)
        if 'avaliacao' not in df_orig.columns:
            df_orig['avaliacao'] = ''

        mapa_aval = dict(zip(df_avaliado['chave'].astype(str).str.strip(), df_avaliado['avaliacao']))
        mask = df_orig['chave'].astype(str).str.strip().isin(mapa_aval)
        df_orig.loc[mask, 'avaliacao'] = df_orig.loc[mask, 'chave'].astype(str).str.strip().map(mapa_aval)

        backup_parquet(caminho_orig)
        df_orig.to_parquet(caminho_orig, index=False)
        logging.info(f"  ✓ Parquet completo sincronizado: {os.path.basename(caminho_orig)} ({mask.sum()} linhas atualizadas)")
    except Exception as e:
        logging.warning(f"  ⚠️  Não foi possível sincronizar avaliações com {os.path.basename(caminho_orig)}: {e}")


def resposta_para_dict(resposta):
    """Converte a coluna resposta (str JSON ou dict) para dict. Retorna None se inválido."""
    if resposta is None or (isinstance(resposta, float) and pd.isna(resposta)):
        return None
    if isinstance(resposta, dict):
        return resposta
    if isinstance(resposta, str):
        resposta = resposta.strip()
        if not resposta:
            return None
        try:
            d = json.loads(resposta)
            return d if isinstance(d, dict) else None
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def extracao_valida(dados):
    """Verifica se o dict da extração tem os campos mínimos para avaliação."""
    if not isinstance(dados, dict):
        return False
    temas = dados.get("Temas", [])
    return isinstance(temas, list) and len(temas) > 0


def _tem_avaliacao(valor):
    """Verifica se o valor da coluna avaliacao é um preenchimento válido."""
    if pd.isna(valor):
        return False
    s = str(valor).strip()
    return s not in ('', '{}')


def _tem_erro_extracao(row):
    """Verifica se a linha do parquet teve erro na extração."""
    if 'erro' not in row.index:
        return False
    erro = row.get('erro')
    return pd.notna(erro) and str(erro).strip() != ''


def backup_parquet(caminho):
    """Cria backup .bak do parquet antes de modificar."""
    bak = caminho + '.bak'
    if os.path.exists(caminho):
        shutil.copy2(caminho, bak)
        logging.info(f"  Backup: {os.path.basename(bak)}")


def gravar_parquet_destino(df, caminho_destino):
    """Grava o parquet de destino do juiz ativo, com backup .bak do anterior.

    Cria a pasta quando necessário (a cópia do juiz isolado é criada na primeira gravação).
    """
    os.makedirs(os.path.dirname(caminho_destino), exist_ok=True)
    backup_parquet(caminho_destino)
    df.to_parquet(caminho_destino, index=False)


def arquivos_juiz(protocolo):
    """Caminhos dos artefatos do juiz ativo (PASTA_SAIDA_AVALIACAO do perfil) para o protocolo."""
    pasta = os.path.abspath(os.path.join(SCRIPT_DIR, PASTA_SAIDA_AVALIACAO))
    return {
        'pasta': pasta,
        'entrada': os.path.join(pasta, f'entrada_juiz_{protocolo}.parquet'),
        'saida': os.path.join(pasta, f'saida_juiz_{protocolo}.parquet'),
        'yaml': os.path.join(pasta, f'config_juiz_{protocolo}.yaml'),
    }


def montar_prompt_juiz(row, integras_idx, template):
    """Monta o prompt do juiz para uma linha do parquet de extração.

    Returns:
        (prompt, None) se a extração deve ir ao juiz, ou (None, motivo) se recebe
        nota 1 direta. motivo: 'erro_extracao', 'json_invalido', 'sem_integra'
        ou a mensagem do ValueError da formatação.
    """
    chave = str(row['chave'])

    # Erro de extração → nota 1
    if _tem_erro_extracao(row):
        return None, 'erro_extracao'

    # Validar JSON da extração
    dados = resposta_para_dict(row.get('resposta'))
    if dados is None or not extracao_valida(dados):
        return None, 'json_invalido'

    # Formatar extração em texto plano
    try:
        texto_extracao = formatar_extracao_texto_plano(dados, chave)
    except ValueError as e:
        return None, str(e)

    # Buscar íntegra do acórdão
    integra = integras_idx.get(chave)
    if not integra or not str(integra).strip():
        return None, 'sem_integra'

    prompt = template.replace(PH_ACORDAO, str(integra))
    return prompt.replace(PH_EXTRACAO, texto_extracao), None


def mapear_avaliacoes_juiz(df_juiz):
    """Converte a saída do juiz em {chave: json_avaliacao}.

    Linhas com erro ou sem 'nota' na resposta viram AVALIACAO_INVALIDA.

    Returns:
        (mapa, qtd_ok, qtd_erro)
    """
    mapa = {}
    avaliacoes_ok = 0
    avaliacoes_erro_juiz = 0

    for _, row_juiz in df_juiz.iterrows():
        chave_juiz = str(row_juiz['chave']).strip()
        erro_juiz = row_juiz.get('erro', '')
        if pd.notna(erro_juiz) and str(erro_juiz).strip():
            mapa[chave_juiz] = AVALIACAO_INVALIDA
            avaliacoes_erro_juiz += 1
            continue

        resp_juiz = row_juiz.get('resposta', '')
        juiz_dict = resposta_para_dict(resp_juiz)
        if juiz_dict and 'nota' in juiz_dict:
            if isinstance(resp_juiz, dict):
                aval_str = json.dumps(resp_juiz, ensure_ascii=False)
            else:
                aval_str = str(resp_juiz).strip()
            mapa[chave_juiz] = aval_str
            avaliacoes_ok += 1
        else:
            mapa[chave_juiz] = AVALIACAO_INVALIDA
            avaliacoes_erro_juiz += 1

    return mapa, avaliacoes_ok, avaliacoes_erro_juiz


def chaves_concluidas_juiz(arquivo_saida):
    """Chaves com resposta e sem erro na saída do juiz.

    Mesmo critério de retomada do lbds-extrair: essas chaves não são reenviadas.
    """
    if not os.path.isfile(arquivo_saida):
        return set()
    df = pd.read_parquet(arquivo_saida)
    mask = pd.Series(True, index=df.index)
    if 'erro' in df.columns:
        mask &= df['erro'].isna() | (df['erro'].astype(str).str.strip() == '')
    if 'resposta' in df.columns:
        mask &= df['resposta'].notna() & (df['resposta'].astype(str).str.strip() != '')
    return set(df.loc[mask, 'chave'].astype(str).str.strip())


def situacao_juiz(protocolo):
    """Situação da última execução do juiz para o protocolo.

    Returns:
        None se não há entrada_juiz_{protocolo}.parquet; senão
        {'entrada', 'concluidas', 'pendentes'}.
    """
    arqs = arquivos_juiz(protocolo)
    if not os.path.isfile(arqs['entrada']):
        return None
    chaves_entrada = set(
        pd.read_parquet(arqs['entrada'], columns=['chave'])['chave'].astype(str).str.strip()
    )
    concluidas = len(chaves_entrada & chaves_concluidas_juiz(arqs['saida']))
    return {
        'entrada': len(chaves_entrada),
        'concluidas': concluidas,
        'pendentes': len(chaves_entrada) - concluidas,
    }


# ---------------------------------------------------------------------------
# Geração do YAML para lbds-extrair
# ---------------------------------------------------------------------------

def gerar_yaml(protocolo, arquivo_entrada, arquivo_saida):
    """Gera o conteúdo YAML para chamar o lbds-extrair como juiz."""
    pasta_base = os.path.abspath(os.path.join(SCRIPT_DIR, PASTA_SAIDA_AVALIACAO))
    return f"""\
# Gerado automaticamente por 07_avaliacao_llm.py — juiz {JUIZ}, protocolo {protocolo}{', fold 12' if FOLD12 else ''}

misc:
  pastas_base:
    - {pasta_base}

modelo:
  caminho: "{MODELO_JUIZ}"
  lora: ""

geracao:
  max_tokens: 8192
  temperature: 0.01
  top_k: 2
  top_p: 0.9
  batch_size: {WORKERS_YAML}
  tentativas: {QTD_TENTATIVAS}
  pausa_tentativas: 5

entrada:
  arquivo: "{arquivo_entrada}"
  campo_chave: "chave"
  campo_texto: "texto"
  prompt_template: ""
  variavel_texto: ""
  system_prompt: ""

saida:
  arquivo: "{arquivo_saida}"
  tipo_saida: "json"
"""


# ---------------------------------------------------------------------------
# Análise pré-execução (resumo para confirmação)
# ---------------------------------------------------------------------------

def analisar_protocolo(protocolo, df, refazer):
    """Analisa o estado de avaliação de um protocolo e retorna estatísticas."""
    total = len(df)

    # Contar já avaliados
    tem_col = 'avaliacao' in df.columns
    ja_avaliados = 0
    if tem_col and not refazer:
        ja_avaliados = sum(1 for v in df['avaliacao'] if _tem_avaliacao(v))

    # Identificar pendentes e contar inválidos entre eles
    json_invalidos = 0
    pendentes = 0

    for _, row in df.iterrows():
        # Pular já avaliados (se não --refazer)
        if tem_col and not refazer and _tem_avaliacao(row.get('avaliacao')):
            continue

        pendentes += 1

        # Verificar erro de extração
        if _tem_erro_extracao(row):
            json_invalidos += 1
            continue

        # Verificar JSON válido
        dados = resposta_para_dict(row.get('resposta'))
        if dados is None or not extracao_valida(dados):
            json_invalidos += 1
            continue

        # Verificar se formata sem erro
        try:
            formatar_extracao_texto_plano(dados, str(row.get('chave', '?')))
        except ValueError:
            json_invalidos += 1

    return {
        'protocolo': protocolo,
        'total': total,
        'ja_avaliados': ja_avaliados,
        'pendentes': pendentes,
        'json_invalidos': json_invalidos,
        'a_enviar': pendentes - json_invalidos,
    }


# ---------------------------------------------------------------------------
# Estimativa de tokens
# ---------------------------------------------------------------------------

def _contar_tokens_texto(texto):
    """Estima tokens a partir do texto (heurística: ~4 caracteres por token para GPT)."""
    return len(texto) // 4


def estimar_tokens_protocolos(protocolos, integras_idx, template, refazer):
    """Monta os prompts de cada protocolo e calcula estimativas de tokens.

    Não faz chamadas à API — apenas contabiliza os tokens de entrada e
    estima os de saída com base na configuração de max_tokens.
    """
    resultados = []

    for proto in protocolos:
        df, caminho_leitura, _, _ = carregar_dataframe_protocolo(proto)
        if df is None:
            print(f"  ✗ {proto:>5}:  ARQUIVO NÃO ENCONTRADO — {os.path.basename(caminho_leitura)}")
            continue

        tem_col = 'avaliacao' in df.columns

        tokens_entrada = []
        instancias_validas = 0
        instancias_invalidas = 0

        for _, row in df.iterrows():
            chave = str(row['chave'])

            # Pular já avaliados (se não --refazer)
            if tem_col and not refazer and _tem_avaliacao(row.get('avaliacao')):
                continue

            # Verificar erro ou JSON inválido
            if _tem_erro_extracao(row):
                instancias_invalidas += 1
                continue

            dados = resposta_para_dict(row.get('resposta'))
            if dados is None or not extracao_valida(dados):
                instancias_invalidas += 1
                continue

            try:
                texto_extracao = formatar_extracao_texto_plano(dados, chave)
            except ValueError:
                instancias_invalidas += 1
                continue

            integra = integras_idx.get(chave)
            if not integra or not str(integra).strip():
                instancias_invalidas += 1
                continue

            # Montar prompt e contar tokens
            prompt = template.replace(PH_ACORDAO, str(integra))
            prompt = prompt.replace(PH_EXTRACAO, texto_extracao)
            tokens_entrada.append(_contar_tokens_texto(prompt))
            instancias_validas += 1

        total_entrada = sum(tokens_entrada)
        media_entrada = total_entrada // len(tokens_entrada) if tokens_entrada else 0
        min_entrada = min(tokens_entrada) if tokens_entrada else 0
        max_entrada = max(tokens_entrada) if tokens_entrada else 0
        saida_estimada = instancias_validas * TOKENS_SAIDA_ESTIMADO_POR_INSTANCIA
        saida_maxima = instancias_validas * MAX_TOKENS_SAIDA

        resultados.append({
            'protocolo': proto,
            'instancias': instancias_validas,
            'invalidas': instancias_invalidas,
            'tokens_entrada_total': total_entrada,
            'tokens_entrada_media': media_entrada,
            'tokens_entrada_min': min_entrada,
            'tokens_entrada_max': max_entrada,
            'tokens_saida_estimado': saida_estimada,
            'tokens_saida_max': saida_maxima,
        })

    # ----- Exibir tabela -----
    if not resultados:
        print("  Nenhum protocolo válido para estimar.")
        return

    def _fmt(n):
        """Formata número com separador de milhar."""
        return f"{n:,.0f}".replace(',', '.')

    print(f"\n{'='*90}")
    print(f"  Estimativa de tokens — juiz {JUIZ} ({MODELO_JUIZ}) (heurística: ~4 chars/token)")
    print(f"{'='*90}")
    print(f"  {'Proto':>6}  {'Inst':>6}  {'Inv':>5}  "
          f"{'Entrada Total':>15}  {'Média':>8}  {'Min':>8}  {'Max':>8}  "
          f"{'Saída Est.':>12}  {'Saída Máx.':>12}")
    print(f"  {'-'*6}  {'-'*6}  {'-'*5}  "
          f"{'-'*15}  {'-'*8}  {'-'*8}  {'-'*8}  "
          f"{'-'*12}  {'-'*12}")

    total_inst = 0
    total_inv = 0
    total_entr = 0
    total_saida_est = 0
    total_saida_max = 0

    for r in resultados:
        print(
            f"  {r['protocolo']:>6}  {r['instancias']:>6}  {r['invalidas']:>5}  "
            f"{_fmt(r['tokens_entrada_total']):>15}  "
            f"{_fmt(r['tokens_entrada_media']):>8}  "
            f"{_fmt(r['tokens_entrada_min']):>8}  "
            f"{_fmt(r['tokens_entrada_max']):>8}  "
            f"{_fmt(r['tokens_saida_estimado']):>12}  "
            f"{_fmt(r['tokens_saida_max']):>12}"
        )
        total_inst += r['instancias']
        total_inv += r['invalidas']
        total_entr += r['tokens_entrada_total']
        total_saida_est += r['tokens_saida_estimado']
        total_saida_max += r['tokens_saida_max']

    print(f"  {'-'*6}  {'-'*6}  {'-'*5}  "
          f"{'-'*15}  {'-'*8}  {'-'*8}  {'-'*8}  "
          f"{'-'*12}  {'-'*12}")
    print(
        f"  {'TOTAL':>6}  {total_inst:>6}  {total_inv:>5}  "
        f"{_fmt(total_entr):>15}  {'':>8}  {'':>8}  {'':>8}  "
        f"{_fmt(total_saida_est):>12}  {_fmt(total_saida_max):>12}"
    )
    print(f"{'='*90}")
    print(f"\n  Resumo geral:")
    print(f"    Tokens de entrada:         {_fmt(total_entr)}")
    print(f"    Tokens de saída (estimado): {_fmt(total_saida_est)}  (~{TOKENS_SAIDA_ESTIMADO_POR_INSTANCIA} por instância)")
    print(f"    Tokens de saída (máximo):   {_fmt(total_saida_max)}  ({MAX_TOKENS_SAIDA} por instância)")
    print(f"    Total estimado:             {_fmt(total_entr + total_saida_est)}")
    print(f"    Total máximo:               {_fmt(total_entr + total_saida_max)}")
    print()


# ---------------------------------------------------------------------------
# Processamento de um protocolo
# ---------------------------------------------------------------------------

def processar_protocolo(protocolo, integras_idx, template, refazer):
    """Processa a avaliação LLM-as-a-judge para um protocolo completo.

    Fluxo:
        1. Carrega parquet de extração
        2. Separa instâncias: inválidas (nota 1 direta) vs. válidas (enviar ao juiz)
        3. Gera parquet de entrada e YAML, chama lbds-extrair
        4. Mergeia resultados no parquet original e salva com backup

    Returns:
        True se processado com sucesso, False em caso de erro.
    """
    df, caminho_leitura, caminho_destino, foi_filtrado = carregar_dataframe_protocolo(protocolo)
    if df is None:
        logging.error(f"[{protocolo}] Parquet não encontrado: {caminho_leitura}")
        return False

    logging.info(f"\n{'='*60}")
    rotulo_extra = ""
    cfg = eh_protocolo_especial(protocolo)
    if cfg:
        rotulo_extra = f" ({cfg['rotulo']})"
    logging.info(f"  Protocolo: {protocolo}{rotulo_extra}")
    logging.info(f"  Origem : {os.path.basename(caminho_leitura)}")
    logging.info(f"  Destino: {os.path.basename(caminho_destino)}")
    logging.info(f"{'='*60}")

    if 'avaliacao' not in df.columns or refazer:
         df['avaliacao'] = ''

    # ----- Separar instâncias -----
    entradas_juiz = []          # [{chave, texto}] → enviar ao juiz
    avaliacoes_diretas = {}     # {chave: json_str} → nota 1 direta
    contagem_sem_integra = 0

    for _, row in df.iterrows():
        chave = str(row['chave'])

        # Pular já avaliados (se não --refazer)
        if not refazer and _tem_avaliacao(row.get('avaliacao')):
            continue

        prompt, motivo = montar_prompt_juiz(row, integras_idx, template)
        if prompt is None:
            if motivo == 'sem_integra':
                contagem_sem_integra += 1
            elif motivo not in ('erro_extracao', 'json_invalido'):
                logging.warning(motivo)
            avaliacoes_diretas[chave] = AVALIACAO_INVALIDA
            continue

        entradas_juiz.append({'chave': chave, 'texto': prompt})

    # ----- Gravar avaliações diretas (inválidos) -----
    if avaliacoes_diretas:
        logging.info(f"  → {len(avaliacoes_diretas)} instâncias inválidas → nota 1 direta")
        if contagem_sem_integra > 0:
            logging.warning(f"    ({contagem_sem_integra} sem íntegra encontrada)")
        chave_para_aval = avaliacoes_diretas
        for chave, aval in chave_para_aval.items():
            mask = df['chave'].astype(str) == chave
            df.loc[mask, 'avaliacao'] = aval

    if not entradas_juiz:
        logging.info("  → Nenhuma instância para enviar ao juiz.")
        # Grava também quando o destino ainda não existe (leitura ≠ destino): primeiro
        # _teste filtrado de um protocolo especial ou primeira cópia do juiz isolado.
        if avaliacoes_diretas or foi_filtrado or caminho_leitura != caminho_destino:
            gravar_parquet_destino(df, caminho_destino)
            logging.info(f"  ✓ Parquet atualizado: {os.path.basename(caminho_destino)}")
            sincronizar_parquet_origem(protocolo, df)
        return True

    logging.info(f"  → {len(entradas_juiz)} instâncias para enviar ao juiz LLM")

    # ----- Gerar artefatos para lbds-extrair -----
    arqs = arquivos_juiz(protocolo)
    pasta_trabalho = arqs['pasta']
    os.makedirs(pasta_trabalho, exist_ok=True)

    # Parquet de entrada do juiz
    arquivo_entrada = arqs['entrada']
    df_entrada = pd.DataFrame(entradas_juiz)
    df_entrada.to_parquet(arquivo_entrada, index=False)
    logging.info(f"  → Entrada: {os.path.basename(arquivo_entrada)} ({len(df_entrada)} linhas)")

    # Saída do juiz
    arquivo_saida_juiz = arqs['saida']
    if refazer:
        arquivo_bak = arquivo_saida_juiz + '.bak'
        arquivo_bkp = arquivo_saida_juiz + '.bkp_refazer'
        if os.path.exists(arquivo_saida_juiz):
            logging.info(f"  → [--refazer] Removendo saída anterior do juiz (backup em {os.path.basename(arquivo_bkp)})")
            shutil.copy2(arquivo_saida_juiz, arquivo_bkp)
            os.remove(arquivo_saida_juiz)
        if os.path.exists(arquivo_bak):
            logging.info(f"  → [--refazer] Removendo backup antigo {os.path.basename(arquivo_bak)} para evitar restauração automática pelo util_vllm_batch")
            os.remove(arquivo_bak)
        # Limpar artefatos de execuções anteriores para não misturar estatísticas
        for ext in ['_predicoes.csv', '_resumo.json', '_processamento.log', '_prompts.log',
                    '_predicoes_tempo.png', '_predicoes_tempo.md',
                    '_predicoes_tokens.png', '_predicoes_tokens.md']:
            arq_antigo = os.path.join(pasta_trabalho, f'saida_juiz_{protocolo}{ext}')
            if os.path.exists(arq_antigo):
                try:
                    os.remove(arq_antigo)
                except OSError:
                    pass
    elif os.path.exists(arquivo_saida_juiz):
        logging.info(f"  → Saída anterior encontrada — itens já processados serão reaproveitados")

    # YAML de configuração
    yaml_content = gerar_yaml(protocolo, arquivo_entrada, arquivo_saida_juiz)
    yaml_path = arqs['yaml']
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    logging.info(f"  → YAML: {os.path.basename(yaml_path)}")

    # ----- Chamar lbds-extrair -----
    logging.info(f"  → Executando lbds-extrair ({MODELO_JUIZ}, {WORKERS_YAML} workers)...")
    cmd = [*CMD_LBDS_EXTRAIR, '--config', yaml_path]
    resultado = subprocess.run(cmd, cwd=pasta_trabalho)

    if resultado.returncode != 0:
        _relatar_falha_batch(protocolo, resultado.returncode)
        return False

    # ----- Ler saída do juiz e mergear -----
    if not os.path.isfile(arquivo_saida_juiz):
        logging.error(f"  ✗ Saída do juiz não encontrada: {arquivo_saida_juiz}")
        return False

    df_juiz = pd.read_parquet(arquivo_saida_juiz)
    logging.info(f"  → Saída do juiz carregada: {len(df_juiz)} linhas")

    # Indexar respostas do juiz por chave
    avaliacoes_ok = 0
    avaliacoes_erro_juiz = 0

    for _, row_juiz in df_juiz.iterrows():
        chave_juiz = str(row_juiz['chave'])
        mask = df['chave'].astype(str) == chave_juiz

        if not mask.any():
            continue

        # Verificar se o juiz teve erro
        erro_juiz = row_juiz.get('erro', '')
        if pd.notna(erro_juiz) and str(erro_juiz).strip():
            df.loc[mask, 'avaliacao'] = AVALIACAO_INVALIDA
            avaliacoes_erro_juiz += 1
            continue

        # Pegar resposta do juiz: {"nota": 1..4, "problemas": [...]}
        resp_juiz = row_juiz.get('resposta', '')
        juiz_dict = resposta_para_dict(resp_juiz)

        if juiz_dict and 'nota' in juiz_dict:
            # Garantir que é string JSON para a coluna do parquet
            if isinstance(resp_juiz, dict):
                aval_str = json.dumps(resp_juiz, ensure_ascii=False)
            else:
                aval_str = str(resp_juiz).strip()
            df.loc[mask, 'avaliacao'] = aval_str
            avaliacoes_ok += 1
        else:
            df.loc[mask, 'avaliacao'] = AVALIACAO_INVALIDA
            avaliacoes_erro_juiz += 1

    logging.info(f"  → Avaliações: {avaliacoes_ok} OK, {avaliacoes_erro_juiz} com erro do juiz")

    # ----- Salvar parquet atualizado no destino do juiz ativo -----
    gravar_parquet_destino(df, caminho_destino)
    logging.info(f"  ✓ Parquet de teste salvo: {os.path.basename(caminho_destino)} ({len(df)} linhas)")

    # ----- Sincronizar com arquivo original se for protocolo especial -----
    sincronizar_parquet_origem(protocolo, df)

    return True


# ---------------------------------------------------------------------------
# Reconstrução da coluna de avaliação (--reconstruir)
# ---------------------------------------------------------------------------

def reconstruir_protocolo(protocolo):
    """Reconstrói a coluna 'avaliacao' para um protocolo a partir do parquet do juiz já gerado.

    Lê o parquet de extração (filtrando para teste se for protocolo especial 'a', 'prof' ou 'base')
    e preenche a coluna 'avaliacao':
      - Linhas presentes em saida_juiz_{protocolo}.parquet recebem a resposta do juiz (ou AVALIACAO_INVALIDA se erro).
      - Linhas ausentes em saida_juiz_{protocolo}.parquet recebem AVALIACAO_INVALIDA (eram extrações inválidas que não foram enviadas ao juiz).
    Salva o parquet de teste com backup e sincroniza com o arquivo original se for protocolo especial.

    Returns:
        True se reconstruído com sucesso, False em caso de erro.
    """
    p = normalizar_protocolo(protocolo)
    df, caminho_leitura, caminho_destino, foi_filtrado = carregar_dataframe_protocolo(p)
    if df is None:
        logging.error(f"[{p}] Parquet de extração não encontrado: {caminho_leitura}")
        return False

    arquivo_saida_juiz = arquivos_juiz(p)['saida']
    if not os.path.isfile(arquivo_saida_juiz):
        logging.error(f"[{p}] Parquet do juiz não encontrado: {arquivo_saida_juiz}")
        return False

    logging.info(f"\n{'='*60}")
    rotulo_extra = ""
    cfg = eh_protocolo_especial(p)
    if cfg:
        rotulo_extra = f" ({cfg['rotulo']})"
    logging.info(f"  Reconstruindo protocolo: {p}{rotulo_extra}")
    logging.info(f"  Origem : {os.path.basename(caminho_leitura)}")
    logging.info(f"  Destino: {os.path.basename(caminho_destino)}")
    logging.info(f"  Juiz   : {os.path.basename(arquivo_saida_juiz)}")
    logging.info(f"{'='*60}")

    df_juiz = pd.read_parquet(arquivo_saida_juiz)
    logging.info(f"  → Saída do juiz carregada: {len(df_juiz)} linhas")

    # Mapear avaliações do juiz por chave
    mapa_juiz, avaliacoes_ok, avaliacoes_erro_juiz = mapear_avaliacoes_juiz(df_juiz)

    # Preencher coluna avaliacao
    chaves_df = df['chave'].astype(str).str.strip()
    em_juiz = chaves_df.isin(mapa_juiz)
    avaliacoes_diretas = int((~em_juiz).sum())
    df['avaliacao'] = chaves_df.map(lambda c: mapa_juiz.get(c, AVALIACAO_INVALIDA))

    logging.info(f"  → Avaliações do juiz aplicadas: {avaliacoes_ok} OK, {avaliacoes_erro_juiz} com erro")
    logging.info(f"  → Avaliações diretas (inválidas / não enviadas ao juiz): {avaliacoes_diretas}")
    logging.info(f"  → Total de instâncias no parquet: {len(df)}")

    # Salvar com backup
    gravar_parquet_destino(df, caminho_destino)
    logging.info(f"  ✓ Parquet salvo: {os.path.basename(caminho_destino)} ({len(df)} linhas)")

    # Sincronizar com arquivo original se for protocolo especial
    sincronizar_parquet_origem(p, df)

    return True


def reconstruir_avaliacoes(protocolos):
    """Reconstrói a coluna avaliacao para uma lista de protocolos."""
    print(f"\n{'='*70}")
    print(f"  Reconstrução da coluna 'avaliacao' a partir de {PASTA_SAIDA_AVALIACAO} (juiz {JUIZ})")
    print(f"{'='*70}")
    print(f"  Protocolos: {protocolos}\n")

    sucessos = []
    falhas = []
    for proto in protocolos:
        ok = reconstruir_protocolo(proto)
        if ok:
            sucessos.append(proto)
        else:
            falhas.append(proto)

    print(f"\n{'='*70}")
    print(f"  Reconstrução concluída: {len(sucessos)} sucesso(s), {len(falhas)} falha(s)")
    if falhas:
        print(f"  Falhas nos protocolos: {falhas}")
    print(f"{'='*70}\n")
    return len(falhas) == 0


# ---------------------------------------------------------------------------
# Continuação de execução interrompida (--continuar)
# ---------------------------------------------------------------------------

def _modelo_yaml(caminho_yaml):
    """Lê o modelo juiz (modelo.caminho) de um YAML gerado por gerar_yaml()."""
    with open(caminho_yaml, 'r', encoding='utf-8') as f:
        m = re.search(r'^\s*caminho:\s*"([^"]*)"', f.read(), re.MULTILINE)
    return m.group(1) if m else None


def validar_continuacao(protocolo, df, integras_idx, template):
    """Confere se a execução anterior do juiz pode ser retomada sem misturar dados.

    Validações (qualquer falha impede a continuação):
      - existe config_juiz_{p}.yaml da execução anterior;
      - todas as chaves da entrada existem no parquet de extração;
      - os prompts da entrada são idênticos aos montados agora (mesma extração,
        íntegra e template do juiz).
    Modelo juiz do YAML diferente do MODELO_JUIZ atual não impede: fica em
    'modelo_anterior' para o pesquisador decidir. Como cada perfil tem a própria
    pasta, isso só ocorre se o 'modelo' do perfil for alterado entre execuções.

    Returns:
        dict com contagens, 'sem_execucao' (não há entrada_juiz_{p}.parquet),
        'modelo_anterior' (None se igual ao atual) e a lista 'erros' (vazia se pode continuar).
    """
    arqs = arquivos_juiz(protocolo)
    info = {'protocolo': protocolo, 'sem_execucao': False, 'erros': [], 'modelo_anterior': None,
            'entrada': 0, 'concluidas': 0, 'pendentes': 0, 'fora_da_entrada': 0}

    if not os.path.isfile(arqs['entrada']):
        info['sem_execucao'] = True
        return info

    if not os.path.isfile(arqs['yaml']):
        info['erros'].append(f"{os.path.basename(arqs['yaml'])} não encontrado")
    else:
        modelo = _modelo_yaml(arqs['yaml'])
        if modelo != MODELO_JUIZ:
            info['modelo_anterior'] = modelo

    df_entrada = pd.read_parquet(arqs['entrada'])
    prompts_entrada = dict(zip(df_entrada['chave'].astype(str).str.strip(), df_entrada['texto']))
    del df_entrada
    info['entrada'] = len(prompts_entrada)

    # Remonta os prompts das chaves da entrada e conta as válidas que ficaram de fora
    prompts_atuais = {}
    for _, row in df.iterrows():
        chave = str(row['chave']).strip()
        prompt, _ = montar_prompt_juiz(row, integras_idx, template)
        if chave in prompts_entrada:
            prompts_atuais[chave] = prompt
        elif prompt is not None and not _tem_avaliacao(row.get('avaliacao')):
            info['fora_da_entrada'] += 1

    ausentes = len(prompts_entrada.keys() - prompts_atuais.keys())
    if ausentes:
        info['erros'].append(f"{ausentes} chaves da entrada não existem no parquet de extração")
    divergentes = sum(1 for c, p in prompts_atuais.items() if p != prompts_entrada[c])
    if divergentes:
        info['erros'].append(f"{divergentes} prompts da entrada diferem dos atuais "
                             f"(extração, íntegra ou template mudaram)")

    info['concluidas'] = len(prompts_entrada.keys() & chaves_concluidas_juiz(arqs['saida']))
    info['pendentes'] = info['entrada'] - info['concluidas']
    return info


def continuar_protocolo(protocolo, integras_idx, template):
    """Retoma a execução do juiz a partir de entrada_juiz_{p}.parquet e aplica o resultado.

    Diferente do --reconstruir (que dá nota 1 a tudo que não está na saída do juiz),
    preserva avaliações de chaves fora da entrada, pois execuções sem --refazer
    enviam ao juiz apenas as pendentes:
      - chaves da entrada: resposta do juiz (nota 1 se erro; vazia se ainda sem resposta);
      - extrações inválidas: nota 1 direta;
      - demais chaves: mantêm a avaliação existente.

    Returns:
        True se processado com sucesso, False em caso de erro.
    """
    df, caminho_leitura, caminho_destino, _ = carregar_dataframe_protocolo(protocolo)
    if df is None:
        logging.error(f"[{protocolo}] Parquet não encontrado: {caminho_leitura}")
        return False

    arqs = arquivos_juiz(protocolo)
    logging.info(f"\n{'='*60}")
    logging.info(f"  Continuando protocolo: {protocolo}")
    logging.info(f"  Entrada: {os.path.basename(arqs['entrada'])}")
    logging.info(f"  Destino: {os.path.basename(caminho_destino)}")
    logging.info(f"{'='*60}")

    sit = situacao_juiz(protocolo)
    if sit['pendentes'] == 0:
        # Nada a enviar: mantém o YAML, que registra o modelo que gerou as notas
        logging.info("  → Saída do juiz já completa — apenas aplicando o resultado")
    else:
        # YAML regenerado com a configuração atual (o modelo passa a ser o MODELO_JUIZ)
        with open(arqs['yaml'], 'w', encoding='utf-8') as f:
            f.write(gerar_yaml(protocolo, arqs['entrada'], arqs['saida']))

        logging.info(f"  → Executando lbds-extrair ({MODELO_JUIZ}, {WORKERS_YAML} workers)...")
        cmd = [*CMD_LBDS_EXTRAIR, '--config', arqs['yaml']]
        resultado = subprocess.run(cmd, cwd=arqs['pasta'])
        if resultado.returncode != 0:
            _relatar_falha_batch(protocolo, resultado.returncode)
            return False
    if not os.path.isfile(arqs['saida']):
        logging.error(f"  ✗ Saída do juiz não encontrada: {arqs['saida']}")
        return False

    mapa_juiz, _, _ = mapear_avaliacoes_juiz(pd.read_parquet(arqs['saida']))
    chaves_entrada = set(
        pd.read_parquet(arqs['entrada'], columns=['chave'])['chave'].astype(str).str.strip()
    )

    if 'avaliacao' not in df.columns:
        df['avaliacao'] = ''

    contagem = {'juiz': 0, 'erro_juiz': 0, 'sem_resposta': 0, 'invalidas': 0, 'mantidas': 0}
    avaliacoes = []
    for _, row in df.iterrows():
        chave = str(row['chave']).strip()
        if chave in chaves_entrada:
            aval = mapa_juiz.get(chave, '')
            if not aval:
                contagem['sem_resposta'] += 1
            elif aval == AVALIACAO_INVALIDA:
                contagem['erro_juiz'] += 1
            else:
                contagem['juiz'] += 1
        else:
            prompt, _ = montar_prompt_juiz(row, integras_idx, template)
            if prompt is None:
                aval = AVALIACAO_INVALIDA
                contagem['invalidas'] += 1
            else:
                aval = row.get('avaliacao') if _tem_avaliacao(row.get('avaliacao')) else ''
                contagem['mantidas'] += 1
        avaliacoes.append(aval)
    df['avaliacao'] = avaliacoes

    logging.info(f"  → Juiz: {contagem['juiz']} OK, {contagem['erro_juiz']} com erro (nota 1)")
    logging.info(f"  → Inválidas (nota 1 direta): {contagem['invalidas']}  |  "
                 f"mantidas de avaliações anteriores: {contagem['mantidas']}")
    if contagem['sem_resposta']:
        logging.warning(f"  ⚠️  {contagem['sem_resposta']} chaves da entrada sem resposta do juiz "
                        f"ficaram pendentes — rode --continuar novamente")

    gravar_parquet_destino(df, caminho_destino)
    logging.info(f"  ✓ Parquet salvo: {os.path.basename(caminho_destino)} ({len(df)} linhas)")
    sincronizar_parquet_origem(protocolo, df)
    return True


def continuar_avaliacoes(protocolos, integras_idx, template):
    """Valida e retoma as execuções interrompidas do juiz para os protocolos."""
    print(f"\n{'='*70}")
    print(f"  Continuação da avaliação LLM-as-a-judge")
    print(f"{'='*70}")
    _imprimir_juiz()
    print(f"  Protocolos:     {protocolos}")
    print(f"{'='*70}\n")

    a_continuar = []
    falhou = False
    for proto in protocolos:
        df, caminho_leitura, _, _ = carregar_dataframe_protocolo(proto)
        if df is None:
            print(f"  ✗ {proto:>5}:  ARQUIVO NÃO ENCONTRADO — {os.path.basename(caminho_leitura)}")
            falhou = True
            continue

        info = validar_continuacao(proto, df, integras_idx, template)
        if info['sem_execucao']:
            print(f"  - {proto:>5}:  sem execução anterior do juiz — ignorado")
            continue
        if info['erros']:
            print(f"  ✗ {proto:>5}:  " + '; '.join(info['erros']))
            falhou = True
            continue

        marcador = "→" if info['pendentes'] > 0 else "✓"
        print(f"  {marcador} {proto:>5}:  "
              f"{info['entrada']:>5} na entrada  |  "
              f"{info['concluidas']:>5} concluídas  |  "
              f"{info['pendentes']:>5} pendentes para o juiz")
        if info['fora_da_entrada']:
            print(f"           ⚠️  {info['fora_da_entrada']} instâncias válidas sem avaliação não estão "
                  f"nesta execução — rode sem --continuar depois")

        if info['modelo_anterior'] is not None:
            print(f"           ⚠️  modelo juiz diferente da execução anterior ({info['modelo_anterior']})")
        a_continuar.append((proto, info))

    if falhou:
        logging.error("Validação falhou — nada foi processado. "
                      "Para descartar a execução anterior, use --refazer.")
        sys.exit(1)

    # Modelo diferente: o pesquisador decide se as notas podem ser misturadas
    for proto, info in list(a_continuar):
        if info['modelo_anterior'] is None or info['pendentes'] == 0:
            continue  # sem pendentes nada vai ao juiz: as notas não se misturam
        print(f"\n  ⚠️  {proto}: modelo juiz diferente da execução anterior")
        print(f"      anterior: {info['modelo_anterior']}  ({info['concluidas']} chaves já avaliadas)")
        print(f"      atual:    {MODELO_JUIZ}  (avaliará as {info['pendentes']} pendentes)")
        print(f"      Se continuar, o protocolo ficará com notas dos dois modelos.")
        resposta = input(f"      Continuar {proto} com modelos diferentes? [s/N]: ").strip().lower()
        if resposta not in ('s', 'sim', 'y', 'yes'):
            print(f"      {proto} ignorado.")
            a_continuar.remove((proto, info))
    a_continuar = [proto for proto, _ in a_continuar]

    if not a_continuar:
        print("\n  ✓ Nada a continuar.")
        return

    resposta = input("\n  Continuar? [S/n]: ").strip().lower()
    if resposta and resposta not in ('s', 'sim', 'y', 'yes'):
        print("  Abortado pelo usuário.")
        return

    for proto in a_continuar:
        if not continuar_protocolo(proto, integras_idx, template):
            logging.error(f"Falha no protocolo '{proto}'. Abortando os próximos.")
            sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  ✓ Continuação concluída para {len(a_continuar)} protocolo(s).")
    print(f"  Para atualizar o resumo: python 07_avaliacao_llm.py{_cli_juiz()} --resumo")
    print(f"{'='*70}")


# ---------------------------------------------------------------------------
# Geração do resumo (--resumo)
# ---------------------------------------------------------------------------

def _extrair_nota(valor_avaliacao):
    """Extrai a nota numérica e se é json_invalido a partir do valor da coluna avaliacao.

    Returns:
        (nota, eh_invalido): nota int ou None, e se a nota 1 veio de json_invalido.
    """
    if pd.isna(valor_avaliacao):
        return None, False
    s = str(valor_avaliacao).strip()
    if not s or s == '{}':
        return None, False
    try:
        d = json.loads(s)
        nota = d.get('nota')
        if nota is None:
            return None, False
        nota = int(nota)
        problemas = d.get('problemas', [])
        eh_inv = nota == 1 and 'json_invalido' in problemas
        return nota, eh_inv
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, False


def _analisar_notas_protocolo(proto, df):
    """Analisa as notas da coluna avaliacao de um DataFrame.

    Returns:
        dict com métricas do protocolo ou None se não houver coluna avaliacao.
    """
    if 'avaliacao' not in df.columns:
        return None

    total = len(df)
    notas = []
    n1_invalido = 0
    n1_juiz = 0
    n2 = 0
    n3 = 0
    n4 = 0
    pendentes = 0

    for val in df['avaliacao']:
        nota, eh_inv = _extrair_nota(val)
        if nota is None:
            pendentes += 1
            continue
        notas.append(nota)
        if nota == 1:
            if eh_inv:
                n1_invalido += 1
            else:
                n1_juiz += 1
        elif nota == 2:
            n2 += 1
        elif nota == 3:
            n3 += 1
        elif nota == 4:
            n4 += 1

    avaliados = len(notas)
    pct_bom = (n3 + n4) / avaliados * 100 if avaliados > 0 else 0.0
    media = statistics.mean(notas) if notas else 0.0
    mediana = statistics.median(notas) if notas else 0.0

    return {
        'protocolo': proto,
        'total': total,
        'avaliados': avaliados,
        'pendentes': pendentes,
        'n1_inv': n1_invalido,
        'n1_juiz': n1_juiz,
        'n2': n2,
        'n3': n3,
        'n4': n4,
        'pct_gte3': pct_bom,
        'media': media,
        'mediana': mediana,
        'notas': notas,  # lista bruta para análise bayesiana
    }


def _ler_resumo_juiz(proto):
    """Lê o resumo.json do juiz para um protocolo, se existir."""
    caminho = os.path.join(SCRIPT_DIR, PASTA_SAIDA_AVALIACAO, f'saida_juiz_{proto}_resumo.json')
    if not os.path.isfile(caminho):
        return None
    try:
        with open(caminho, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _fmt_num(n):
    """Formata número inteiro com separador de milhar (ponto)."""
    return f"{n:,.0f}".replace(',', '.')


def _mapa_chave_nota(df):
    """{chave: nota} das linhas com nota válida na coluna avaliacao."""
    mapa = {}
    for chave, aval in zip(df['chave'], df['avaliacao']):
        nota, _ = _extrair_nota(aval)
        if nota is not None:
            mapa[str(chave).strip()] = nota
    return mapa


# ---------------------------------------------------------------------------
# ROPE Likert: calibração pelas réplicas (controle negativo)
# ---------------------------------------------------------------------------

def validar_replicas_rope(replicas):
    """Confere se as réplicas da calibração estão completamente avaliadas.

    Returns:
        (notas, problemas, avisos)
        notas: {replica: {chave: nota}} das réplicas sem problema;
        problemas: impedem a calibração;
        avisos: não impedem (ex: modelos juiz diferentes entre as réplicas).
    """
    notas, problemas, avisos = {}, [], []
    if len(replicas) < 2:
        problemas.append(f"são necessárias ao menos 2 réplicas (informadas: {replicas})")

    modelos = {}
    for p in replicas:
        df, caminho_leitura, _, _ = carregar_dataframe_protocolo(p)
        if df is None:
            problemas.append(f"{p}: parquet não encontrado ({os.path.basename(caminho_leitura)})")
            continue
        info = _analisar_notas_protocolo(p, df)
        if info is None:
            problemas.append(f"{p}: não avaliado pelo juiz {JUIZ} (sem coluna 'avaliacao')")
            continue
        if info['pendentes'] > 0:
            problemas.append(f"{p}: {info['pendentes']} de {info['total']} instâncias sem avaliação")
            continue
        sit = situacao_juiz(p)
        if sit and sit['pendentes'] > 0:
            problemas.append(f"{p}: última execução do juiz com {sit['pendentes']} de {sit['entrada']} "
                             f"chaves sem resposta válida (interrompida ou com erro) — as notas do "
                             f"parquet podem ser de uma execução anterior; use --continuar")
            continue
        arq_yaml = arquivos_juiz(p)['yaml']
        modelos[p] = _modelo_yaml(arq_yaml) if os.path.isfile(arq_yaml) else 'desconhecido'
        notas[p] = _mapa_chave_nota(df)

    if len(set(modelos.values())) > 1:
        avisos.append("réplicas avaliadas por modelos juiz diferentes ("
                      + ", ".join(f"{p}: {m}" for p, m in modelos.items())
                      + ") — a ROPE inclui a diferença entre os juízes")
    if not problemas and not set.intersection(*(set(m) for m in notas.values())):
        problemas.append("as réplicas não têm chaves em comum")
    return notas, problemas, avisos


def resolver_rope(rope_cli, replicas_cli):
    """Define a ROPE Likert do resumo.

    Prioridade: --rope > calibração pelas réplicas (--rope-protocolos ou
    ROPE_PROTOCOLOS) > ROPE_LIKERT. A calibração usa o calibrar_rope() do
    lbds.avaliacao.pipeline: a menor margem sob a qual TODOS os pares de réplicas
    seriam 'equivalentes' ao limiar (máximo da rope_minima_equivalencia entre os pares).

    Se a validação das réplicas falhar, mostra os problemas e pergunta se continua
    com o fallback (ROPE_LIKERT ou resumo sem análise bayesiana).

    No fold 12 não há calibração: vale a ROPE do teste principal (rope_fold12 do perfil).
    Recalibrar em 471 documentos alargaria a margem só pelo tamanho da amostra.

    Returns:
        dict {'rope', 'origem', 'calibracao', 'avisos'}, ou None se o usuário não continuar.
    """
    if rope_cli is not None:
        return {'rope': rope_cli, 'origem': 'parâmetro --rope', 'calibracao': None, 'avisos': []}

    fallback = {'rope': ROPE_LIKERT,
                'origem': 'ROPE_LIKERT do script' if ROPE_LIKERT is not None else None,
                'calibracao': None, 'avisos': []}
    if FOLD12:
        rope = JUIZES[JUIZ]['rope_fold12']
        if rope is None:
            return {'rope': None, 'origem': None, 'calibracao': None,
                    'avisos': [f'o juiz {JUIZ} não tem ROPE do teste principal (rope_fold12 em JUIZES)']}
        return {'rope': rope, 'origem': f'do teste principal, juiz {JUIZ} (sem recalibrar no fold 12)',
                'calibracao': None, 'avisos': []}
    replicas = replicas_cli if replicas_cli is not None else (ROPE_PROTOCOLOS or [])
    replicas = list(dict.fromkeys(normalizar_protocolo(p) for p in replicas))
    if not replicas:
        return fallback

    print(f"\n  Calibrando a ROPE Likert pelas réplicas {replicas}...")
    notas, problemas, avisos = validar_replicas_rope(replicas)
    for aviso in avisos:
        print(f"  ⚠️  {aviso}")
    if problemas:
        return _perguntar_fallback_rope(replicas, problemas, avisos, fallback)

    # Matriz itens × réplicas sobre as chaves comuns
    comuns = sorted(set.intersection(*(set(m) for m in notas.values())))
    matriz = pd.DataFrame({p: [notas[p][c] for c in comuns] for p in replicas})

    from lbds.avaliacao.pipeline import calibrar_rope
    calibracao = calibrar_rope(matriz, replicas)
    rope = float(calibracao['rope_notas'])

    # Sem piso: margem zero (réplicas idênticas em todos os itens) não é usável pelo baycomp
    if not rope > 0:
        problemas = [f"calibração degenerada: as réplicas têm notas idênticas em todos os "
                     f"itens (ROPE = {rope:g}) e não definem margem"]
        return _perguntar_fallback_rope(replicas, problemas, avisos, fallback)

    origem = (f"calibrada pela divergência entre as réplicas {', '.join(replicas)} "
              f"({calibracao['n_itens']} itens, {calibracao['n_pares']} "
              f"{'par' if calibracao['n_pares'] == 1 else 'pares'})")
    print(f"  ✓ ROPE Likert = {rope:g} ({origem})")
    return {'rope': rope, 'origem': origem, 'calibracao': calibracao, 'avisos': avisos}


def _perguntar_fallback_rope(replicas, problemas, avisos, fallback):
    """Mostra por que a calibração não foi possível e pergunta se segue com o fallback.

    Returns:
        o fallback (com os problemas registrados nos avisos), ou None se o usuário não continuar.
    """
    print(f"\n  ✗ Não é possível calibrar a ROPE:")
    for problema in problemas:
        print(f"     - {problema}")
    if ROPE_LIKERT is not None:
        acao = f"usar a ROPE fixa ROPE_LIKERT = {ROPE_LIKERT}"
    else:
        acao = "ser gerado SEM a análise bayesiana (ROPE_LIKERT não está definido)"
    print(f"\n  Se continuar, o resumo vai {acao}.")
    print(f"  Alternativas: concluir a avaliação das réplicas, informar --rope <valor> "
          f"ou outras réplicas em --rope-protocolos.")
    resposta = input("  Continuar mesmo assim? [s/N]: ").strip().lower()
    if resposta not in ('s', 'sim', 'y', 'yes'):
        return None
    fallback['avisos'] = avisos + [f"calibração pelas réplicas {', '.join(replicas)} não realizada: "
                                   + '; '.join(problemas)]
    return fallback


def _pares_unicos(matriz):
    """Uma linha por par NÃO ordenado da matriz de pares, na ordem original."""
    vistos = set()
    for _, linha in matriz.iterrows():
        par = frozenset((linha['linha'], linha['coluna']))
        if par not in vistos:
            vistos.add(par)
            yield linha


def _sensibilidade_rope(df_pareado, nomes, rope, matriz_pares):
    """Quantos pares mudam de categoria com ROPE/2, ROPE e 2·ROPE.

    Mesma varredura das métricas automáticas (_sensibilidade_rope do
    lbds.comparacao.baycomp_runner): a ROPE muda as probabilidades, então cada
    valor exige uma nova matriz de pares.
    """
    referencia = round(rope, 6)
    classes = {}
    for valor in sorted({round(rope / 2, 6), referencia, round(rope * 2, 6)}):
        m = matriz_pares(df_pareado, rope=valor, nomes=nomes)
        classes[valor] = [linha['classificacao'] for linha in _pares_unicos(m)]

    linhas = []
    for valor, cls in classes.items():
        linhas.append({'ROPE': valor,
                       **{c: cls.count(c) for c in ('superior', 'equivalente', 'inferior', 'incerto')},
                       'Muda vs. referência': sum(a != b for a, b in zip(cls, classes[referencia])),
                       'Referência': 'sim' if valor == referencia else 'não'})
    return pd.DataFrame(linhas)


def _md_rope(rope_info, pasta):
    """Seção do resumo com a origem da ROPE, avisos e a tabela de calibração."""
    md = ['## 3. ROPE Likert\n']
    if rope_info['rope'] is None:
        md.append('> ROPE não definida — análise bayesiana não gerada.  ')
    else:
        md.append(f"> ROPE = **{rope_info['rope']:g}** — {rope_info['origem']}  ")
    for aviso in rope_info['avisos']:
        md.append(f'> ⚠️ {aviso}  ')
    md.append('')

    calibracao = rope_info['calibracao']
    if calibracao is not None:
        # Mesma calibração do lbds.avaliacao.pipeline: menor margem sob a qual todos
        # os pares de réplicas seriam 'equivalentes' ao limiar
        colunas = ['Par', 'n', 'Divergência abs. (notas)', 'Viés médio (notas)', 'IC 95% notas']
        tabela = calibracao['tabela'][colunas]
        md.append('| Par de réplicas | n | Divergência abs. | Viés médio | IC 95% da diferença |')
        md.append('|-----------------|--:|-----------------:|-----------:|---------------------|')
        for _, linha in tabela.iterrows():
            md.append(f"| {linha['Par']} | {linha['n']} | {linha['Divergência abs. (notas)']:.4f} | "
                      f"{linha['Viés médio (notas)']:+.4f} | {linha['IC 95% notas']} |")
        md.append('\n> A ROPE é a menor margem sob a qual TODOS os pares de réplicas seriam '
                  'classificados como `equivalente` ao limiar (calibrar_rope do lbds.avaliacao.pipeline).  ')
        tabela.to_csv(os.path.join(pasta, 'resumo_rope_calibracao.csv'), index=False, encoding='utf-8')
        md.append('> Dados exportados: `resumo_rope_calibracao.csv`\n')
    return md


def gerar_resumo_avaliacao(protocolos, rope_info, recorte=None):
    """Gera o RESUMO_AVALIACAO_LLM.md com tabelas, CSVs e análise bayesiana.

    rope_info: retorno de resolver_rope() ({'rope', 'origem', 'calibracao', 'avisos'}).
    recorte:   nome do recorte (--recorte); grava em <pasta do juiz>/recortes/<recorte>/
               para que cada questão de pesquisa tenha o próprio resumo. None = pasta do juiz.
    """
    from datetime import datetime

    rope = rope_info['rope']
    pasta = os.path.join(SCRIPT_DIR, PASTA_SAIDA_AVALIACAO)
    if recorte:
        pasta = os.path.join(pasta, 'recortes', recorte)
    os.makedirs(pasta, exist_ok=True)

    dados_protocolos = []  # lista de dicts com métricas por protocolo
    dados_notas = {}       # {proto: [notas]} para análise bayesiana
    dados_chave_nota = {}  # {proto: {chave: nota}} para pareamento

    print(f"\n{'='*70}")
    print(f"  Gerando resumo de avaliações — juiz {JUIZ} ({MODELO_JUIZ})")
    print(f"{'='*70}\n")

    for proto in protocolos:
        df, caminho_leitura, _, _ = carregar_dataframe_protocolo(proto)
        if df is None:
            print(f"  ✗ {proto:>5}: ARQUIVO NÃO ENCONTRADO")
            continue

        info = _analisar_notas_protocolo(proto, df)
        if info is None:
            print(f"  ✗ {proto:>5}: sem avaliação do juiz {JUIZ} (sem coluna 'avaliacao')")
            continue

        dados_protocolos.append(info)
        dados_notas[proto] = info['notas']

        # Guardar mapeamento chave→nota para pareamento bayesiano
        if 'chave' in df.columns:
            dados_chave_nota[proto] = _mapa_chave_nota(df)

        status = '✓' if info['pendentes'] == 0 else '→'
        print(f"  {status} {proto:>5}: {info['avaliados']}/{info['total']} avaliados "
              f"(média {info['media']:.2f}, %≥3 {info['pct_gte3']:.1f}%)")

    if not dados_protocolos:
        logging.error("Nenhum protocolo com avaliações encontrado.")
        return

    # =====================================================================
    # 1. Tabela de avaliações (markdown + CSV)
    # =====================================================================
    md = []
    md.append(f'# Avaliação LLM-as-a-Judge — Resumo{" — Fold 12" if FOLD12 else ""}{f" — {recorte}" if recorte else ""}\n')
    md.append(f'> Gerado em: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  ')
    if recorte:
        md.append(f'> Recorte: {recorte} — protocolos {", ".join(protocolos)}  ')
    md.append(f'> Juiz: {JUIZ} ({MODELO_JUIZ}) — notas lidas de '
              f'`{PASTA_DESTINO_AVALIACAO or PASTA_SAIDA_EXTRACAO}`  ')
    if rope is None:
        md.append('> ROPE Likert: não definida (sem análise bayesiana)  \n')
    else:
        md.append(f"> ROPE Likert: {rope:g} — {rope_info['origem']}  \n")

    md.append('## 1. Tabela de Avaliações por Protocolo\n')
    md.append('| Proto | Total | Avaliados | Pend. | N1 (inv.) | N1 (juiz) | N2 | N3 | N4 | %≥3 | Média | Mediana |')
    md.append('|-------|------:|----------:|------:|----------:|----------:|---:|---:|---:|----:|------:|--------:|')

    csv_rows = []
    for d in dados_protocolos:
        md.append(
            f"| {d['protocolo']} | {d['total']} | {d['avaliados']} | {d['pendentes']} | "
            f"{d['n1_inv']} | {d['n1_juiz']} | {d['n2']} | {d['n3']} | {d['n4']} | "
            f"{d['pct_gte3']:.1f}% | {d['media']:.2f} | {d['mediana']:.0f} |"
        )
        csv_rows.append(d)

    # Salvar CSV de avaliações
    df_csv = pd.DataFrame([{k: v for k, v in r.items() if k != 'notas'} for r in csv_rows])
    csv_path = os.path.join(pasta, 'resumo_avaliacoes.csv')
    df_csv.to_csv(csv_path, index=False, encoding='utf-8')
    md.append(f'\n> Dados exportados: `resumo_avaliacoes.csv`\n')

    # =====================================================================
    # 2. Custos e Tokens
    # =====================================================================
    custos = []
    for d in dados_protocolos:
        resumo_juiz = _ler_resumo_juiz(d['protocolo'])
        if resumo_juiz:
            custos.append({
                'protocolo': d['protocolo'],
                'tokens_entrada': resumo_juiz.get('input_tokens_total', 0),
                'tokens_saida': resumo_juiz.get('output_tokens_total', 0),
                'tempo_s': resumo_juiz.get('tempo_total_s', 0),
                'modelo': resumo_juiz.get('modelo_usado', ''),
            })

    if custos:
        md.append('## 2. Custos e Tokens\n')
        md.append('| Proto | Tokens Entrada | Tokens Saída | Tempo (h) | Modelo |')
        md.append('|-------|---------------:|-------------:|----------:|--------|')
        for c in custos:
            horas = c['tempo_s'] / 3600 if c['tempo_s'] else 0
            md.append(
                f"| {c['protocolo']} | {_fmt_num(c['tokens_entrada'])} | "
                f"{_fmt_num(c['tokens_saida'])} | {horas:.1f} | {c['modelo']} |"
            )
        md.append('')

    # =====================================================================
    # 3. ROPE Likert
    # =====================================================================
    md.extend(_md_rope(rope_info, pasta))

    # =====================================================================
    # 4. Análise Bayesiana
    # =====================================================================
    # Filtrar protocolos completos (sem pendentes) para análise bayesiana
    protos_completos = [d['protocolo'] for d in dados_protocolos if d['pendentes'] == 0 and d['avaliados'] > 0]
    protos_incompletos = [d['protocolo'] for d in dados_protocolos if d['pendentes'] > 0]
    gerou_bayesiana = rope is not None and len(protos_completos) >= 2

    if gerou_bayesiana:
        md.append('## 4. Análise Bayesiana (Likert)\n')
        md.append(f'> Protocolos incluídos: {", ".join(protos_completos)} (100% avaliados)  ')
        if protos_incompletos:
            md.append(f'> Protocolos excluídos: {", ".join(protos_incompletos)} (em andamento)  ')
        md.append('')

        try:
            # Importar o módulo de análise bayesiana
            from lbds.comparacao.bayesiana import matriz_pares, sintese, heatmap, grafico_diferencas

            # Montar DataFrame pareado: alinhar por chave
            chaves_comuns = None
            for proto in protos_completos:
                if proto in dados_chave_nota:
                    chaves_proto = set(dados_chave_nota[proto].keys())
                    chaves_comuns = chaves_proto if chaves_comuns is None else chaves_comuns & chaves_proto

            if chaves_comuns and len(chaves_comuns) > 0:
                chaves_ordenadas = sorted(chaves_comuns)
                dados_pareados = {}
                for proto in protos_completos:
                    dados_pareados[proto] = [dados_chave_nota[proto][c] for c in chaves_ordenadas]

                df_pareado = pd.DataFrame(dados_pareados)
                n_pareados = len(chaves_ordenadas)

                md.append(f'> Instâncias pareadas: {n_pareados}  \n')

                # Calcular matriz de pares
                matriz = matriz_pares(df_pareado, rope=rope, nomes=protos_completos)

                # --- 4.1 Tabela de síntese ---
                tabela_sint = sintese(matriz)
                ciclos = tabela_sint.attrs.get('ciclos', [])

                md.append('### 4.1 Síntese por Protocolo\n')
                md.append('| Protocolo | Média | Superior a | Equivalente a | Inferior a | Incerto |')
                md.append('|-----------|------:|-----------:|--------------:|-----------:|--------:|')
                for proto_nome in tabela_sint.index:
                    row = tabela_sint.loc[proto_nome]
                    md.append(
                        f"| {proto_nome} | {row['média']:.4f} | "
                        f"{int(row.get('superior a', 0))} | "
                        f"{int(row.get('equivalente a', 0))} | "
                        f"{int(row.get('inferior a', 0))} | "
                        f"{int(row.get('incerto', 0))} |"
                    )

                ciclos_txt = 'nenhum' if not ciclos else str(ciclos)
                md.append(f'\n> Ciclos de transitividade: {ciclos_txt}  ')

                # Salvar CSV de síntese
                csv_sint_path = os.path.join(pasta, 'resumo_bayesiana_sintese.csv')
                tabela_sint.to_csv(csv_sint_path, encoding='utf-8')
                md.append(f'> Dados exportados: `resumo_bayesiana_sintese.csv`\n')

                # --- 4.2 Tabela de pares (simplificada) ---
                pares_unic = list(_pares_unicos(matriz))

                md.append('### 4.2 Comparação entre Pares\n')
                md.append('| Par | P(sup) | P(equiv) | P(inf) | Δ média | IC 95% | Classif. |')
                md.append('|-----|-------:|---------:|-------:|--------:|--------|----------|')
                for row in pares_unic:
                    par_nome = f"{row['linha']} − {row['coluna']}"
                    ic = f"[{row['ic_inf']:+.4f}; {row['ic_sup']:+.4f}]"
                    md.append(
                        f"| {par_nome} | {row['p_esquerda']:.3f} | {row['p_rope']:.3f} | "
                        f"{row['p_direita']:.3f} | {row['diferenca_media']:+.4f} | {ic} | "
                        f"{row['classificacao']} |"
                    )

                # Salvar CSV de pares completo
                csv_pares_path = os.path.join(pasta, 'resumo_bayesiana_pares.csv')
                colunas_csv = ['linha', 'coluna', 'n', 'rope',
                               'p_esquerda', 'p_rope', 'p_direita',
                               'x_melhor', 'empate', 'y_melhor',
                               'diferenca_media', 'variancia', 'gl',
                               'ic_inf', 'ic_sup',
                               'media_linha', 'media_coluna',
                               'rope_minima', 'classificacao', 'probabilidade']
                colunas_presentes = [c for c in colunas_csv if c in matriz.columns]
                matriz[colunas_presentes].to_csv(csv_pares_path, index=False, encoding='utf-8')
                md.append(f'\n> Dados exportados: `resumo_bayesiana_pares.csv`\n')

                # --- 4.3 Sensibilidade à ROPE ---
                sensibilidade = _sensibilidade_rope(df_pareado, protos_completos, rope, matriz_pares)
                md.append('### 4.3 Sensibilidade à ROPE\n')
                md.append('Quantos pares mudam de categoria com ROPE/2, ROPE e 2·ROPE '
                          '(mesma varredura das métricas automáticas).\n')
                md.append('| ROPE | Superior | Equivalente | Inferior | Incerto | Muda vs. referência | Referência |')
                md.append('|-----:|---------:|------------:|---------:|--------:|--------------------:|:----------:|')
                for _, linha in sensibilidade.iterrows():
                    md.append(f"| {linha['ROPE']:g} | {linha['superior']} | {linha['equivalente']} | "
                              f"{linha['inferior']} | {linha['incerto']} | "
                              f"{linha['Muda vs. referência']} | {linha['Referência']} |")
                sensibilidade.to_csv(os.path.join(pasta, 'resumo_bayesiana_sensibilidade_rope.csv'),
                                     index=False, encoding='utf-8')
                md.append(f'\n> Dados exportados: `resumo_bayesiana_sensibilidade_rope.csv`\n')

                # --- 4.4 Heatmap ---
                try:
                    import matplotlib
                    matplotlib.use('Agg')  # backend não-interativo
                    heatmap_path = os.path.join(pasta, 'avaliacao_llm_heatmap.png')
                    heatmap(matriz, arquivo_saida=heatmap_path,
                            titulo=f'Avaliação LLM ({JUIZ}) — Heatmap Bayesiano')
                    md.append('### 4.4 Heatmap\n')
                    md.append(f'![Heatmap bayesiano](avaliacao_llm_heatmap.png)\n')
                    print(f"  ✓ Heatmap salvo: avaliacao_llm_heatmap.png")
                except Exception as e:
                    logging.warning(f"  ⚠️  Erro ao gerar heatmap: {e}")

                # --- 4.5 Forest Plot ---
                try:
                    forest_path = os.path.join(pasta, 'avaliacao_llm_diferencas.png')
                    grafico_diferencas(matriz, arquivo_saida=forest_path,
                                       titulo=f'Avaliação LLM ({JUIZ}) — Medindo as Diferenças')
                    md.append('### 4.5 Medindo as Diferenças (Forest Plot)\n')
                    md.append(f'![Forest plot bayesiano](avaliacao_llm_diferencas.png)\n')
                    print(f"  ✓ Forest plot salvo: avaliacao_llm_diferencas.png")
                except Exception as e:
                    logging.warning(f"  ⚠️  Erro ao gerar forest plot: {e}")

                import matplotlib.pyplot as plt
                plt.close('all')

            else:
                md.append('> ⚠️ Não foi possível parear os protocolos (chaves incompatíveis).\n')

        except ImportError as e:
            logging.warning(f"  ⚠️  util_est_bayesiana não disponível: {e}")
            md.append(f'> ⚠️ Análise bayesiana indisponível: {e}\n')
        except Exception as e:
            logging.warning(f"  ⚠️  Erro na análise bayesiana: {e}")
            md.append(f'> ⚠️ Erro na análise bayesiana: {e}\n')
    else:
        md.append('## 4. Análise Bayesiana\n')
        if rope is None:
            md.append('> ROPE Likert não definida (ver seção 3). Informe --rope, conclua as réplicas '
                      'de ROPE_PROTOCOLOS ou defina ROPE_LIKERT.\n')
        elif len(protos_completos) == 1:
            md.append(f'> Apenas 1 protocolo completo ({protos_completos[0]}). '
                      f'São necessários ao menos 2 para a comparação bayesiana.\n')
        else:
            md.append('> Nenhum protocolo com 100% das avaliações concluídas. '
                      'A análise bayesiana será gerada quando houver ao menos 2 protocolos completos.\n')

    # =====================================================================
    # Salvar markdown
    # =====================================================================
    md_path = os.path.join(pasta, 'RESUMO_AVALIACAO_LLM.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    print(f"\n{'='*70}")
    print(f"  ✓ Resumo salvo: {md_path}")
    print(f"  ✓ CSV avaliações: {csv_path}")
    if rope is None:
        print(f"  ⚠️  Sem análise bayesiana: ROPE Likert não definida")
    elif gerou_bayesiana:
        print(f"  ✓ CSV síntese bayesiana: {os.path.join(pasta, 'resumo_bayesiana_sintese.csv')}")
        print(f"  ✓ CSV pares bayesianos: {os.path.join(pasta, 'resumo_bayesiana_pares.csv')}")
    print(f"{'='*70}")


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Avaliação LLM-as-a-judge para os protocolos de treinamento SUMMA'
    )
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument(
        '--refazer', action='store_true',
        help='Ignora avaliações existentes e reenvia tudo ao juiz'
    )
    modo.add_argument(
        '--continuar', action='store_true',
        help='Retoma a execução interrompida do juiz (entrada_juiz já gerada) e aplica o resultado'
    )
    parser.add_argument(
        '--juiz', choices=list(JUIZES), default=JUIZ_PADRAO,
        help=f'Perfil do juiz (JUIZES). Padrão: {JUIZ_PADRAO}. Perfis isolados gravam só na '
             f'própria pasta (ex: sabia4 → {JUIZES["sabia4"]["pasta"]})'
    )
    parser.add_argument(
        '--fold12', action='store_true',
        help=f'Avalia o fold 12 (teste final): lê {PASTA_EXTRACAO_FOLD12}, grava em '
             f'{PASTA_AVALIACAO_FOLD12}/<juiz> e usa a ROPE do teste principal'
    )
    parser.add_argument(
        '--protocolos', nargs='+', default=None,
        help=f'Protocolos a processar (padrão: "protocolos" do perfil do juiz ou PROTOCOLOS = {PROTOCOLOS})'
    )
    parser.add_argument(
        '--tokens', action='store_true',
        help='Estima tokens de entrada e saída por protocolo (sem chamar a API)'
    )
    parser.add_argument(
        '--resumo', action='store_true',
        help='Gera RESUMO_AVALIACAO_LLM.md com estatísticas, tabelas e análise bayesiana'
    )
    modo.add_argument(
        '--reconstruir', action='store_true',
        help='Reconstrói a coluna avaliacao do parquet de destino a partir da saída do juiz '
             'na pasta do perfil (sem chamar a API do juiz)'
    )
    parser.add_argument(
        '--rope', type=float, default=None,
        help='ROPE fixa para a análise bayesiana Likert (tem prioridade sobre a calibração)'
    )
    parser.add_argument(
        '--rope-protocolos', nargs='+', default=None,
        help=f'Réplicas para calibrar a ROPE Likert (padrão: ROPE_PROTOCOLOS = {ROPE_PROTOCOLOS})'
    )
    parser.add_argument(
        '--recorte', default=None,
        help='Nome do recorte (ex: Q1_ajuste_fino) para --resumo/--reconstruir: grava o resumo em '
             '<pasta do juiz>/recortes/<nome>/ em vez de sobrescrever o resumo geral'
    )
    args = parser.parse_args()
    if args.rope is not None and args.rope <= 0:
        parser.error('--rope deve ser > 0')
    if args.fold12 and args.rope_protocolos:
        parser.error('--rope-protocolos não vale com --fold12: a ROPE é a do teste principal')
    if args.recorte is not None:
        if not (args.resumo or args.reconstruir):
            parser.error('--recorte só vale com --resumo ou --reconstruir')
        if not re.fullmatch(r'[\w.-]+', args.recorte) or args.recorte in ('.', '..'):
            parser.error('--recorte deve ser um nome simples (letras, números, _ . -), sem barras')
        if not args.protocolos:
            parser.error('--recorte exige --protocolos com os protocolos do recorte')

    # Ativa o perfil antes de qualquer leitura: caminhos, modelo e workers vêm dele
    aplicar_juiz(args.juiz, fold12=args.fold12)

    protocolos_raw = args.protocolos or JUIZES[JUIZ]['protocolos'] or (PROTOCOLOS_FOLD12 if FOLD12 else PROTOCOLOS)
    protocolos = [normalizar_protocolo(p) for p in protocolos_raw]
    protocolos = list(dict.fromkeys(protocolos))

    # ----- Modos --reconstruir / --resumo: (reconstruir e) gerar relatório e sair -----
    if args.reconstruir or args.resumo:
        if args.reconstruir and not reconstruir_avaliacoes(protocolos):
            return
        rope_info = resolver_rope(args.rope, args.rope_protocolos)
        if rope_info is None:
            print("  Resumo não gerado.")
            return
        gerar_resumo_avaliacao(protocolos, rope_info, recorte=args.recorte)
        return

    # ----- Validar arquivos essenciais -----
    arquivos_essenciais = [
        (ARQUIVO_INTEGRAS, "Parquet de íntegras"),
        (PROMPT_TEMPLATE_PATH, "Template do prompt do juiz"),
    ]
    for caminho, desc in arquivos_essenciais:
        if not os.path.isfile(caminho):
            logging.error(f"{desc} não encontrado: {caminho}")
            sys.exit(1)

    # ----- Carregar template do prompt -----
    with open(PROMPT_TEMPLATE_PATH, 'r', encoding='utf-8') as f:
        template = f.read()

    if PH_ACORDAO not in template or PH_EXTRACAO not in template:
        logging.error("Placeholders não encontrados no template do juiz.")
        sys.exit(1)

    # ----- Carregar íntegras (indexar por chave) -----
    logging.info("Carregando íntegras...")
    df_integras = pd.read_parquet(ARQUIVO_INTEGRAS)
    integras_idx = {}
    for _, row in df_integras.iterrows():
        chave = str(row['seq_documento_acordao'])
        integra = str(row['integra']) if pd.notna(row['integra']) else ''
        integras_idx[chave] = integra
    logging.info(f"  → {len(integras_idx)} íntegras carregadas.")
    del df_integras  # liberar memória

    # ----- Modo --tokens: apenas estimar e sair -----
    if args.tokens:
        estimar_tokens_protocolos(protocolos, integras_idx, template, args.refazer)
        return

    # ----- Modo --continuar: retomar execução interrompida e sair -----
    if args.continuar:
        continuar_avaliacoes(protocolos, integras_idx, template)
        return

    # ----- Analisar protocolos e mostrar resumo -----
    print(f"\n{'='*70}")
    print(f"  Avaliação LLM-as-a-judge")
    print(f"{'='*70}")
    _imprimir_juiz()
    print(f"  Workers:        {WORKERS_YAML}")
    print(f"  Tentativas:     {QTD_TENTATIVAS}")
    print(f"  Refazer:        {'Sim' if args.refazer else 'Não'}")
    print(f"  Protocolos:     {protocolos}")
    print(f"{'='*70}\n")

    resumos = []
    protocolos_validos = []
    protocolos_incompletos = []

    for proto in protocolos:
        df, caminho_leitura, caminho_destino, foi_filtrado = carregar_dataframe_protocolo(proto)
        if df is None:
            print(f"  ✗ {proto:>5}:  ARQUIVO NÃO ENCONTRADO — {os.path.basename(caminho_leitura)}")
            continue

        info = analisar_protocolo(proto, df, args.refazer)
        resumos.append(info)
        protocolos_validos.append(proto)

        marcador = "→" if info['a_enviar'] > 0 else "✓"
        extra_desc = f" [{os.path.basename(caminho_destino)}]" if foi_filtrado else ""
        print(
            f"  {marcador} {proto:>5}:  "
            f"{info['total']:>5} total  |  "
            f"{info['ja_avaliados']:>5} avaliados  |  "
            f"{info['pendentes']:>5} pendentes  "
            f"({info['json_invalidos']} inválidos → nota 1,  "
            f"{info['a_enviar']} para o juiz){extra_desc}"
        )

        # Execução anterior interrompida: o parquet de destino não reflete o juiz
        sit = situacao_juiz(proto)
        if sit and sit['pendentes'] > 0:
            print(f"           ⚠️  execução anterior do juiz incompleta "
                  f"({sit['concluidas']}/{sit['entrada']} concluídas) — para retomá-la use --continuar")
            protocolos_incompletos.append(proto)

    if not protocolos_validos:
        logging.error("Nenhum protocolo válido encontrado.")
        sys.exit(1)

    total_enviar = sum(r['a_enviar'] for r in resumos)
    total_invalidos = sum(r['json_invalidos'] for r in resumos)

    print(f"\n  Resumo: {total_enviar} chamadas ao juiz  +  {total_invalidos} notas diretas (inválidos)")

    if protocolos_incompletos:
        print(f"\n  ⚠️  Execução anterior incompleta em {protocolos_incompletos}: "
              f"prosseguir sem --continuar {'descarta' if args.refazer else 'substitui'} "
              f"a entrada do juiz desses protocolos.")
        print(f"      Para retomar: python 07_avaliacao_llm.py{_cli_juiz()} --continuar "
              f"--protocolos {' '.join(protocolos_incompletos)}")

    if total_enviar == 0 and total_invalidos == 0:
        print("\n  ✓ Nada a fazer — todos os protocolos já estão avaliados.")
        return

    # ----- Confirmação -----
    resposta = input("\n  Continuar? [S/n]: ").strip().lower()
    if resposta and resposta not in ('s', 'sim', 'y', 'yes', ''):
        print("  Abortado pelo usuário.")
        return

    # ----- Processar cada protocolo sequencialmente -----
    for proto in protocolos_validos:
        ok = processar_protocolo(proto, integras_idx, template, args.refazer)
        if not ok:
            logging.error(f"Falha no protocolo '{proto}'. Abortando os próximos.")
            sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  ✓ Avaliação concluída para {len(protocolos_validos)} protocolo(s).")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
