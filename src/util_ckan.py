# -*- coding: utf-8 -*-
"""
Autor: Luiz Anísio
Fonte: https://github.com/luizanisio/llms/tree/main/src

Descrição:
-----------
Coletor do Portal de Dados Abertos do STJ (API CKAN).
Centraliza listagem de recursos, download com cache, processamento de ZIPs
e leitura de JSONs de espelhos e íntegras de acórdãos e decisões do STJ.
Guia de uso: util_ckan.md; tutorial com exemplos: ckan_playground/README.md.

CLI:
----
    python util_ckan.py --config extracao.yaml            # extrai e grava o arquivo de saída
    python util_ckan.py --config extracao.yaml --contar   # só conta o que seria extraído
    python util_ckan.py --config extracao.yaml --view     # exibe o arquivo já gerado
    python util_ckan.py --assistente [extracao.yaml]      # cria o YAML respondendo perguntas
    python util_ckan.py --info                            # estado da cache local
    python util_ckan.py --consultar "REsp 2045705" 266239985 [--texto]

Hierarquia de classes:
-----------------------
    UtilCkanBase     — infraestrutura compartilhada: filtros, cache, download,
                       mapa de íntegras e métodos utilitários.
    UtilCkan         — foco no espelho do acórdão, com possibilidade de trazer
                       a íntegra junto (cruzamento espelho × íntegra).
    UtilCkanIntegra  — foco exclusivo no dataset de íntegras e seus metadados,
                       sem dependência dos espelhos.

Arquitetura de Mapas:
---------------------
Cada classe mantém arquivos de índice (JSON) que mapeiam documentos
publicados no Portal de Dados Abertos do STJ.

A chave composta é:
    id_mapa = {numeroRegistro}.{YYYYMMDD}.{tipoDecisao}

Quando há duplicatas para um mesmo id_mapa, elas são registradas em
self.duplicados (dict) para análise posterior, sem interromper o processamento.

Como usar:
-----------
    from util_ckan import UtilCkan, UtilCkanIntegra

    # ── UtilCkan: espelhos (com opção de trazer íntegras) ──
    ckan = UtilCkan(
        anos   = {'2023', '2024'},
        orgaos = ['T5', 'T6', 'S3'],
    )
    ckan.atualizar_mapas()
    df = ckan.gerar_dataset_espelhos('../data/exemplo.parquet', incluir_integras=True)

    # ── UtilCkanIntegra: apenas íntegras e metadados ──
    integra = UtilCkanIntegra(
        anos = {'2024'},
    )
    integra.atualizar_mapas()
    df = integra.gerar_dataset_integras('../data/integras.parquet')

Parâmetros comuns do construtor (UtilCkanBase):
------------------------------------------------
    anos                      : set[str] | None  — anos de publicação (YYYY). None = todos.
    datas                     : set|list | None   — datas de publicação específicas.
                                Aceita vários formatos: 'YYYYMMDD', 'YYYY-MM-DD', 'DD/MM/YYYY'.
                                None = sem filtro por data específica (usa apenas ``anos`` se informado).
    classes                   : set[str] | None  — siglas de classes processuais. None = todas.
    documentos                : set[int] | None  — filtrar por seq_documento_acordao específico.
    download_dir              : Path      — pasta raiz para cache (padrão: downloads_stj).
    timeout                   : int       — timeout HTTP em segundos (padrão: 600).
    atualizar_cache_e_mapas   : int|bool|None
                                    — controla quando os caches e mapas são atualizados (padrão: True):
                                      • None / False  → nunca baixa nada novo; usa exclusivamente o cache local.
                                      • True          → sempre baixa/atualiza; retenta recursos com erro.
                                      • int (minutos) → atualiza os mapas se o mais antigo tiver > N min;
                                                        recursos com erro (.info) são retentados individualmente
                                                        se o respectivo .info for mais antigo que N minutos.
                                    Estratégia de cache por recurso (zip/json):
                                      • Arquivo existe com tamanho > 0 e igual ao do CKAN → usa cache.
                                      • Arquivo ausente + .info presente → erro anterior; retenta conforme param.
                                      • Arquivo ausente + sem .info      → nunca tentado; baixa se permitido.
                                      • Falha no download                → cria/atualiza .info com detalhes.
                                    Independentemente, atualização é forçada se os arquivos de mapa não existirem.

O que é baixado:
----------------
    • Metadados das íntegras (JSONs diários/mensais): só os dos anos de ``anos``/``datas``,
      quando informados; sem esses filtros, todos (necessários para localizar processos/documentos).
    • ZIPs das íntegras: só os que contêm os documentos selecionados, no momento em que
      os textos são pedidos (obter_integras / gerar_dataset_*).
    • Espelhos: todos os meses dos órgãos selecionados. Os arquivos mensais de espelhos
      são organizados pelo mês de inclusão, não pelo de publicação (há atrasos de vários
      meses), por isso o download não é filtrado por ano.

Parâmetros adicionais de UtilCkan:
-----------------------------------
    colunas : list[str] | None — campos do espelho a importar. None = padrão.
    orgaos  : list[str] | None — siglas dos órgãos (ex: ['T5', 'S3']). None = todos.
"""

import gc
import json
import re
import os
import sys
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

try:
    import yaml
except ImportError:
    yaml = None

# ─── Constantes de datasets ──────────────────────────────────────────────────

DATASETS_ESPELHOS_PADRAO = [
    ('CE', 'espelhos-de-acordaos-corte-especial'),
    ('S1', 'espelhos-de-acordaos-primeira-secao'),
    ('S2', 'espelhos-de-acordaos-segunda-secao'),
    ('S3', 'espelhos-de-acordaos-terceira-secao'),
    ('T1', 'espelhos-de-acordaos-primeira-turma'),
    ('T2', 'espelhos-de-acordaos-segunda-turma'),
    ('T3', 'espelhos-de-acordaos-terceira-turma'),
    ('T4', 'espelhos-de-acordaos-quarta-turma'),
    ('T5', 'espelhos-de-acordaos-quinta-turma'),
    ('T6', 'espelhos-de-acordaos-sexta-turma'),
]

DATASET_TEXTOS_PADRAO = 'integras-de-decisoes-terminativas-e-acordaos-do-diario-da-justica'

COLUNAS_ESPELHO_PADRAO = [
    'id', 'numeroRegistro', 'siglaClasse', 'descricaoClasse',
    'nomeOrgaoJulgador', 'ministroRelator', 'tipoDeDecisao',
    'dataPublicacao', 'dataDecisao',
    'teseJuridica', 'tema', 'referenciasLegislativas',
    'jurisprudenciaCitada', 'notas', 'termosAuxiliares',
    'informacoesComplementares', 'acordaosSimilares',
]

COLUNAS_RESUMO_EDA = [
    'ministroRelator', 'ministro', 'siglaClasse', 'sg_classe',
    'descricaoClasse', 'nomeOrgaoJulgador', 'orgao_julgador',
    'tipoDeDecisao', 'tipo_decisao', 'sg_ramo_direito', 'orgao'
]

CKAN_BASE_URL = 'https://dadosabertos.web.stj.jus.br'


# ─── Funções utilitárias de datas ─────────────────────────────────────────────

def _extrair_data_pub_espelho(valor: str) -> str:
    """Extrai YYYYMMDD de string tipo 'DJE        DATA:01/06/2023'."""
    if not valor:
        return ''
    m = re.search(r'(\d{2})/(\d{2})/(\d{4})', valor)
    return f'{m.group(3)}{m.group(2)}{m.group(1)}' if m else ''



def _padronizar_data_filtro(valor: str) -> str:
    """Padroniza data contida nos filtros (registros) para formato YYYYMMDD."""
    if not valor: return ''
    v = str(valor).strip()
    
    # Remove parte de hora caso venha de um datetime/timestamp (ex: 'YYYY-MM-DD 00:00:00' ou 'YYYY-MM-DDTHH:MM:SS')
    v = v.split(' ')[0].split('T')[0]
    
    if re.match(r'^\d{8}$', v): return v
    
    # DD/MM/YYYY ou DD-MM-YYYY
    m = re.match(r'^(\d{2})[-/](\d{2})[-/](\d{4})$', v)
    if m: return f"{m.group(3)}{m.group(2)}{m.group(1)}"
    
    # YYYY-MM-DD ou YYYY/MM/DD
    m = re.match(r'^(\d{4})[-/](\d{2})[-/](\d{2})$', v)
    if m: return f"{m.group(1)}{m.group(2)}{m.group(3)}"
    
    d = _extrair_data_pub_integra(v)
    if d: return d
    d = _extrair_data_pub_espelho(v)
    return d or v

def _extrair_data_pub_integra(valor) -> str:
    """Converte dataPublicacao de metadados de íntegra para YYYYMMDD.

    Aceita:
      - epoch-ms (int): 1685588400000 → 20230601
      - ISO string: '2024-02-08' → 20240208
    """
    if not valor:
        return ''
    # Tenta como string ISO (YYYY-MM-DD)
    if isinstance(valor, str):
        m = re.match(r'(\d{4})-(\d{2})-(\d{2})', valor)
        if m:
            return f'{m.group(1)}{m.group(2)}{m.group(3)}'
    # Tenta como epoch-ms
    try:
        ts = int(valor) / 1000
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%Y%m%d')
    except (ValueError, TypeError, OSError):
        return ''


def _gerar_id_mapa(num_registro: str, data_pub_yyyymmdd: str, tipo_decisao: str) -> str:
    """Gera a chave composta que liga espelhos a íntegras."""
    return f'{num_registro}.{data_pub_yyyymmdd}.{tipo_decisao.upper().strip()}'


def _caminho_exibicao(caminho) -> str:
    """Caminho relativo à pasta atual, para mensagens (não expõe o caminho absoluto da máquina)."""
    try:
        return os.path.relpath(caminho)
    except ValueError:   # outro drive no Windows
        return str(caminho)


def _sem_acentos_minusculo(valor) -> str:
    """Remove acentos e converte para minúsculas ('ACÓRDÃO' → 'acordao')."""
    if valor is None or (isinstance(valor, float) and valor != valor):
        return ''
    return unicodedata.normalize('NFKD', str(valor)).encode('ASCII', 'ignore').decode('utf-8').strip().lower()


# 'primeira turma' → 'T1', a partir dos nomes dos datasets ('espelhos-de-acordaos-primeira-turma')
_SIGLA_POR_ORGAO = {
    dataset.removeprefix('espelhos-de-acordaos-').replace('-', ' '): sigla
    for sigla, dataset in DATASETS_ESPELHOS_PADRAO
}


def _sigla_orgao(nome_orgao) -> str:
    """Sigla do órgão julgador pelo nome ('PRIMEIRA SEÇÃO' → 'S1'); '' se não reconhecido."""
    return _SIGLA_POR_ORGAO.get(' '.join(_sem_acentos_minusculo(nome_orgao).split()), '')


def _normalizar_processo(valor) -> str:
    """Padroniza 'REsp  2045705 ' → 'RESP 2045705' (maiúsculas, espaços simples)."""
    return ' '.join(str(valor or '').split()).upper()


def _processo_espelho(sigla_classe: str, numero_processo: str) -> str:
    """Monta 'classe número' a partir do espelho, usando a classe principal.

    O espelho informa a classe completa ('AgInt no AREsp') e o número ('2340841');
    o processo correspondente na íntegra é 'AREsp 2340841'.
    """
    sigla = str(sigla_classe or '').split()
    numero = str(numero_processo or '').strip()
    if not sigla or not numero:
        return ''
    return f'{sigla[-1]} {numero}'


def _ano_do_nome_recurso(nome: str) -> str:
    """Extrai o ano do primeiro bloco YYYYMM(DD) do nome ('metadados20240822.json' → '2024')."""
    m = re.search(r'(\d{4})\d{2}', nome or '')
    return m.group(1) if m else ''


# ══════════════════════════════════════════════════════════════════════════════
# UtilCkanBase — infraestrutura compartilhada
# ══════════════════════════════════════════════════════════════════════════════

class UtilCkanBase:
    """Classe base com infraestrutura compartilhada para acesso ao Portal de
    Dados Abertos do STJ via API CKAN.

    Responsabilidades:
      - Gerenciamento de filtros (anos, classes, registros, documentos).
      - Cache de downloads (com .info para falhas).
      - Mapa de íntegras (metadados + ZIPs).
      - Controle de duplicatas.
      - Métodos utilitários (leitura de JSON, normalização de texto, etc.).

    As subclasses UtilCkan e UtilCkanIntegra adicionam seus mapas específicos
    e métodos de alto nível.
    """

    def __init__(
        self,
        anos:    Optional[set[str]]    = None,
        datas:   Optional[set]         = None,
        classes: Optional[set[str]]    = None,
        documentos: Optional[set] = None,
        processos: Optional[set[str]] = None,
        tipos_decisao: list[str] | set[str] | str | None = None,
        download_dir: Path              = Path('downloads_stj'),
        base_url:     str               = CKAN_BASE_URL,
        timeout:      int               = 600,
        atualizar_cache_e_mapas: bool | int | None = True,
    ):
        """Inicializa a infraestrutura comum.

        Args:
            anos: Anos de interesse (ex: {'2023', '2024'}).
            datas: Datas de publicação específicas. Aceita vários formatos:
                'YYYYMMDD', 'YYYY-MM-DD', 'DD/MM/YYYY'. Ex: {'2023-06-01', '15/06/2023'}.
            classes: Classes de processos (ex: {'AREsp', 'REsp'}). Casa com a palavra
                inteira em qualquer posição da classe ('REsp' casa 'EDcl no REsp', não 'AREsp').
            processos: Processos (ex: 'REsp 12345') ou números de registro (ex: '202512345678').
                Aceita strings puras ou tuplas (processo, data_pub) ou (processo, data_pub, tipo).
            documentos: Sequências de documentos (ex: {123456}).
            tipos_decisao: Tipo de decisão, sem acentos e em minúsculas: 'acordao' ou 'decisao'.
            download_dir: Diretório raiz para cache.
            base_url: URL base do CKAN.
            timeout: Timeout HTTP em segundos.
            atualizar_cache_e_mapas: Controla atualização de cache e mapas.
                - None / False  → nunca baixa nada novo.
                - True          → sempre baixa/atualiza.
                - int (minutos) → atualiza se o mapa mais antigo tiver > N min.
        """
        if anos:
            self.anos = set()
            for a in anos:
                val = str(a).strip()
                if val.endswith('.0'): val = val[:-2]
                if val.isdigit():
                    self.anos.add(int(val))
        else:
            self.anos = None

        self.datas        = {_padronizar_data_filtro(d) for d in datas} if datas else None
        self.classes      = {c.upper() for c in classes} if classes else None
        # Filtros de processos aceitam string ou tuplas (processo, data) ou (processo, data, tipo)
        # O "processo" pode ser tanto a classe+numero ("REsp 12345") quanto só o número
        self.processos = set()
        if processos:
            for p in processos:
                if isinstance(p, (tuple, list)):
                    if len(p) == 2:
                        self.processos.add((_normalizar_processo(p[0]), _padronizar_data_filtro(p[1])))
                    elif len(p) >= 3:
                        self.processos.add((_normalizar_processo(p[0]), _padronizar_data_filtro(p[1]), _sem_acentos_minusculo(p[2])))
                else:
                    self.processos.add(_normalizar_processo(p))

        # Documentos vindos de colunas float ('266239985.0') também casam
        self.documentos = {re.sub(r'\.0$', '', str(d).strip()) for d in documentos} if documentos else None

        self.tipos_decisao = None
        if tipos_decisao:
            if isinstance(tipos_decisao, str):
                self.tipos_decisao = {_sem_acentos_minusculo(tipos_decisao)}
            else:
                self.tipos_decisao = {_sem_acentos_minusculo(td) for td in tipos_decisao}

        self.download_dir  = Path(download_dir)
        self.metadados_dir = self.download_dir / 'metadados_integras'
        self.integras_dir  = self.download_dir / 'integras'
        self.base_url     = base_url
        self.timeout      = timeout
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.metadados_dir.mkdir(parents=True, exist_ok=True)
        self.integras_dir.mkdir(parents=True, exist_ok=True)

        # ── Mapa de íntegras (compartilhado) ──
        self._caminho_mapa_integras = self.download_dir / 'mapa_integras.json'
        self._mapa_integras: dict[str, dict] = {}   # id_mapa → registro
        self.duplicados: dict[str, list[dict]] = {}  # id_mapa → lista de ocorrências

        # Preserva o valor original para decisões por recurso individual
        self._param_cache = atualizar_cache_e_mapas
        # Resultado de _resolver_atualizacao (definido pelas subclasses)
        self.atualizar_cache_e_mapas = False
        # Recursos ZIP do CKAN (nome → recurso), listados uma vez quando necessário
        self._recursos_zip: Optional[dict[str, dict]] = None

    # ══════════════════════════════════════════════════════════════════════════
    # Filtros
    # ══════════════════════════════════════════════════════════════════════════

    def _passou_filtro_ano(self, data_pub: str) -> bool:
        """Verifica se a data de publicação está entre os anos filtrados."""
        if not self.anos:
            return True
        return len(data_pub) >= 4 and data_pub[:4].isdigit() and int(data_pub[:4]) in self.anos

    def _passou_filtro_data(self, data_pub: str) -> bool:
        """Verifica se a data de publicação (YYYYMMDD) está entre as datas filtradas."""
        if not self.datas:
            return True
        return data_pub.strip() in self.datas

    def _passou_filtro_classe(self, sigla_classe: str) -> bool:
        """Verifica se a sigla da classe processual está entre as filtradas."""
        if not self.classes:
            return True
        sigla = sigla_classe.upper()
        return any(re.search(rf'\b{re.escape(c)}\b', sigla) for c in self.classes)

    def _passou_filtro_documento(self, seq_doc, id_mapa: str = '') -> bool:
        """Verifica se o seq_documento está entre os filtrados.
        
        Args:
            seq_doc: Sequência do documento a verificar.
            id_mapa: Chave do mapa (usada para buscar seq no mapa de íntegras).
        """
        if not self.documentos:
            return True
        if seq_doc and str(seq_doc).strip() in self.documentos:
            return True
        # Tenta buscar no mapa de íntegras
        if id_mapa:
            integra = self._mapa_integras.get(id_mapa, {})
            seq_int = str(integra.get('seq_documento', '')).strip()
            if seq_int in self.documentos:
                return True
        return False

    def _passou_filtro_processo(
        self,
        numero_registro: str,
        processos: list[str] | str = (),
        data_publicacao: str = '',
        tipo_decisao: str = ''
    ) -> bool:
        """Verifica se o número de registro ou algum dos processos candidatos está entre os filtrados.

        Args:
            numero_registro: Número de registro (12 dígitos).
            processos: Um ou mais textos 'classe número' que identificam o registro
                (ex: 'AREsp 2340841' e 'AgInt no AREsp 2340841').
            data_publicacao: Data de publicação (qualquer formato aceito pelos filtros).
            tipo_decisao: Tipo de decisão ('ACÓRDÃO', 'Acórdão' ou 'acordao' são equivalentes).
        """
        if not self.processos:
            return True
        if isinstance(processos, str):
            processos = [processos]

        data = _padronizar_data_filtro(data_publicacao) if data_publicacao else ''
        tipo = _sem_acentos_minusculo(tipo_decisao) if tipo_decisao else ''

        # Cada filtro pode ser string, tupla (id, data) ou tupla (id, data, tipo)
        candidatos = [str(numero_registro or '').strip()] + [_normalizar_processo(p) for p in processos]
        for c in candidatos:
            if c and (c in self.processos or (c, data) in self.processos or (c, data, tipo) in self.processos):
                return True
        return False

    def _passou_filtro_tipo_decisao(self, tipo_decisao: str) -> bool:
        """Verifica se o tipo_decisao (normalizado) está entre os filtrados."""
        if not self.tipos_decisao:
            return True
        if not tipo_decisao:
            return False
        return _sem_acentos_minusculo(tipo_decisao) in self.tipos_decisao

    def _passou_filtros_identificadores(self, id_mapa: str, reg: dict, seq_doc, processos: list[str]) -> bool:
        """Filtros de identificadores com lógica OU: basta casar documento OU processo."""
        if not self.documentos and not self.processos:
            return True
        if self.documentos and self._passou_filtro_documento(seq_doc, id_mapa):
            return True
        if self.processos and self._passou_filtro_processo(
            reg.get('numero_registro', ''), processos,
            reg.get('data_publicacao', ''), reg.get('tipo_decisao', ''),
        ):
            return True
        return False

    @staticmethod
    def _passou_filtros_adicionais(reg: dict, filtros: Optional[dict]) -> bool:
        """Filtros extras de igualdade exata por campo do mapa (consultar_mapa(filtros=...))."""
        return not filtros or all(reg.get(k) == v for k, v in filtros.items())

    # ══════════════════════════════════════════════════════════════════════════
    # Duplicatas
    # ══════════════════════════════════════════════════════════════════════════

    def _registrar_duplicado(self, id_mapa: str, registro_novo: dict, registro_existente: dict, origem: str):
        """Registra uma duplicata detectada durante a indexação."""
        self._adicionar_duplicado({
            'id_mapa': id_mapa,
            'origem': origem,
            'existente': registro_existente,
            'duplicado': registro_novo,
        })

    @staticmethod
    def _chave_duplicado(entrada: dict) -> tuple:
        """Identifica a ocorrência pelo par (existente, duplicado), cada um por arquivo e documento."""
        def doc(reg):
            reg = reg or {}
            return (reg.get('arquivo_espelho') or reg.get('arquivo_metadados'),
                    str(reg.get('id_espelho') or reg.get('seq_documento') or ''))
        return entrada.get('origem'), doc(entrada.get('existente')), doc(entrada.get('duplicado'))

    def _adicionar_duplicado(self, entrada: dict):
        """Guarda a ocorrência em self.duplicados, ignorando a que já estiver registrada."""
        ocorrencias = self.duplicados.setdefault(entrada['id_mapa'], [])
        chave = self._chave_duplicado(entrada)
        if all(self._chave_duplicado(o) != chave for o in ocorrencias):
            ocorrencias.append(entrada)

    def exportar_duplicados(self):
        """Exporta os duplicados em memória para arquivos JSON separados."""
        dups_int = [d for lst in self.duplicados.values() for d in lst if d.get('origem') == 'integra']
        if dups_int:
            caminho_int = getattr(self, 'download_dir', Path('.')) / 'mapa_integras_duplicados.json'
            caminho_int.write_text(json.dumps(dups_int, ensure_ascii=False, indent=2), encoding='utf-8')
        
        dups_esp = [d for lst in self.duplicados.values() for d in lst if d.get('origem') == 'espelho']
        if dups_esp:
            caminho_esp = getattr(self, 'download_dir', Path('.')) / 'mapa_espelhos_duplicados.json'
            caminho_esp.write_text(json.dumps(dups_esp, ensure_ascii=False, indent=2), encoding='utf-8')

    def obter_duplicados(self, filtro=None) -> dict[str, list[dict]]:
        """Retorna dicionário com os id_mapa que possuem duplicatas e suas ocorrências.

        Args:
            filtro: Opcional. Restringe o resultado aos id_mapa presentes no conjunto
                    informado. Aceita:
                      - set / list  de strings  (id_mapa)
                      - pandas DataFrame com coluna 'id_mapa'
                    Se None, retorna todos os duplicados.
        """
        if filtro is None:
            return self.duplicados
        if isinstance(filtro, pd.DataFrame):
            ids = set(filtro['id_mapa'].dropna()) if 'id_mapa' in filtro.columns else set()
        else:
            ids = set(filtro)
        return {k: v for k, v in self.duplicados.items() if k in ids}

    def diagnosticar_documentos(self, encontrados: set[str]) -> list[dict]:
        """Explica por que documentos do filtro ``documentos`` ficaram fora do resultado.

        Args:
            encontrados: seq_documento (str) presentes no resultado.

        Returns:
            Lista de dicts {seq_documento, id_mapa, motivo}, um por documento ausente.
        """
        if not self.documentos:
            return []
        faltam = self.documentos - {str(e).strip() for e in encontrados}
        if not faltam:
            return []
        no_mapa: dict[str, str] = {}
        for id_mapa, reg in self._mapa_integras.items():
            seq = str(reg.get('seq_documento') or '').strip()
            if seq in faltam:
                no_mapa[seq] = id_mapa
        duplicado: dict[str, tuple[str, str]] = {}
        for id_mapa, ocorrencias in self.duplicados.items():
            for d in ocorrencias:
                if d.get('origem') != 'integra':
                    continue
                seq = str((d.get('duplicado') or {}).get('seq_documento') or '').strip()
                if seq in faltam and seq not in no_mapa:
                    duplicado[seq] = (id_mapa, str((d.get('existente') or {}).get('seq_documento')))
        resultado = []
        for seq in sorted(faltam):
            if seq in no_mapa:
                resultado.append({'seq_documento': seq, 'id_mapa': no_mapa[seq],
                                  'motivo': 'no mapa de íntegras, mas excluído pelos demais filtros (ou sem espelho)'})
            elif seq in duplicado:
                id_mapa, seq_mantido = duplicado[seq]
                resultado.append({'seq_documento': seq, 'id_mapa': id_mapa,
                                  'motivo': f'id_mapa duplicado; o mapa mantém o documento {seq_mantido}'})
            else:
                resultado.append({'seq_documento': seq, 'id_mapa': '',
                                  'motivo': 'ausente no mapa de íntegras (metadados não baixados ou documento inexistente)'})
        return resultado

    # ══════════════════════════════════════════════════════════════════════════
    # Mapa de íntegras — construção e persistência
    # ══════════════════════════════════════════════════════════════════════════

    def _carregar_mapa_integras(self):
        """Carrega mapa de íntegras do disco, se existir."""
        if self._caminho_mapa_integras.is_file():
            dados = json.loads(self._caminho_mapa_integras.read_text('utf-8'))
            self._mapa_integras = dados.get('mapa', {})
            for dup in dados.get('duplicados', []):
                # Mapas antigos registravam como duplicata o mesmo documento repetido em outro metadado
                if str((dup.get('existente') or {}).get('seq_documento')) == str((dup.get('duplicado') or {}).get('seq_documento')):
                    continue
                self._adicionar_duplicado(dup)
            print(f'  📋  Mapa íntegras carregado: {len(self._mapa_integras)} registros')
            if not (self.download_dir / 'mapa_integras_duplicados.json').exists():
                self.exportar_duplicados()

    def _salvar_mapa_integras(self):
        """Persiste mapa de íntegras no disco."""
        dups = [d for lst in self.duplicados.values() for d in lst if d.get('origem') == 'integra']
        payload = {
            'atualizado_em': datetime.now().isoformat(),
            'total': len(self._mapa_integras),
            'duplicados': dups,
            'mapa': self._mapa_integras,
        }
        self._caminho_mapa_integras.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8'
        )
        if dups:
            caminho_dups = self._caminho_mapa_integras.with_name(self._caminho_mapa_integras.stem + '_duplicados.json')
            caminho_dups.write_text(json.dumps(dups, ensure_ascii=False, indent=2), encoding='utf-8')

    def _atualizar_mapa_integras(self, baixar: bool = True):
        """Indexa íntegras usando os JSONs de metadados publicados no CKAN.

        Os JSONs de metadados são recursos separados no dataset de íntegras
        (ex: metadados20240110.json). Não é necessário abrir os ZIPs para indexar.
        Cada metadado contém: seqDocumento, numeroRegistro, dataPublicacao (epoch ms),
        tipoDocumento. Com esses campos, geramos o id_mapa e mapeamos o ZIP/TXT.

        Args:
            baixar: Se False, não consulta o CKAN: só indexa os JSONs locais ainda não indexados.
        """
        from tqdm.auto import tqdm

        # Arquivos de metadados já indexados
        arquivos_indexados = {
            v.get('arquivo_metadados') for v in self._mapa_integras.values()
            if v.get('arquivo_metadados')
        }

        # Lista JSONs de metadados já em cache local
        jsons_locais = sorted(self.metadados_dir.glob('*.json'))
        novos_locais = [j for j in jsons_locais if j.name not in arquivos_indexados]

        # Tenta listar recursos no CKAN para baixar novos metadados.
        # Com anos/datas informados, baixa só os metadados desses anos.
        recursos_meta = self._listar_recursos_metadados() if baixar else []
        anos_meta = self._anos_dos_filtros()
        if anos_meta:
            recursos_meta = [r for r in recursos_meta if _ano_do_nome_recurso(r['name']) in anos_meta]
        if recursos_meta:
            para_baixar = []
            for r in recursos_meta:
                caminho = self.metadados_dir / r['name']
                valido = False
                if caminho.is_file() and caminho.stat().st_size > 0:
                    valido = True
                    if r.get('size') is not None and caminho.stat().st_size != r['size']:
                        valido = False
                    if valido and r.get('last_modified'):
                        try:
                            mtime_local = caminho.stat().st_mtime
                            mtime_remoto = datetime.fromisoformat(r['last_modified'].replace('Z', '+00:00')).timestamp()
                            if mtime_local < mtime_remoto:
                                valido = False
                        except Exception:
                            pass
                if not valido:
                    para_baixar.append(r)
            if para_baixar:
                print(f'  🔄  Baixando {len(para_baixar)} JSON(s) de metadados de íntegras...')
                for r in tqdm(para_baixar, desc='Metadados íntegras'):
                    try:
                        self._baixar(r['url'], r['name'], self.metadados_dir, True, size=r.get('size'), last_modified=r.get('last_modified'))
                    except Exception as e:
                        print(f'  ⚠️  Erro ao baixar {r["name"]}: {e}')
                # Reavalia JSONs locais após download
                jsons_locais = sorted(self.metadados_dir.glob('*.json'))
                novos_locais = [j for j in jsons_locais if j.name not in arquivos_indexados]

        if not novos_locais:
            if baixar:
                print(f'  📋  Mapa íntegras já atualizado ({len(self._mapa_integras)} registros)')
            return

        # Montamos lookup de ZIPs disponíveis em cache para verificar
        zips_cache = {z.stem: z.name for z in self.integras_dir.glob('*.zip')}

        print(f'  🔄  Indexando {len(novos_locais)} JSON(s) de metadados...')
        inseridos = 0
        for arq_meta in tqdm(novos_locais, desc='Indexando íntegras'):
            try:
                meta = json.loads(arq_meta.read_text('utf-8', errors='replace'))
                if isinstance(meta, dict):
                    meta = [meta]

                # Extrair data base do nome do arquivo para achar o ZIP
                nome_base = arq_meta.stem
                data_zip = re.sub(r'^metadados(?:Publicacao)?', '', nome_base)
                nome_zip = f'{data_zip}.zip' if data_zip else ''

                for item in meta:
                    num_reg  = str(item.get('numeroRegistro') or '').strip()
                    data_pub = _extrair_data_pub_integra(item.get('dataPublicacao'))
                    tipo_doc = str(item.get('tipoDocumento') or '').strip()
                    seq_doc  = item.get('seqDocumento') or item.get('SeqDocumento')
                    ministro = str(item.get('ministro') or item.get('NM_MINISTRO') or '').strip()

                    if not num_reg or not data_pub or not tipo_doc:
                        continue

                    id_mapa = _gerar_id_mapa(num_reg, data_pub, tipo_doc)
                    arquivo_txt = f'{data_pub}/{seq_doc}.txt'

                    registro = {
                        'id_mapa':             id_mapa,
                        'numero_registro':     num_reg,
                        'data_publicacao':     data_pub,
                        'tipo_decisao':        tipo_doc,
                        'seq_documento':       seq_doc,
                        'arquivo_integra':     nome_zip,
                        'arquivo_txt':         arquivo_txt,
                        'arquivo_metadados':   arq_meta.name,
                        'processo':            str(item.get('processo') or '').strip(),
                        'ministro':            ministro,
                    }

                    existente = self._mapa_integras.get(id_mapa)
                    if existente is not None:
                        # O mesmo documento pode aparecer no metadado diário e no mensal: não é colisão
                        if str(existente.get('seq_documento')) != str(seq_doc):
                            self._registrar_duplicado(id_mapa, registro, existente, 'integra')
                    else:
                        self._mapa_integras[id_mapa] = registro
                        inseridos += 1
            except Exception as e:
                print(f'  ⚠️  Erro ao indexar {arq_meta.name}: {e}')

        print(f'  ✅  Mapa íntegras: +{inseridos} novos → {len(self._mapa_integras)} total')
        self._salvar_mapa_integras()

    # ══════════════════════════════════════════════════════════════════════════
    # Listagem e download — CKAN API e cache
    # ══════════════════════════════════════════════════════════════════════════

    def _listar_recursos(self, dataset_id: str) -> list[dict]:
        """Retorna a lista de recursos de um dataset CKAN."""
        url = f'{self.base_url}/api/3/action/package_show'
        r = requests.get(url, params={'id': dataset_id}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()['result'].get('resources', [])

    def _listar_recursos_metadados(self) -> list[dict]:
        """Lista os JSONs de metadados publicados no dataset de íntegras do CKAN."""
        recursos = []
        try:
            for r in self._listar_recursos(DATASET_TEXTOS_PADRAO):
                nome = r.get('name', '')
                fmt  = r.get('format', '').upper()
                if fmt == 'JSON' or nome.endswith('.json'):
                    if not nome.endswith('.json'):
                        nome = nome + '.json'
                    recursos.append({
                        'name': nome, 
                        'url': r['url'],
                        'size': r.get('size'),
                        'last_modified': r.get('last_modified') or r.get('metadata_modified')
                    })
        except Exception as e:
            print(f'  ⚠️  Erro ao listar metadados de íntegras no CKAN: {e}')
        return recursos

    def listar_recursos_zip(
        self,
        dataset_id: str = DATASET_TEXTOS_PADRAO,
        anos: Optional[set[str]] = None,
    ) -> list[dict]:
        """Lista recursos ZIP de íntegras, filtrados por ano."""
        anos = anos if anos is not None else self.anos
        recursos: list[dict] = []
        try:
            for r in self._listar_recursos(dataset_id):
                nome = r.get('name', '')
                fmt  = r.get('format', '').upper()
                if not (nome.lower().endswith('.zip') or fmt == 'ZIP'):
                    continue
                if anos and not any(nome.startswith(str(a)) for a in anos):
                    continue
                recursos.append({
                    'name': nome, 
                    'url': r['url'],
                    'size': r.get('size'),
                    'last_modified': r.get('last_modified') or r.get('metadata_modified')
                })
        except Exception as e:
            print(f'  ⚠️  Erro ao listar ZIPs: {e}')
        return recursos

    def _anos_dos_filtros(self) -> set[str]:
        """Anos (str) informados diretamente nos filtros: ``anos`` e o ano de cada data de ``datas``."""
        anos = {str(a) for a in self.anos} if self.anos else set()
        if self.datas:
            anos |= {d[:4] for d in self.datas if len(d) >= 4 and d[:4].isdigit()}
        return anos

    def _anos_fora_do_mapa(self) -> set[str]:
        """Anos pedidos nos filtros (anos/datas) sem nenhum arquivo de metadados indexado no mapa."""
        anos = self._anos_dos_filtros()
        if not anos:
            return set()
        indexados = {v.get('arquivo_metadados') for v in self._mapa_integras.values()}
        return anos - {_ano_do_nome_recurso(n) for n in indexados if n}

    def _itens_com_integra(self) -> list[dict]:
        """Itens filtrados que têm íntegra no mapa (com 'id_mapa' e 'arquivo_integra').

        Implementado pelas subclasses, que sabem qual mapa é o principal.
        """
        raise NotImplementedError

    def baixar_integras(self):
        """Baixa (ou revalida no CKAN) os ZIPs que contêm as íntegras dos itens filtrados.

        Não é obrigatório chamar: obter_integras() e gerar_dataset_*() baixam os ZIPs
        que faltarem no momento da extração, quando o download estiver permitido.
        """
        nomes = {i.get('arquivo_integra') for i in self._itens_com_integra() if i.get('arquivo_integra')}
        self._garantir_zips(nomes, revalidar=True)

    def _listar_zips_ckan(self) -> dict[str, dict]:
        """Lista (uma única vez por instância) os ZIPs do dataset de íntegras: nome → recurso."""
        if self._recursos_zip is None:
            self._recursos_zip = {r['name']: r for r in self.listar_recursos_zip(anos=set())}
        return self._recursos_zip

    def _garantir_zips(self, nomes: set[str], revalidar: bool = False):
        """Garante em cache os ZIPs de íntegras informados, baixando só os necessários.

        Args:
            nomes: Nomes dos ZIPs (ex: {'20240822.zip'}).
            revalidar: Se True, confere também os ZIPs já em cache contra o tamanho e a
                data de alteração publicados no CKAN (rebaixa os que mudaram).
        """
        from tqdm.auto import tqdm
        if not nomes:
            return
        faltantes = []
        for n in sorted(nomes):
            caminho = self.integras_dir / n
            if not (caminho.is_file() and caminho.stat().st_size > 0):
                faltantes.append(n)
            elif not zipfile.is_zipfile(caminho):
                # ZIP corrompido (download interrompido): rebaixa se permitido
                print(f'  ⚠️  ZIP inválido em cache: {n}' + (' (será baixado novamente)' if self._param_cache else ''))
                if self._param_cache:
                    caminho.unlink()
                    faltantes.append(n)
        alvo = sorted(nomes) if revalidar else faltantes
        if not alvo:
            return
        if not self._param_cache:
            if faltantes:
                print(f'  ⚠️  {len(faltantes)} ZIP(s) de íntegras fora do cache e download desabilitado '
                      f'(atualizar_cache_e_mapas: false). Ex.: {", ".join(faltantes[:3])}')
            return
        recursos = self._listar_zips_ckan()
        if not recursos:
            print('  ⚠️  Não foi possível listar os ZIPs de íntegras no CKAN.')
            return
        print(f'  🔄  ZIPs de íntegras: {len(faltantes)} a baixar'
              + (f', {len(alvo) - len(faltantes)} a conferir no CKAN' if revalidar else ''))
        for nome in tqdm(alvo, desc='ZIPs'):
            r = recursos.get(nome)
            if not r:
                print(f'  ⚠️  {nome}: não encontrado no CKAN')
                continue
            try:
                self._baixar(r['url'], r['name'], self.integras_dir, self._param_cache,
                             size=r.get('size'), last_modified=r.get('last_modified'))
            except Exception as e:
                print(f'  ⚠️  {nome}: {e}')

    def baixar_zip(self, recurso: dict) -> Path:
        """Baixa um ZIP de íntegras para o cache."""
        return self._baixar(recurso['url'], recurso['name'],
                            self.integras_dir, self._param_cache)

    def _deve_tentar_recurso(self, caminho_info: Path, param) -> bool:
        """Decide se um recurso com falha anterior (arquivo .info) deve ser retentado.

        Regras:
          - None / False   → False (nunca retenta).
          - True           → True  (sempre retenta).
          - int (minutos)  → True se a falha registrada no .info tiver mais de N minutos.
        """
        if param is None or param is False:
            return False
        if param is True:
            return True
        try:
            minutos = int(param)
        except (TypeError, ValueError):
            return False
        if minutos <= 0:
            return False
        idade_min = (datetime.now().timestamp() - caminho_info.stat().st_mtime) / 60
        return idade_min >= minutos

    def _baixar(self, url: str, nome_arquivo: str, pasta: Path, param, size=None, last_modified=None) -> Path:
        """Baixa o arquivo para ``pasta`` usando cache local com estratégia por recurso.

        Regras de cache:
          1. Arquivo existe com tamanho > 0 e não sofreu alteração no CKAN → usa o cache (nunca re-baixa).
          2. Arquivo ausente + .info presente → falha anterior;
             retenta somente se ``_deve_tentar_recurso`` autorizar.
          3. Arquivo ausente + sem .info → nunca tentado;
             baixa se ``param`` for truthy (True ou int > 0).
          4. Falha no download → cria/atualiza .info; remove arquivo parcial.
          5. Sucesso → remove .info se existir.
        """
        caminho      = Path(pasta) / nome_arquivo
        caminho_info = caminho.parent / (caminho.name + '.info')

        # 1. Cache válido
        if caminho.is_file() and caminho.stat().st_size > 0:
            valido = True
            if size is not None and caminho.stat().st_size != size:
                valido = False
            if valido and last_modified:
                try:
                    mtime_local = caminho.stat().st_mtime
                    mtime_remoto = datetime.fromisoformat(last_modified.replace('Z', '+00:00')).timestamp()
                    if mtime_local < mtime_remoto:
                        valido = False
                except Exception:
                    pass
            if valido:
                print(f'  [cache] {nome_arquivo:<55}', end='\r', flush=True)
                return caminho

        # 2. Falha anterior registrada no .info
        if caminho_info.is_file():
            if not self._deve_tentar_recurso(caminho_info, param):
                try:
                    info = json.loads(caminho_info.read_text('utf-8'))
                    erro_anterior = info.get('erro', '?')
                    tentativa_em  = info.get('tentativa_em', '?')
                except Exception:
                    erro_anterior, tentativa_em = '?', '?'
                raise FileNotFoundError(
                    f'[erro anterior em {tentativa_em}] {nome_arquivo}: {erro_anterior}'
                )
            # Autorizado a retentar — prossegue para o download

        # 3. Nunca tentado: verifica se download é permitido
        elif not param:
            raise FileNotFoundError(
                f'[ignorado] {nome_arquivo} não está em cache e download está desabilitado'
            )

        # 4. Executa o download
        print(f'  [↓]     {nome_arquivo:<55}', end='\r', flush=True)
        try:
            with requests.get(url, stream=True, timeout=self.timeout) as resp:
                resp.raise_for_status()
                with open(caminho, 'wb') as f:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
        except Exception as exc:
            # Registra a falha no .info e limpa arquivo parcial
            if caminho.is_file():
                try:
                    caminho.unlink()
                except OSError:
                    pass
            info_payload = {
                'url':          url,
                'tentativa_em': datetime.now().isoformat(),
                'erro':         str(exc),
            }
            caminho_info.write_text(
                json.dumps(info_payload, ensure_ascii=False, indent=2), encoding='utf-8'
            )
            raise

        # 5. Sucesso — remove .info se existir
        if caminho_info.is_file():
            try:
                caminho_info.unlink()
            except OSError:
                pass
        return caminho

    # ══════════════════════════════════════════════════════════════════════════
    # Extração de íntegras a partir de ZIPs
    # ══════════════════════════════════════════════════════════════════════════

    def _extrair_integras_de_itens(self, itens: list[dict]) -> dict[str, str]:
        """Extrai textos integrais dos ZIPs para os itens informados.

        Args:
            itens: Lista de dicts com 'id_mapa', 'arquivo_integra' e 'arquivo_txt' / 'seq_documento'.

        Returns:
            dict: id_mapa → texto integral.
        """
        from tqdm.auto import tqdm
        integras: dict[str, str] = {}

        # Agrupa por arquivo ZIP para abrir cada ZIP apenas uma vez
        por_zip: dict[str, list[dict]] = {}
        for item in itens:
            arq = item.get('arquivo_integra', '')
            if arq:
                por_zip.setdefault(arq, []).append(item)

        # Baixa só os ZIPs necessários (se permitido); revalida no CKAN quando os mapas foram atualizados
        self._garantir_zips(set(por_zip), revalidar=bool(self.atualizar_cache_e_mapas))

        for nome_zip, itens_zip in tqdm(por_zip.items(), desc='Extraindo íntegras'):
            caminho_zip = self.integras_dir / nome_zip
            if not caminho_zip.is_file():
                print(f'  ⚠️  ZIP não encontrado em cache: {nome_zip}')
                continue
            try:
                with zipfile.ZipFile(caminho_zip) as zf:
                    # Monta lookup de TXTs por stem (seq_documento) para busca flexível
                    txt_por_seq: dict[str, str] = {}
                    for entry in zf.namelist():
                        if entry.endswith('.txt'):
                            txt_por_seq[Path(entry).stem] = entry

                    for item in itens_zip:
                        seq = str(item.get('seq_documento', ''))
                        txt_path = item.get('arquivo_txt', '')
                        # Tenta: 1) caminho exato, 2) busca por seq no lookup
                        texto = None
                        if txt_path and txt_path in zf.namelist():
                            texto = zf.read(txt_path).decode('utf-8', errors='replace')
                        elif seq in txt_por_seq:
                            texto = zf.read(txt_por_seq[seq]).decode('utf-8', errors='replace')
                            
                        if texto is not None:
                            if texto.lstrip().startswith('#ERRO'):
                                print(f"  ⚠️  Íntegra com erro de carga (ignorado): {item.get('id_mapa', seq)}")
                            else:
                                integras[item['id_mapa']] = self._normalizar_texto(texto)
            except Exception as e:
                print(f'  ⚠️  Erro ao ler {nome_zip}: {e}')

        return integras

    # ══════════════════════════════════════════════════════════════════════════
    # Resolução de atualização (lógica para mapas em geral)
    # ══════════════════════════════════════════════════════════════════════════

    def _resolver_atualizacao_para_mapas(self, parametro, *caminhos_mapa: Path) -> bool:
        """Determina se os mapas e caches devem ser atualizados.

        Regras (aplicadas nesta ordem):
          1. Algum mapa ausente em disco → True (forçado).
          2. parametro is None or False  → False.
          3. parametro is True           → True.
          4. parametro é int (minutos)   → True se algum ano dos filtros (anos/datas) ainda
             não estiver no mapa de íntegras ou se o mapa mais antigo tiver mais de
             ``parametro`` minutos; False caso contrário.
        """
        for cam in caminhos_mapa:
            if not cam.is_file():
                return True
        if parametro is None or parametro is False:
            return False
        if parametro is True:
            return True
        try:
            minutos = int(parametro)
            if minutos <= 0:
                return False
            if self._anos_fora_do_mapa():
                return True
            mtime = min(cam.stat().st_mtime for cam in caminhos_mapa)
            idade_min = (datetime.now().timestamp() - mtime) / 60
            return idade_min >= minutos
        except (TypeError, ValueError):
            return False

    # ══════════════════════════════════════════════════════════════════════════
    # Métodos utilitários estáticos
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _ler_json(caminho: Path) -> list[dict]:
        """Lê JSON com tratamento de encoding. Retorna lista de dicts."""
        for enc in ('utf-8', 'latin-1'):
            try:
                with open(caminho, encoding=enc) as f:
                    dados = json.load(f)
                return dados if isinstance(dados, list) else [dados]
            except UnicodeDecodeError:
                continue
            except json.JSONDecodeError:
                conteudo = caminho.read_text(encoding='utf-8', errors='replace')
                if 'sem lançamentos' in conteudo.lower():
                    return []
                raise
        return []

    @staticmethod
    def _formatar_valor(v):
        """Normaliza strings estruturadas (campos curtos) e arredonda floats."""
        if isinstance(v, str):
            return v.replace('\n', ' ').replace('\r', ' ').strip()
        if isinstance(v, float):
            return round(v, 3)
        return v

    @staticmethod
    def _normalizar_texto(v) -> str:
        """Normaliza texto longo (ementa, decisão, íntegra): converte \\r em \\n preservando parágrafos."""
        if not v or not isinstance(v, str):
            return v or ''
        # substitui <br> por quebra de linha pois alguns documentos estão com <br> no lugar de \n
        return v.replace('<br>','\n').replace('\r\n', '\n').replace('\r', '\n').strip()

    @staticmethod
    def _imprimir_resumo(df, caminho_saida: Path, col_texto: str = 'integra'):
        """Imprime estatísticas do dataset gerado."""
        sep = '─' * 55
        total = len(df)
        print(sep)
        print(f'  📄  {_caminho_exibicao(caminho_saida)}')
        print(f'      {caminho_saida.stat().st_size / 1024**2:.2f} MB | {len(df.columns)} colunas | {total} registros')
        print(sep)
        if col_texto in df.columns:
            com = df[col_texto].str.len().gt(0).sum()
            print(f'  Com {col_texto:<12}: {com:>6}  ({com/total*100:.1f}%)')
            print(f'  Sem {col_texto:<12}: {total - com:>6}  ({(total-com)/total*100:.1f}%)')
            print(sep)
        if 'data_publicacao_iso' in df.columns:
            df_tmp = df.copy()
            df_tmp['_ano'] = df['data_publicacao_iso'].str[:4]
            print('  📅  Por ano de publicação:')
            for ano, grp in df_tmp.groupby('_ano'):
                ct = grp[col_texto].str.len().gt(0).sum() if col_texto in grp.columns else 0
                lbl = f' | {col_texto}: {ct}'
                print(f'      {ano} → {len(grp):>5} registros{lbl}')
            print(sep)
        if 'siglaClasse' in df.columns:
            top = df['siglaClasse'].value_counts().head(10)
            print('  ⚖️  Top classes:')
            for cls, cnt in top.items():
                print(f'      {str(cls):<35} {cnt:>5}')
            print(sep)
        print('  ✅  Concluído!')

    @staticmethod
    def salvar_dataframe(df: pd.DataFrame, caminho_saida: str | Path):
        """Salva o DataFrame no formato especificado pela extensão do arquivo (.parquet, .feather, .csv)
        e gera automaticamente um arquivo .md com resumo exploratório (EDA) das colunas configuráveis.
        """
        caminho_saida = Path(caminho_saida)
        caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        ext = caminho_saida.suffix.lower()
        
        if ext == '.parquet':
            df.to_parquet(caminho_saida, index=False)
        elif ext == '.feather':
            df.to_feather(caminho_saida)
        elif ext == '.csv':
            df.to_csv(caminho_saida, index=False, encoding='utf-8', sep=';', escapechar='\\')
        else:
            print(f"⚠️  Extensão não reconhecida '{ext}'. Salvando como .parquet por padrão.")
            caminho_saida = caminho_saida.with_suffix('.parquet')
            df.to_parquet(caminho_saida, index=False)
            
        UtilCkanBase.gerar_resumo_eda_md(df, caminho_saida)

    @staticmethod
    def gerar_resumo_eda_md(df: pd.DataFrame, caminho_saida: Path):
        """Gera um arquivo Markdown de resumo (EDA) focado em contagens de dados categóricos."""
        caminho_md = caminho_saida.with_suffix('.md')
        linhas = [
            f"# Resumo EDA: {caminho_saida.name}",
            "",
            f"**Total de Registros:** {len(df)}",
            ""
        ]
        
        colunas_presentes = [c for c in COLUNAS_RESUMO_EDA if c in df.columns]
        if not colunas_presentes:
            linhas.append("Nenhuma coluna configurada para o resumo (EDA) foi encontrada no dataset.")
        else:
            for col in colunas_presentes:
                linhas.append(f"## {col}")
                contagem = df[col].fillna('(vazio)').value_counts()
                total_val = contagem.sum()
                linhas.append("| Valor | Quantidade | Percentual |")
                linhas.append("|---|---|---|")
                for valor, qtd in contagem.items():
                    pct = (qtd / total_val * 100) if total_val > 0 else 0
                    linhas.append(f"| {valor} | {qtd} | {pct:.1f}% |")
                linhas.append("")

        for campo_texto in ['integra', 'ementa']:
            if campo_texto in df.columns:
                tamanhos = df[campo_texto].astype(str).str.len()
                tamanhos = tamanhos[tamanhos > 0]
                if not tamanhos.empty:
                    linhas.append(f"## Distribuição de Tamanho: {campo_texto}")
                    linhas.extend(UtilCkanBase._gerar_histograma_ascii(tamanhos, bins=10))
                    linhas.append("")
                
        caminho_md.write_text("\n".join(linhas), encoding='utf-8')
        print(f"  📝  Resumo EDA gerado em: {_caminho_exibicao(caminho_md)}")

    @staticmethod
    def _gerar_histograma_ascii(serie: pd.Series, bins=10) -> list[str]:
        """Gera um histograma em texto ASCII para uma série numérica."""
        if serie.empty or serie.isna().all():
            return ["(Nenhum dado disponível para histograma)"]
            
        import numpy as np
        counts, edges = np.histogram(serie.dropna(), bins=bins)
        
        if len(counts) == 0 or max(counts) == 0:
            return ["(Nenhum dado disponível para histograma)"]
            
        max_count = max(counts)
        total_count = sum(counts)
        max_bar_len = 30
        
        linhas = [
            "```text",
            f"{'Intervalo (tamanho)':<25} | {'Contagem':<10} | {'%':<6} | Distribuição",
            "-" * 75
        ]
        
        for i in range(bins):
            start = int(edges[i])
            end = int(edges[i+1])
            intervalo = f"[{start:<8} - {end:<8})"
            
            count = counts[i]
            pct = (count / total_count * 100) if total_count > 0 else 0
            pct_str = f"{pct:.1f}%"
            
            bar_len = int((count / max_count) * max_bar_len) if max_count > 0 else 0
            bar = "█" * bar_len
            
            linhas.append(f"{intervalo:<25} | {count:<10} | {pct_str:<6} | {bar}")
            
        linhas.append("```")
        return linhas

    @classmethod
    def _obter_trecho_texto(cls, texto: str, inicio=200, fim=100, quebras=None):
        """Retorna o texto inteiro caso seja menor que inicio+fim ou trecho inicial e final com [..] entre eles.

        Args:
            quebras: se diferente de None, substitui \\n pelo conteúdo de quebras.
        """
        if len(texto) <= inicio + fim:
            res = texto
        else:
            res = texto[:inicio] + ' [..] ' + texto[-fim:]
        return res if quebras is None else res.replace('\n', quebras)

    @classmethod
    def exibir_amostra(cls, df, n: int = 2, titulo: str = 'Amostra'):
        """Exibe até n registros do DataFrame de forma legível."""
        if df is None or df.empty:
            print('⚠️  Nenhum dado disponível.')
            return
        print(f'\n{titulo} ({len(df)} registros totais, exibindo {min(n, len(df))}):')        
        print('═' * 65)
        col_integra = 'integra' if 'integra' in df.columns else None
        col_ementa  = 'ementa'  if 'ementa'  in df.columns else None

        def _texto(v) -> str:
            if v is None:
                return ''
            s = str(v).replace('\r\n', '\n').replace('\r', '\n').strip()
            return s if s not in ('', 'None', 'nan') else ''

        tem_ementa   = df[col_ementa].fillna('').astype(str).str.strip().str.len().gt(0)   if col_ementa  else pd.Series(False, index=df.index)
        tem_integra_ = df[col_integra].fillna('').astype(str).str.strip().str.len().gt(0)  if col_integra else pd.Series(False, index=df.index)

        idx_completos = df.index[tem_ementa & tem_integra_]
        idx_parciais  = df.index[(tem_ementa | tem_integra_) & ~(tem_ementa & tem_integra_)]
        idx_vazios    = df.index[~tem_ementa & ~tem_integra_]

        idx_ordenados = idx_completos.tolist() + idx_parciais.tolist() + idx_vazios.tolist()
        amostra = df.loc[idx_ordenados[:n]]
        for i, row in amostra.iterrows():
            excluir = {'integra', 'ementa', 'decisao'}
            dados = [
                f'  {str(c).ljust(28)}: {v}'
                for c, v in row.items()
                if c not in excluir and str(v) not in ('', '[]', 'None', 'nan')
            ]
            dados.sort()
            [print(d) for d in dados]
            if col_ementa:
                txt = _texto(row.get(col_ementa))
                if txt:
                    print(f'  {"EMENTA:":12}: {cls._obter_trecho_texto(texto=txt, quebras=" // ")}')
            if col_integra:
                txt = _texto(row.get(col_integra))
                if txt:
                    print(f'  {"ÍNTEGRA:":12}: {cls._obter_trecho_texto(texto=txt, quebras=" // ")}')
            print('─' * 65)


# ══════════════════════════════════════════════════════════════════════════════
# UtilCkan — foco nos espelhos de acórdão (com opção de trazer íntegras)
# ══════════════════════════════════════════════════════════════════════════════

class UtilCkan(UtilCkanBase):
    """Acesso ao Portal de Dados Abertos do STJ — foco nos espelhos de acórdão.

    Herda de UtilCkanBase a infraestrutura de filtros, cache, download e
    mapa de íntegras. Adiciona:
      - Mapa de espelhos.
      - Cruzamento espelho × íntegra.
      - Geração de datasets combinados.

    Filtros configurados no construtor são aplicados automaticamente
    nos métodos de alto nível.
    """

    def __init__(
        self,
        anos:    Optional[set[str]]    = None,
        datas:   Optional[set]         = None,
        classes: Optional[set[str]]    = None,
        orgaos:  Optional[list[str]]    = None,
        documentos: Optional[set] = None,
        processos: Optional[set[str]] = None,
        colunas: Optional[list[str]] = None,
        tipos_decisao: list[str] | set[str] | str | None = None,
        download_dir: Path              = Path('downloads_stj'),
        base_url:     str               = CKAN_BASE_URL,
        timeout:      int               = 600,
        atualizar_cache_e_mapas: bool | int | None = True,
    ):
        """Inicializa o utilitário CKAN para espelhos.

        Args:
            anos: Anos de interesse (ex: {'2023', '2024'}).
            datas: Datas de publicação específicas (ex: {'2023-06-01', '15/06/2023'}).
            classes: Classes de processos (ex: {'AREsp', 'REsp'}).
            orgaos: Siglas dos órgãos (ex: ['T1', 'T2']). None = todos.
            processos: Processos ou números de registro (ex: {'AREsp 2340841', '202301154530'}).
                A classe pode ser a principal ('AREsp 2340841') ou a completa do espelho
                ('AgInt no AREsp 2340841').
            documentos: Sequências de documentos (ex: {123456}).
            colunas: Colunas a serem extraídas dos espelhos. None = padrão.
            tipos_decisao: Tipo de decisão ('acordao' ou 'decisao').
            download_dir: Diretório raiz para cache.
            base_url: URL base do CKAN.
            timeout: Timeout HTTP em segundos.
            atualizar_cache_e_mapas: Controla atualização de cache e mapas.
        """
        super().__init__(
            anos=anos, datas=datas, classes=classes,
            documentos=documentos, processos=processos, tipos_decisao=tipos_decisao,
            download_dir=download_dir, base_url=base_url, timeout=timeout,
            atualizar_cache_e_mapas=atualizar_cache_e_mapas
        )

        self.colunas = colunas or COLUNAS_ESPELHO_PADRAO
        self.orgaos = self._validar_orgaos(orgaos)

        self.espelhos_dir = self.download_dir / 'espelhos'
        self.espelhos_dir.mkdir(parents=True, exist_ok=True)

        # ── Mapa de espelhos ──
        self._caminho_mapa_espelhos = self.download_dir / 'mapa_espelhos.json'
        self._mapa_espelhos: dict[str, dict] = {}   # id_mapa → registro
        self._arquivos_espelhos: dict[str, dict] = {}   # JSON já varrido → tamanho e data

        # Carrega mapas existentes do disco
        self._carregar_mapas()

        # Determina a necessidade de atualização com base no parâmetro e na idade dos mapas
        self.atualizar_cache_e_mapas = self._resolver_atualizacao(atualizar_cache_e_mapas)

        if self.atualizar_cache_e_mapas:
            # Baixa metadados e espelhos (se permitido) e indexa os dois mapas.
            # Os ZIPs das íntegras só são baixados quando os textos forem pedidos.
            self.atualizar_mapas()
        else:
            # Sem rede: indexa só os arquivos locais que ainda não estão nos mapas
            self._atualizar_mapa_integras(baixar=False)
            self._atualizar_mapa_espelhos(avisar_sem_novos=False)

    def _validar_orgaos(self, orgaos: Optional[list[str]]) -> list[tuple[str, str]]:
        """Valida e retorna os datasets dos órgãos."""
        if orgaos:
            siglas = {s.upper() for s in orgaos}
            validos = [(s, d) for s, d in DATASETS_ESPELHOS_PADRAO if s in siglas]
            nao_encontrados = siglas - {s for s, _ in validos}
            if nao_encontrados:
                print(f'  ⚠️  Órgãos não reconhecidos: {nao_encontrados}')
            return validos
        return DATASETS_ESPELHOS_PADRAO

    def _resolver_atualizacao(self, parametro) -> bool:
        """Determina se os mapas e caches devem ser atualizados (espelhos + íntegras)."""
        return self._resolver_atualizacao_para_mapas(
            parametro,
            self._caminho_mapa_espelhos,
            self._caminho_mapa_integras,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Mapa de espelhos — construção e consulta
    # ══════════════════════════════════════════════════════════════════════════

    # Versão 2: registros com 'processo' e 'numero_processo' (filtro por 'classe número').
    # Versão 3: órgão lido do conteúdo (nomeOrgaoJulgador) e lista dos arquivos já varridos.
    VERSAO_MAPA_ESPELHOS = 3

    def _carregar_mapas(self):
        """Carrega mapas de espelhos e íntegras do disco, se existirem.

        Um mapa de espelhos de versão anterior é reindexado a partir dos JSONs já em
        cache (sem acesso à rede).
        """
        reindexar = False
        if self._caminho_mapa_espelhos.is_file():
            dados = json.loads(self._caminho_mapa_espelhos.read_text('utf-8'))
            if dados.get('versao', 1) < self.VERSAO_MAPA_ESPELHOS:
                print('  🔄  Mapa de espelhos em formato anterior: reindexando a partir dos JSONs locais...')
                reindexar = True
            else:
                self._mapa_espelhos = dados.get('mapa', {})
                self._arquivos_espelhos = dados.get('arquivos', {})
                for dup in dados.get('duplicados', []):
                    self._adicionar_duplicado(dup)
                print(f'  📋  Mapa espelhos carregado: {len(self._mapa_espelhos)} registros')
                if not (self.download_dir / 'mapa_espelhos_duplicados.json').exists():
                    self.exportar_duplicados()
        self._carregar_mapa_integras()
        if reindexar:
            self._atualizar_mapa_espelhos()

    def _salvar_mapa_espelhos(self):
        """Persiste mapa de espelhos no disco."""
        dups = [d for lst in self.duplicados.values() for d in lst if d.get('origem') == 'espelho']
        payload = {
            'versao': self.VERSAO_MAPA_ESPELHOS,
            'atualizado_em': datetime.now().isoformat(),
            'total': len(self._mapa_espelhos),
            'arquivos': self._arquivos_espelhos,
            'duplicados': dups,
            'mapa': self._mapa_espelhos,
        }
        self._caminho_mapa_espelhos.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8'
        )
        if dups:
            caminho_dups = self._caminho_mapa_espelhos.with_name(self._caminho_mapa_espelhos.stem + '_duplicados.json')
            caminho_dups.write_text(json.dumps(dups, ensure_ascii=False, indent=2), encoding='utf-8')

    def atualizar_mapas(self, forcar: bool = False):
        """Atualiza os dois mapas (espelhos + íntegras).

        Baixa os metadados das íntegras e os JSONs de espelhos que faltarem (se o download
        estiver permitido) e indexa os arquivos ainda não indexados.
        Se `forcar=True`, reconstrói ambos os mapas do zero.
        """
        if forcar:
            self._mapa_espelhos = {}
            self._arquivos_espelhos = {}
            self._mapa_integras = {}
            self.duplicados = {}
        self._atualizar_mapa_integras()
        if self._param_cache:
            self.baixar_espelhos()
        self._atualizar_mapa_espelhos()
        n_dups = sum(len(v) for v in self.duplicados.values())
        if n_dups:
            print(f'  ⚠️  {n_dups} duplicata(s) detectada(s) em {len(self.duplicados)} id_mapa(s). '
                  f'Use ckan.obter_duplicados() para analisar.')

    def _atualizar_mapa_espelhos(self, avisar_sem_novos: bool = True):
        """Indexa os JSONs de espelhos em cache ainda não varridos (ou alterados desde a varredura).

        Cada arquivo varrido fica registrado no mapa com tamanho e data, mesmo quando não acrescenta
        registros (mês sem lançamentos, ou arquivo publicado com o conteúdo de outro órgão).
        O órgão de cada registro vem do campo nomeOrgaoJulgador; o prefixo do arquivo só é usado
        quando o campo falta ou não é reconhecido.
        """
        from tqdm.auto import tqdm

        def assinatura(arq: Path) -> dict:
            st = arq.stat()
            return {'tamanho': st.st_size, 'modificado': int(st.st_mtime)}

        jsons = sorted(self.espelhos_dir.glob('*.json'))
        novos = [j for j in jsons if self._arquivos_espelhos.get(j.name) != assinatura(j)]

        if not novos:
            if avisar_sem_novos:
                print(f'  📋  Mapa espelhos já atualizado ({len(self._mapa_espelhos)} registros)')
            return

        print(f'  🔄  Indexando {len(novos)} arquivo(s) de espelhos...')
        inseridos = 0
        outro_orgao = {}   # arquivo → nomes de órgão diferentes do prefixo do arquivo
        for arq in tqdm(novos, desc='Indexando espelhos'):
            orgao_arquivo = arq.stem.split('_')[0] if '_' in arq.stem else ''
            try:
                itens_json = self._ler_json(arq)
            except Exception as e:
                print(f'  ⚠️  Erro ao indexar {arq.name}: {e}')
                continue
            self._arquivos_espelhos[arq.name] = assinatura(arq)
            vistos = set()   # id_mapa já lidos neste arquivo, nesta varredura
            for item in itens_json:
                num_reg = str(item.get('numeroRegistro') or '').strip()
                data_pub_raw = str(item.get('dataPublicacao') or '')
                tipo_decisao = str(item.get('tipoDeDecisao') or '').strip()
                data_pub = _extrair_data_pub_espelho(data_pub_raw)

                if not num_reg or not data_pub or not tipo_decisao:
                    continue

                id_mapa = _gerar_id_mapa(num_reg, data_pub, tipo_decisao)
                orgao = _sigla_orgao(item.get('nomeOrgaoJulgador')) or orgao_arquivo
                if orgao != orgao_arquivo:
                    nomes = outro_orgao.setdefault(arq.name, {})
                    nomes[item.get('nomeOrgaoJulgador')] = nomes.get(item.get('nomeOrgaoJulgador'), 0) + 1
                id_espelho = str(item.get('id') or '').strip()
                sigla_classe = str(item.get('siglaClasse') or '').strip()
                numero_processo = str(item.get('numeroProcesso') or '').strip()

                registro = {
                    'id_mapa':          id_mapa,
                    'numero_registro':  num_reg,
                    'data_publicacao':  data_pub,
                    'tipo_decisao':     tipo_decisao,
                    'id_espelho':       id_espelho,
                    'orgao':            orgao,
                    'sigla_classe':     sigla_classe,
                    'numero_processo':  numero_processo,
                    'processo':         _processo_espelho(sigla_classe, numero_processo),
                    'arquivo_espelho':  arq.name,
                }

                existente = self._mapa_espelhos.get(id_mapa)
                if existente is None:
                    self._mapa_espelhos[id_mapa] = registro
                    inseridos += 1
                elif existente.get('arquivo_espelho') == arq.name and id_mapa not in vistos:
                    self._mapa_espelhos[id_mapa] = registro   # arquivo republicado: nova versão do registro
                else:
                    self._registrar_duplicado(id_mapa, registro, existente, 'espelho')
                vistos.add(id_mapa)

        for nome, nomes in outro_orgao.items():
            descricao = ', '.join(f'{n} {o}' for o, n in nomes.items())
            print(f'  ⚠️  {nome}: espelhos de outro órgão ({descricao}); o mapa usa o órgão do conteúdo')
        print(f'  ✅  Mapa espelhos: +{inseridos} novos → {len(self._mapa_espelhos)} total')
        self._salvar_mapa_espelhos()

    # ══════════════════════════════════════════════════════════════════════════
    # Consultas com base nos mapas (espelho como mapa principal)
    # ══════════════════════════════════════════════════════════════════════════

    def consultar_mapa(self, filtros: Optional[dict] = None) -> list[dict]:
        """Retorna registros do mapa de espelhos que satisfazem os filtros configurados.

        Combina os filtros do construtor (anos, datas, orgaos, classes, tipos_decisao,
        processos, documentos) com filtros adicionais opcionais passados como dict.
        """
        resultados = []
        orgaos_siglas = {s for s, _ in self.orgaos}
        todas_siglas  = {s for s, _ in DATASETS_ESPELHOS_PADRAO}
        filtrar_orgao = orgaos_siglas != todas_siglas

        for id_mapa, reg in self._mapa_espelhos.items():
            if not self._passou_filtro_ano(reg.get('data_publicacao', '')):
                continue
            if not self._passou_filtro_data(reg.get('data_publicacao', '')):
                continue
            if filtrar_orgao and reg.get('orgao', '') not in orgaos_siglas:
                continue
            if not self._passou_filtro_classe(reg.get('sigla_classe', '')):
                continue
            if not self._passou_filtro_tipo_decisao(reg.get('tipo_decisao', '')):
                continue
            # Processo pela classe principal ('AREsp 2340841') ou pela completa ('AgInt no AREsp 2340841')
            processos = [reg.get('processo', '')]
            if reg.get('numero_processo') and reg.get('sigla_classe'):
                processos.append(f"{reg['sigla_classe']} {reg['numero_processo']}")
            if not self._passou_filtros_identificadores(id_mapa, reg, reg.get('seq_documento'), processos):
                continue
            if not self._passou_filtros_adicionais(reg, filtros):
                continue
            resultados.append(reg)
        return resultados

    def _itens_com_integra(self) -> list[dict]:
        return [c for c in self.cruzar_espelhos_integras() if c.get('tem_integra')]

    def cruzar_espelhos_integras(self) -> list[dict]:
        """Cruza mapa de espelhos com mapa de íntegras pelo id_mapa.

        Retorna lista de dicts com dados combinados (espelho + íntegra),
        já aplicando todos os filtros configurados na classe.
        """
        espelhos_filtrados = self.consultar_mapa()
        resultado = []
        for reg_espelho in espelhos_filtrados:
            id_mapa = reg_espelho['id_mapa']
            reg_integra = self._mapa_integras.get(id_mapa, {})
            combinado = {**reg_espelho}
            if reg_integra:
                combinado['seq_documento']   = reg_integra.get('seq_documento')
                combinado['arquivo_integra'] = reg_integra.get('arquivo_integra', '')
                combinado['arquivo_txt']     = reg_integra.get('arquivo_txt', '')
                combinado['tem_integra']     = True
            else:
                combinado['seq_documento']   = None
                combinado['arquivo_integra'] = ''
                combinado['arquivo_txt']     = ''
                combinado['tem_integra']     = False
            resultado.append(combinado)
        return resultado

    # ══════════════════════════════════════════════════════════════════════════
    # Métodos de alto nível
    # ══════════════════════════════════════════════════════════════════════════

    def obter_integras(self) -> dict[str, str]:
        """Obtém íntegras indexadas por id_mapa, usando o cruzamento dos mapas.

        Retorna dict: id_mapa → texto integral.
        """
        itens = self._itens_com_integra()
        if not itens:
            print('⚠️  Nenhum item com íntegra encontrado nos mapas.')
            return {}

        integras = self._extrair_integras_de_itens(itens)
        print(f'Íntegras extraídas: {len(integras)} / {len(itens)}')
        return integras

    def obter_espelhos(self) -> dict[str, dict]:
        """Obtém dados completos dos espelhos, indexados por id_mapa.

        Aplica os filtros configurados, lê os JSONs necessários e retorna
        dict: id_mapa → {campos do espelho}.
        """
        items_filtrados = self.consultar_mapa()
        if not items_filtrados:
            print('⚠️  Nenhum espelho encontrado com os filtros informados.')
            return {}

        from tqdm.auto import tqdm
        espelhos: dict[str, dict] = {}

        por_arquivo: dict[str, list[dict]] = {}
        for item in items_filtrados:
            arq = item.get('arquivo_espelho', '')
            if arq:
                por_arquivo.setdefault(arq, []).append(item)

        ids_alvo = {item['id_mapa'] for item in items_filtrados}

        for nome_arq, itens_arq in tqdm(por_arquivo.items(), desc='Lendo espelhos'):
            caminho = self.espelhos_dir / nome_arq
            if not caminho.is_file():
                continue

            ids_neste_arquivo = {it['id_mapa'] for it in itens_arq}
            for item_json in self._ler_json(caminho):
                num_reg = str(item_json.get('numeroRegistro') or '').strip()
                data_pub = _extrair_data_pub_espelho(str(item_json.get('dataPublicacao') or ''))
                tipo = str(item_json.get('tipoDeDecisao') or '').strip()
                if not num_reg or not data_pub or not tipo:
                    continue
                id_mapa = _gerar_id_mapa(num_reg, data_pub, tipo)
                if id_mapa not in ids_neste_arquivo:
                    continue

                reg = {c: self._formatar_valor(item_json.get(c)) for c in self.colunas}
                reg['id_mapa'] = id_mapa
                espelhos[id_mapa] = reg

        print(f'Espelhos extraídos: {len(espelhos)} / {len(ids_alvo)}')
        return espelhos

    def gerar_dataset_espelhos(
        self,
        caminho_saida: Optional[str | Path] = None,
        incluir_integras: bool = False,
        incluir_ementas: bool = True,
        incluir_decisoes: bool = True,
    ):
        """Gera um DataFrame com espelhos + opcionalmente íntegras, usando os mapas.

        Aplica automaticamente os filtros configurados no construtor.
        Retorna o DataFrame gerado. Se caminho_saida for fornecido, salva o parquet.
        """
        from tqdm.auto import tqdm

        if caminho_saida:
            caminho_saida = Path(caminho_saida)
            caminho_saida.parent.mkdir(parents=True, exist_ok=True)

        # ── 1. Cruzar mapas e obter espelhos ──────────────────────────────────
        cruzados = self.cruzar_espelhos_integras()
        if not cruzados:
            print('⚠️  Nenhum registro encontrado com os filtros informados.')
            return None

        print(f'Registros cruzados (espelho × íntegra): {len(cruzados)}')

        por_arquivo: dict[str, list[dict]] = {}
        for item in cruzados:
            arq = item.get('arquivo_espelho', '')
            if arq:
                por_arquivo.setdefault(arq, []).append(item)

        registros: list[dict] = []
        ids_alvo = {c['id_mapa'] for c in cruzados}

        for nome_arq, itens in tqdm(por_arquivo.items(), desc='Espelhos'):
            caminho = self.espelhos_dir / nome_arq
            if not caminho.is_file():
                continue
            ids_neste = {it['id_mapa'] for it in itens}
            cruzados_map = {it['id_mapa']: it for it in itens}

            for item_json in self._ler_json(caminho):
                num_reg = str(item_json.get('numeroRegistro') or '').strip()
                data_pub_raw = str(item_json.get('dataPublicacao') or '')
                data_pub = _extrair_data_pub_espelho(data_pub_raw)
                tipo = str(item_json.get('tipoDeDecisao') or '').strip()
                if not num_reg or not data_pub or not tipo:
                    continue
                id_mapa = _gerar_id_mapa(num_reg, data_pub, tipo)
                if id_mapa not in ids_neste:
                    continue

                reg = {c: self._formatar_valor(item_json.get(c)) for c in self.colunas}
                if incluir_ementas:
                    reg['ementa'] = self._normalizar_texto(item_json.get('ementa'))
                if incluir_decisoes:
                    reg['decisao'] = self._normalizar_texto(item_json.get('decisao'))

                cruzado = cruzados_map[id_mapa]
                reg['id_mapa']                = id_mapa
                reg['processo']               = cruzado.get('processo', '')
                reg['orgao']                  = cruzado.get('orgao', '')
                reg['data_publicacao_iso']     = data_pub
                reg['seq_documento_acordao']   = cruzado.get('seq_documento')
                reg['tem_integra']            = cruzado.get('tem_integra', False)
                registros.append(reg)

        print(f'\nRegistros extraídos: {len(registros)}')
        if not registros:
            print('⚠️  Nenhum registro extraído.')
            return None

        df = pd.DataFrame(registros)
        df = df.drop_duplicates(subset=['id_mapa']).reset_index(drop=True)
        # Espelhos sem íntegra não têm seq_documento: Int64 evita que a coluna vire float
        df['seq_documento_acordao'] = pd.to_numeric(df['seq_documento_acordao'], errors='coerce').astype('Int64')

        # ── 2. Íntegras (opcional) ────────────────────────────────────────────
        if incluir_integras:
            integras = self.obter_integras()
            df['integra'] = df['id_mapa'].map(integras).fillna('')

        # ── 3. Salvamento e resumo ────────────────────────────────────────────
        if caminho_saida:
            self.salvar_dataframe(df, caminho_saida)
            self._imprimir_resumo(df, caminho_saida, col_texto='integra')
        return df

    # ══════════════════════════════════════════════════════════════════════════
    # Listagem e download — espelhos
    # ══════════════════════════════════════════════════════════════════════════

    def listar_recursos_espelhos(
        self,
        datasets: Optional[list[tuple[str, str]]] = None,
        anos: Optional[set[str]] = None,
    ) -> list[dict]:
        """Lista recursos JSON de espelhos por órgão julgador.

        Args:
            datasets: Pares (sigla, dataset_id). None = órgãos do construtor.
            anos: Anos do nome do arquivo (mês de inclusão, não de publicação).
                None = todos. O filtro de anos do construtor não é usado aqui porque
                espelhos publicados em um ano podem estar em arquivos do ano seguinte.
        """
        ds   = datasets or self.orgaos
        anos = {str(a) for a in anos} if anos else None
        recursos: list[dict] = []
        for orgao, dataset_id in ds:
            try:
                for r in self._listar_recursos(dataset_id):
                    nome = r.get('name', '')
                    fmt  = r.get('format', '').upper()
                    if not (nome.lower().endswith('.json') or fmt == 'JSON'):
                        continue
                    if anos:
                        m = re.match(r'^(\d{4})\d{4}\.json$', nome, re.IGNORECASE)
                        if not m or m.group(1) not in anos:
                            continue
                    recursos.append({
                        'orgao'        : orgao,
                        'name'         : f'{orgao}_{nome}',
                        'url'          : r['url'],
                        'resource_id'  : r.get('id', ''),
                        'size'         : r.get('size'),
                        'last_modified': r.get('last_modified') or r.get('metadata_modified'),
                    })
            except Exception as e:
                print(f'  ⚠️  Erro ao listar espelhos de {orgao}: {e}')
        return recursos

    def baixar_espelhos(self):
        """Baixa os espelhos dos órgãos selecionados (todos os meses; ver listar_recursos_espelhos)."""
        from tqdm.auto import tqdm
        recursos = self.listar_recursos_espelhos()
        print(f'Conferindo {len(recursos)} arquivo(s) de espelhos...')
        for r in tqdm(recursos, desc='Espelhos'):
            try:
                self._baixar(r['url'], r['name'], self.espelhos_dir, self._param_cache,
                             size=r.get('size'), last_modified=r.get('last_modified'))
            except Exception as e:
                print(f'  ⚠️  {r["name"]}: {e}')

    def baixar_espelho(self, recurso: dict) -> Path:
        """Baixa um recurso de espelho para o cache."""
        return self._baixar(recurso['url'], recurso['name'],
                            self.espelhos_dir, self._param_cache)

    # ══════════════════════════════════════════════════════════════════════════
    # Métricas (específicas para espelhos)
    # ══════════════════════════════════════════════════════════════════════════

    def exibir_metricas(self, df, caminho_saida=None):
        """Exibe métricas abrangentes do DataFrame resultante da extração.

        Args:
            df: DataFrame retornado por gerar_dataset_espelhos.
            caminho_saida: caminho do parquet salvo (opcional, exibe info de arquivo).
        """
        sep   = '─' * 55
        total = len(df)

        if caminho_saida:
            p = Path(caminho_saida)
            print(sep)
            print('  ✅  ARQUIVO GERADO')
            print(sep)
            print(f'  Arquivo   : {p}')
            if p.exists():
                print(f'  Tamanho   : {p.stat().st_size / 1024**2:.2f} MB')
            print(f'  Colunas   : {len(df.columns)}  →  {df.columns.tolist()}')

        com_integra  = df['integra'].str.len().gt(0).sum() if 'integra' in df.columns else 0
        sem_integra  = total - com_integra
        com_espelho  = df['id_mapa'].notna().sum() if 'id_mapa' in df.columns else total
        sem_espelho  = total - com_espelho
        dups         = self.obter_duplicados(df)
        n_dups_ids   = len(dups)
        n_dups_total = sum(len(v) for v in dups.values())

        print(sep)
        print('  📊  COBERTURA DOS DADOS')
        print(sep)
        print(f'  Total de registros        : {total:>6}')
        print(f'  Com texto da íntegra      : {com_integra:>6}  ({com_integra/total*100:.1f}%)')
        print(f'  Sem texto da íntegra      : {sem_integra:>6}  ({sem_integra/total*100:.1f}%)')
        print(f'  Com dados de espelho      : {com_espelho:>6}  ({com_espelho/total*100:.1f}%)')
        print(f'  Sem dados de espelho      : {sem_espelho:>6}  ({sem_espelho/total*100:.1f}%)')
        if n_dups_ids:
            print(f'  ⚠️  IDs com duplicatas    : {n_dups_ids:>6}  ({n_dups_total} ocorrência(s) — use ckan.obter_duplicados())')

        tamanhos = (
            df.loc[df['integra'].str.len() > 0, 'integra'].str.len()
            if 'integra' in df.columns
            else pd.Series(dtype=int)
        )
        print(sep)
        print('  📏  TAMANHO DOS TEXTOS INTEGRAIS (chars)')
        print(sep)
        if not tamanhos.empty:
            print(f'  Média                     : {tamanhos.mean():>10.0f}')
            print(f'  Mediana                   : {tamanhos.median():>10.0f}')
            print(f'  Mínimo                    : {tamanhos.min():>10.0f}')
            print(f'  Máximo                    : {tamanhos.max():>10.0f}')
            print(f'  Total de caracteres       : {tamanhos.sum():>10,.0f}')
        else:
            print('  (nenhum texto disponível)')

        data_col = next(
            (c for c in ('data_publicacao_iso', 'publicacao', 'ano') if c in df.columns),
            None,
        )
        if data_col:
            print(sep)
            print('  📅  REGISTROS POR ANO DE PUBLICAÇÃO')
            print(sep)
            tmp = df.copy()
            tmp['_ano'] = df[data_col].astype(str).str[:4]
            agr = tmp.groupby('_ano').agg(
                total=('_ano', 'count'),
                com_integra=('integra', lambda x: x.str.len().gt(0).sum())
                if 'integra' in df.columns
                else ('_ano', lambda x: 0),
            ).sort_index()
            for ano, row in agr.iterrows():
                pct = row['com_integra'] / row['total'] * 100 if row['total'] else 0
                print(f'  {ano}  →  {row["total"]:>5} registros | texto: {row["com_integra"]:>5} ({pct:.0f}%)')

        org_col = next(
            (c for c in ('nomeOrgaoJulgador', 'orgao') if c in df.columns),
            None,
        )
        if org_col:
            print(sep)
            print('  ⚖️   REGISTROS POR ÓRGÃO JULGADOR (top 10)')
            print(sep)
            por_orgao = (
                df[org_col]
                .fillna('(não informado)')
                .value_counts()
                .head(10)
            )
            for org, cnt in por_orgao.items():
                print(f'  {str(org):<35} : {cnt:>5}')

        print(sep)
        print('  ✅  Processamento concluído!')
        print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# UtilCkanIntegra — foco exclusivo nas íntegras e metadados
# ══════════════════════════════════════════════════════════════════════════════

class UtilCkanIntegra(UtilCkanBase):
    """Acesso ao Portal de Dados Abertos do STJ — foco exclusivo nas íntegras.

    Herda de UtilCkanBase a infraestrutura de filtros, cache, download e
    mapa de íntegras. Trabalha apenas com o dataset de íntegras e seus
    metadados, sem dependência dos espelhos.

    Como usar:
        integra = UtilCkanIntegra(
            anos = {'2024'},
            processos = {'202302829818'},
        )
        df = integra.gerar_dataset_integras('saidas/integras.parquet')

        # Ou obter dict de íntegras:
        textos = integra.obter_integras()  # dict: id_mapa → texto
    """

    def __init__(
        self,
        anos:    Optional[set[str]]    = None,
        datas:   Optional[set]         = None,
        classes: Optional[set[str]]    = None,
        documentos: Optional[set] = None,
        processos: Optional[set[str]] = None,
        tipos_decisao: list[str] | set[str] | str | None = None,
        download_dir: Path              = Path('downloads_stj'),
        base_url:     str               = CKAN_BASE_URL,
        timeout:      int               = 600,
        atualizar_cache_e_mapas: bool | int | None = True,
    ):
        """Inicializa o utilitário CKAN para íntegras.

        Args:
            anos: Anos de interesse (ex: {'2023', '2024'}).
            datas: Datas de publicação específicas (ex: {'2023-06-01', '15/06/2023'}).
            classes: Classes de processos (ex: {'AREsp', 'REsp'}).
            processos: Processos ('REsp 2045705') ou números de registro. Aceita strings ou tuplas.
            documentos: Sequências de documentos (ex: {123456}).
            tipos_decisao: Tipo de decisão ('acordao' ou 'decisao').
            download_dir: Diretório raiz para cache.
            base_url: URL base do CKAN.
            timeout: Timeout HTTP em segundos.
            atualizar_cache_e_mapas: Controla atualização de cache e mapas.
        """
        super().__init__(
            anos=anos, datas=datas, classes=classes,
            documentos=documentos, processos=processos, tipos_decisao=tipos_decisao, download_dir=download_dir,
            base_url=base_url, timeout=timeout,
            atualizar_cache_e_mapas=atualizar_cache_e_mapas,
        )

        # Carrega mapa de íntegras do disco
        self._carregar_mapa_integras()

        # Determina a necessidade de atualização
        self.atualizar_cache_e_mapas = self._resolver_atualizacao(atualizar_cache_e_mapas)

        if self.atualizar_cache_e_mapas:
            # Baixa os metadados e atualiza o mapa. Os ZIPs só são baixados
            # quando os textos forem pedidos, e apenas os que contêm os documentos filtrados.
            self.atualizar_mapas()
        else:
            # Sem rede: indexa só os metadados locais que ainda não estão no mapa
            self._atualizar_mapa_integras(baixar=False)

    def _resolver_atualizacao(self, parametro) -> bool:
        """Determina se o mapa de íntegras deve ser atualizado."""
        return self._resolver_atualizacao_para_mapas(
            parametro,
            self._caminho_mapa_integras,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Mapas
    # ══════════════════════════════════════════════════════════════════════════

    def atualizar_mapas(self, forcar: bool = False):
        """Atualiza o mapa de íntegras.

        Por padrão, processa apenas arquivos que ainda não foram indexados.
        Se `forcar=True`, reconstrói o mapa do zero.
        """
        if forcar:
            self._mapa_integras = {}
            self.duplicados = {}
        self._atualizar_mapa_integras()
        n_dups = sum(len(v) for v in self.duplicados.values())
        if n_dups:
            print(f'  ⚠️  {n_dups} duplicata(s) detectada(s) em {len(self.duplicados)} id_mapa(s). '
                  f'Use integra.obter_duplicados() para analisar.')

    # ══════════════════════════════════════════════════════════════════════════
    # Consultas com base no mapa de íntegras
    # ══════════════════════════════════════════════════════════════════════════

    def consultar_mapa(self, filtros: Optional[dict] = None) -> list[dict]:
        """Retorna registros do mapa de íntegras que satisfazem os filtros configurados.

        Combina os filtros do construtor (anos, datas, classes, tipos_decisao, processos,
        documentos) com filtros adicionais opcionais passados como dict.
        """
        resultados = []
        for id_mapa, reg in self._mapa_integras.items():
            if not self._passou_filtro_ano(reg.get('data_publicacao', '')):
                continue
            if not self._passou_filtro_data(reg.get('data_publicacao', '')):
                continue
            if not self._passou_filtro_classe(reg.get('processo', '')):
                continue
            if not self._passou_filtro_tipo_decisao(reg.get('tipo_decisao', '')):
                continue
            if not self._passou_filtros_identificadores(id_mapa, reg, reg.get('seq_documento'), [reg.get('processo', '')]):
                continue
            if not self._passou_filtros_adicionais(reg, filtros):
                continue
            resultados.append(reg)
        return resultados

    def _itens_com_integra(self) -> list[dict]:
        return [i for i in self.consultar_mapa() if i.get('arquivo_integra')]

    # ══════════════════════════════════════════════════════════════════════════
    # Métodos de alto nível
    # ══════════════════════════════════════════════════════════════════════════

    def obter_integras(self) -> dict[str, str]:
        """Obtém textos integrais indexados por id_mapa.

        Aplica os filtros configurados no construtor e retorna
        dict: id_mapa → texto integral.
        """
        itens_com_zip = self._itens_com_integra()
        if not itens_com_zip:
            print('⚠️  Nenhum item com íntegra encontrado no mapa.')
            return {}

        integras = self._extrair_integras_de_itens(itens_com_zip)
        print(f'Íntegras extraídas: {len(integras)} / {len(itens_com_zip)}')
        return integras

    def gerar_dataset_integras(
        self,
        caminho_saida: Optional[str | Path] = None,
        incluir_texto: bool = True,
    ):
        """Gera um DataFrame com metadados de íntegras + opcionalmente textos.

        Aplica automaticamente os filtros configurados no construtor.
        Retorna o DataFrame gerado. Se caminho_saida for fornecido, salva o parquet.

        Args:
            caminho_saida: Caminho para salvar o parquet. None = não salva.
            incluir_texto: Se True, extrai e inclui o texto integral dos ZIPs.
        """
        if caminho_saida:
            caminho_saida = Path(caminho_saida)
            caminho_saida.parent.mkdir(parents=True, exist_ok=True)

        # ── 1. Consultar mapa de íntegras ────────────────────────────────────
        itens = self.consultar_mapa()
        if not itens:
            print('⚠️  Nenhum registro encontrado com os filtros informados.')
            return None

        print(f'Registros no mapa de íntegras: {len(itens)}')

        # ── 2. Montar DataFrame base com metadados ───────────────────────────
        registros: list[dict] = []
        for item in itens:
            reg = {
                'id_mapa':             item.get('id_mapa', ''),
                'numero_registro':     item.get('numero_registro', ''),
                'data_publicacao':     item.get('data_publicacao', ''),
                'data_publicacao_iso': item.get('data_publicacao', ''),
                'tipo_decisao':        item.get('tipo_decisao', ''),
                'seq_documento':       item.get('seq_documento'),
                'processo':            item.get('processo', ''),
                'ministro':            item.get('ministro', ''),
                'arquivo_integra':     item.get('arquivo_integra', ''),
                'arquivo_metadados':   item.get('arquivo_metadados', ''),
            }
            registros.append(reg)

        df = pd.DataFrame(registros)
        df = df.drop_duplicates(subset=['id_mapa']).reset_index(drop=True)
        df['seq_documento'] = pd.to_numeric(df['seq_documento'], errors='coerce').astype('Int64')
        print(f'Registros únicos: {len(df)}')

        # ── 3. Textos integrais (opcional) ────────────────────────────────────
        if incluir_texto:
            integras = self.obter_integras()
            df['integra'] = df['id_mapa'].map(integras).fillna('')
            com = df['integra'].str.len().gt(0).sum()
            print(f'Com texto da íntegra: {com} / {len(df)}')

        # ── 4. Salvamento e resumo ────────────────────────────────────────────
        if caminho_saida:
            self.salvar_dataframe(df, caminho_saida)
            self._imprimir_resumo(df, caminho_saida, col_texto='integra')
        return df

    def exibir_metricas(self, df, caminho_saida=None):
        """Exibe métricas abrangentes do DataFrame de íntegras.

        Args:
            df: DataFrame retornado por gerar_dataset_integras.
            caminho_saida: caminho do parquet salvo (opcional).
        """
        sep   = '─' * 55
        total = len(df)

        if caminho_saida:
            p = Path(caminho_saida)
            print(sep)
            print('  ✅  ARQUIVO GERADO')
            print(sep)
            print(f'  Arquivo   : {p}')
            if p.exists():
                print(f'  Tamanho   : {p.stat().st_size / 1024**2:.2f} MB')
            print(f'  Colunas   : {len(df.columns)}  →  {df.columns.tolist()}')

        com_integra  = df['integra'].str.len().gt(0).sum() if 'integra' in df.columns else 0
        sem_integra  = total - com_integra
        dups         = self.obter_duplicados(df)
        n_dups_ids   = len(dups)
        n_dups_total = sum(len(v) for v in dups.values())

        print(sep)
        print('  📊  COBERTURA DOS DADOS')
        print(sep)
        print(f'  Total de registros        : {total:>6}')
        print(f'  Com texto da íntegra      : {com_integra:>6}  ({com_integra/total*100:.1f}%)')
        print(f'  Sem texto da íntegra      : {sem_integra:>6}  ({sem_integra/total*100:.1f}%)')
        if n_dups_ids:
            print(f'  ⚠️  IDs com duplicatas    : {n_dups_ids:>6}  ({n_dups_total} ocorrência(s) — use integra.obter_duplicados())')

        tamanhos = (
            df.loc[df['integra'].str.len() > 0, 'integra'].str.len()
            if 'integra' in df.columns
            else pd.Series(dtype=int)
        )
        print(sep)
        print('  📏  TAMANHO DOS TEXTOS INTEGRAIS (chars)')
        print(sep)
        if not tamanhos.empty:
            print(f'  Média                     : {tamanhos.mean():>10.0f}')
            print(f'  Mediana                   : {tamanhos.median():>10.0f}')
            print(f'  Mínimo                    : {tamanhos.min():>10.0f}')
            print(f'  Máximo                    : {tamanhos.max():>10.0f}')
            print(f'  Total de caracteres       : {tamanhos.sum():>10,.0f}')
        else:
            print('  (nenhum texto disponível)')

        data_col = next(
            (c for c in ('data_publicacao_iso', 'data_publicacao') if c in df.columns),
            None,
        )
        if data_col:
            print(sep)
            print('  📅  REGISTROS POR ANO')
            print(sep)
            tmp = df.copy()
            tmp['_ano'] = df[data_col].astype(str).str[:4]
            for ano, grp in tmp.groupby('_ano'):
                ct = grp['integra'].str.len().gt(0).sum() if 'integra' in grp.columns else 0
                print(f'  {ano}  →  {len(grp):>5} registros | texto: {ct:>5} ({ct/len(grp)*100:.0f}%)')

        ministro_col = 'ministro' if 'ministro' in df.columns else None
        if ministro_col:
            print(sep)
            print('  ⚖️   REGISTROS POR MINISTRO (top 10)')
            print(sep)
            por_min = (
                df[ministro_col]
                .fillna('(não informado)')
                .replace('', '(não informado)')
                .value_counts()
                .head(10)
            )
            for min_nome, cnt in por_min.items():
                print(f'  {str(min_nome):<35} : {cnt:>5}')

        print(sep)
        print('  ✅  Processamento concluído!')
        print(sep)


##############################################################################
####### EXTRAÇÃO EM LOTE (YAML)
##############################################################################

# Chaves aceitas no YAML (avisos para chaves desconhecidas evitam erros de digitação silenciosos)
CHAVES_FILTROS = {
    'anos', 'datas', 'classes', 'orgaos', 'processos', 'documentos', 'tipo_decisao',
    'arquivo_origem', 'coluna_anos', 'coluna_documentos', 'coluna_processos',
}
CHAVES_EXTRACAO = {
    'tipo', 'filtros', 'incluir_integras', 'incluir_ementas', 'incluir_decisoes',
    'incluir_texto', 'descartar_sem_integra', 'colunas_fixas',
}

# Colunas da extração de espelhos copiadas para os nomes usados na extração de íntegras,
# para que a padronização, o merge com o arquivo de origem e colunas_ckan funcionem igual.
ALIASES_ESPELHO = {
    'numero_registro': 'numeroRegistro',
    'data_publicacao': 'data_publicacao_iso',
    'tipo_decisao':    'tipoDeDecisao',
    'seq_documento':   'seq_documento_acordao',
    'ministro':        'ministroRelator',
    'orgao_julgador':  'nomeOrgaoJulgador',
}


def _como_lista(valor) -> list:
    """None → [], escalar → [escalar], lista/tupla/conjunto → lista."""
    if valor is None:
        return []
    if isinstance(valor, (list, tuple, set)):
        return list(valor)
    return [valor]


def _avisar_chaves_desconhecidas(dados: dict, validas: set, onde: str):
    desconhecidas = sorted(set(dados) - validas)
    if desconhecidas:
        print(f"⚠️  Chave(s) desconhecida(s) em {onde}: {', '.join(desconhecidas)} "
              f"(aceitas: {', '.join(sorted(validas))})")


def carregar_config_ckan(yaml_path: str) -> dict:
    """Lê e valida o YAML de extração. Caminhos relativos são resolvidos a partir da pasta atual."""
    if not yaml:
        print("❌ O pacote 'pyyaml' não está instalado. Instale com: pip install pyyaml")
        sys.exit(1)

    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Arquivo YAML não encontrado: '{yaml_path}'")

    with open(yaml_path, "r", encoding="utf-8") as fp:
        config = yaml.safe_load(fp) or {}

    if not isinstance(config, dict):
        raise ValueError(f"YAML deve conter um dicionário, recebido: {type(config)}")

    # --- Config ---
    cfg = config.get("config", {}) or {}
    cfg["download_dir"] = os.path.abspath(cfg.get("download_dir") or "downloads_stj")
    config["config"] = cfg

    # --- Saída ---
    saida = config.get("saida", {}) or {}
    arquivo_saida = saida.get("arquivo", "")
    if not arquivo_saida:
        raise ValueError("saida.arquivo é obrigatório no YAML")
    saida["arquivo"] = os.path.abspath(arquivo_saida)
    config["saida"] = saida

    # --- Extrações ---
    extracoes = config.get("extracoes", [])
    if not extracoes or not isinstance(extracoes, list):
        raise ValueError("A chave 'extracoes' deve ser uma lista e não pode estar vazia.")
    for i, extracao in enumerate(extracoes, 1):
        if not isinstance(extracao, dict):
            raise ValueError(f"A extração {i} deve ser um dicionário.")
        _avisar_chaves_desconhecidas(extracao, CHAVES_EXTRACAO, f'extracoes[{i}]')
        _avisar_chaves_desconhecidas(extracao.get('filtros') or {}, CHAVES_FILTROS, f'extracoes[{i}].filtros')

    return config


def _ler_tabela(caminho: str) -> pd.DataFrame:
    """Lê .csv (vírgula ou ponto e vírgula), .feather ou .parquet."""
    ext = caminho.lower()
    if ext.endswith('.csv'):
        df = pd.read_csv(caminho)
        if len(df.columns) == 1 and ';' in str(df.columns[0]):
            df = pd.read_csv(caminho, sep=';')
        return df
    if ext.endswith('.feather'):
        return pd.read_feather(caminho)
    return pd.read_parquet(caminho)


def exibir_view_ckan(yaml_path: str):
    try:
        config = carregar_config_ckan(yaml_path)
    except Exception as e:
        print(f"Erro ao carregar configuração: {e}")
        return

    arquivo_saida = config["saida"]["arquivo"]
    print(f"👁️  Visualizando arquivo de saída: {_caminho_exibicao(arquivo_saida)}\n")
    if not os.path.isfile(arquivo_saida):
        print(f"⚠️  Arquivo '{_caminho_exibicao(arquivo_saida)}' não existe. Rode a extração sem --view primeiro.")
        return

    try:
        df = _ler_tabela(arquivo_saida)
    except Exception as e:
        print(f"Erro ao ler '{arquivo_saida}': {e}")
        return

    print(f"📊 Total de registros: {len(df)}")
    print(f"📑 Colunas presentes: {list(df.columns)}")
    print("-" * 55)
    UtilCkanBase.exibir_amostra(df, n=3, titulo="Amostra do Arquivo Final")


def _aplicar_tipos_padrao_ckan(df):
    """Garante que colunas típicas do CKAN tenham o tipo correto."""
    if df is None or df.empty:
        return df

    df_out = df.copy()

    # seq_documento deve ser Int64 (Integer que suporta Nulos no Pandas)
    for col in ['seq_documento', 'seq_documento_acordao']:
        if col in df_out.columns:
            try:
                df_out[col] = pd.to_numeric(df_out[col], errors='raise').astype('Int64')
            except Exception as e:
                raise ValueError(f"Erro ao converter '{col}' para Inteiro. Verifique o arquivo de origem. Detalhe: {e}")

    # Demais identificadores devem ser strings puras (evitar floats como '123.0')
    str_cols = ['id_mapa', 'numero_registro', 'processo', 'ministro', 'orgao_julgador', 'tipo_decisao']
    for col in str_cols:
        if col in df_out.columns:
            if pd.api.types.is_float_dtype(df_out[col]) or pd.api.types.is_numeric_dtype(df_out[col]):
                df_out[col] = pd.to_numeric(df_out[col], errors='coerce').astype('Int64').astype(str).replace('<NA>', '')
            else:
                df_out[col] = df_out[col].astype(str).replace('nan', '')

    # Datas (sempre strings)
    date_cols = ['data_publicacao', 'data_publicacao_iso', 'dt_publicacao']
    for col in date_cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].astype(str).str.strip().replace('nan', '')

    return df_out


def _preparar_extracao(extracao: dict) -> dict:
    """Lê os filtros de uma extração (inclusive os vindos de arquivo_origem).

    Returns:
        dict com 'tipo', 'filtros' (dict bruto, completado), 'df_origem' (DataFrame ou None)
        e 'kwargs' (argumentos do construtor de UtilCkan/UtilCkanIntegra).
    """
    tipo = str(extracao.get("tipo", "")).strip().lower()
    filtros = dict(extracao.get("filtros", {}) or {})
    for chave in ('anos', 'datas', 'classes', 'orgaos', 'processos', 'documentos'):
        if chave in filtros:
            filtros[chave] = _como_lista(filtros[chave])

    # Filtros dinâmicos a partir de um arquivo (csv, feather ou parquet)
    df_origem = None
    arq_origem = filtros.get("arquivo_origem", "")
    if arq_origem:
        arq_origem = os.path.abspath(arq_origem)
        if os.path.isfile(arq_origem):
            print(f"   📥 Carregando filtros dinâmicos de: {_caminho_exibicao(arq_origem)}")
            df_origem = _aplicar_tipos_padrao_ckan(_ler_tabela(arq_origem))
            for chave_col, chave_filtro, rotulo in (('coluna_anos', 'anos', 'ano(s)'),
                                                    ('coluna_documentos', 'documentos', 'documento(s)'),
                                                    ('coluna_processos', 'processos', 'processo(s)')):
                col = filtros.get(chave_col)
                if not col:
                    continue
                if col not in df_origem.columns:
                    print(f"   ⚠️  Coluna '{col}' ({chave_col}) não existe em {os.path.basename(arq_origem)}")
                    continue
                vals = set(df_origem[col].dropna().astype(str).str.strip().unique())
                filtros[chave_filtro] = filtros.get(chave_filtro, []) + sorted(vals)
                print(f"      - {len(vals)} {rotulo} recuperado(s) da coluna '{col}'")
        else:
            print(f"   ⚠️  Arquivo de origem dinâmico não encontrado: {arq_origem}")

    kwargs = dict(
        anos=set(str(a) for a in filtros["anos"]) if "anos" in filtros else None,
        datas=set(str(d) for d in filtros["datas"]) if "datas" in filtros else None,
        classes=set(str(c) for c in filtros["classes"]) if "classes" in filtros else None,
        documentos=filtros.get("documentos") or None,
        processos=filtros.get("processos") or None,
        tipos_decisao=filtros.get("tipo_decisao"),
    )
    if tipo == "espelhos":
        kwargs['orgaos'] = filtros.get("orgaos") or None
    return {'tipo': tipo, 'filtros': filtros, 'df_origem': df_origem, 'kwargs': kwargs}


def _criar_extrator(prep: dict, download_dir: str, atualizar_cache) -> Optional[UtilCkanBase]:
    if prep['tipo'] == "espelhos":
        return UtilCkan(**prep['kwargs'], download_dir=Path(download_dir), atualizar_cache_e_mapas=atualizar_cache)
    if prep['tipo'] == "integras":
        return UtilCkanIntegra(**prep['kwargs'], download_dir=Path(download_dir), atualizar_cache_e_mapas=atualizar_cache)
    print(f"⚠️  Tipo de extração desconhecido: '{prep['tipo']}' (use 'integras' ou 'espelhos'). Ignorando.")
    return None


def _padronizar_colunas_espelho(df: pd.DataFrame) -> pd.DataFrame:
    """Cria, na extração de espelhos, as colunas com os nomes da extração de íntegras."""
    for destino, origem in ALIASES_ESPELHO.items():
        if destino not in df.columns and origem in df.columns:
            df[destino] = df[origem]
    return df


def _aplicar_colunas_fixas(df: pd.DataFrame, colunas_fixas) -> list[str]:
    """Insere colunas com valor constante. Aceita lista de dicts ou dict.

    Valores especiais: "$hoje"/"$data" → data atual (YYYY-MM-DD); "$agora"/"$now" → data e hora.
    Retorna os nomes das colunas inseridas.
    """
    itens = colunas_fixas if isinstance(colunas_fixas, list) else [colunas_fixas or {}]
    nomes = []
    for item in itens:
        if not isinstance(item, dict):
            continue
        for k, v in item.items():
            if isinstance(v, str) and v.strip().lower() in ("$hoje", "$data"):
                v = datetime.now().strftime('%Y-%m-%d')
            elif isinstance(v, str) and v.strip().lower() in ("$agora", "$now"):
                v = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            df[k] = v
            nomes.append(k)
    return nomes


def _juntar_origem(df_parcial: pd.DataFrame, df_origem: pd.DataFrame, filtros: dict, colunas_origem) -> pd.DataFrame:
    """Left join com o arquivo de origem para trazer as colunas de ``saida.colunas_origem``.

    A chave é a coluna de documentos (seq_documento) ou, na falta dela, a de processos
    (número de registro, se todos os valores tiverem 12 dígitos, ou 'classe número').
    """
    cols_trazer = [c for c in (colunas_origem or {}) if c in df_origem.columns] if isinstance(colunas_origem, dict) else []
    if not cols_trazer:
        return df_parcial

    col_docs = filtros.get("coluna_documentos")
    col_procs = filtros.get("coluna_processos")
    if col_docs and col_docs in df_origem.columns and 'seq_documento' in df_parcial.columns:
        left_on, right_on = 'seq_documento', col_docs
        direita = df_origem[list(dict.fromkeys(cols_trazer + [right_on]))]
    elif col_procs and col_procs in df_origem.columns:
        valores = df_origem[col_procs].dropna().astype(str).str.strip()
        if len(valores) and valores.str.fullmatch(r'\d{12}').all() and 'numero_registro' in df_parcial.columns:
            left_on, right_on = 'numero_registro', '_chave_origem'
            df_parcial = df_parcial.assign(**{left_on: df_parcial[left_on].astype(str).str.strip()})
            chave = df_origem[col_procs].astype(str).str.strip()
        elif 'processo' in df_parcial.columns:
            left_on, right_on = '_chave_ckan', '_chave_origem'
            df_parcial = df_parcial.assign(_chave_ckan=df_parcial['processo'].map(_normalizar_processo))
            chave = df_origem[col_procs].map(_normalizar_processo)
        else:
            return df_parcial
        direita = df_origem[cols_trazer].assign(_chave_origem=chave)
    else:
        return df_parcial

    n_dup = direita[right_on].duplicated().sum()
    if n_dup:
        print(f"   ⚠️  {n_dup} chave(s) repetida(s) em '{right_on}' no arquivo de origem; usando a primeira ocorrência.")
        direita = direita.drop_duplicates(subset=[right_on])
    print(f"   🔗 Fazendo merge com origem (ON ckan.{left_on} = origem.{right_on})")
    df_parcial = pd.merge(df_parcial, direita, how='left', left_on=left_on, right_on=right_on)
    remover = [c for c in (right_on, '_chave_ckan', '_chave_origem')
               if c in df_parcial.columns and c != left_on and c not in cols_trazer]
    if left_on == '_chave_ckan':
        remover.append('_chave_ckan')
    return df_parcial.drop(columns=list(dict.fromkeys(remover)))


def _seqs(df: pd.DataFrame) -> set[str]:
    """seq_documento (str) presentes no DataFrame."""
    for col in ('seq_documento', 'seq_documento_acordao'):
        if col in df.columns:
            return set(df[col].dropna().astype(str).str.strip())
    return set()


def _contar_extracao(extrator: UtilCkanBase, prep: dict) -> tuple[set[str], list[dict]]:
    """Conta o que uma extração traria, sem ler textos. Retorna (id_mapas, não encontrados)."""
    if prep['tipo'] == 'espelhos':
        itens = extrator.cruzar_espelhos_integras()
        com_integra = [i for i in itens if i.get('tem_integra')]
        print(f"   🔢 Espelhos: {len(itens)} | com íntegra no mapa: {len(com_integra)}")
    else:
        itens = extrator.consultar_mapa()
        com_integra = [i for i in itens if i.get('arquivo_integra')]
        print(f"   🔢 Íntegras no mapa: {len(itens)}")
    zips = {i['arquivo_integra'] for i in com_integra if i.get('arquivo_integra')}
    em_cache = sum(1 for z in zips if (extrator.integras_dir / z).is_file())
    print(f"   📦 ZIPs de íntegras necessários: {len(zips)} ({em_cache} em cache)")
    nao_encontrados = extrator.diagnosticar_documentos(
        {str(i.get('seq_documento')).strip() for i in itens if i.get('seq_documento') is not None})
    return {i['id_mapa'] for i in itens}, nao_encontrados


def _imprimir_nao_encontrados(nao_encontrados: list[dict], limite: int = 5):
    if not nao_encontrados:
        return
    print(f"   ⚠️  {len(nao_encontrados)} documento(s) do filtro fora do resultado:")
    motivos = {}
    for n in nao_encontrados:
        motivos[n['motivo'].split(';')[0]] = motivos.get(n['motivo'].split(';')[0], 0) + 1
    for motivo, qtd in motivos.items():
        print(f"      - {qtd}: {motivo}")
    for n in nao_encontrados[:limite]:
        print(f"        ex.: {n['seq_documento']} {n['id_mapa']} ({n['motivo']})")


def executar_ckan_batch(yaml_path: str, somente_contar: bool = False):
    """Executa as extrações do YAML e grava o arquivo consolidado.

    Args:
        yaml_path: Caminho do YAML de extração.
        somente_contar: Se True, só mostra quantos registros cada extração traria
            (sem ler textos nem gravar o arquivo de saída).
    """
    config = carregar_config_ckan(yaml_path)

    cfg = config["config"]
    saida = config["saida"]
    extracoes = config["extracoes"]

    download_dir = cfg["download_dir"]
    atualizar_cache = cfg.get("atualizar_cache_e_mapas", True)
    arquivo_saida = saida["arquivo"]

    dfs_resultado = []
    referencia_tipos = {}
    nao_encontrados: list[dict] = []
    ids_contados: set[str] = set()

    print("🚀 " + ("Contagem" if somente_contar else "Extração") + " em lote (CKAN)")
    print(f"📂 Diretório de download: {_caminho_exibicao(download_dir)}")
    if somente_contar:
        print("   (só contagem: textos não são lidos e os ZIPs não são baixados)\n")
    else:
        print(f"💾 Arquivo de saída: {_caminho_exibicao(arquivo_saida)}\n")

    for i, extracao in enumerate(extracoes, 1):
        prep = _preparar_extracao(extracao)
        print(f"--- Extração {i}/{len(extracoes)}: Tipo '{prep['tipo']}' ---")
        # O mapa de íntegras ocupa alguns GB: libera o da extração anterior antes de carregar o próximo
        extrator = None
        gc.collect()
        extrator = _criar_extrator(prep, download_dir, atualizar_cache)
        if extrator is None:
            continue

        if somente_contar:
            ids, faltantes = _contar_extracao(extrator, prep)
            ids_contados |= ids
            _imprimir_nao_encontrados(faltantes)
            continue

        if prep['tipo'] == "espelhos":
            df_parcial = extrator.gerar_dataset_espelhos(
                incluir_integras=extracao.get("incluir_integras", False),
                incluir_ementas=extracao.get("incluir_ementas", True),
                incluir_decisoes=extracao.get("incluir_decisoes", True)
            )
            if df_parcial is not None:
                df_parcial = _padronizar_colunas_espelho(df_parcial)
        else:
            df_parcial = extrator.gerar_dataset_integras(
                incluir_texto=extracao.get("incluir_texto", True)
            )

        if df_parcial is None or df_parcial.empty:
            print(f"⚠️  Extração {i} não retornou nenhum registro.")
            faltantes = extrator.diagnosticar_documentos(set())
            _imprimir_nao_encontrados(faltantes)
            nao_encontrados += [{'extracao': i, **n} for n in faltantes]
            continue

        df_parcial = _aplicar_tipos_padrao_ckan(df_parcial)
        faltantes = extrator.diagnosticar_documentos(_seqs(df_parcial))

        # --- Descartar registros sem texto da íntegra (opcional) ---
        if extracao.get("descartar_sem_integra") and 'integra' in df_parcial.columns:
            vazias = df_parcial['integra'].fillna('').astype(str).str.strip().eq('')
            if vazias.any():
                print(f"   🧹 {vazias.sum()} registro(s) sem texto da íntegra descartado(s).")
                if extrator.documentos:
                    for seq in sorted(_seqs(df_parcial[vazias]) & extrator.documentos):
                        faltantes.append({'seq_documento': seq, 'id_mapa': '', 'motivo': 'sem texto na íntegra (descartado)'})
                df_parcial = df_parcial[~vazias].reset_index(drop=True)
        _imprimir_nao_encontrados(faltantes)
        nao_encontrados += [{'extracao': i, **n} for n in faltantes]
        print(f"✔️  Extração {i} resultou em {len(df_parcial)} registros.")

        # --- Colunas fixas e merge com o arquivo de origem ---
        _aplicar_colunas_fixas(df_parcial, extracao.get("colunas_fixas", []))
        if prep['df_origem'] is not None:
            df_parcial = _juntar_origem(df_parcial, prep['df_origem'], prep['filtros'], saida.get("colunas_origem", {}))

        # --- Harmonização dinâmica de tipos entre extrações ---
        for col in df_parcial.columns:
            if col in referencia_tipos:
                try:
                    df_parcial[col] = df_parcial[col].astype(referencia_tipos[col])
                except Exception:
                    print(f"⚠️  Aviso: Não foi possível harmonizar o tipo da coluna '{col}' ({df_parcial[col].dtype} -> {referencia_tipos[col]}).")
            else:
                referencia_tipos[col] = df_parcial[col].dtype

        dfs_resultado.append(df_parcial)

    print("\n" + "=" * 55)
    if somente_contar:
        print(f"🔢 Total (id_mapa únicos entre as extrações): {len(ids_contados)}")
        print("   Registros sem texto só são conhecidos na extração (descartar_sem_integra).")
        return

    if not dfs_resultado:
        print("❌ Nenhuma extração retornou dados. O arquivo de saída não será gerado.")
        return

    print(f"🔄 Concatenando {len(dfs_resultado)} dataframes...")
    df_final = pd.concat(dfs_resultado, ignore_index=True)

    if 'id_mapa' in df_final.columns:
        antes = len(df_final)
        df_final = df_final.drop_duplicates(subset=['id_mapa']).reset_index(drop=True)
        depois = len(df_final)
        if antes > depois:
            print(f"🧹 Duplicados removidos por id_mapa: {antes} -> {depois} registros únicos.")

    # === PADRONIZAÇÃO AUTOMÁTICA CKAN ===
    if 'numero_registro' in df_final.columns:
        df_final['num_registro'] = df_final['numero_registro']

    # seq_documento_acordao (mantém Int64)
    if 'seq_documento' in df_final.columns:
        df_final['seq_documento_acordao'] = df_final['seq_documento']

    # sg_classe a partir do processo ('REsp 2045705' → 'REsp')
    if 'processo' in df_final.columns:
        df_final['sg_classe'] = df_final['processo'].astype(str).str.split(' ').str[0].str.strip()

    # ano e dt_publicacao (YYYY-MM-DD) a partir de data_publicacao (YYYYMMDD)
    if 'data_publicacao' in df_final.columns:
        dp_str = df_final['data_publicacao'].astype(str).str.strip()
        df_final['ano'] = pd.to_numeric(dp_str.str[:4], errors='coerce').astype('Int64')

        mask_8 = dp_str.str.len() == 8
        dt_pub = dp_str.copy()
        dt_pub.loc[mask_8] = dp_str.loc[mask_8].str[:4] + '-' + dp_str.loc[mask_8].str[4:6] + '-' + dp_str.loc[mask_8].str[6:8]
        df_final['dt_publicacao'] = dt_pub
    elif 'data_publicacao_iso' in df_final.columns and 'ano' not in df_final.columns:
        df_final['ano'] = df_final['data_publicacao_iso'].astype(str).str[:4]
    # ====================================

    # Seleciona e renomeia colunas, na ordem: colunas_ckan, colunas_origem, colunas_fixas
    colunas_ckan = saida.get("colunas_ckan", {})
    colunas_origem = saida.get("colunas_origem", {})
    if colunas_ckan or colunas_origem:
        renomear_dict = {}
        cols_manter = []
        for mapa in (colunas_ckan, colunas_origem):
            if isinstance(mapa, dict):
                for orig, dest in mapa.items():
                    if orig in df_final.columns:
                        renomear_dict[orig] = dest
                        cols_manter.append(orig)
        for extracao in extracoes:
            fixas = extracao.get("colunas_fixas", [])
            for f in (fixas if isinstance(fixas, list) else [fixas]):
                if isinstance(f, dict):
                    cols_manter += [k for k in f if k in df_final.columns]
        df_final = df_final[list(dict.fromkeys(cols_manter))].rename(columns=renomear_dict)
        print(f"🔀 Colunas finais após mapeamento: {list(df_final.columns)}")

    print(f"💾 Salvando arquivo consolidado: {_caminho_exibicao(arquivo_saida)}...")
    UtilCkanBase.salvar_dataframe(df_final, arquivo_saida)

    # Relatório dos documentos pedidos que ficaram de fora (removido se não houver nenhum)
    caminho_nao_enc = Path(arquivo_saida).with_name(Path(arquivo_saida).stem + '_nao_encontrados.csv')
    if nao_encontrados:
        pd.DataFrame(nao_encontrados).to_csv(caminho_nao_enc, index=False, encoding='utf-8')
        print(f"📝 {len(nao_encontrados)} documento(s) do filtro fora do resultado: {_caminho_exibicao(caminho_nao_enc)}")
    elif caminho_nao_enc.is_file():
        caminho_nao_enc.unlink()

    UtilCkanBase._imprimir_resumo(df_final, Path(arquivo_saida))
    print("✅ Extração em lote concluída com sucesso.")


##############################################################################
####### CLI: --info, --consultar e --assistente
##############################################################################

def exibir_info_cache(download_dir: str | Path):
    """Mostra o estado da cache local (mapas, anos, arquivos e tamanhos), sem gravar nada."""
    from collections import Counter
    d = Path(download_dir)
    sep = '─' * 60
    print(sep)
    print(f'  📂  Cache: {d.resolve()}')
    print(sep)
    if not d.is_dir():
        print('  (pasta inexistente: rode uma extração ou o --assistente para criá-la)')
        return

    for nome, rotulo in (('mapa_integras.json', 'Íntegras'), ('mapa_espelhos.json', 'Espelhos')):
        caminho = d / nome
        if not caminho.is_file():
            print(f'  {rotulo:<9}: mapa ausente ({nome})')
            continue
        print(f'  {rotulo:<9}: lendo {nome} ({caminho.stat().st_size / 1024**2:.0f} MB)...', end='\r', flush=True)
        dados = json.loads(caminho.read_text('utf-8'))
        mapa = dados.get('mapa', {})
        anos = Counter(str(v.get('data_publicacao', ''))[:4] for v in mapa.values())
        tipos = Counter(v.get('tipo_decisao', '') for v in mapa.values())
        print(f'  {rotulo:<9}: {len(mapa):,} registros | {len(dados.get("duplicados", [])):,} duplicata(s) '
              f'| atualizado em {str(dados.get("atualizado_em", "?"))[:19]}')
        print(f'             tipos: ' + ', '.join(f'{t or "?"}={q:,}' for t, q in tipos.most_common()))
        print(f'             anos : ' + ', '.join(f'{a}={q:,}' for a, q in sorted(anos.items())))
        if nome == 'mapa_espelhos.json':
            orgaos = Counter(v.get('orgao', '') for v in mapa.values())
            print(f'             órgãos: ' + ', '.join(f'{o}={q:,}' for o, q in sorted(orgaos.items())))
    print(sep)

    for pasta, padrao, rotulo in (('metadados_integras', '*.json', 'Metadados'),
                                  ('integras', '*.zip', 'ZIPs'),
                                  ('espelhos', '*.json', 'Espelhos')):
        arquivos = sorted((d / pasta).glob(padrao)) if (d / pasta).is_dir() else []
        falhas = len(list((d / pasta).glob('*.info'))) if (d / pasta).is_dir() else 0
        tamanho = sum(a.stat().st_size for a in arquivos) / 1024**2
        anos = sorted({_ano_do_nome_recurso(a.name) for a in arquivos} - {''})
        faixa = f'{anos[0]}–{anos[-1]}' if anos else '-'
        print(f'  {rotulo:<9}: {len(arquivos):>5} arquivo(s) | {tamanho:>9,.0f} MB | anos {faixa}'
              + (f' | {falhas} falha(s) de download (.info)' if falhas else ''))
    print(sep)


def _classificar_termos(termos: list[str]) -> tuple[list[str], list[str]]:
    """Separa termos em processos/registros e documentos.

    12 dígitos → número de registro; outros só com dígitos → seq_documento; demais → processo.
    """
    processos, documentos = [], []
    for t in termos:
        t = str(t).strip()
        if not t:
            continue
        if t.isdigit() and len(t) != 12:
            documentos.append(t)
        else:
            processos.append(t)
    return processos, documentos


def consultar_cli(termos: list[str], download_dir: str | Path, espelhos: bool = False,
                  texto: bool = False, baixar: bool = False):
    """Busca processos, registros ou documentos nos mapas locais e imprime o resultado."""
    d = Path(download_dir)
    necessarios = ['mapa_integras.json'] + (['mapa_espelhos.json'] if espelhos else [])
    ausentes = [n for n in necessarios if not (d / n).is_file()]
    if ausentes:
        print(f"⚠️  Cache sem {', '.join(ausentes)} em {d.resolve()}.")
        print("   Rode antes uma extração (--config) ou informe a pasta com --download-dir.")
        return

    processos, documentos = _classificar_termos(termos)
    classe = UtilCkan if espelhos else UtilCkanIntegra
    extrator = classe(processos=processos or None, documentos=documentos or None,
                      download_dir=d, atualizar_cache_e_mapas=False)
    itens = extrator.cruzar_espelhos_integras() if espelhos else extrator.consultar_mapa()
    itens = sorted(itens, key=lambda r: (r.get('numero_registro', ''), r.get('data_publicacao', '')))

    print(f'\n🔎 {len(itens)} registro(s) para: {", ".join(termos)}')
    if itens:
        extra = 'orgao' if espelhos else 'ministro'
        print(f"  {'id_mapa':<38} {'processo':<18} {'seq_doc':>10}  {'zip':<14} {extra}")
        for r in itens:
            zip_ = r.get('arquivo_integra') or ''
            marca = ('✓' if (extrator.integras_dir / zip_).is_file() else '✗') if zip_ else ' '
            print(f"  {r.get('id_mapa', ''):<38} {str(r.get('processo', '')):<18} "
                  f"{str(r.get('seq_documento') or ''):>10}  {zip_:<12}{marca:>2} {r.get(extra, '')}")
        print('  (zip ✓ = em cache, ✗ = fora do cache)')
    _imprimir_nao_encontrados(extrator.diagnosticar_documentos(
        {str(r.get('seq_documento')) for r in itens if r.get('seq_documento') is not None}), limite=20)

    if texto and itens:
        if baixar:
            extrator._param_cache = True  # permite baixar só os ZIPs das íntegras consultadas
        textos = extrator.obter_integras()
        for id_mapa, txt in textos.items():
            print('─' * 65)
            print(f'{id_mapa} ({len(txt):,} caracteres)')
            print(UtilCkanBase._obter_trecho_texto(txt, inicio=600, fim=200))
        if not textos and not baixar:
            print('   Use --baixar para baixar os ZIPs que faltarem.')


def _perguntar(texto: str, padrao: str = '') -> str:
    sufixo = f' [{padrao}]' if padrao else ''
    try:
        resp = input(f'{texto}{sufixo}: ').strip()
    except EOFError:
        resp = ''
    return resp or padrao


def _perguntar_lista(texto: str, exemplo: str, sep: str = ',') -> list[str]:
    resp = _perguntar(f'{texto} (ex.: {exemplo}; Enter = sem filtro)')
    return [p.strip() for p in resp.split(sep) if p.strip()]


def _perguntar_sim(texto: str, padrao: bool = False) -> bool:
    resp = _perguntar(f'{texto} ({"S/n" if padrao else "s/N"})').lower()
    if not resp:
        return padrao
    return resp in ('s', 'sim', 'y', 'yes')


def assistente_yaml(caminho_yaml: Optional[str] = None):
    """Cria um YAML de extração a partir de poucas perguntas e oferece executá-lo."""
    if not yaml:
        print("❌ O pacote 'pyyaml' não está instalado. Instale com: pip install pyyaml")
        sys.exit(1)
    print('═' * 65)
    print('  Assistente de extração — Portal de Dados Abertos do STJ')
    print('  Enter aceita o valor entre colchetes ou deixa o filtro vazio.')
    print('═' * 65)

    print('\nO que extrair?')
    print('  1) íntegras: texto integral de acórdãos e decisões + metadados')
    print('  2) espelhos: metadados ricos e ementa dos acórdãos (opcionalmente com a íntegra)')
    tipo = 'espelhos' if _perguntar('Opção', '1') == '2' else 'integras'

    print('\nFiltros (combinados com E; processos e documentos combinados com OU entre si):')
    filtros: dict = {}
    if anos := _perguntar_lista('Anos de publicação', '2024, 2025'):
        filtros['anos'] = anos
    if datas := _perguntar_lista('Datas de publicação', '2024-08-22, 22/08/2024'):
        filtros['datas'] = datas
    if classes := _perguntar_lista('Classes processuais', 'REsp, AREsp, HC'):
        filtros['classes'] = classes
    if processos := _perguntar_lista('Processos ou números de registro, separados por ";"',
                                     'REsp 2045705; 202302829818', sep=';'):
        filtros['processos'] = processos
    if documentos := _perguntar_lista('Documentos (seq_documento)', '266239985, 146044158'):
        filtros['documentos'] = [int(x) if x.isdigit() else x for x in documentos]
    arq = _perguntar('Arquivo .csv/.parquet com uma coluna de documentos (Enter = nenhum)')
    if arq:
        filtros['arquivo_origem'] = arq
        filtros['coluna_documentos'] = _perguntar('Nome da coluna com os documentos', 'seq_documento_acordao')
    if tipo == 'espelhos':
        if orgaos := _perguntar_lista('Órgãos julgadores (CE, S1–S3, T1–T6)', 'T1, T2'):
            filtros['orgaos'] = [o.upper() for o in orgaos]
    else:
        print('Tipo de decisão: 1) acórdãos  2) decisões monocráticas  3) todos')
        opcao = _perguntar('Opção', '1')
        if opcao in ('1', '2'):
            filtros['tipo_decisao'] = 'acordao' if opcao == '1' else 'decisao'

    extracao: dict = {'tipo': tipo}
    com_texto = True
    if tipo == 'espelhos':
        com_texto = _perguntar_sim('\nIncluir o texto integral (íntegra) de cada acórdão?', True)
        extracao['incluir_integras'] = com_texto
        extracao['incluir_ementas'] = True
        extracao['incluir_decisoes'] = True
    else:
        extracao['incluir_texto'] = True
    if com_texto:
        extracao['descartar_sem_integra'] = _perguntar_sim('Descartar registros sem texto da íntegra?', True)
    extracao['filtros'] = filtros

    if not any(k in filtros for k in ('anos', 'datas', 'processos', 'documentos', 'arquivo_origem')):
        print('\n⚠️  Sem filtro de ano, data, processo ou documento a extração cobre todo o acervo '
              '(dezenas de GB de download).')
        if not _perguntar_sim('Continuar mesmo assim?', False):
            print('Nada foi gravado.')
            return

    print()
    download_dir = _perguntar('Pasta da cache de downloads', './downloads_stj')
    arquivo_saida = _perguntar('Arquivo de saída (.parquet, .csv ou .feather)', './saidas/extracao.parquet')
    caminho_yaml = caminho_yaml or _perguntar('Arquivo YAML a criar', 'extracao.yaml')
    if os.path.isfile(caminho_yaml) and not _perguntar_sim(f"'{caminho_yaml}' já existe. Sobrescrever?", False):
        print('Nada foi gravado.')
        return

    script = os.path.relpath(os.path.abspath(__file__))
    nome = os.path.relpath(caminho_yaml)
    conteudo = {
        'config': {'download_dir': download_dir, 'atualizar_cache_e_mapas': True},
        'saida': {'arquivo': arquivo_saida},
        'extracoes': [extracao],
    }
    cabecalho = (
        '# ==========================================================================\n'
        f'# Extração do Portal de Dados Abertos do STJ (criado por --assistente em {datetime.now():%Y-%m-%d})\n'
        f'# Contar:  python {script} --config {nome} --contar\n'
        f'# Extrair: python {script} --config {nome}\n'
        f'# Ver:     python {script} --config {nome} --view\n'
        '# Caminhos relativos partem da pasta onde o comando é executado.\n'
        '# ==========================================================================\n'
    )
    texto = cabecalho + yaml.safe_dump(conteudo, allow_unicode=True, sort_keys=False, default_flow_style=None)
    Path(caminho_yaml).parent.mkdir(parents=True, exist_ok=True)
    Path(caminho_yaml).write_text(texto, encoding='utf-8')
    print(f"\n✅ YAML criado: {caminho_yaml}\n")
    print(texto)

    print('O que fazer agora? 1) contar  2) extrair  3) sair')
    acao = _perguntar('Opção', '1')
    if acao == '1':
        executar_ckan_batch(caminho_yaml, somente_contar=True)
        if _perguntar_sim('\nExtrair agora?', False):
            executar_ckan_batch(caminho_yaml)
    elif acao == '2':
        executar_ckan_batch(caminho_yaml)


_EXEMPLOS_CLI = """\
exemplos:
  python util_ckan.py --assistente                     cria um YAML de extração respondendo perguntas
  python util_ckan.py --config extracao.yaml --contar  conta o que seria extraído
  python util_ckan.py --config extracao.yaml           extrai e grava o arquivo de saída
  python util_ckan.py --config extracao.yaml --view    mostra uma amostra do arquivo gerado
  python util_ckan.py --info                           estado da cache em ./downloads_stj
  python util_ckan.py --consultar "REsp 2045705" 202302829818 266239985 --texto

guia: src/util_ckan.md | tutorial: src/ckan_playground/README.md
"""


def _criar_parser():
    import argparse
    parser = argparse.ArgumentParser(
        prog='util_ckan.py',
        description='Coletor do Portal de Dados Abertos do STJ (acórdãos, decisões, espelhos e íntegras).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXEMPLOS_CLI,
    )
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--config', metavar='YAML', help='executa as extrações do YAML')
    modo.add_argument('--assistente', nargs='?', const='', metavar='YAML',
                      help='cria um YAML de extração respondendo perguntas (e oferece executá-lo)')
    modo.add_argument('--info', action='store_true', help='mostra o estado da cache local')
    modo.add_argument('--consultar', nargs='+', metavar='TERMO',
                      help='busca no mapa local: processo ("REsp 2045705"), registro (12 dígitos) '
                           'ou documento (seq_documento)')
    parser.add_argument('--contar', action='store_true', help='com --config: só conta o que seria extraído')
    parser.add_argument('--view', action='store_true', help='com --config: mostra uma amostra do arquivo gerado')
    parser.add_argument('--download-dir', default='./downloads_stj', metavar='PASTA',
                        help='pasta da cache para --info e --consultar (padrão: ./downloads_stj)')
    parser.add_argument('--espelhos', action='store_true', help='com --consultar: busca no mapa de espelhos')
    parser.add_argument('--texto', action='store_true', help='com --consultar: mostra um trecho da íntegra')
    parser.add_argument('--baixar', action='store_true',
                        help='com --consultar --texto: baixa os ZIPs das íntegras que faltarem')
    return parser


def main(argv: Optional[list[str]] = None):
    parser = _criar_parser()
    args = parser.parse_args(argv)

    if (args.contar or args.view) and not args.config:
        parser.error('--contar e --view exigem --config')
    if args.contar and args.view:
        parser.error('use --contar ou --view, não os dois')
    if (args.espelhos or args.texto or args.baixar) and not args.consultar:
        parser.error('--espelhos, --texto e --baixar exigem --consultar')

    if args.config:
        if not os.path.isfile(args.config):
            print(f"⚠️  Arquivo '{args.config}' não encontrado.")
            if _perguntar_sim('Criar com o assistente?', False):
                assistente_yaml(args.config)
            return
        if args.view:
            exibir_view_ckan(args.config)
        else:
            executar_ckan_batch(args.config, somente_contar=args.contar)
    elif args.assistente is not None:
        assistente_yaml(args.assistente or None)
    elif args.info:
        exibir_info_cache(args.download_dir)
    elif args.consultar:
        consultar_cli(args.consultar, args.download_dir, espelhos=args.espelhos,
                      texto=args.texto, baixar=args.baixar)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
