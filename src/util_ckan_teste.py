''' Testes de util_ckan.py (UtilCkan, UtilCkanIntegra, extração em lote e CLI).

Todos os arquivos dos testes ficam em src/ckan_playground/, nunca nas pastas dos experimentos.

- Testes offline (sempre rodam, sem rede): uma cache sintética minúscula é criada numa
  pasta temporária dentro de ckan_playground/ e removida ao final.
- Testes de integração (dados reais do CKAN): usam ckan_playground/downloads_stj.
  Rodam se essa cache já tiver os mapas ou com CKAN_TESTE_REDE=1, que baixa o necessário
  (cerca de 3 GB e 40 min: metadados de 2022–2025, espelhos de todos os órgãos e alguns ZIPs).

Executar (de qualquer pasta):
    python src/util_ckan_teste.py                       # tudo; integração pulada sem cache
    python src/util_ckan_teste.py TestLoteYaml          # uma classe
    CKAN_TESTE_REDE=1 python src/util_ckan_teste.py TestIntegracaoIntegras
'''
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

PASTA_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_SRC))

import pandas as pd
import yaml

import util_ckan
from util_ckan import (
    UtilCkan, UtilCkanBase, UtilCkanIntegra, executar_ckan_batch, main,
    _ano_do_nome_recurso, _extrair_data_pub_espelho, _extrair_data_pub_integra,
    _gerar_id_mapa, _normalizar_processo, _padronizar_data_filtro, _processo_espelho,
)

PLAYGROUND = PASTA_SRC / 'ckan_playground'
CACHE_REAL = PLAYGROUND / 'downloads_stj'
REDE = os.environ.get('CKAN_TESTE_REDE') == '1'


# ══════════════════════════════════════════════════════════════════════════════
# Cache sintética
# ══════════════════════════════════════════════════════════════════════════════

def _epoch_ms(data_iso: str) -> int:
    """Data 'YYYY-MM-DD' à meia-noite de Brasília (03:00 UTC), como no CKAN."""
    from datetime import datetime, timezone
    return int(datetime.fromisoformat(f'{data_iso}T03:00:00').replace(tzinfo=timezone.utc).timestamp() * 1000)


METADADOS = {
    'metadados20240822.json': [
        {'SeqDocumento': 1001, 'dataPublicacao': '2024-08-22', 'tipoDocumento': 'ACÓRDÃO',
         'numeroRegistro': '202300000001', 'processo': 'REsp 1000001', 'NM_MINISTRO': 'MINISTRO A'},
        {'SeqDocumento': 1002, 'dataPublicacao': '2024-08-22', 'tipoDocumento': 'DECISÃO',
         'numeroRegistro': '202300000002', 'processo': 'AREsp 1000002   ', 'NM_MINISTRO': 'MINISTRO B'},
        # Mesmo id_mapa de 1001: fica registrado como duplicata
        {'SeqDocumento': 1003, 'dataPublicacao': '2024-08-22', 'tipoDocumento': 'ACÓRDÃO',
         'numeroRegistro': '202300000001', 'processo': 'REsp 1000001', 'NM_MINISTRO': 'MINISTRO A'},
        # Texto com erro de carga no ZIP ('#ERRO')
        {'SeqDocumento': 1004, 'dataPublicacao': '2024-08-22', 'tipoDocumento': 'ACÓRDÃO',
         'numeroRegistro': '202300000004', 'processo': 'HC 1000004', 'NM_MINISTRO': 'MINISTRO C'},
    ],
    'metadados20230315.json': [
        {'SeqDocumento': 2001, 'dataPublicacao': _epoch_ms('2023-03-15'), 'tipoDocumento': 'ACÓRDÃO',
         'numeroRegistro': '202200000005', 'processo': 'RHC 2000005', 'NM_MINISTRO': 'MINISTRO D'},
        {'SeqDocumento': 2002, 'dataPublicacao': _epoch_ms('2023-03-15'), 'tipoDocumento': 'DECISÃO',
         'numeroRegistro': '202200000006', 'processo': 'REsp 2000006', 'NM_MINISTRO': 'MINISTRO E'},
    ],
}

TEXTOS_ZIP = {
    '20240822.zip': {'1001.txt': 'Íntegra 1001\r\nsegunda linha', '1002.txt': 'Íntegra 1002',
                     '1003.txt': 'Íntegra 1003', '1004.txt': '#ERRO texto indisponível'},
    '20230315.zip': {'2001.txt': 'Íntegra 2001', '2002.txt': 'Íntegra 2002'},
}


def _espelho(id_, num_proc, registro, sigla, data_br, orgao_nome, ementa):
    return {'id': id_, 'numeroProcesso': num_proc, 'numeroRegistro': registro, 'siglaClasse': sigla,
            'descricaoClasse': sigla.upper(), 'nomeOrgaoJulgador': orgao_nome, 'ministroRelator': 'MINISTRO A',
            'dataPublicacao': f'DJE        DATA:{data_br}', 'ementa': ementa, 'tipoDeDecisao': 'ACÓRDÃO',
            'dataDecisao': '20240801', 'decisao': f'Decisão de {registro}', 'jurisprudenciaCitada': None,
            'notas': None, 'informacoesComplementares': None, 'termosAuxiliares': None, 'teseJuridica': None,
            'tema': None, 'referenciasLegislativas': [], 'acordaosSimilares': []}


ESPELHOS = {
    'T2_20240831.json': [_espelho('E1', '1000001', '202300000001', 'AgInt no REsp', '22/08/2024',
                                  'SEGUNDA TURMA', 'Ementa 1001')],
    'T5_20230331.json': [_espelho('E2', '2000005', '202200000005', 'RHC', '15/03/2023',
                                  'QUINTA TURMA', 'Ementa 2001')],
    # Arquivo publicado sem registros no mês
    'S2_20240229.json': '[ {\n "Obs": "Sem lançamentos para o mês de fevereiro/2024",\n} ]',
}


def gravar_zip(pasta: Path, nome: str):
    with zipfile.ZipFile(pasta / nome, 'w') as zf:
        for arq, txt in TEXTOS_ZIP[nome].items():
            zf.writestr(arq, txt)


def criar_cache_sintetica(pasta: Path, zips=('20240822.zip', '20230315.zip')) -> Path:
    """Cria em ``pasta`` uma cache no formato de downloads_stj, sem mapas."""
    for sub in ('metadados_integras', 'integras', 'espelhos'):
        (pasta / sub).mkdir(parents=True, exist_ok=True)
    for nome, itens in METADADOS.items():
        (pasta / 'metadados_integras' / nome).write_text(json.dumps(itens, ensure_ascii=False), encoding='utf-8')
    for nome in zips:
        gravar_zip(pasta / 'integras', nome)
    for nome, itens in ESPELHOS.items():
        conteudo = itens if isinstance(itens, str) else json.dumps(itens, ensure_ascii=False)
        (pasta / 'espelhos' / nome).write_text(conteudo, encoding='utf-8')
    return pasta


class TesteComCache(unittest.TestCase):
    """Base dos testes offline: cache sintética em ckan_playground/ e rede bloqueada."""

    zips_iniciais = ('20240822.zip', '20230315.zip')

    @classmethod
    def setUpClass(cls):
        PLAYGROUND.mkdir(exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix='_teste_', dir=PLAYGROUND))
        cls.cache = criar_cache_sintetica(cls.tmp / 'downloads_stj', cls.zips_iniciais)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        # Sem rede: listagem do CKAN vazia e qualquer requests.get falha
        self._patches = [
            mock.patch.object(UtilCkanBase, '_listar_recursos', return_value=[]),
            mock.patch.object(util_ckan.requests, 'get', side_effect=AssertionError('acesso à rede nos testes offline')),
        ]
        for p in self._patches:
            p.start()
        self._stdout = redirect_stdout(io.StringIO())
        self._stdout.__enter__()

    def tearDown(self):
        self._stdout.__exit__(None, None, None)
        for p in self._patches:
            p.stop()

    def integra(self, **kw):
        return UtilCkanIntegra(download_dir=self.cache, atualizar_cache_e_mapas=False, **kw)

    def espelho(self, **kw):
        return UtilCkan(download_dir=self.cache, atualizar_cache_e_mapas=False, **kw)


# ══════════════════════════════════════════════════════════════════════════════
# Funções puras
# ══════════════════════════════════════════════════════════════════════════════

class TestFuncoes(unittest.TestCase):

    def test_padronizar_data_filtro(self):
        for entrada in ('2024-08-22', '22/08/2024', '22-08-2024', '20240822', '2024/08/22',
                        '2024-08-22 00:00:00', '2024-08-22T10:30:00', 20240822):
            with self.subTest(entrada=entrada):
                self.assertEqual(_padronizar_data_filtro(entrada), '20240822')
        self.assertEqual(_padronizar_data_filtro(1656644400000), '20220701')
        self.assertEqual(_padronizar_data_filtro(''), '')

    def test_extrair_datas(self):
        self.assertEqual(_extrair_data_pub_integra(1679281200000), '20230320')
        self.assertEqual(_extrair_data_pub_integra('2025-01-03'), '20250103')
        self.assertEqual(_extrair_data_pub_integra(None), '')
        self.assertEqual(_extrair_data_pub_espelho('DJE        DATA:22/08/2024'), '20240822')
        self.assertEqual(_extrair_data_pub_espelho(''), '')

    def test_identificadores(self):
        self.assertEqual(_gerar_id_mapa('202302829818', '20240822', ' acórdão '), '202302829818.20240822.ACÓRDÃO')
        self.assertEqual(_processo_espelho('AgInt no AREsp', '2340841'), 'AREsp 2340841')
        self.assertEqual(_processo_espelho('', '2340841'), '')
        self.assertEqual(_normalizar_processo(' REsp   2045705 '), 'RESP 2045705')
        self.assertEqual(_ano_do_nome_recurso('metadados20240822.json'), '2024')
        self.assertEqual(_ano_do_nome_recurso('metadados202202.json'), '2022')
        self.assertEqual(_ano_do_nome_recurso('sem_data.json'), '')

    def test_retentar_recurso_com_falha(self):
        with tempfile.TemporaryDirectory(dir=PLAYGROUND) as tmp:
            base = UtilCkanBase(download_dir=Path(tmp) / 'cache')
            info = Path(tmp) / 'x.zip.info'
            info.write_text('{}', encoding='utf-8')
            self.assertTrue(base._deve_tentar_recurso(info, True))
            self.assertFalse(base._deve_tentar_recurso(info, False))
            self.assertFalse(base._deve_tentar_recurso(info, None))
            self.assertFalse(base._deve_tentar_recurso(info, 60), 'falha recente não deve ser retentada')
            antigo = time.time() - 2 * 3600
            os.utime(info, (antigo, antigo))
            self.assertTrue(base._deve_tentar_recurso(info, 60), 'falha com mais de 60 min deve ser retentada')


# ══════════════════════════════════════════════════════════════════════════════
# Filtros (offline)
# ══════════════════════════════════════════════════════════════════════════════

ID_1001 = '202300000001.20240822.ACÓRDÃO'
ID_1002 = '202300000002.20240822.DECISÃO'
ID_1004 = '202300000004.20240822.ACÓRDÃO'
ID_2001 = '202200000005.20230315.ACÓRDÃO'
ID_2002 = '202200000006.20230315.DECISÃO'


class TestFiltrosIntegras(TesteComCache):

    def test_cenarios(self):
        cenarios = [
            ('processo (classe número)',          {'processos': ['REsp 1000001']},                        {ID_1001}),
            ('processo com espaços extras',       {'processos': ['aresp  1000002']},                      {ID_1002}),
            ('número de registro',                {'processos': ['202300000002']},                        {ID_1002}),
            ('registro numérico',                 {'processos': [202300000002]},                          {ID_1002}),
            ('tupla (registro, data DD/MM/AAAA)', {'processos': [('202300000001', '22/08/2024')]},        {ID_1001}),
            ('tupla (registro, data, tipo)',      {'processos': [('202300000002', '2024-08-22', 'DECISÃO')]}, {ID_1002}),
            ('tupla com tipo divergente',         {'processos': [('202300000002', '2024-08-22', 'ACÓRDÃO')]}, set()),
            ('tupla com tipo sem acento',         {'processos': [('202300000002', '20240822', 'Decisao')]}, {ID_1002}),
            ('documento',                         {'documentos': [2001]},                                 {ID_2001}),
            ('documento vindo de float',          {'documentos': ['2001.0']},                             {ID_2001}),
            ('OU entre processos e documentos',   {'processos': ['REsp 1000001'], 'documentos': [2001]},  {ID_1001, ID_2001}),
            ('data',                              {'datas': {'15/03/2023'}},                              {ID_2001, ID_2002}),
            ('ano + tipo de decisão',             {'anos': {'2023'}, 'tipos_decisao': 'decisao'},         {ID_2002}),
            ('classe por palavra inteira',        {'classes': {'REsp'}},                                  {ID_1001, ID_2002}),
            ('tipo restritivo barra decisão',     {'processos': ['AREsp 1000002'], 'tipos_decisao': 'acordao'}, set()),
            ('tipo compatível',                   {'processos': ['AREsp 1000002'], 'tipos_decisao': 'DECISÃO'}, {ID_1002}),
        ]
        for nome, filtros, esperados in cenarios:
            with self.subTest(cenario=nome):
                ids = {r['id_mapa'] for r in self.integra(**filtros).consultar_mapa()}
                self.assertEqual(ids, esperados)

    def test_modo_minutos_atualiza_quando_falta_ano_no_mapa(self):
        self.integra()  # garante o mapa (recém-criado: idade < 60 min)
        self.assertFalse(self.integra(datas={'2024-08-22'})._resolver_atualizacao(60))
        self.assertTrue(self.integra(anos={'2022'})._resolver_atualizacao(60), '2022 não está no mapa')
        self.assertFalse(self.integra(anos={'2022'})._resolver_atualizacao(False))

    def test_sem_rede_indexa_metadados_locais_novos(self):
        cache = criar_cache_sintetica(self.tmp / 'indexacao_local')
        UtilCkanIntegra(download_dir=cache, atualizar_cache_e_mapas=False)  # cria o mapa
        meta = cache / 'metadados_integras'
        (meta / 'metadados20250102.json').write_text(json.dumps([
            {'SeqDocumento': 3001, 'dataPublicacao': '2025-01-02', 'tipoDocumento': 'ACÓRDÃO',
             'numeroRegistro': '202400000007', 'processo': 'HC 3000007'}]), encoding='utf-8')
        # Metadado mensal repete um documento do diário: não é colisão de id_mapa
        (meta / 'metadados202408.json').write_text(json.dumps(METADADOS['metadados20240822.json'][:1]), encoding='utf-8')
        integra = UtilCkanIntegra(download_dir=cache, atualizar_cache_e_mapas=False, documentos=[3001])
        self.assertEqual([r['id_mapa'] for r in integra.consultar_mapa()], ['202400000007.20250102.ACÓRDÃO'])
        self.assertEqual({k: len(v) for k, v in integra.obter_duplicados().items()}, {ID_1001: 1})

    def test_metadados_do_mapa(self):
        reg = self.integra(documentos=[1002]).consultar_mapa()[0]
        self.assertEqual(reg['processo'], 'AREsp 1000002')
        self.assertEqual(reg['ministro'], 'MINISTRO B')
        self.assertEqual(reg['arquivo_integra'], '20240822.zip')

    def test_textos(self):
        textos = self.integra(documentos=[1001, 1004]).obter_integras()
        self.assertEqual(textos, {ID_1001: 'Íntegra 1001\nsegunda linha'}, '#ERRO deve ser ignorado e \\r\\n normalizado')

    def test_diagnostico_documentos(self):
        integra = self.integra(documentos=[1001, 1003, 9999], anos={'2023'})
        motivos = {d['seq_documento']: d['motivo'] for d in integra.diagnosticar_documentos(set())}
        self.assertIn('excluído pelos demais filtros', motivos['1001'])
        self.assertIn('id_mapa duplicado; o mapa mantém o documento 1001', motivos['1003'])
        self.assertIn('ausente no mapa', motivos['9999'])

    def test_dataset(self):
        df = self.integra(processos=['REsp 1000001', 'HC 1000004']).gerar_dataset_integras()
        self.assertEqual(set(df['id_mapa']), {ID_1001, ID_1004})
        self.assertEqual(df.set_index('id_mapa').loc[ID_1004, 'integra'], '')
        self.assertEqual(str(df['seq_documento'].dtype), 'Int64')


class TestFiltrosEspelhos(TesteComCache):

    def test_cenarios(self):
        cenarios = [
            ('classe principal + número',  {'processos': ['REsp 1000001']},          {ID_1001}),
            ('classe completa + número',   {'processos': ['AgInt no REsp 1000001']}, {ID_1001}),
            ('número de registro',         {'processos': ['202200000005']},          {ID_2001}),
            ('órgão',                      {'orgaos': ['T5']},                       {ID_2001}),
            ('documento via íntegra',      {'documentos': [1001]},                   {ID_1001}),
            ('ano',                        {'anos': {'2024'}},                       {ID_1001}),
            ('classe',                     {'classes': {'RHC'}},                     {ID_2001}),
        ]
        for nome, filtros, esperados in cenarios:
            with self.subTest(cenario=nome):
                ids = {r['id_mapa'] for r in self.espelho(**filtros).cruzar_espelhos_integras()}
                self.assertEqual(ids, esperados)

    def test_cruzamento(self):
        reg = self.espelho(processos=['RHC 2000005']).cruzar_espelhos_integras()[0]
        self.assertTrue(reg['tem_integra'])
        self.assertEqual(reg['seq_documento'], 2001)
        self.assertEqual(reg['orgao'], 'T5')
        self.assertEqual(reg['processo'], 'RHC 2000005')

    def test_dataset_com_integras(self):
        df = self.espelho(orgaos=['T2']).gerar_dataset_espelhos(incluir_integras=True)
        linha = df.iloc[0]
        self.assertEqual(linha['id_mapa'], ID_1001)
        self.assertEqual(linha['processo'], 'REsp 1000001')
        self.assertEqual(linha['ementa'], 'Ementa 1001')
        self.assertEqual(linha['integra'], 'Íntegra 1001\nsegunda linha')

    def test_seq_documento_inteiro(self):
        # Int64 aceita espelhos sem íntegra (seq vazio) sem converter a coluna para float
        df = self.espelho(orgaos=['T2', 'T5']).gerar_dataset_espelhos().set_index('processo')
        self.assertEqual(str(df['seq_documento_acordao'].dtype), 'Int64')
        self.assertEqual(df['seq_documento_acordao'].to_dict(), {'REsp 1000001': 1001, 'RHC 2000005': 2001})

    def test_mapa_de_versao_anterior_e_reindexado(self):
        caminho = self.cache / 'mapa_espelhos.json'
        self.espelho()  # garante o mapa atual
        antigo = json.loads(caminho.read_text('utf-8'))
        antigo.pop('versao')
        for reg in antigo['mapa'].values():
            reg.pop('processo')
            reg.pop('numero_processo')
        caminho.write_text(json.dumps(antigo, ensure_ascii=False), encoding='utf-8')
        ids = {r['id_mapa'] for r in self.espelho(processos=['REsp 1000001']).consultar_mapa()}
        self.assertEqual(ids, {ID_1001})
        self.assertEqual(json.loads(caminho.read_text('utf-8'))['versao'], UtilCkan.VERSAO_MAPA_ESPELHOS)


class TestVarreduraEspelhos(TesteComCache):
    """Arquivos de espelhos que não acrescentam registros e arquivos com o conteúdo de outro órgão."""

    def setUp(self):
        super().setUp()
        # O portal já publicou no lugar de um órgão o arquivo de outro: T1_20240831 com espelhos da
        # Segunda Turma. Em ordem alfabética, ele é varrido antes do T2_20240831 verdadeiro.
        self.cache2 = Path(tempfile.mkdtemp(prefix='varredura_', dir=self.tmp)) / 'downloads_stj'
        criar_cache_sintetica(self.cache2)
        shutil.copy2(self.cache2 / 'espelhos' / 'T2_20240831.json', self.cache2 / 'espelhos' / 'T1_20240831.json')

    def criar(self, **kw):
        saida = io.StringIO()
        with redirect_stdout(saida):
            ckan = UtilCkan(download_dir=self.cache2, atualizar_cache_e_mapas=False, **kw)
        return ckan, saida.getvalue()

    def test_orgao_vem_do_conteudo(self):
        ckan, saida = self.criar()
        self.assertEqual(ckan._mapa_espelhos[ID_1001]['orgao'], 'T2')
        self.assertEqual(ckan._mapa_espelhos[ID_1001]['arquivo_espelho'], 'T1_20240831.json')
        self.assertIn('T1_20240831.json: espelhos de outro órgão (1 SEGUNDA TURMA)', saida)
        self.assertEqual({r['id_mapa'] for r in self.criar(orgaos=['T1'])[0].consultar_mapa()}, set())
        self.assertEqual({r['id_mapa'] for r in self.criar(orgaos=['T2'])[0].consultar_mapa()}, {ID_1001})

    def test_arquivos_varridos_uma_vez(self):
        _, saida = self.criar()
        self.assertIn('Indexando 4 arquivo(s) de espelhos', saida)
        for _ in range(2):
            ckan, saida = self.criar()
            self.assertNotIn('Indexando', saida)
        # O mês sem lançamentos e a cópia da T2 também ficam registrados como varridos
        self.assertEqual(set(ckan._arquivos_espelhos),
                         {'S2_20240229.json', 'T1_20240831.json', 'T2_20240831.json', 'T5_20230331.json'})
        # A duplicata (T2 verdadeiro × cópia em T1) aparece uma vez, no mapa e no arquivo exportado
        espelhos = [d for d in ckan.obter_duplicados({ID_1001})[ID_1001] if d['origem'] == 'espelho']
        self.assertEqual(len(espelhos), 1)
        exportados = json.loads((self.cache2 / 'mapa_espelhos_duplicados.json').read_text('utf-8'))
        self.assertEqual(len(exportados), 1)

    def test_arquivo_alterado_e_varrido_de_novo(self):
        self.criar()
        arq = self.cache2 / 'espelhos' / 'T5_20230331.json'
        itens = json.loads(arq.read_text('utf-8'))
        itens[0]['siglaClasse'] = 'HC'   # o portal republica o arquivo com o registro corrigido
        arq.write_text(json.dumps(itens, ensure_ascii=False), encoding='utf-8')
        os.utime(arq, (time.time() + 60, time.time() + 60))
        ckan, saida = self.criar()
        self.assertIn('Indexando 1 arquivo(s) de espelhos', saida)
        self.assertEqual(ckan._mapa_espelhos[ID_2001]['sigla_classe'], 'HC')
        self.assertEqual(ckan.obter_duplicados({ID_2001}), {})


# ══════════════════════════════════════════════════════════════════════════════
# Downloads (offline, com o CKAN simulado)
# ══════════════════════════════════════════════════════════════════════════════

def _recurso(nome, fmt):
    return {'name': nome, 'format': fmt, 'url': f'https://ckan.invalido/{nome}', 'size': None, 'id': nome}


class TestDownloads(TesteComCache):
    """Confere que só o necessário é baixado. _baixar é simulado e grava o arquivo local."""

    zips_iniciais = ()

    def setUp(self):
        super().setUp()
        self.baixados = []

        def falso_baixar(url, nome, pasta, param, size=None, last_modified=None):
            self.baixados.append(nome)
            destino = Path(pasta) / nome
            if not destino.is_file():
                if nome.endswith('.zip'):
                    gravar_zip(Path(pasta), nome)
                else:
                    destino.write_text('[]', encoding='utf-8')
            return destino

        recursos = [_recurso('20230315.zip', 'ZIP'), _recurso('20240822.zip', 'ZIP'),
                    _recurso('20250101.zip', 'ZIP'), _recurso('metadados20220101.json', 'JSON'),
                    _recurso('metadados20240822.json', 'JSON')]
        self._patches += [
            mock.patch.object(UtilCkanBase, '_baixar', side_effect=falso_baixar),
            mock.patch.object(UtilCkanBase, '_listar_recursos', return_value=recursos),
        ]
        for p in self._patches[-2:]:
            p.start()
        for z in (self.cache / 'integras').glob('*.zip'):
            z.unlink()

    def test_baixa_so_os_zips_dos_documentos(self):
        integra = UtilCkanIntegra(documentos=[2001], download_dir=self.cache, atualizar_cache_e_mapas=60)
        self.assertNotIn('20230315.zip', self.baixados, 'ZIPs não devem ser baixados no construtor')
        textos = integra.obter_integras()
        self.assertEqual(textos, {ID_2001: 'Íntegra 2001'})
        self.assertEqual([b for b in self.baixados if b.endswith('.zip')], ['20230315.zip'])

    def test_sem_download_permitido(self):
        integra = self.integra(documentos=[1001])
        self.assertEqual(integra.obter_integras(), {})
        self.assertEqual([b for b in self.baixados if b.endswith('.zip')], [])

    def test_metadados_so_dos_anos_filtrados(self):
        for nome in ('metadados20220101.json', 'metadados20240822.json'):
            (self.cache / 'metadados_integras' / nome).unlink(missing_ok=True)
        UtilCkanIntegra(anos={'2024'}, download_dir=self.cache, atualizar_cache_e_mapas=True)
        meta = [b for b in self.baixados if b.endswith('.json')]
        self.assertIn('metadados20240822.json', meta)
        self.assertNotIn('metadados20220101.json', meta)

    def test_espelhos_por_orgao_sem_filtro_de_ano(self):
        ckan = self.espelho(anos={'2024'}, orgaos=['T2'])
        recursos = [_recurso('20231231.json', 'JSON'), _recurso('20240131.json', 'JSON')]
        with mock.patch.object(UtilCkanBase, '_listar_recursos', return_value=recursos):
            nomes = [r['name'] for r in ckan.listar_recursos_espelhos(anos={2024})]
            self.assertEqual(nomes, ['T2_20240131.json'], 'filtro explícito de anos aceita int ou str')
            nomes = [r['name'] for r in ckan.listar_recursos_espelhos()]
            self.assertEqual(nomes, ['T2_20231231.json', 'T2_20240131.json'])


# ══════════════════════════════════════════════════════════════════════════════
# Extração em lote (YAML) e CLI (offline)
# ══════════════════════════════════════════════════════════════════════════════

class TestLoteYaml(TesteComCache):

    def _yaml(self, nome: str, conteudo: dict) -> str:
        caminho = self.tmp / nome
        caminho.write_text(yaml.safe_dump(conteudo, allow_unicode=True, sort_keys=False), encoding='utf-8')
        return str(caminho)

    def _config_base(self, saida: str, extracoes: list, **saida_extra) -> dict:
        return {'config': {'download_dir': str(self.cache), 'atualizar_cache_e_mapas': False},
                'saida': {'arquivo': str(self.tmp / saida), **saida_extra},
                'extracoes': extracoes}

    def test_lote_completo(self):
        origem = self.tmp / 'origem.csv'
        pd.DataFrame({'seq_documento_acordao': [1001, 1003, 1004, 9999], 'fold': [1, 1, 2, 3],
                      'grupo': ['a', 'b', 'c', 'd']}).to_csv(origem)
        colunas_ckan = {'processo': 'processo', 'num_registro': 'num_registro',
                        'seq_documento_acordao': 'seq_documento_acordao', 'integra': 'texto',
                        'ano': 'ano', 'dt_publicacao': 'dt_publicacao'}
        config = self._config_base('saida/lote.parquet', [
            {'tipo': 'integras', 'descartar_sem_integra': True,
             'filtros': {'arquivo_origem': str(origem), 'coluna_documentos': 'seq_documento_acordao'},
             'colunas_fixas': [{'lote': 'x'}]},
            {'tipo': 'espelhos', 'incluir_integras': True,
             'filtros': {'processos': 'RHC 2000005'},
             'colunas_fixas': {'lote': 'y'}},
        ], colunas_ckan=colunas_ckan, colunas_origem={'fold': 'fold', 'grupo': 'grupo'})
        executar_ckan_batch(self._yaml('lote.yaml', config))

        df = pd.read_parquet(self.tmp / 'saida/lote.parquet')
        self.assertEqual(list(df.columns), ['processo', 'num_registro', 'seq_documento_acordao', 'texto',
                                            'ano', 'dt_publicacao', 'fold', 'grupo', 'lote'])
        df = df.set_index('seq_documento_acordao')
        self.assertEqual(sorted(df.index), [1001, 2001], '1004 sem texto descartado; 1003 duplicado; 9999 ausente')
        self.assertEqual(df.loc[1001, 'fold'], 1)
        self.assertEqual(df.loc[1001, 'grupo'], 'a')
        self.assertEqual(df.loc[1001, 'lote'], 'x')
        self.assertEqual(df.loc[1001, 'dt_publicacao'], '2024-08-22')
        self.assertEqual(df.loc[2001, 'lote'], 'y')
        self.assertEqual(df.loc[2001, 'processo'], 'RHC 2000005')
        self.assertEqual(df.loc[2001, 'texto'], 'Íntegra 2001')
        self.assertTrue((self.tmp / 'saida/lote.md').is_file(), 'resumo EDA')

        nao_enc = pd.read_csv(self.tmp / 'saida/lote_nao_encontrados.csv', dtype=str).set_index('seq_documento')
        self.assertEqual(sorted(nao_enc.index), ['1003', '1004', '9999'])
        self.assertIn('duplicado', nao_enc.loc['1003', 'motivo'])
        self.assertIn('sem texto', nao_enc.loc['1004', 'motivo'])
        self.assertIn('ausente', nao_enc.loc['9999', 'motivo'])

    def test_merge_por_coluna_de_processos(self):
        origem = self.tmp / 'processos.csv'
        pd.DataFrame({'registro': ['202300000002'], 'rotulo': ['r2']}).to_csv(origem, index=False)
        config = self._config_base('saida/processos.parquet', [
            {'tipo': 'integras',
             'filtros': {'arquivo_origem': str(origem), 'coluna_processos': 'registro'}}],
            colunas_ckan={'id_mapa': 'id_mapa'}, colunas_origem={'rotulo': 'rotulo'})
        executar_ckan_batch(self._yaml('processos.yaml', config))
        df = pd.read_parquet(self.tmp / 'saida/processos.parquet')
        self.assertEqual(df.to_dict('records'), [{'id_mapa': ID_1002, 'rotulo': 'r2'}])

    def test_contar_nao_grava_saida(self):
        config = self._config_base('saida/contagem.parquet', [
            {'tipo': 'integras', 'filtros': {'anos': 2023}}])
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            executar_ckan_batch(self._yaml('contagem.yaml', config), somente_contar=True)
        self.assertIn('Íntegras no mapa: 2', buffer.getvalue())
        self.assertFalse((self.tmp / 'saida/contagem.parquet').exists())

    def test_aviso_de_chave_desconhecida(self):
        config = self._config_base('saida/aviso.parquet', [
            {'tipo': 'integras', 'filtros': {'ano': ['2023']}}])
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            util_ckan.carregar_config_ckan(self._yaml('aviso.yaml', config))
        self.assertIn('Chave(s) desconhecida(s) em extracoes[1].filtros: ano', buffer.getvalue())


class TestCli(TesteComCache):

    def _rodar(self, *args) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            main(list(args))
        return buffer.getvalue()

    def test_sem_argumentos_mostra_ajuda(self):
        self.assertIn('exemplos:', self._rodar())

    def test_argumentos_incompativeis(self):
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), mock.patch('sys.stderr', io.StringIO()):
            main(['--contar'])

    def test_info(self):
        self.integra()  # cria o mapa de íntegras
        saida = self._rodar('--info', '--download-dir', str(self.cache))
        self.assertIn('Íntegras : 5 registros', saida)
        self.assertIn('ZIPs', saida)

    def test_consultar(self):
        self.integra()  # cria o mapa de íntegras
        saida = self._rodar('--consultar', 'REsp 1000001', '2001', '--download-dir', str(self.cache), '--texto')
        self.assertIn(ID_1001, saida)
        self.assertIn(ID_2001, saida)
        self.assertIn('Íntegra 2001', saida)

    def test_assistente(self):
        caminho = self.tmp / 'assistente.yaml'
        respostas = ['1',            # íntegras
                     '2024', '', 'REsp, HC', '', '1001', '',  # anos, datas, classes, processos, documentos, arquivo
                     '1',            # acórdãos
                     '',             # descartar sem íntegra (padrão: sim)
                     str(self.cache), str(self.tmp / 'saida/assistente.parquet'),
                     '3']            # sair sem executar
        with mock.patch('builtins.input', side_effect=respostas):
            self._rodar('--assistente', str(caminho))
        config = yaml.safe_load(caminho.read_text('utf-8'))
        extracao = config['extracoes'][0]
        self.assertEqual(extracao['tipo'], 'integras')
        self.assertTrue(extracao['descartar_sem_integra'])
        self.assertEqual(extracao['filtros'], {'anos': ['2024'], 'classes': ['REsp', 'HC'],
                                               'documentos': [1001], 'tipo_decisao': 'acordao'})
        self.assertEqual(config['config']['download_dir'], str(self.cache))


# ══════════════════════════════════════════════════════════════════════════════
# Integração com dados reais (ckan_playground/downloads_stj)
# ══════════════════════════════════════════════════════════════════════════════

# Com rede, int (minutos) permite baixar ZIPs sob demanda sem reatualizar mapas recentes
ATUALIZAR_INTEGRACAO = 24 * 60 if REDE else False
ANOS_INTEGRACAO = {'2022', '2023', '2024', '2025'}


def _pular_integracao(*mapas: str):
    """Pula sem rede quando a cache real não cobre os anos e órgãos usados nos testes."""
    if REDE:
        return False, ''
    faltam = [m for m in mapas if not (CACHE_REAL / m).is_file()]
    faltam += [f'metadados de {a}' for a in sorted(ANOS_INTEGRACAO)
               if not any((CACHE_REAL / 'metadados_integras').glob(f'metadados{a}*.json'))]
    if 'mapa_espelhos.json' in mapas:
        faltam += [f'espelhos {s}' for s, _ in util_ckan.DATASETS_ESPELHOS_PADRAO
                   if not any((CACHE_REAL / 'espelhos').glob(f'{s}_*.json'))]
    return bool(faltam), (f'cache {CACHE_REAL} incompleta ({", ".join(faltam[:4])}...); '
                          'use CKAN_TESTE_REDE=1 para baixar os dados reais')


@unittest.skipIf(*_pular_integracao('mapa_integras.json', 'mapa_espelhos.json'))
class TestIntegracaoEspelhos(unittest.TestCase):
    """UtilCkan com dados reais."""

    @classmethod
    def setUpClass(cls):
        if REDE:
            UtilCkan(anos=ANOS_INTEGRACAO, download_dir=CACHE_REAL, atualizar_cache_e_mapas=True)

    def ckan(self, **kw):
        return UtilCkan(download_dir=CACHE_REAL, atualizar_cache_e_mapas=ATUALIZAR_INTEGRACAO, **kw)

    def test_cenarios(self):
        cenarios = [
            ('tupla completa + documento + órgão',
             {'orgaos': ['T2'], 'processos': [('202302829818', '20240822', 'ACÓRDÃO')], 'documentos': [266239985]},
             {'id_mapa': '202302829818.20240822.ACÓRDÃO', 'orgao': 'T2', 'tem_integra': True}),
            ('tupla (registro, data com hífen)', {'processos': [('202302829818', '2024-08-22')]},
             {'id_mapa': '202302829818.20240822.ACÓRDÃO', 'orgao': 'T2', 'tem_integra': True}),
            ('número de registro', {'processos': ['202302829818']},
             {'id_mapa': '202302829818.20240822.ACÓRDÃO', 'numero_registro': '202302829818'}),
            ('documento', {'documentos': [266239985]}, {'id_mapa': '202302829818.20240822.ACÓRDÃO'}),
            ('classe principal + número (AgInt no AREsp)', {'processos': ['AREsp 2340841'], 'orgaos': ['T2']},
             {'id_mapa': '202301154530.20240822.ACÓRDÃO', 'sigla_classe': 'AgInt no AREsp'}),
        ]
        for nome, filtros, esperado in cenarios:
            with self.subTest(cenario=nome):
                resultado = {r['id_mapa']: r for r in self.ckan(**filtros).cruzar_espelhos_integras()}
                self.assertIn(esperado['id_mapa'], resultado, nome)
                for campo, valor in esperado.items():
                    self.assertEqual(resultado[esperado['id_mapa']].get(campo), valor, campo)

    def test_varios_ids(self):
        cenarios = [
            ('processos de anos distintos com datas em formatos variados',
             {'processos': [('202201876389', 1656644400000), ('202400109342', '2025-11-12')]},
             {'202201876389.20220701.ACÓRDÃO', '202400109342.20251112.ACÓRDÃO'}),
            ('OU entre processos e documentos', {'processos': ['202302829818'], 'documentos': [146044158]},
             {'202302829818.20240822.ACÓRDÃO', '201703248142.20220224.ACÓRDÃO'}),
        ]
        for nome, filtros, esperados in cenarios:
            with self.subTest(cenario=nome):
                ids = {r['id_mapa'] for r in self.ckan(**filtros).cruzar_espelhos_integras()}
                self.assertTrue(esperados <= ids, f'faltam {esperados - ids}')

    def test_datas(self):
        for datas in ({'2024-08-22'}, {'22/08/2024'}, {'20240822'}):
            with self.subTest(datas=datas):
                resultado = self.ckan(datas=datas, orgaos=['T2']).cruzar_espelhos_integras()
                self.assertGreater(len(resultado), 0)
                self.assertEqual({r['data_publicacao'] for r in resultado}, {'20240822'})
                self.assertEqual({r['orgao'] for r in resultado}, {'T2'})

    def test_ministro_no_mapa_de_integras(self):
        ckan = self.ckan(processos=['202302829818'])
        self.assertEqual(ckan._mapa_integras['202302829818.20240822.ACÓRDÃO']['ministro'], 'HERMAN BENJAMIN')


@unittest.skipIf(*_pular_integracao('mapa_integras.json'))
class TestIntegracaoIntegras(unittest.TestCase):
    """UtilCkanIntegra com dados reais."""

    @classmethod
    def setUpClass(cls):
        if REDE:
            UtilCkanIntegra(anos=ANOS_INTEGRACAO, download_dir=CACHE_REAL, atualizar_cache_e_mapas=True)

    def integra(self, **kw):
        return UtilCkanIntegra(download_dir=CACHE_REAL, atualizar_cache_e_mapas=ATUALIZAR_INTEGRACAO, **kw)

    def test_configuracao_com_seis_registros(self):
        itens = self.integra(
            processos=['REsp 2046214', 'AREsp 2831077', ['202403674719', '2025-01-03'],
                       ['REsp 2045705', '20230320', 'DECISÃO']],
            documentos=[289154352, 146044158],
        ).consultar_mapa()
        self.assertEqual({i['numero_registro'] for i in itens},
                         {'202300025898', '202204045424', '201703248142', '202404413996',
                          '202403674719', '202500067396'})
        self.assertEqual(len(itens), 6)

    def test_cenarios(self):
        cenarios = [
            ('tupla completa', {'processos': {('202302829818', '20240822', 'ACÓRDÃO')}},
             {'id_mapa': '202302829818.20240822.ACÓRDÃO', 'ministro': 'HERMAN BENJAMIN'}),
            ('tupla com hífen', {'processos': {('202302829818', '2024-08-22')}},
             {'id_mapa': '202302829818.20240822.ACÓRDÃO'}),
            ('documento', {'documentos': [266239985]},
             {'id_mapa': '202302829818.20240822.ACÓRDÃO', 'seq_documento': '266239985'}),
            ('decisão monocrática com tipo compatível',
             {'processos': [('202300025898', '20230320')], 'tipos_decisao': 'decisao'},
             {'id_mapa': '202300025898.20230320.DECISÃO'}),
        ]
        for nome, filtros, esperado in cenarios:
            with self.subTest(cenario=nome):
                itens = {i['id_mapa']: i for i in self.integra(**filtros).consultar_mapa()}
                self.assertIn(esperado['id_mapa'], itens, nome)
                for campo, valor in esperado.items():
                    self.assertEqual(str(itens[esperado['id_mapa']].get(campo)), valor, campo)

    def test_tipo_restritivo_barra_decisao(self):
        itens = self.integra(processos=[('202300025898', '20230320')], tipos_decisao='acordao').consultar_mapa()
        self.assertEqual(itens, [])

    def test_datas(self):
        for datas in ({'2024-08-22'}, {'22/08/2024'}):
            with self.subTest(datas=datas):
                itens = self.integra(datas=datas).consultar_mapa()
                self.assertGreater(len(itens), 0)
                self.assertEqual({i['data_publicacao'] for i in itens}, {'20240822'})

    @unittest.skipUnless(REDE or (CACHE_REAL / 'integras' / '20240822.zip').is_file(),
                         'sem o ZIP 20240822.zip na cache (use CKAN_TESTE_REDE=1)')
    def test_obter_integras(self):
        textos = self.integra(processos={('202302829818', '20240822', 'ACÓRDÃO')}).obter_integras()
        self.assertEqual(list(textos), ['202302829818.20240822.ACÓRDÃO'])
        self.assertGreater(len(textos['202302829818.20240822.ACÓRDÃO']), 1000)


if __name__ == '__main__':
    unittest.main()
