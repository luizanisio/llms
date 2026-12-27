#!/usr/bin/env python3
'''
Autor: Luiz Anísio

Extração do fold 12 (teste final) para todos os protocolos.

O fold 12 tem 471 acórdãos publicados em 25/05/2026, posteriores ao cutoff de todos os
modelos. Nenhum deles entrou em treino, validação ou teste: o fold inteiro é teste, e a
coluna 'alvo' da divisão não vale para ele. Desenho da análise: README_SUMMA_EXPERIMENTO.md, Passo 08.

O que o script faz:
  - Protocolos treinados: lê o 05_extracao_<p>_teste.yaml, troca só o filtro e a saída e roda
    o lbds-extrair, um processo por protocolo. O YAML derivado é temporário e não fica gravado.
  - a (zero-shot), prof (professor) e base (GPT-5): já têm o fold 12 extraído. São recortados
    das saídas completas de ./saida, sem nova inferência.
  - Confere os 471 IDs de cada saída e registra a execução em saida12/extracoes_fold12.csv.

Saídas em ./saida12, com o sufixo _fold12. A pasta ./saida é apenas lida.
Rodar de novo retoma o que falta: protocolos completos são pulados e o limite de tentativas
por documento é o mesmo do teste principal.

Com --graficos nada é extraído: se a extração de todos os protocolos terminou e a comparação já foi
feita, redesenha os gráficos a partir da planilha existente, sem recalcular notas nem estatísticas.

Exemplos:
  python 08_avalia_fold12.py --conferir              # confere modelos e IDs, sem gravar nada
  python 08_avalia_fold12.py                         # todos os protocolos
  python 08_avalia_fold12.py --protocolos d1 d1a d1b # só os informados
  python 08_avalia_fold12.py --graficos              # só atualiza os gráficos da comparação

Próximos passos: 09_compara_fold12.yaml (comparação) e 07_avaliacao_llm.py --fold12 (juízes).
'''

import argparse
import contextlib
import fcntl
import glob
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
from datetime import datetime

import pandas as pd
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PASTA_ORIGEM = os.path.join(SCRIPT_DIR, 'saida')      # extrações completas (somente leitura)
PASTA_FOLD12 = os.path.join(SCRIPT_DIR, 'saida12')
ARQUIVO_IDS = os.path.join(SCRIPT_DIR, 'dados', 'filtro_documentos_experimento_summa_fold12.csv')
ARQUIVO_CONTROLE = os.path.join(PASTA_FOLD12, 'extracoes_fold12.csv')
YAML_COMPARACAO = os.path.join(SCRIPT_DIR, '09_compara_fold12.yaml')
YAML_ORIGEM = '05_extracao_{protocolo}_teste.yaml'
SAIDA_PROTOCOLO = 'saida_qwen7b({protocolo})_fold12.parquet'

# Extrações completas que já contêm o fold 12: {protocolo: (origem em ./saida, saída em ./saida12)}
RECORTES = {
    'a': ('saida_qwen7b.parquet', 'saida_qwen7b(a)_fold12.parquet'),
    'prof': ('saida_or_235b.parquet', 'saida_or_235b(prof)_fold12.parquet'),
    'base': ('saida_oa_gpt5.parquet', 'saida_oa_gpt5(base)_fold12.parquet'),
}

# Tempo para o lbds-extrair gravar o parcial e liberar a GPU quando o job é interrompido
ESPERA_INTERRUPCAO_S = 90


# ---------------------------------------------------------------------------
# Protocolos e situação das saídas
# ---------------------------------------------------------------------------

def protocolos_treinados():
    """Protocolos com YAML de extração na etapa 05, em ordem natural (b, b16, c, d1, d1a, d2...)."""
    nomes = []
    for arquivo in glob.glob(os.path.join(SCRIPT_DIR, YAML_ORIGEM.format(protocolo='*'))):
        nomes.append(re.fullmatch(r'05_extracao_(.+)_teste\.yaml', os.path.basename(arquivo)).group(1))
    return sorted(nomes, key=lambda n: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', n)])


def caminho_saida(protocolo):
    nome = RECORTES[protocolo][1] if protocolo in RECORTES else SAIDA_PROTOCOLO.format(protocolo=protocolo)
    return os.path.join(PASTA_FOLD12, nome)


def carregar_ids():
    """IDs do fold 12, da lista versionada em dados/."""
    return set(pd.read_csv(ARQUIVO_IDS)['seq_documento_acordao'].astype(str).str.strip())


def situacao(protocolo, ids):
    """Situação da saída: None se não existe; senão total, faltam, estranhos, repetidos e erros."""
    arquivo = caminho_saida(protocolo)
    if not os.path.isfile(arquivo):
        return None
    df = pd.read_parquet(arquivo, columns=['chave', 'erro'])
    chaves = df['chave'].astype(str).str.strip()
    return {
        'total': len(df),
        'faltam': len(ids - set(chaves)),
        'estranhos': len(set(chaves) - ids),
        'repetidos': int(chaves.duplicated().sum()),
        'erros': int((df['erro'].fillna('').astype(str).str.strip() != '').sum()),
    }


def ids_conferem(sit):
    return sit is not None and not (sit['faltam'] or sit['estranhos'] or sit['repetidos'])


def descrever(sit):
    if sit is None:
        return 'não extraído'
    texto = f"{sit['total']} documentos, {sit['erros']} com erro"
    if not ids_conferem(sit):
        texto += (f" | IDs não conferem: {sit['faltam']} faltam, {sit['estranhos']} de fora do fold 12, "
                  f"{sit['repetidos']} repetidos")
    return texto


# ---------------------------------------------------------------------------
# Configuração derivada da etapa 05
# ---------------------------------------------------------------------------

def derivar_config(protocolo):
    """Configuração do 05_extracao_<p>_teste.yaml com o filtro e a saída do fold 12.

    Modelo, vLLM, geração e prompt são os do teste principal. As pastas passam a incluir a do
    script, porque o YAML temporário fica fora dela.
    """
    with open(os.path.join(SCRIPT_DIR, YAML_ORIGEM.format(protocolo=protocolo)), encoding='utf-8') as f:
        config = yaml.safe_load(f)
    config['entrada']['filtro'] = {'dataset_filtro': {'fold': 12}}   # sem 'alvo': o fold inteiro é teste
    config['saida']['arquivo'] = caminho_saida(protocolo)
    config['misc']['pastas_base'] = [SCRIPT_DIR]
    treinos = os.path.join(SCRIPT_DIR, 'treinos')
    if treinos not in config['misc']['pastas_modelos']:
        config['misc']['pastas_modelos'].append(treinos)
    return config


@contextlib.contextmanager
def yaml_temporario(protocolo):
    """Grava a configuração derivada em pasta temporária, removida ao final (inclusive em erro)."""
    with tempfile.TemporaryDirectory(prefix='fold12_') as pasta:
        caminho = os.path.join(pasta, f'extracao_{protocolo}_fold12.yaml')
        with open(caminho, 'w', encoding='utf-8') as f:
            yaml.safe_dump(derivar_config(protocolo), f, allow_unicode=True, sort_keys=False)
        yield caminho


def _tem_pesos(pasta):
    return any(glob.glob(os.path.join(glob.escape(pasta), padrao)) for padrao in ('*.safetensors', '*.bin'))


def validar_protocolo(protocolo, ids):
    """Confere, sem gravar nada, o que a extração do protocolo vai precisar.

    Returns:
        (detalhe, erros): modelo usado (ou origem do recorte) e lista de problemas.
    """
    if protocolo in RECORTES:
        origem = os.path.join(PASTA_ORIGEM, RECORTES[protocolo][0])
        if not os.path.isfile(origem):
            return origem, [f'arquivo não encontrado: {origem}']
        chaves = set(pd.read_parquet(origem, columns=['chave'])['chave'].astype(str).str.strip())
        faltam = len(ids - chaves)
        return f'recorte de saida/{RECORTES[protocolo][0]}', (
            [f'{faltam} documentos do fold 12 ausentes em {origem}'] if faltam else [])

    from lbds.extracao.batch import carregar_config, validar_config
    with yaml_temporario(protocolo) as caminho, contextlib.redirect_stdout(io.StringIO()):
        config = carregar_config(caminho)
        erros = [erro.splitlines()[0] for erro in validar_config(config)]
    modelo, lora = config['modelo']['caminho'], config['modelo'].get('lora') or ''
    # A pasta do treino pode existir só com métricas, sem os pesos
    for pasta in filter(None, (modelo, lora)):
        if os.path.isdir(pasta) and not _tem_pesos(pasta):
            erros.append(f'pasta sem pesos (*.safetensors): {pasta}')
    return f"{modelo}{f' + LoRA {lora}' if lora else ''}", erros


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def trava(nome, esperar=False):
    """Trava em saida12/<nome>.lock. Sem `esperar`, falha se outro processo já a tiver.

    A trava do lbds-extrair é pelo caminho do YAML, que aqui é temporário e muda a cada
    execução; sem esta, dois jobs poderiam gravar o mesmo parquet.
    """
    os.makedirs(PASTA_FOLD12, exist_ok=True)
    with open(os.path.join(PASTA_FOLD12, f'{nome}.lock'), 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX if esperar else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f


def registrar(protocolo, origem, modelo, sit):
    """Atualiza a linha do protocolo em extracoes_fold12.csv (o YAML derivado não fica gravado)."""
    from lbds import versao_completa
    linha = {'protocolo': protocolo, 'data': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
             'origem': origem, 'modelo': modelo, 'lbds': versao_completa(),
             'total': sit['total'], 'erros': sit['erros'],
             'arquivo': os.path.basename(caminho_saida(protocolo))}
    with trava('extracoes_fold12', esperar=True):
        df = pd.DataFrame([linha])
        if os.path.isfile(ARQUIVO_CONTROLE):
            anterior = pd.read_csv(ARQUIVO_CONTROLE)
            df = pd.concat([anterior[anterior['protocolo'] != protocolo], df])
        df.to_csv(ARQUIVO_CONTROLE, index=False)


def recortar(protocolo, ids):
    """Copia o fold 12 da extração completa, sem as notas de juiz que ela possa ter."""
    df = pd.read_parquet(os.path.join(PASTA_ORIGEM, RECORTES[protocolo][0]))
    df = df[df['chave'].astype(str).str.strip().isin(ids)].drop(columns=['avaliacao'], errors='ignore')
    temporario = caminho_saida(protocolo) + '.tmp'
    df.to_parquet(temporario, index=False)
    os.replace(temporario, caminho_saida(protocolo))
    return 0


def extrair(protocolo, arquivo_trava):
    """Roda o lbds-extrair com o YAML temporário e retorna o código de saída."""
    with yaml_temporario(protocolo) as caminho:
        # O filho herda a trava: ela só é liberada quando a extração realmente termina
        processo = subprocess.Popen([sys.executable, '-m', 'lbds', 'extrair', '--config', caminho],
                                    cwd=SCRIPT_DIR, pass_fds=(arquivo_trava.fileno(),))
        try:
            return processo.wait()
        except BaseException as e:
            # Ctrl+C já chega ao filho pelo terminal; no fim do job (SIGTERM) é preciso repassar
            if not isinstance(e, KeyboardInterrupt):
                processo.send_signal(signal.SIGINT)
            try:
                processo.wait(timeout=ESPERA_INTERRUPCAO_S)
            except subprocess.TimeoutExpired:
                processo.kill()
                processo.wait()
            raise


def processar(protocolo, ids, modelo):
    """Extrai (ou recorta) o protocolo e confere a saída. Retorna True se os 471 IDs conferem."""
    try:
        with trava(os.path.basename(caminho_saida(protocolo))) as arquivo_trava:
            if protocolo in RECORTES:
                origem = f'saida/{RECORTES[protocolo][0]}'
                codigo = recortar(protocolo, ids)
            else:
                origem = YAML_ORIGEM.format(protocolo=protocolo)
                codigo = extrair(protocolo, arquivo_trava)
            sit = situacao(protocolo, ids)
            print(f'  [{protocolo}] {descrever(sit)}', flush=True)
            if codigo != 0:
                print(f'  ❌ [{protocolo}] lbds-extrair terminou com código {codigo}', flush=True)
                return False
            if not ids_conferem(sit):
                print(f'  ❌ [{protocolo}] a saída não corresponde ao fold 12', flush=True)
                return False
            registrar(protocolo, origem, modelo, sit)
            return True
    except BlockingIOError:
        print(f'  ❌ [{protocolo}] já está em execução em outro processo', flush=True)
        return False


# ---------------------------------------------------------------------------
# Gráficos da comparação
# ---------------------------------------------------------------------------

def extracao_finalizada(protocolo, ids):
    """True se a saída tem os 471 IDs e não há mais tentativas a fazer.

    Documentos com JSON inválido em todas as tentativas continuam com erro. O registro em
    extracoes_fold12.csv, feito quando o lbds-extrair termina, separa esse caso de uma extração
    ainda em andamento.
    """
    sit = situacao(protocolo, ids)
    if not ids_conferem(sit):
        return False
    if protocolo in RECORTES or sit['erros'] == 0:
        return True
    return os.path.isfile(ARQUIVO_CONTROLE) and protocolo in set(pd.read_csv(ARQUIVO_CONTROLE)['protocolo'])


def atualizar_graficos(protocolos, ids):
    """Redesenha os gráficos da comparação do fold 12. Retorna o código de saída do lbds-comparar."""
    faltam = [p for p in protocolos if not extracao_finalizada(p, ids)]
    if faltam:
        sys.exit(f'❌ Gráficos não atualizados: extração não finalizada em {" ".join(faltam)}')

    with open(YAML_COMPARACAO, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    planilha = os.path.join(SCRIPT_DIR, config['saida']['pasta'], f"{config['saida']['arquivo_base']}.xlsx")
    comando = f'lbds-comparar --config {os.path.basename(YAML_COMPARACAO)}'
    if not os.path.isfile(planilha):
        sys.exit(f'❌ Gráficos não atualizados: a comparação ainda não foi feita. Rode: {comando}')
    # Extração mais nova que a planilha: os gráficos misturariam dados de momentos diferentes
    entradas = [m['arquivo'] for m in (config['modelo_base'], *config['modelos_comparacao'])]
    novas = [a for a in entradas if os.path.getmtime(os.path.join(SCRIPT_DIR, a)) > os.path.getmtime(planilha)]
    if novas:
        sys.exit(f'❌ Gráficos não atualizados: extrações mais novas que a comparação ({", ".join(novas)}).\n'
                 f'   Refaça a comparação completa: {comando}')

    print('Extração finalizada: atualizando os gráficos da comparação\n', flush=True)
    return subprocess.run([sys.executable, '-m', 'lbds', 'comparar', '--config', YAML_COMPARACAO, '--graficos'],
                          cwd=SCRIPT_DIR).returncode


def main():
    todos = [*RECORTES, *protocolos_treinados()]
    parser = argparse.ArgumentParser(description='Extração do fold 12 (teste final) do SUMMA')
    parser.add_argument('--protocolos', nargs='+', default=todos,
                        help=f'Protocolos a processar (padrão: todos — {" ".join(todos)})')
    parser.add_argument('--conferir', action='store_true',
                        help='Mostra a situação, os modelos e os problemas encontrados; não grava nada')
    parser.add_argument('--graficos', action='store_true',
                        help='Só atualiza os gráficos da comparação, se a extração de todos já terminou')
    args = parser.parse_args()
    if args.graficos and (args.conferir or args.protocolos != todos):
        parser.error('--graficos vale para todos os protocolos e não combina com --conferir nem --protocolos')

    protocolos = list(dict.fromkeys(p.lower() for p in args.protocolos))
    desconhecidos = [p for p in protocolos if p not in todos]
    if desconhecidos:
        parser.error(f'protocolos desconhecidos: {desconhecidos}')

    ids = carregar_ids()
    integras = pd.read_parquet(os.path.join(SCRIPT_DIR, 'dados', 'integras_experimento_summa_novos.parquet'),
                               columns=['seq_documento_acordao', 'fold'])
    if set(integras.loc[integras['fold'] == 12, 'seq_documento_acordao'].astype(str)) != ids:
        sys.exit('❌ Os documentos do fold 12 nas íntegras diferem da lista em dados/')
    print(f'Fold 12: {len(ids)} documentos | saídas em {PASTA_FOLD12}\n')

    if args.graficos:
        sys.exit(atualizar_graficos(todos, ids))

    # Tudo é validado antes da primeira extração, para um job longo não falhar no meio
    pendentes, com_problema = {}, []
    for p in protocolos:
        sit = situacao(p, ids)
        if ids_conferem(sit) and (sit['erros'] == 0 or p in RECORTES):
            print(f'  ✓ {p:>5}: completo — {descrever(sit)}')
            continue
        modelo, erros = validar_protocolo(p, ids)
        print(f"  {'✗' if erros else '→'} {p:>5}: {descrever(sit)} | {modelo}")
        for erro in erros:
            print(f'           {erro}')
        pendentes[p] = modelo
        if erros:
            com_problema.append(p)

    if args.conferir:
        print(f'\n{len(pendentes)} a processar, {len(com_problema)} com problema. Nada foi gravado.')
        sys.exit(1 if com_problema else 0)
    if com_problema:
        sys.exit(f'\n❌ Nada foi executado. Corrija ou retire de --protocolos: {" ".join(com_problema)}')

    # O fim do job (SIGTERM) passa pela limpeza do YAML temporário
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    falhas = []
    for i, (p, modelo) in enumerate(pendentes.items(), 1):
        print(f'\n=== [{i}/{len(pendentes)}] {p} — {datetime.now():%Y-%m-%d %H:%M:%S} ===', flush=True)
        if not processar(p, ids, modelo):
            falhas.append(p)

    print(f'\n{len(pendentes) - len(falhas)} protocolo(s) concluído(s), {len(falhas)} com falha.')
    if falhas:
        sys.exit(f'❌ Falhas: {" ".join(falhas)} (rode de novo para retomar)')


if __name__ == '__main__':
    main()
