# -*- coding: utf-8 -*-
"""
Monta, a partir dos checkpoints LoRA, as pastas dos treinos com etapas LoRA e Full (Summa).

Usado por retreino_1_monta_prontos.sh e retreino_2_prepara_treino.sh. Motivo e roteiro:
TODO_CORRECAO_MERGE_FULL_LORA.md, na raiz do repositório.

    treinos/<modelo>(<p>)--erro-merge   pasta antiga, renomeada pelo usuário; nunca é alterada
    treinos/<modelo>(<p>)--montando     pasta nova enquanto é gravada
    treinos/<modelo>(<p>)               pasta nova, só com esse nome depois de pronta

- Full → LoRA: soma o LoRA ao modelo Full antigo. O modelo fica pronto, sem novo treino.
- LoRA → Full: soma o LoRA ao modelo base e deixa o estado em "última etapa LoRA concluída".
  O lbds-treinar continua na primeira etapa Full.

Todos os protocolos pedidos são conferidos antes de gravar o primeiro.

Uso:
    python retreino_monta_pasta.py montar d1 d2 ...
    python retreino_monta_pasta.py avaliar d1 ...    # eval_loss do modelo pronto (Full → LoRA; usa GPU)
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

import yaml

AQUI = os.path.dirname(os.path.abspath(__file__))
SUFIXO_ANTIGA, SUFIXO_PARCIAL = "--erro-merge", "--montando"
REGISTRO = "montagem.json"
INDICE = "model.safetensors.index.json"


class Problema(Exception):
    """Impede a montagem do protocolo; a mensagem é mostrada ao usuário."""


# -----------------------------------------------------------------------------
# Leitura
# -----------------------------------------------------------------------------
def ler_json(*partes):
    with open(os.path.join(*partes), encoding="utf-8") as f:
        return json.load(f)


def ler_jsonl(*partes):
    with open(os.path.join(*partes), encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def gravar_json(dados, *partes):
    with open(os.path.join(*partes), "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def gravar_jsonl(registros, *partes):
    with open(os.path.join(*partes), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in registros)


def ler_yaml(protocolo):
    arquivo = os.path.join(AQUI, f"04_treinar_{protocolo}.yaml")
    if not os.path.isfile(arquivo):
        raise Problema(f"{os.path.basename(arquivo)} não encontrado")
    with open(arquivo, encoding="utf-8") as f:
        return yaml.safe_load(f)


def pasta_do_modelo(cfg):
    return os.path.join(AQUI, cfg["modelo"]["saida"])


def arquivos_de_pesos(pasta):
    """Caminhos dos pesos do modelo completo; Problema se faltar algum ou se estiver cortado."""
    from safetensors import safe_open
    nomes = ["model.safetensors"]
    if os.path.isfile(os.path.join(pasta, INDICE)):
        nomes = sorted(set(ler_json(pasta, INDICE)["weight_map"].values()))
    for nome in nomes:
        arquivo = os.path.join(pasta, nome)
        if not os.path.isfile(arquivo):
            raise Problema(f"falta {nome} em {pasta}")
        try:
            with safe_open(arquivo, framework="pt"):
                pass
        except Exception as e:
            raise Problema(f"{arquivo} está incompleto ou ilegível ({e})")
    return [os.path.join(pasta, nome) for nome in nomes]


def melhor_step(metricas, etapa):
    """(step do treino inteiro, eval_loss) do checkpoint de menor eval_loss da etapa."""
    avaliados = {}
    for r in metricas:
        if r.get("etapa_index") == etapa and r.get("eval_loss") is not None:
            avaliados.setdefault(r["step_global"], r["eval_loss"])
    if not avaliados:
        raise Problema(f"training_metrics.jsonl não tem eval_loss da etapa {etapa + 1}")
    step = min(avaliados, key=avaliados.get)
    return step, avaliados[step]


def nome_checkpoint(step):
    return f"checkpoint-{step:05d}"


# -----------------------------------------------------------------------------
# Conferência
# -----------------------------------------------------------------------------
def conferir(protocolo):
    """Confere tudo o que a montagem usa e devolve o plano; None se a pasta já está montada."""
    cfg = ler_yaml(protocolo)
    nova = pasta_do_modelo(cfg)
    antiga, parcial = nova + SUFIXO_ANTIGA, nova + SUFIXO_PARCIAL
    if os.path.exists(nova):
        if os.path.isfile(os.path.join(nova, REGISTRO)):
            return None
        if os.path.isdir(antiga):
            raise Problema(f"já existem {nova} (não montada por este script) e {antiga}")
        raise Problema(f"renomeie a pasta antiga antes de montar:\n    mv \"{nova}\" \"{antiga}\"")
    if not os.path.isdir(antiga):
        raise Problema(f"pasta antiga não encontrada: {antiga}")
    if os.path.exists(parcial) and not os.path.isfile(os.path.join(parcial, REGISTRO)):
        raise Problema(f"{parcial} não foi criada por este script: verifique e remova")

    for arq in ("curriculum_metrics.jsonl", "curriculum_state.json", "tokenizer_config.json",
                os.path.join("treinamento", "training_metrics.jsonl")):
        if not os.path.isfile(os.path.join(antiga, arq)):
            raise Problema(f"falta {arq} em {antiga}")
    if os.path.isfile(os.path.join(antiga, "lora_mesclado.json")):
        raise Problema(f"{antiga} já tem o LoRA incorporado (lora_mesclado.json)")
    if ler_json(antiga, "curriculum_state.json").get("status") != "finished":
        raise Problema(f"o treino de {antiga} não foi concluído")

    eventos = ler_jsonl(antiga, "curriculum_metrics.jsonl")
    tipos = {e["step_index"]: e["tipo"] for e in eventos if e["event"] == "etapa_inicio"}
    tipos = [tipos[i] for i in sorted(tipos)]
    do_yaml = [d["tipo"] for d in cfg["curriculum"]["divisao"] if d.get("tipo")]
    fins = [e for e in eventos if e["event"] == "etapa_fim"]
    if tipos != do_yaml or len(fins) != len(tipos):
        raise Problema(f"as etapas do treino antigo ({tipos}) não são as do YAML ({do_yaml})")
    if set(tipos) != {"lora", "full"}:
        raise Problema(f"não mistura etapas LoRA e Full: {tipos}")

    pronto = tipos[-1] == "lora"
    etapa = len(tipos) - 1 if pronto else tipos.index("full") - 1  # última etapa LoRA a incorporar
    primeira_lora = tipos.index("lora")
    if (pronto and "full" in tipos[primeira_lora:]) or (not pronto and "lora" in tipos[etapa + 1:]):
        raise Problema(f"sequência de etapas não prevista: {tipos}")

    metricas = ler_jsonl(antiga, "treinamento", "training_metrics.jsonl")
    step, loss = melhor_step(metricas, etapa)
    checkpoint = os.path.join(antiga, "chkpt", nome_checkpoint(step))
    for arq in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        if not os.path.isfile(os.path.join(checkpoint, arq)):
            raise Problema(f"falta {arq} em {checkpoint}")
    offset = fins[etapa - 1]["step_offset_acumulado"] if etapa else 0
    global_step = ler_json(checkpoint, "trainer_state.json")["global_step"]
    if offset + global_step != step:
        raise Problema(f"{checkpoint} não é da etapa {etapa + 1}: step {global_step} dela, que começa em {offset}")
    from safetensors import safe_open
    try:
        with safe_open(os.path.join(checkpoint, "adapter_model.safetensors"), framework="pt") as f:
            assert any("lora_B" in k for k in f.keys()), "sem camadas LoRA"
    except Exception as e:
        raise Problema(f"adaptador incompleto ou ilegível em {checkpoint} ({e})")

    if pronto:
        base = antiga  # o modelo salvo é o da última etapa Full, sobre o qual o LoRA foi treinado
        registrado = ler_json(antiga, "metrics_summary.json").get("best_checkpoint_step")
        if registrado != step:
            raise Problema(f"o melhor checkpoint do metrics_summary.json ({registrado}) não é o das métricas ({step})")
    else:
        from lbds.core.util import Util
        nome = cfg["modelo"]["base_model_name"]
        base = Util.buscar_caminho_modelo(nome, AQUI, cfg["misc"]["pastas_modelos"], AQUI)
        if not os.path.isdir(base):
            raise Problema(f"modelo base '{nome}' não está em nenhuma das pastas de misc.pastas_modelos")
    pesos = arquivos_de_pesos(base)
    return {"protocolo": protocolo, "nova": nova, "antiga": antiga, "parcial": parcial, "tipos": tipos,
            "pronto": pronto, "etapa": etapa, "step": step, "eval_loss": loss, "checkpoint": checkpoint,
            "base": base, "bytes": sum(map(os.path.getsize, pesos)), "eventos": eventos, "metricas": metricas,
            "fins": fins}


def conferir_base_full(plano):
    """Full → LoRA: o modelo salvo tem de ser o da etapa Full, sem nada do LoRA.

    Compara com o melhor checkpoint daquela etapa. Se ele não foi copiado, só avisa.
    """
    from safetensors import safe_open
    etapa = plano["tipos"].index("lora") - 1
    step, _ = melhor_step(plano["metricas"], etapa)
    pasta = os.path.join(plano["antiga"], "chkpt", nome_checkpoint(step))
    if not os.path.isdir(pasta):
        return f"não conferido ({nome_checkpoint(step)}, da etapa Full, não está em chkpt/)"

    def abrir(origem):
        return {k: (f, arq) for arq in arquivos_de_pesos(origem)
                for f in [safe_open(arq, framework="pt", device="cpu")] for k in f.keys()}
    salvos, originais = abrir(plano["antiga"]), abrir(pasta)
    comuns = sorted(set(salvos) & set(originais))
    if not comuns:
        raise Problema(f"{pasta} e {plano['antiga']} não têm pesos em comum")
    for nome in comuns:
        a, b = salvos[nome][0].get_tensor(nome), originais[nome][0].get_tensor(nome)
        if a.shape != b.shape or not bool((a == b.to(a.dtype)).all()):
            raise Problema(f"o modelo de {plano['antiga']} não é o da etapa Full ({nome} difere de "
                           f"{nome_checkpoint(step)}): somar o LoRA poderia aplicá-lo em dobro")
    return f"igual ao {nome_checkpoint(step)} da etapa Full ({len(comuns)} tensores)"


# -----------------------------------------------------------------------------
# Montagem
# -----------------------------------------------------------------------------
def copiar_registros(plano):
    """Copia a pasta antiga sem pesos nem checkpoints e sem o que descreve o modelo errado."""
    fora = ["chkpt", "*.safetensors", INDICE, "adapter_config.json", ".ipynb_checkpoints", "_merge_tmp"]
    if not plano["pronto"]:
        # Arquivos da etapa Full antiga: o novo treino grava os dele
        fora += ["*.png", "metrics_stream.jsonl", "metrics_summary.json", "RESUMO_TREINO.md",
                 "relatorio_treinamento.md", "relatorio_estatistico.md", "uso_hardware*", "treinamento_eventos.md"]
    shutil.copytree(plano["antiga"], plano["parcial"], ignore=shutil.ignore_patterns(*fora), dirs_exist_ok=True)
    # Cartão gerado pelo PEFT: descreve o modelo como adaptador
    leiame = os.path.join(plano["parcial"], "README.md")
    if os.path.isfile(leiame):
        with open(leiame, encoding="utf-8") as f:
            do_peft = "library_name: peft" in f.read()
        if do_peft:
            os.remove(leiame)


def cortar_na_ultima_lora(plano):
    """LoRA → Full: deixa nos registros só as etapas LoRA, e o estado pronto para a primeira Full."""
    etapa, eventos, destino = plano["etapa"], plano["eventos"], plano["parcial"]
    corte = next(i for i, e in enumerate(eventos) if e.get("step_index") == etapa + 1)
    fim = plano["fins"][etapa]
    gravar_jsonl(eventos[:corte], destino, "curriculum_metrics.jsonl")
    gravar_jsonl([r for r in plano["metricas"] if (r.get("etapa_index") or 0) <= etapa],
                 destino, "treinamento", "training_metrics.jsonl")
    chaves = ("step_offset_acumulado", "epoch_offset_acumulado", "instancias_acumuladas", "tokens_acumulados")
    gravar_json({"current_step": etapa, "status": "completed", "alias": fim["alias"],
                 "updated_at": datetime.now().isoformat(), **{k: fim[k] for k in chaves}},
                destino, "curriculum_state.json")

    # O lbds-treinar recria estes dois ao iniciar: o trecho das etapas LoRA fica à parte
    origem = os.path.join(plano["antiga"], "treinamento", "treinamento_eventos.md")
    if os.path.isfile(origem):
        with open(origem, encoding="utf-8") as f:
            texto = f.read()
        inicio_full = re.search(r"^### \[[^\]]*\] ETAPA CURRICULUM:[^\n]*\n+- \*\*Etapa:\*\* %d\n" % (etapa + 1),
                                texto, flags=re.M)
        if not inicio_full:
            raise Problema(f"início da etapa {etapa + 2} não encontrado em {origem}")
        with open(os.path.join(destino, "treinamento", "treinamento_eventos_etapas_lora.md"), "w", encoding="utf-8") as f:
            f.write(texto[:inicio_full.start()])
    origem = os.path.join(plano["antiga"], "treinamento", "uso_hardware.csv")
    if os.path.isfile(origem):
        limite = fim["timestamp"][:19].replace("T", " ")
        with open(origem, encoding="utf-8", newline="") as f:
            linhas = list(csv.reader(f))
        with open(os.path.join(destino, "treinamento", "uso_hardware_etapas_lora.csv"), "w",
                  encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(linhas[:1] + [
                li for li in linhas[1:] if li and li[0] <= limite and f"Preparando Etapa {etapa + 1} " not in li[4]])


def registrar_evento(pasta, arquivo, titulo, detalhes):
    with open(os.path.join(pasta, "treinamento", arquivo), "a", encoding="utf-8") as f:
        f.write(f"\n### [{datetime.now():%Y-%m-%d %H:%M:%S}] {titulo}\n\n{detalhes}\n")


def montar(plano):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from lbds import versao_completa
    from lbds.treinamento.model_loader import ModelLoader

    parcial, etapa = plano["parcial"], plano["etapa"]
    fim = plano["fins"][etapa]
    conferencia = conferir_base_full(plano) if plano["pronto"] else "modelo base"
    print(f"  base: {plano['base']}\n        {conferencia}")

    if os.path.exists(parcial):
        print("  refazendo a montagem interrompida")
        shutil.rmtree(parcial)
    os.makedirs(parcial)
    registro = {"protocolo": plano["protocolo"], "concluida": False,
                "ordem": "Full → LoRA" if plano["pronto"] else "LoRA → Full",
                "origem": plano["antiga"], "checkpoint": os.path.basename(plano["checkpoint"]),
                "etapa_lora": fim["alias"], "eval_loss_checkpoint": plano["eval_loss"],
                "base": plano["base"], "conferencia_base": conferencia,
                "data": datetime.now().isoformat(timespec="seconds"), "lbds": versao_completa()}
    gravar_json(registro, parcial, REGISTRO)
    copiar_registros(plano)

    modelo = AutoModelForCausalLM.from_pretrained(plano["base"], dtype=torch.bfloat16)
    modelo = PeftModel.from_pretrained(modelo, plano["checkpoint"])
    camadas = ModelLoader.salvar_lora_mesclado(modelo, plano["base"], parcial,
                                               info={"ultimo_checkpoint_step": fim["step_offset_acumulado"]})
    del modelo
    print(f"  LoRA de {registro['checkpoint']} (eval_loss {plano['eval_loss']}) somado em {camadas} camadas")

    try:  # lb-ds a partir da 0.3.1: de que etapa é o modelo salvo
        from lbds.treinamento import retomada
        retomada.registrar_modelo(parcial, retomada.COMPLETO, etapa_index=etapa, alias=fim["alias"], tipo="lora",
                                  fusao=False, origem=os.path.basename(__file__))
    except ImportError:
        pass

    detalhes = (f"- **Origem:** `{plano['antiga']}`\n- **Checkpoint LoRA:** {registro['checkpoint']} "
                f"(etapa '{fim['alias']}', eval_loss {plano['eval_loss']})\n- **Somado a:** `{plano['base']}`\n"
                f"- **Camadas:** {camadas}\n- **lb-ds:** {registro['lbds']}")
    if plano["pronto"]:
        registrar_evento(parcial, "treinamento_eventos.md", "LORA INCORPORADO AO MODELO SALVO, SEM NOVO TREINO", detalhes)
        resumo = os.path.join(parcial, "RESUMO_TREINO.md")
        if os.path.isfile(resumo):
            with open(resumo, encoding="utf-8") as f:
                titulo, resto = f.read().split("\n", 1)
            aviso = (f"\n> **LoRA incorporado em {datetime.now():%d/%m/%Y}, sem novo treino.** O modelo salvo por este "
                     f"treino não tinha as etapas LoRA. Esta pasta foi montada com o `{registro['checkpoint']}` somado "
                     f"ao modelo da etapa Full (`{REGISTRO}`). Os `eval_loss` e a verificação abaixo são do modelo em "
                     f"memória no treino, com a base em {ler_yaml(plano['protocolo'])['treinamento'].get('nbits')} bits.\n")
            with open(resumo, "w", encoding="utf-8") as f:
                f.write(f"{titulo}\n{aviso}{resto}")
    else:
        cortar_na_ultima_lora(plano)
        registrar_evento(parcial, "treinamento_eventos_etapas_lora.md", "PASTA PREPARADA PARA AS ETAPAS FULL", detalhes)

    registro.update(concluida=True, camadas=camadas)
    gravar_json(registro, parcial, REGISTRO)
    os.rename(parcial, plano["nova"])
    print(f"  {'modelo pronto' if plano['pronto'] else 'pasta pronta para treinar'}: {plano['nova']}")


def comando_montar(protocolos):
    planos, problemas = [], []
    for p in protocolos:
        try:
            plano = conferir(p)
            if plano is None:
                print(f"{p}: já montado. Pulando.")
            else:
                planos.append(plano)
                print(f"{p}: {' → '.join(plano['tipos'])} | {os.path.basename(plano['checkpoint'])} | "
                      f"eval_loss {plano['eval_loss']}")
        except Problema as e:
            problemas.append(f"{p}: {e}")
        except (OSError, KeyError, ValueError) as e:
            problemas.append(f"{p}: registro ausente ou ilegível na pasta antiga ({type(e).__name__}: {e})")
    if planos:
        livre = shutil.disk_usage(os.path.dirname(planos[0]["nova"])).free
        preciso = int(sum(pl["bytes"] for pl in planos) * 1.05)
        print(f"Disco: {preciso / 1e9:.0f} GB necessários, {livre / 1e9:.0f} GB livres")
        if livre < preciso:
            problemas.append("espaço em disco insuficiente")
    if problemas:
        sys.exit("\nERRO: nada foi gravado.\n\n" + "\n".join(f"- {x}" for x in problemas))
    for i, plano in enumerate(planos, 1):
        print(f"\n[{i}/{len(planos)}] {plano['protocolo']}: {datetime.now():%d/%m/%Y %H:%M:%S}", flush=True)
        try:
            montar(plano)
        except Problema as e:
            sys.exit(f"\nERRO em {plano['protocolo']}: {e}\nOs anteriores estão prontos; este não foi montado.")


# -----------------------------------------------------------------------------
# Avaliação do modelo pronto
# -----------------------------------------------------------------------------
def medir_eval_loss(cfg, nova):
    """eval_loss do modelo da pasta, em 16 bits, na validação da última etapa.

    Usa o trainer do lb-ds com um YAML temporário que tem o modelo como base e outra pasta de
    saída: nada é gravado na pasta do modelo.
    """
    from lbds.treinamento.trainer import LLMsTrainer
    with tempfile.TemporaryDirectory(prefix="retreino_eval_", ignore_cleanup_errors=True) as tmp:
        cfg = json.loads(json.dumps(cfg))
        cfg["misc"]["pastas_base"] = [AQUI]
        cfg["curriculum"]["divisao"] = [{**cfg["curriculum"]["divisao"][-1], "tipo": "full"}]
        cfg["modelo"] = {"base_model_name": nova, "saida": os.path.join(tmp, "saida")}
        cfg["treinamento"].update(nbits=16, resume_from_checkpoint=False)
        arquivo = os.path.join(tmp, "avaliar.yaml")
        with open(arquivo, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        t = LLMsTrainer(arquivo)
        if t._base_pesos != nova:
            raise RuntimeError(f"modelo avaliado não é o da pasta: {t._base_pesos}")
        etapa = t._etapas[0]
        t._aplicar_etapa_curriculum(0, etapa)
        t.trainer = t._build_trainer(etapa_index=0, etapa_alias=etapa.alias, etapa=etapa)
        valor = t.trainer.evaluate()["eval_loss"]
        from lbds.core.sysinfo import MemoryLogger
        MemoryLogger.finalizar()
        return valor


def avaliar(protocolo):
    cfg = ler_yaml(protocolo)
    nova = pasta_do_modelo(cfg)
    if not os.path.isfile(os.path.join(nova, REGISTRO)):
        sys.exit(f"ERRO: {nova} ainda não foi montada")
    registro, resumo = ler_json(nova, REGISTRO), ler_json(nova, "metrics_summary.json")
    if registro["ordem"] != "Full → LoRA":
        sys.exit(f"ERRO: {protocolo} ainda tem etapas a treinar; o eval dele é o do treino")
    if resumo.get("eval_loss_mesclado") is not None:
        print(f"{protocolo}: já avaliado. Pulando.")
        return
    valor = medir_eval_loss(cfg, nova)
    conjunto = "etapa" if cfg["curriculum"]["divisao"][-1].get("dataset_filtro") else "global"
    resumo.update(eval_loss_mesclado=valor, eval_loss_mesclado_conjunto=conjunto)
    gravar_json(resumo, nova, "metrics_summary.json")
    arquivo = os.path.join(nova, "RESUMO_TREINO.md")
    if os.path.isfile(arquivo):
        with open(arquivo, encoding="utf-8") as f:
            linhas = f.read().split("\n")
        posicao = max((i for i, li in enumerate(linhas) if li.startswith("| eval_loss")), default=None)
        if posicao is not None:
            linhas.insert(posicao + 1, f"| eval_loss do modelo mesclado salvo (16 bits, validação {conjunto}) | {valor:.6f} |")
            with open(arquivo, "w", encoding="utf-8") as f:
                f.write("\n".join(linhas))
    registrar_evento(nova, "treinamento_eventos.md", "MODELO MESCLADO AVALIADO",
                     f"- **eval_loss (16 bits, validação {conjunto}):** {valor:.6f}\n"
                     f"- **eval_loss do checkpoint no treino:** {registro['eval_loss_checkpoint']}")


def comando_avaliar(protocolos):
    falhas = []
    for p in protocolos:
        print(f"\nAvaliando {p}: {datetime.now():%d/%m/%Y %H:%M:%S}", flush=True)
        # Um processo por modelo, para liberar a GPU
        if subprocess.run([sys.executable, os.path.abspath(__file__), "avaliar-um", p]).returncode:
            falhas.append(p)
    print(f"\n{'protocolo':<10}{'no treino':>12}{'mesclado':>12}{'diferença':>12}")
    for p in protocolos:
        nova = pasta_do_modelo(ler_yaml(p))
        try:
            treino = ler_json(nova, REGISTRO)["eval_loss_checkpoint"]
            valor = ler_json(nova, "metrics_summary.json")["eval_loss_mesclado"]
            print(f"{p:<10}{treino:>12.4f}{valor:>12.4f}{(valor - treino) / treino:>+12.1%}")
        except (OSError, KeyError):
            print(f"{p:<10}{'não avaliado':>24}")
    if falhas:
        sys.exit(f"\nERRO: avaliação não concluída: {', '.join(falhas)}. Os modelos montados não foram alterados.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("comando", choices=["montar", "avaliar", "avaliar-um"])
    ap.add_argument("protocolos", nargs="+")
    args = ap.parse_args()
    os.chdir(AQUI)
    import lbds
    if tuple(int(n) for n in lbds.__version__.split(".")[:2]) < (0, 3):
        sys.exit(f"ERRO: requer o lb-ds 0.3.0 ou mais novo (instalado: {lbds.__version__})")
    if args.comando == "montar":
        comando_montar(args.protocolos)
    elif args.comando == "avaliar":
        comando_avaliar(args.protocolos)
    else:
        avaliar(args.protocolos[0])
