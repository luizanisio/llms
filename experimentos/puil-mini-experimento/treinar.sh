#!/bin/bash
# PUIL-MINI · treinos locais (RTX 3060): puil_full, puil_lora_full e puil_lora, nessa ordem.
# O puil_lora_etapas roda à parte:
#   python ../../src/treinar_unsloth.py --treinar 04_treinar_puil_lora_etapas.yaml --reset
# Detalhes e valores de referência de cada teste: cabeçalho do respectivo 04_treinar_puil_*.yaml.
# Uso (dentro desta pasta, com o env ativo): bash treinar.sh

python ../../src/treinar_unsloth.py --treinar 04_treinar_puil_full.yaml --reset

python ../../src/treinar_unsloth.py --treinar 04_treinar_puil_lora_full.yaml --reset

python ../../src/treinar_unsloth.py --treinar 04_treinar_puil_lora.yaml --reset

