#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../system"

ALGO="${ALGO:-FedUnlearnFedQUIT}"
SEED="${SEED:-0}"
DEV="${DEV:-cuda}"
UE="${UE:-5}"   # unlearning epochs, UE=2 for FedEraser
SEEDS="-sd $SEED -useed $SEED"

# closed-set VQA, small dual-encoder
python main.py -data pathvqa -nc 12 -m VQANet -ncl 30 -ptr 150 -ue $UE -rr 5 -lbs 64 -ls 2 -lr 0.01 \
               -dev $DEV -go VQA -ug client -ufc 0 -algo "$ALGO" $SEEDS -savemodel

# closed-set VQA, ResNet-18 + frozen DistilBERT
python main.py -data pathvqa_vlm -nc 12 -m VQANetVLM -ncl 30 -ptr 150 -ue $UE -rr 5 -lbs 32 -ls 2 -lr 0.005 \
               -dev $DEV -go VLM -ug client -ufc 0 -algo "$ALGO" $SEEDS -savemodel

# open-ended VQA (token accuracy)
python main.py -data pathvqagen -nc 12 -m VQAGenNet -ncl 256 -ptr 150 -ue $UE -rr 5 -lbs 64 -ls 2 -lr 0.01 \
               -dev $DEV -go VQAG -ug client -ufc 0 -algo "$ALGO" $SEEDS -savemodel

# finer granularities
python main.py -data pathvqa -nc 12 -m VQANet -ncl 30 -ptr 150 -ue $UE -rr 5 -lbs 64 -ls 2 -lr 0.01 \
               -dev $DEV -go VQAC -ug class -ufcls 2 -algo "$ALGO" $SEEDS
python main.py -data pathvqa -nc 12 -m VQANet -ncl 30 -ptr 150 -ue $UE -rr 5 -lbs 64 -ls 2 -lr 0.01 \
               -dev $DEV -go VQAS -ug sample -ufc 0 -usr 0.1 -algo "$ALGO" $SEEDS
