#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../system"

ALGO="${ALGO:-FedUnlearnFedQUIT}"
SEED="${SEED:-0}"
DEV="${DEV:-cuda}"
UE="${UE:-5}"   # unlearning epochs, UE=2 for FedEraser
BASE="-data bloodmnist -ncl 8 -nc 20 -m CNN -ptr 150 -lbs 64 -ls 1 -lr 0.005 -rr 5 -dev $DEV -sd $SEED -useed $SEED"

# client-level forgetting, with relearning durability
python main.py $BASE -algo "$ALGO" -ue $UE -go A_main -ug client -ufc 0 -crr -rle -rlep 3 -seqc 0,1,2

# class-level forgetting
python main.py $BASE -algo "$ALGO" -ue $UE -go C_class -ug class -ufcls 2

# sample-level forgetting
python main.py $BASE -algo "$ALGO" -ue $UE -go D_sample -ug sample -ufc 0 -usr 0.1

# backdoor erasure
python main.py $BASE -algo "$ALGO" -ue $UE -go E_backdoor -ug client -ufc 0 -bd -bdt 1 -rle -rlep 3

# stronger backbone
python main.py -data bloodmnist -ncl 8 -nc 20 -m ResNet18 -ptr 150 -ue $UE -rr 5 -lbs 64 -ls 1 \
               -dev $DEV -go H_resnet -ug client -ufc 0 -algo "$ALGO" -sd $SEED -useed $SEED

# 3D volumetric classification
python main.py -data nodule3d -ncl 2 -nc 20 -m CNN3D -ptr 60 -ue $UE -rr 5 -lbs 32 -ls 1 \
               -dev $DEV -go D3D -ug client -ufc 0 -algo "$ALGO" -sd $SEED -useed $SEED
