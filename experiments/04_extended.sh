#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../system"

ALGO="${ALGO:-FedUnlearnPUF}"
SEED="${SEED:-0}"
DEV="${DEV:-cuda}"
UE="${UE:-5}"   # unlearning epochs, UE=2 for FedEraser
BASE="-nc 20 -lbs 64 -ls 1 -ptr 150 -rr 5 -ue $UE -dev $DEV -sd $SEED -useed $SEED"

# retain-only fine-tuning baseline, client and class level
python main.py -data bloodmnist -ncl 8 -m CNN $BASE -eg 10 -go E1_ft -ug client -ufc 0 -algo FedUnlearnFinetune -crr
python main.py -data organamnist -ncl 11 -m CNN $BASE -eg 10 -go E1_ft -ug class -ufcls 2 -algo FedUnlearnFinetune

# controlled difficulty: another departing client, and another Dirichlet partition
#   (cd ../dataset && FL_PART_SEED=2 python generate_MedMNIST.py noniid - dir bloodmnist)
python main.py -data bloodmnist -ncl 8 -m CNN $BASE -eg 10 -go E5c -ug client -ufc 2 -algo "$ALGO"
python main.py -data bloodmnist_ps2 -ncl 8 -m CNN $BASE -eg 10 -go E12ps -ug client -ufc 0 -algo "$ALGO"

# hyperparameter sensitivity on the sole-holder request
#   (cd ../dataset && python generate_MedMNIST.py noniid - dir organamnist 0.1 0)
python main.py -data organamnist_hf -ncl 11 -m CNN $BASE -eg 10 -go E2h_pufe0.5 -ug client -ufc 0 -algo FedUnlearnPUF -pufe 0.5

# hard requests on ResNet-18, from scratch and ImageNet-initialized
python main.py -data organamnist_hf -ncl 11 -m ResNet18 $BASE -eg 10 -go E4h_r18 -ug client -ufc 0 -algo "$ALGO"
python main.py -data organamnist_hf -ncl 11 -m ResNet18IN $BASE -eg 10 -go E4h_r18in -ug client -ufc 0 -algo "$ALGO"
python main.py -data organamnist -ncl 11 -m ResNet18IN $BASE -eg 10 -go E4k_r18in -ug class -ufcls 2 -algo FedUnlearnPrune

# recent methods: FUCRT (class level) and FedAU, without and with recovery rounds
python main.py -data bloodmnist -ncl 8 -m CNN $BASE -eg 1 -go E10_fucrt -ug class -ufcls 2 -algo FedUnlearnFUCRT -crr -rle -rlep 3
python main.py -data bloodmnist -ncl 8 -m CNN $BASE -eg 1 -go E11_fedau -ug client -ufc 0 -algo FedUnlearnFedAU -crr
python main.py -data bloodmnist -ncl 8 -m CNN $BASE -eg 1 -go E11_fedau_rec -ug client -ufc 0 -algo FedUnlearnFedAU -crr -fedaurec
