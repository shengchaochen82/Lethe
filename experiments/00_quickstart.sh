#!/usr/bin/env bash
#
# One dataset, all three forgetting granularities. A walkthrough of the CLI, not
# a benchmark run -- PTR is small so it finishes in minutes.
#
#   cd ../dataset     && python generate_MedMNIST.py noniid - dir bloodmnist
#   cd ../experiments && bash 00_quickstart.sh
#
# Reports land in ../results/*.json.
set -e
cd "$(dirname "$0")/../system"

DATA=bloodmnist
COMMON="-data $DATA -ncl 8 -nc 20 -m CNN -lbs 64 -dev cuda -ptr 80 -crr"

echo "===== client level: forget client 0 ====="
python main.py $COMMON -algo FedUnlearnRetrain -ug client -ufc 0
python main.py $COMMON -algo FedUnlearnGA      -ug client -ufc 0 -ue 5 -rr 5
python main.py $COMMON -algo FedUnlearnPGA     -ug client -ufc 0 -ue 5 -rr 5 -pgar 10
python main.py $COMMON -algo FedEraser         -ug client -ufc 0 -ue 2
python main.py $COMMON -algo FedUnlearnFedQUIT -ug client -ufc 0 -ue 5 -rr 5

echo "===== class level: forget class 2 ====="
python main.py $COMMON -algo FedUnlearnRetrain -ug class -ufcls 2
python main.py $COMMON -algo FedUnlearnGA      -ug class -ufcls 2 -ue 5 -rr 5
python main.py $COMMON -algo FedUnlearnPrune   -ug class -ufcls 2 -prr 0.2 -rr 5

echo "===== sample level: forget 10% of client 0 ====="
python main.py $COMMON -algo FedUnlearnRetrain -ug sample -ufc 0 -usr 0.1
python main.py $COMMON -algo FedUnlearnGA      -ug sample -ufc 0 -usr 0.1 -ue 5 -rr 5

echo "===== backdoor erasure: is the trigger really gone ====="
python main.py $COMMON -algo FedUnlearnPGA -ug client -ufc 0 -ue 5 -rr 5 -bd -bdt 1

echo "Done. Compare each method against the FedUnlearnRetrain run of the same granularity."
