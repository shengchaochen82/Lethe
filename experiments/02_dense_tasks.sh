#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../system"

ALGO="${ALGO:-FedUnlearnFedQUIT}"
SEED="${SEED:-0}"
DEV="${DEV:-cuda}"
UE="${UE:-5}"   # unlearning epochs, UE=2 for FedEraser
BASE="-ncl 1 -m UNet -ptr 80 -ue $UE -rr 5 -lbs 8 -ls 2 -dev $DEV -ug client -ufc 0 -algo $ALGO -sd $SEED -useed $SEED"

# segmentation (Dice)
python main.py $BASE -nc 20 -lr 0.02 -crr -data cvcseg -go SEG

# low-dose CT denoising (PSNR)
python main.py $BASE -nc 10 -data ldctmayo -go DENOISE -savemodel

# cross-modality MRI synthesis (PSNR / SSIM)
python main.py $BASE -nc 20 -lr 0.02 -data ixisynth -go SYNTH -savemodel

# deformable registration (PSNR / SSIM)
python main.py $BASE -nc 20 -lr 0.02 -data ixireg -go REG -savemodel

# lesion localization (hit-rate)
python main.py $BASE -nc 20 -data cvcdet -go DETECT -savemodel
