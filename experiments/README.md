# Experiments

```bash
bash 00_quickstart.sh         # one dataset, all three granularities, short pre-training
bash 01_classification.sh     # client, class, sample, backdoor, ResNet-18, 3D
bash 02_dense_tasks.sh        # segmentation, denoising, synthesis, registration, localization
bash 03_vqa.sh                # closed-set, stronger encoder, open-ended, finer granularities
bash 04_extended.sh           # fine-tuning baseline, controlled difficulty, sensitivity, ResNet-18 hard requests, FUCRT, FedAU
```

Override with `ALGO=... SEED=... DEV=... UE=...`:

```bash
ALGO=FedUnlearnBFU SEED=1 DEV=cuda bash 01_classification.sh
ALGO=FedEraser UE=2 bash 01_classification.sh
```

`UE` is the number of unlearning epochs, 5 by default and 2 for FedEraser.

Results are written to `results/` at the repository root as one JSON per run.
`gen_datasets.sh` builds the MedMNIST partitions.
`collect.py` folds every report into a single CSV.
