<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.png">
  <img src="assets/banner_light.png" alt="Lethe" width="72%">
</picture>

<h3>How Hard Is It to Forget?<br>A Benchmark for Federated Unlearning in Medical Imaging</h3>

**Shengchao Chen**<sup>3</sup> &nbsp;·&nbsp; **Ting Shu**<sup>1,2</sup>

<sub><sup>1</sup>School of Artificial Intelligence, Shenzhen University &nbsp;&nbsp; <sup>2</sup>Intelligent Computing Center, Shenzhen University<br><sup>3</sup>Australian AI Institute, University of Technology Sydney</sub>

**The 41st Annual AAAI Conference on Artificial Intelligence (AAAI 2027)**

[![Paper](https://img.shields.io/badge/arXiv-2608.01094-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2608.01094)
[![Venue](https://img.shields.io/badge/AAAI-2027-1f6feb.svg?style=flat-square)](https://aaai.org/conference/aaai/aaai-27/)
[![License](https://img.shields.io/badge/License-Apache_2.0-2ea44f.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-ee4c2c.svg?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

[🎬 Demo](#-lethe-in-75-seconds) &nbsp;·&nbsp; [✨ Findings](#-key-findings) &nbsp;·&nbsp; [🚀 Quick Start](#-quick-start) &nbsp;·&nbsp; [📦 Datasets](#-datasets-and-configurations) &nbsp;·&nbsp; [🧩 Methods](#-unlearning-methods) &nbsp;·&nbsp; [🧪 Experiments](#-running-experiments) &nbsp;·&nbsp; [📝 Citation](#-citation)

</div>

<br>

<p align="center">
  <img src="assets/overview.png" alt="Overview of Lethe" width="96%">
</p>

**Lethe** evaluates federated unlearning on medical imaging under one protocol. A federated model receives a forgetting request, an unlearning method produces the unlearned model, and the result is scored against a gold model retrained without the forgotten data on utility, privacy, and cost.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stats_dark.png">
    <img src="assets/stats_light.png" alt="12 unlearning methods in seven mechanism families, 8 task families from classification to medical VQA, 16 public datasets, and 3 forgetting granularities (client, class, sample)" width="100%">
  </picture>
</p>

## 🎬 Lethe in 75 Seconds

<div align="center">
  <a href="assets/lethe_demo.mp4"><img src="assets/lethe_demo_preview.gif" alt="Preview of the Lethe overview video" width="92%"></a>
  <br>
  <sub>A preview of the overview video. The full version is <a href="assets/lethe_demo.mp4"><code>assets/lethe_demo.mp4</code></a>.</sub>
</div>

<br>

Each dot is one unlearning method and the star is the gold retrain. Both axes are differences to gold, so a method that matches the retrained model sits on the star. The preview steps through six classification datasets under client removal and then shows class-level removal.

## ✨ Key Findings

> **Forgetting difficulty, not the method, decides whether methods separate.**<br>
> Easy client-level removals leave the methods that preserve utility indistinguishable from the gold retrain. Hard class-level and sole-class requests are where they separate.

> **On tasks that generalize across sites, membership is the signal to erase.**<br>
> Forgetting a client barely changes the task metric on the many clinical tasks that generalize across sites, which leaves membership rather than task contribution as what an unlearner must remove.

## 🚀 Quick Start

**1. Install**

```bash
conda create -n lethe python=3.10 && conda activate lethe
pip install -r requirements.txt
```

**2. Build a federated partition**

```bash
cd dataset && python generate_MedMNIST.py noniid - dir bloodmnist
```

**3. Run all three granularities on it**

```bash
cd ../experiments && bash 00_quickstart.sh
```

A single run, from inside `system/`:

```bash
python main.py -data bloodmnist -ncl 8 -nc 20 -m CNN -ptr 150 -lbs 64 -ls 1 -lr 0.005 \
               -algo FedUnlearnFedQUIT -ug client -ufc 0 -ue 5 -rr 5 -sd 0 -useed 0
```

This pre-trains a federated model for 150 rounds, removes client 0 with FedQUIT, runs 5 recovery rounds on the retained clients, and writes a report to `results/`.

## 📦 Datasets and Configurations

Eight task families, sixteen public datasets, one protocol.

| Task family | Datasets | Clients | Client split | Model |
|---|---|:---:|---|---|
| **2D classification** | BloodMNIST, OrganAMNIST, PathMNIST, OCTMNIST, Kvasir | 20 | Dirichlet label, α = 0.1 | CNN, ResNet-18 |
| | Camelyon17 | 5 | real hospitals | CNN |
| **3D classification** | NoduleMNIST3D, OrganMNIST3D | 20 | Dirichlet label, α = 0.1 | 3D CNN |
| **Segmentation** | Kvasir-SEG, CVC-ClinicDB, ISIC-2016 | 20 | Dirichlet quantity, α = 0.5 | U-Net |
| **Denoising** | AAPM-Mayo low-dose CT | 10 | real patients | U-Net |
| **MRI synthesis** | IXI, T1 to T2 | 20 | IID over patients | U-Net |
| **Registration** | IXI | 20 | IID | U-Net |
| **Lesion localization** | Kvasir-SEG, CVC-ClinicDB, ISIC-2016 | 20 | Dirichlet quantity, α = 0.5 | U-Net |
| **Medical VQA** | VQA-RAD, SLAKE, PathVQA | 8, 10, 12 | Dirichlet label | VQA network |

Default setup for each dataset:

```text
-data          -nc   -ncl   -m          -ptr   -lbs   -lr     -ls
-----------------------------------------------------------------
# 2D classification
bloodmnist     20    8      CNN         150    64     0.005   1
organamnist    20    11     CNN         150    64     0.005   1
pathmnist      20    9      CNN         150    64     0.005   1
octmnist       20    4      CNN         150    64     0.005   1
kvasir-0.1     20    8      CNN         150    64     0.005   1
Camelyon17     5     2      CNN         50     256    0.005   1

# 3D classification
nodule3d       20    2      CNN3D       60     32     0.005   1
organ3d        20    11     CNN3D       60     32     0.005   1

# Segmentation
kvasirseg      20    1      UNet        80     8      0.02    2
cvcseg         20    1      UNet        80     8      0.02    2
isicseg        20    1      UNet        80     8      0.02    2

# Denoising
ldctmayo       10    1      UNet        80     8      0.005   2

# MRI synthesis
ixisynth       20    1      UNet        80     8      0.02    2

# Registration
ixireg         20    1      UNet        80     8      0.02    2

# Lesion localization
kvasirdet      20    1      UNet        80     8      0.005   2
cvcdet         20    1      UNet        80     8      0.005   2
isicdet        20    1      UNet        80     8      0.005   2

# Medical VQA, closed-set
vqarad         8     30     VQANet      150    64     0.01    2
slake          10    30     VQANet      150    64     0.01    2
pathvqa        12    30     VQANet      150    64     0.01    2

# Medical VQA, stronger encoder
<name>_vlm     same  30     VQANetVLM   150    32     0.005   2

# Medical VQA, open-ended
<name>gen      same  256    VQAGenNet   150    64     0.01    2
<name>genvlm   same  256    VQAGenVLM   150    32     0.005   2
```

The MedMNIST classification datasets also run with `-m ResNet18`, and registration with `-m RegUNet`. The VQA variants keep the client count of their base dataset.

Every method starts from the shared pre-trained model, unlearns for 5 local epochs (`-ue 5`, FedEraser uses `-ue 2`), and then runs 5 recovery rounds on the retained clients (`-rr 5`). Results are averaged over three seeds (`-sd`, `-useed`).

<details>
<summary><b>Data format</b></summary>

<br>

| Family | `x` | `y` |
|---|---|---|
| 2D classification (MedMNIST) | 3 × 28 × 28 | class id |
| 2D classification (Kvasir) | 3 × 64 × 64 | class id |
| 2D classification (Camelyon17) | 3 × 32 × 32 | class id |
| 3D classification | 1 × 28 × 28 × 28 | class id |
| Segmentation, localization | 3 × 128 × 128 | 1 × 128 × 128 mask or heatmap |
| Denoising, synthesis | 1 × 128 × 128 | 1 × 128 × 128 target |
| Registration | 2 × 128 × 128 (moving, fixed) | fixed image |
| VQA, closed-set | image 3 × 64 × 64 + 20 question tokens | answer class in the top 30 |
| VQA, stronger encoder | image 3 × 96 × 96 + DistilBERT `[CLS]` (768) | answer class in the top 30 |
| VQA, open-ended | as the matching closed-set packing | 3 answer-word ids, 0 = PAD |

Each generator writes `dataset/<name>/` as per-client `train/<cid>.npz` and `test/<cid>.npz` plus a `config.json`.

</details>

<details>
<summary><b>Official sources</b></summary>

<br>

All sources are public and none is redistributed here.

| Dataset | Task family | Official source |
|---|---|---|
| MedMNIST v2 / MedMNIST3D | 2D and 3D classification | https://medmnist.com |
| Kvasir | classification | https://datasets.simula.no/kvasir/ |
| Camelyon17 (WILDS) | classification | https://wilds.stanford.edu |
| Kvasir-SEG | segmentation, localization | https://datasets.simula.no/kvasir-seg/ |
| CVC-ClinicDB | segmentation, localization | https://polyp.grand-challenge.org/CVCClinicDB/ |
| ISIC-2016 | segmentation, localization | https://challenge.isic-archive.com |
| AAPM-Mayo-2016 low-dose CT | denoising | https://www.aapm.org/grandchallenge/lowdosect/ |
| IXI | MRI synthesis, registration | https://brain-development.org/ixi-dataset/ |
| VQA-RAD | medical VQA | https://osf.io/89kps/ |
| SLAKE | medical VQA | https://www.med-vqa.com/slake/ |
| PathVQA | medical VQA | https://huggingface.co/datasets/flaviagiammarino/path-vqa |

</details>

<details>
<summary><b>Building the partitions</b></summary>

<br>

Run every generator from inside `dataset/`.

**2D classification (MedMNIST v2, Kvasir, Camelyon17)**

```bash
pip install medmnist
python generate_MedMNIST.py <iid|noniid> <balance|-> <pat|dir|-> <flag> [alpha] [hard_forget_class]

python generate_MedMNIST.py noniid - dir bloodmnist       # blood microscopy, 8 classes
python generate_MedMNIST.py noniid - dir organamnist      # abdominal CT, 11 classes
python generate_MedMNIST.py noniid - dir pathmnist        # colon histology, 9 classes
python generate_MedMNIST.py noniid - dir octmnist         # retinal OCT, 4 classes

python generate_kvasir.py noniid - dir                    # Kvasir v2, 8 classes -> kvasir-0.1
python generate_Camelyon17.py noniid - -                  # WILDS (pip install wilds), 5 hospitals
```

`experiments/gen_datasets.sh` builds all MedMNIST partitions.

**Partition variants**

Non-default settings are encoded in the directory name.

| Variant | Command | Directory |
|---|---|---|
| Heterogeneity α | `python generate_MedMNIST.py noniid - dir bloodmnist 0.5` | `bloodmnist_a0.5` |
| Client count | `FL_NUM_CLIENTS=50 python generate_MedMNIST.py noniid - dir bloodmnist` | `bloodmnist_nc50` |
| Sole-holder request | `python generate_MedMNIST.py noniid - dir organamnist 0.1 0` | `organamnist_hf` |
| Partition seed | `FL_PART_SEED=2 python generate_MedMNIST.py noniid - dir bloodmnist` | `bloodmnist_ps2` |

**3D classification (MedMNIST3D)**

```bash
python generate_medmnist3d.py [alpha]   # -> nodule3d (lung nodule, 2 classes) and organ3d (abdominal organ, 11 classes)
```

**Segmentation and lesion localization**

Raw images and masks go under `dataset/<name>/rawdata/`.

```bash
python generate_seg.py kvasirseg   # Kvasir-SEG, colonoscopy polyp
python generate_seg.py cvcseg      # CVC-ClinicDB, colonoscopy polyp
python generate_seg.py isicseg     # ISIC-2016 Part 1, dermoscopy lesion
python generate_detect.py          # kvasirseg/cvcseg/isicseg -> kvasirdet/cvcdet/isicdet
```

**Denoising, MRI synthesis, registration**

```bash
python generate_ldctmayo.py    # AAPM-Mayo low-dose CT, one patient per client
python generate_synth_ixi.py   # IXI brain MRI, T1 -> T2
python generate_reg.py         # deformable registration built from the IXI slices
```

**Medical VQA**

`--name` accepts `vqarad`, `slake`, and `pathvqa`. The DistilBERT text encoder is frozen and run offline.

```bash
python generate_vqa.py         --name vqarad   # closed-set          -> vqarad
python generate_vqa_vlm.py     --name vqarad   # stronger encoder    -> vqarad_vlm
python generate_vqa_gen.py     --name vqarad   # open-ended          -> vqaradgen
python generate_vqa_gen_vlm.py --name vqarad   # open-ended, encoder -> vqaradgenvlm
```

</details>

## 🧩 Unlearning Methods

Selected with `-algo`. Each method is a class in `system/flcore/unlearning/`, grouped into one module per mechanism and registered in `METHODS`. All of them extend `UnlearnServer` in `base.py`, which holds pre-training, recovery, and evaluation.

| Mechanism | `-algo` | Method | Forget data | Stored updates |
|---|---|---|:---:|---|
| **Gold standard** | `FedUnlearnRetrain` | retrain on the retained clients | | |
| **Ascent** | `FedUnlearnGA` | gradient ascent on the forget set | ● | |
| | `FedUnlearnPGA` | projected gradient ascent in an L2 ball | ● | |
| | `FedUnlearnPUF` | negated pseudo-gradient of the departing client | | last round |
| **Replay** | `FedEraser` | recalibrated replay of saved client updates | | all rounds |
| | `FedUnlearnFedRecovery` | subtract weighted gradient residuals with noise | | all rounds |
| **Distillation** | `FedUnlearnFedQUIT` | distillation against a virtual teacher | ● | |
| **Pruning** | `FedUnlearnPrune` | prune the dimensions most attributable to the forget class | ● | |
| **Noise and Bayesian** | `FedUnlearnDNI` | diffusive noise injection | | |
| | `FedUnlearnBFU` | variational forgetting with parameter self-sharing | ● | |
| **Overwriting** | `FedUnlearnNoT` | weight negation | | |
| | `FedUnlearnFUSED` | overwrite through sparse adapters | ● | last round |
| **Projection** | `FedUnlearnFedCARE` | conflict-aware projection of the forget gradient | ● | |

Every method recovers on the retained clients. `FedUnlearnPrune` applies to class requests and `FedEraser` to client requests. To plug in your own method, see [Adding a New Method](#-adding-a-new-method).

<details>
<summary><b>Further baselines</b></summary>

<br>

| `-algo` | Method | Notes |
|---|---|---|
| `FedUnlearnFinetune` | recovery rounds on the retained clients without an unlearning step | all granularities |
| `FedUnlearnFUCRT` | class-aware representation transformation | class requests, `-fucrtR -fucrtl1 -fucrtl2 -fucrttau -fucrttp` |
| `FedUnlearnFedAU` | auxiliary unlearning module trained alongside the model | `-fedaualpha -fedaugamma`, `-fedaurec` adds the recovery rounds |

</details>

<details>
<summary><b>Method hyperparameters and defaults</b></summary>

<br>

| Flag | Method | Default |
|---|---|---:|
| `-pgar` | PGA, radius of the L2 ball | 10.0 |
| `-prr` | Prune, fraction of dimensions pruned | 0.1 |
| `-pufe` | PUF, scale of the negated pseudo-gradient | 1.0 |
| `-kdt` | FedQUIT, distillation temperature | 4.0 |
| `-dnisig` | FedDNI, noise standard deviation | 0.1 |
| `-fusedl` | FUSED, number of overwritten layers | 2 |
| `-frsig` | FedRecovery, noise standard deviation | 0.01 |
| `-bfubeta`, `-bfuur` | BFU, anchor weight and unlearn rate | 0.05, 0.05 |

</details>

## 🎯 Forgetting Requests

| Request | Flags | Forgets |
|---|---|---|
| **Client** | `-ug client -ufc 0` | every sample held by client 0 |
| **Multi-client** | `-ug client -ufc 0,1` | clients 0 and 1 together |
| **Sequential** | `-ug client -seqc 0,1,2` | clients 0, 1, 2 one after another |
| **Class** | `-ug class -ufcls 2` | label 2 across all clients |
| **Sample** | `-ug sample -ufc 0 -usr 0.1` | a random 10% of client 0's samples |
| **Sole-holder** | `-data <flag>_hf -ug client -ufc 0` | a client that is the only holder of one class |

The forget and retain split is derived from `(seed, client id)`.

## 🧪 Running Experiments

One script per group of experiments, each holding representative commands.

| Script | Covers |
|---|---|
| `00_quickstart.sh` | one dataset, all three granularities, short pre-training |
| `01_classification.sh` | client, class, sample, backdoor, ResNet-18, 3D |
| `02_dense_tasks.sh` | segmentation, denoising, synthesis, registration, localization |
| `03_vqa.sh` | closed-set, stronger encoder, open-ended, finer granularities |
| `04_extended.sh` | fine-tuning baseline, controlled difficulty, sensitivity, ResNet-18 hard requests, FUCRT, FedAU |

```bash
cd experiments
bash 01_classification.sh
```

Override the method, seed, device, and unlearning epochs from the environment:

```bash
ALGO=FedUnlearnBFU SEED=1 DEV=cuda bash 01_classification.sh
ALGO=FedEraser UE=2 bash 01_classification.sh
```

<details>
<summary><b>Common flags</b></summary>

<br>

| Flag | Meaning | Default |
|---|---|---:|
| `-ptr` | federated pre-training rounds | 0 |
| `-ue` | local epochs of the unlearning step | 5 |
| `-rr` | recovery rounds on the retained clients | 5 |
| `-sd`, `-useed` | training seed and forget-split seed | 0, 0 |
| `-crr` | also retrain from scratch and report distance and speedup against it | off |
| `-rle`, `-rlep` | relearning durability probe and its epochs | off, 3 |
| `-bd`, `-bdt` | plant a backdoor in the forget client, target label | off, 0 |
| `-savemodel` | save the pre-unlearn and unlearned models | off |
| `-go` | experiment tag used in the result file name | `test` |
| `-dev` | device | `cuda` |

</details>

## 📊 Outputs

Each run writes one JSON report to `results/`, named by experiment tag, dataset, method, request, and seed. `experiments/collect.py` folds all reports into a single CSV.

| Field | Content |
|---|---|
| `metrics.pre_unlearn` | `test_acc`, `retain_test_acc`, `forget_test_acc`, and `mia_auc` of the pre-trained model |
| `metrics.unlearned` | the same for the unlearned model |
| `metrics.retrain_ref` | the same for the retrain reference, with `-crr` |
| `mia_auc_calibrated` | retrain-calibrated per-sample membership AUC, with `-crr` |
| `l2_to_retrain`, `kl_to_retrain` | parameter and output distance to the retrain reference, with `-crr` |
| `speedup_vs_retrain` | retrain time divided by unlearning time |
| `timings` | `pretrain`, `unlearn`, and `retrain` time in seconds |

For dense tasks the utility fields hold the task metric (Dice, PSNR, hit-rate) in place of accuracy.

Pre-trained models are cached under `system/models/pretrain_cache/` and shared across methods. The cache key covers the dataset, model size, client count, rounds, batch size, local epochs, learning rate, and seed.

## 📁 Repository Layout

```
Lethe/
├── assets/                          README pictures and the overview video
├── dataset/                         one generator per dataset
│   └── utils/dataset_utils.py       partitioning and saving
├── system/
│   ├── main.py                      entry point and command-line flags
│   ├── flcore/
│   │   ├── unlearning/              the unlearning methods
│   │   │   ├── base.py              UnlearnServer: pre-training, recovery, evaluation
│   │   │   ├── retrain.py           gold retrain, retain-only fine-tuning
│   │   │   ├── ascent.py            GA, PGA, PUF
│   │   │   ├── replay.py            FedEraser, FedRecovery
│   │   │   ├── distillation.py      FedQUIT
│   │   │   ├── pruning.py           Prune
│   │   │   ├── noise.py             FedDNI, BFU
│   │   │   ├── overwriting.py       NoT, FUSED
│   │   │   ├── projection.py        FedCARE
│   │   │   ├── fucrt.py             FUCRT
│   │   │   └── fedau.py             FedAU
│   │   ├── servers/                 federated server base and FedAvg
│   │   ├── clients/                 client-side training and unlearning
│   │   └── trainmodel/              model factory, CNN, 3D CNN, U-Net, registration U-Net, VQA models
│   └── utils/                       data loading and unlearning metrics
└── experiments/                     runnable scripts, dataset builder, result collector
```

## 🔧 Adding a New Method

A method is one class with one function, added in three steps.

**1. Write the class** in `system/flcore/unlearning/mymethod.py`

```python
from flcore.unlearning.base import UnlearnServer


class FedUnlearnMyMethod(UnlearnServer):
    def unlearn(self):
        def erase(client):
            client.unlearn_grad_ascent(self.unlearn_epochs, 0.5 * self.unlearn_lr)

        self._erase_and_recover(erase)
```

This example runs gradient ascent at half the learning rate on every client that holds forget data, aggregates the result, and recovers on the retained clients.

**2. Register it** in `system/flcore/unlearning/__init__.py`

```python
from flcore.unlearning.mymethod import FedUnlearnMyMethod

METHODS = {cls.__name__: cls for cls in (
    ...,
    FedUnlearnMyMethod,
)}
```

**3. Run it** like any other method

```bash
python main.py -data bloodmnist -ncl 8 -nc 20 -m CNN -ptr 150 -lbs 64 -ls 1 -lr 0.005 \
               -algo FedUnlearnMyMethod -ug client -ufc 0 -ue 5 -rr 5 -crr
```

Pre-training, the retrain reference, evaluation, and the JSON report come from `UnlearnServer`. Inside `unlearn()` the following are available:

| Name | Meaning |
|---|---|
| `self.pre_model` | the shared pre-trained model |
| `self.global_model` | the model that is evaluated when `unlearn()` returns |
| `self.clients` | all clients |
| `self.retain_clients()` | clients that still hold retained data |
| `self._forget_holders()` | clients that hold forget data |
| `self.spec` | the forgetting request, with `granularity`, `forget_clients`, `forget_classes`, `sample_ratio` |
| `self.unlearn_epochs`, `self.unlearn_lr`, `self.recovery_rounds` | the values of `-ue`, `-ulr`, `-rr` |
| `self._fedavg_retain(rounds, clients)` | FedAvg rounds on retained data, used for recovery |
| `self._erase_and_recover(erase_fn)` | apply `erase_fn` to every forget holder, aggregate, then recover |

## 🙏 Acknowledgements

Lethe is built on open medical-imaging datasets. We thank the creators and maintainers of [MedMNIST v2 and MedMNIST3D](https://medmnist.com), [Kvasir](https://datasets.simula.no/kvasir/), [Camelyon17 in WILDS](https://wilds.stanford.edu), [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/), [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/), [ISIC](https://challenge.isic-archive.com), the [AAPM-Mayo Low-Dose CT Grand Challenge](https://www.aapm.org/grandchallenge/lowdosect/), [IXI](https://brain-development.org/ixi-dataset/), [VQA-RAD](https://osf.io/89kps/), [SLAKE](https://www.med-vqa.com/slake/), and [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa) for making their data publicly available to the research community.

## 📝 Citation

If Lethe is useful in your research, please cite the paper.

```bibtex
@misc{chen2026lethehardforgetbenchmark,
      title={Lethe: How Hard Is It to Forget? A Benchmark for Federated Unlearning in Medical Imaging},
      author={Shengchao Chen and Ting Shu},
      year={2026},
      eprint={2608.01094},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.01094},
}
```

## 📄 License

Released under the Apache License 2.0 (see [`LICENSE`](LICENSE)). Datasets are not redistributed, and each remains under its original provider's license.
