import os
import sys
import json
import numpy as np
from PIL import Image

os.chdir(os.path.dirname(os.path.abspath(__file__)))
np.random.seed(1)

num_clients = int(os.environ.get("FL_NUM_CLIENTS", 20))
DIM = int(os.environ.get("KSEG_DIM", 128))
ALPHA = float(os.environ.get("FL_ALPHA", 0.5))
SUBSAMPLE = int(os.environ.get("SEG_SUBSAMPLE", 1200))
TEST_FRAC = 0.25
MIN_PER_CLIENT = 16


def _kvasir_pairs():
    root = "kvasirseg/rawdata/Kvasir-SEG"
    img, msk = os.path.join(root, "images"), os.path.join(root, "masks")
    names = sorted(f for f in os.listdir(img) if f.lower().endswith((".jpg", ".png")))
    return [(os.path.join(img, n), os.path.join(msk, n)) for n in names]

def _cvc_pairs():
    root = "cvcseg/rawdata/PNG"
    img, msk = os.path.join(root, "Original"), os.path.join(root, "Ground Truth")
    names = sorted(os.listdir(img), key=lambda s: int(os.path.splitext(s)[0]) if os.path.splitext(s)[0].isdigit() else 0)
    return [(os.path.join(img, n), os.path.join(msk, n)) for n in names]

def _isic_pairs():
    root = "isicseg/rawdata"
    img = os.path.join(root, "ISBI2016_ISIC_Part1_Training_Data")
    msk = os.path.join(root, "ISBI2016_ISIC_Part1_Training_GroundTruth")
    names = sorted(f for f in os.listdir(img) if f.lower().endswith(".jpg"))
    out = []
    for n in names:
        stem = os.path.splitext(n)[0]
        out.append((os.path.join(img, n), os.path.join(msk, stem + "_Segmentation.png")))
    return out

CONFIG = {
    "kvasirseg": ("Kvasir-SEG (endoscopy/polyp)", _kvasir_pairs),
    "cvcseg":    ("CVC-ClinicDB (endoscopy/polyp)", _cvc_pairs),
    "isicseg":   ("ISIC-2016 (dermoscopy/skin lesion)", _isic_pairs),
}


def _load(pairs):
    if SUBSAMPLE and len(pairs) > SUBSAMPLE:
        sel = np.random.permutation(len(pairs))[:SUBSAMPLE]
        pairs = [pairs[i] for i in sorted(sel)]
    imgs, masks = [], []
    for ip, mp in pairs:
        if not os.path.exists(mp):
            continue
        im = Image.open(ip).convert("RGB").resize((DIM, DIM), Image.BILINEAR)
        mk = Image.open(mp).convert("L").resize((DIM, DIM), Image.NEAREST)
        imgs.append(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0)
        masks.append((np.asarray(mk, dtype=np.float32) > 127.0).astype(np.float32)[None])
    X = np.stack(imgs).astype(np.float32)
    Y = np.stack(masks).astype(np.float32)
    return X, Y


def _partition_sizes(n, k):
    while True:
        p = np.random.dirichlet([ALPHA] * k)
        sizes = np.floor(p * n).astype(int)
        sizes[-1] = n - sizes[:-1].sum()
        if sizes.min() >= MIN_PER_CLIENT and sizes.sum() == n:
            return sizes
        if np.random.rand() < 0.02:
            base = n // k
            sizes = np.full(k, base)
            sizes[: n - base * k] += 1
            return sizes


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in CONFIG:
        sys.exit(f"usage: python generate_seg.py <{'|'.join(CONFIG)}>")
    name = sys.argv[1]
    desc, pair_fn = CONFIG[name]
    suffix = "" if num_clients == 20 else f"_nc{num_clients}"
    dir_path = f"{name}{suffix}/"
    os.makedirs(dir_path + "train", exist_ok=True)
    os.makedirs(dir_path + "test", exist_ok=True)

    X, Y = _load(pair_fn())
    print(f"{desc}: loaded {X.shape[0]} images, x={X.shape}, y={Y.shape}, "
          f"mean foreground={Y.mean():.3f}")

    n = X.shape[0]
    order = np.random.permutation(n)
    sizes = _partition_sizes(n, num_clients)
    train_data, test_data, statistic = [], [], []
    cur = 0
    for cid, sz in enumerate(sizes):
        idx = order[cur:cur + sz]; cur += sz
        n_test = max(2, int(round(TEST_FRAC * sz)))
        te_idx, tr_idx = idx[:n_test], idx[n_test:]
        train_data.append({"x": X[tr_idx], "y": Y[tr_idx]})
        test_data.append({"x": X[te_idx], "y": Y[te_idx]})
        fg = float(Y[tr_idx].mean()) if len(tr_idx) else 0.0
        statistic.append([cid, int(len(tr_idx)), int(len(te_idx)), round(fg, 3)])

    for cid, d in enumerate(train_data):
        with open(dir_path + f"train/{cid}.npz", "wb") as f:
            np.savez_compressed(f, data=d)
    for cid, d in enumerate(test_data):
        with open(dir_path + f"test/{cid}.npz", "wb") as f:
            np.savez_compressed(f, data=d)
    config = {"num_clients": num_clients, "num_classes": 1, "task": "segmentation",
              "source": desc, "image_dim": DIM, "alpha": ALPHA,
              "partition": "dirichlet-quantity-skew",
              "client_stats[id,train,test,fg_frac]": statistic}
    with open(dir_path + "config.json", "w") as f:
        json.dump(config, f, indent=1)
    print(f"Saved {dir_path}: {num_clients} clients, "
          f"{sum(s[1] for s in statistic)} train + {sum(s[2] for s in statistic)} test images.")


if __name__ == "__main__":
    main()
