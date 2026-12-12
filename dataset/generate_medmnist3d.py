import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_CLIENTS = 20
ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
RNG = np.random.RandomState(0)
SETS = [("nodule3d", "NoduleMNIST3D", 2), ("organ3d", "OrganMNIST3D", 11)]


def _dirichlet_split(labels, nclass):
    idx_by_c = [np.where(labels == c)[0] for c in range(nclass)]
    client_idx = [[] for _ in range(NUM_CLIENTS)]
    for c in range(nclass):
        idx = idx_by_c[c]; RNG.shuffle(idx)
        prop = RNG.dirichlet([ALPHA] * NUM_CLIENTS)
        cuts = (np.cumsum(prop) * len(idx)).astype(int)[:-1]
        for cid, part in enumerate(np.split(idx, cuts)):
            client_idx[cid].extend(part.tolist())
    return [np.array(sorted(ix)) for ix in client_idx]


def main():
    from medmnist import NoduleMNIST3D, OrganMNIST3D
    CLS = {"NoduleMNIST3D": NoduleMNIST3D, "OrganMNIST3D": OrganMNIST3D}
    for name, cls_name, nclass in SETS:
        out = os.path.join(HERE, name)
        os.makedirs(os.path.join(out, "train"), exist_ok=True)
        os.makedirs(os.path.join(out, "test"), exist_ok=True)

        C = CLS[cls_name]
        imgs, labs = [], []
        for sp in ("train", "val", "test"):
            d = C(split=sp, download=True, size=28)
            imgs.append(d.imgs); labs.append(d.labels.reshape(-1))
        X = np.concatenate(imgs).astype(np.float32); Y = np.concatenate(labs).astype(np.int64)
        X = (X - X.min()) / (X.max() - X.min() + 1e-8)
        X = X[:, None]
        parts = _dirichlet_split(Y, nclass)
        stats = []
        for cid, ix in enumerate(parts):
            if len(ix) < 5:
                extra = RNG.choice(len(Y), 5, replace=False); ix = np.array(sorted(set(ix.tolist()) | set(extra.tolist())))
            RNG.shuffle(ix)
            ntest = max(1, int(len(ix) * 0.2)); te, tr = ix[:ntest], ix[ntest:]
            np.savez_compressed(os.path.join(out, "train", f"{cid}.npz"), data={"x": X[tr], "y": Y[tr]})
            np.savez_compressed(os.path.join(out, "test", f"{cid}.npz"), data={"x": X[te], "y": Y[te]})
            stats.append((cid, len(tr), len(te)))
        json.dump({"num_clients": NUM_CLIENTS, "num_classes": nclass, "task": "cls3d",
                   "dim": 28, "alpha": ALPHA, "source": cls_name,
                   "note": "MedMNIST3D volumetric classification; x float32 [N,1,28,28,28], y int label."},
                  open(os.path.join(out, "config.json"), "w"), indent=2)
        print(f"{name}: {len(stats)} clients, {sum(s[1]+s[2] for s in stats)} volumes, {nclass} classes -> {out}")


if __name__ == "__main__":
    main()
