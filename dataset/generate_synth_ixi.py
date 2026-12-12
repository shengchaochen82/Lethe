import os, io, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ixisynth")
DIM = 128
NUM_CLIENTS = 20
TEST_FRAC = 0.2
MAX_PER_CLIENT = 220
RNG = np.random.RandomState(0)
PARQUETS = [f"https://huggingface.co/datasets/dpelacani/mri-t1-t2-2D-sliced-64/"
            f"resolve/main/data/train-{i:05d}-of-00004.parquet" for i in range(4)]


def _to_img(v):
    a = v
    while isinstance(a, np.ndarray) and a.dtype == object and a.shape == (1,):
        a = a[0]
    if isinstance(a, np.ndarray) and a.dtype == object:
        a = np.stack([np.asarray(r, dtype=np.float32) for r in a])
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        s = int(round(len(a) ** 0.5)); a = a.reshape(s, s)
    return a


def _norm_resize(img):
    from skimage.transform import resize
    img = img - img.min()
    if img.max() > 0:
        img = img / img.max()
    return resize(img, (DIM, DIM), order=1, mode="reflect", anti_aliasing=True).astype(np.float32)


def main():
    import pandas as pd
    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)

    by_pat = {}
    for url in PARQUETS:
        df = pd.read_parquet(url)
        for _, row in df.iterrows():
            pid = str(row["patient_id"]) + "_" + str(row.get("view", ""))
            by_pat.setdefault(pid, []).append((row["t1"], row["t2"]))
        print(f"  loaded {url.split('/')[-1]}: {len(df)} slices, {len(by_pat)} groups so far")
    groups = sorted(by_pat)
    RNG.shuffle(groups)

    client_groups = {c: [] for c in range(NUM_CLIENTS)}
    for i, g in enumerate(groups):
        client_groups[i % NUM_CLIENTS].append(g)

    stats = []
    for cid in range(NUM_CLIENTS):
        pairs = [p for g in client_groups[cid] for p in by_pat[g]]
        RNG.shuffle(pairs)
        pairs = pairs[:MAX_PER_CLIENT]
        if not pairs:
            continue
        X = np.stack([_norm_resize(_to_img(t1))[None] for t1, _ in pairs]).astype(np.float32)
        Y = np.stack([_norm_resize(_to_img(t2))[None] for _, t2 in pairs]).astype(np.float32)
        n = len(X); ntest = max(1, int(n * TEST_FRAC))
        perm = RNG.permutation(n); te, tr = perm[:ntest], perm[ntest:]
        np.savez_compressed(os.path.join(OUT, "train", f"{cid}.npz"), data={"x": X[tr], "y": Y[tr]})
        np.savez_compressed(os.path.join(OUT, "test", f"{cid}.npz"), data={"x": X[te], "y": Y[te]})
        stats.append((cid, len(tr), len(te)))
        print(f"  client {cid}: train {len(tr)} test {len(te)}")

    json.dump({"num_clients": len(stats), "num_classes": 1, "task": "synth", "dim": DIM,
               "note": "IXI T1->T2 cross-modality synthesis (image-to-image regression). "
                       "x=T1, y=T2, float32 [N,1,128,128]. Metrics: PSNR/SSIM."},
              open(os.path.join(OUT, "config.json"), "w"), indent=2)
    print(f"done: {len(stats)} clients, {sum(s[1]+s[2] for s in stats)} T1/T2 pairs -> {OUT}")


if __name__ == "__main__":
    main()
