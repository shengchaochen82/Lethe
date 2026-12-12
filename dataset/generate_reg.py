import os, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ixireg")
DIM = 128
MAX_PER_CLIENT = 200
RNG = np.random.RandomState(0)


def _elastic(img, alpha=42.0, sigma=7.0):
    from scipy.ndimage import gaussian_filter, map_coordinates
    dx = gaussian_filter((RNG.rand(DIM, DIM) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((RNG.rand(DIM, DIM) * 2 - 1), sigma) * alpha
    yy, xx = np.meshgrid(np.arange(DIM), np.arange(DIM), indexing="ij")
    coords = np.stack([(yy + dy).ravel(), (xx + dx).ravel()])
    return map_coordinates(img, coords, order=1, mode="reflect").reshape(DIM, DIM).astype(np.float32)


def _source_slices():
    ixi = os.path.join(HERE, "ixisynth")
    imgs = []
    if os.path.isdir(ixi):
        for f in sorted(glob.glob(os.path.join(ixi, "*", "*.npz"))):
            d = np.load(f, allow_pickle=True)["data"].tolist()
            for t2 in d["y"]:
                imgs.append(t2.squeeze().astype(np.float32))
    if len(imgs) < 200:
        for f in sorted(glob.glob(os.path.join(HERE, "kvasirseg", "*", "*.npz"))):
            d = np.load(f, allow_pickle=True)["data"].tolist()
            for x in d["x"]:
                imgs.append(x.mean(0).astype(np.float32))
    return imgs


def _resize(img):
    from skimage.transform import resize
    if img.shape != (DIM, DIM):
        img = resize(img, (DIM, DIM), order=1, mode="reflect", anti_aliasing=True)
    img = img - img.min()
    return (img / (img.max() + 1e-8)).astype(np.float32)


def main():
    slices = [_resize(s) for s in _source_slices()]
    RNG.shuffle(slices)
    n_clients = 20
    per = min(MAX_PER_CLIENT, max(10, len(slices) // n_clients))
    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    stats = []
    ptr = 0
    for cid in range(n_clients):
        chunk = slices[ptr:ptr + per]; ptr += per
        if not chunk:
            break
        fixed = np.stack(chunk)
        moving = np.stack([_elastic(f) for f in fixed])
        X = np.stack([moving, fixed], axis=1).astype(np.float32)
        Y = fixed[:, None].astype(np.float32)
        n = len(X); ntest = max(1, int(n * 0.2))
        perm = RNG.permutation(n); te, tr = perm[:ntest], perm[ntest:]
        np.savez_compressed(os.path.join(OUT, "train", f"{cid}.npz"), data={"x": X[tr], "y": Y[tr]})
        np.savez_compressed(os.path.join(OUT, "test", f"{cid}.npz"), data={"x": X[te], "y": Y[te]})
        stats.append((cid, len(tr), len(te)))
    json.dump({"num_clients": len(stats), "num_classes": 1, "task": "reg", "dim": DIM,
               "note": "Deformable registration: x=[moving,fixed] (2,128,128), y=fixed (1,128,128); "
                       "model aligns moving->fixed. Metric: PSNR/SSIM of aligned output vs fixed."},
              open(os.path.join(OUT, "config.json"), "w"), indent=2)
    print(f"ixireg: {len(stats)} clients, {sum(s[1]+s[2] for s in stats)} pairs -> {OUT}")


if __name__ == "__main__":
    main()
