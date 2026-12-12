import os, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEG_SETS = [("kvasirseg", "kvasirdet"), ("cvcseg", "cvcdet"), ("isicseg", "isicdet")]
DIM = 128
SIGMA = 10.0


def _heatmap(mask):
    m = mask.squeeze()
    ys, xs = np.nonzero(m > 0.5)
    hm = np.zeros((DIM, DIM), dtype=np.float32)
    if len(xs) == 0:
        return hm
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.mgrid[0:DIM, 0:DIM]
    hm = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * SIGMA ** 2)).astype(np.float32)
    return hm


def main():
    for seg, det in SEG_SETS:
        src = os.path.join(HERE, seg)
        if not os.path.isdir(src):
            print(f"[skip] {seg} not found"); continue
        out = os.path.join(HERE, det)
        os.makedirs(os.path.join(out, "train"), exist_ok=True)
        os.makedirs(os.path.join(out, "test"), exist_ok=True)
        ncli = 0; total = 0
        for split in ("train", "test"):
            for f in sorted(glob.glob(os.path.join(src, split, "*.npz"))):
                d = np.load(f, allow_pickle=True)["data"].tolist()
                X = d["x"].astype(np.float32)
                Y = np.stack([_heatmap(m)[None] for m in d["y"]]).astype(np.float32)
                cid = os.path.splitext(os.path.basename(f))[0]
                np.savez_compressed(os.path.join(out, split, f"{cid}.npz"), data={"x": X, "y": Y})
                total += len(X)
                if split == "train":
                    ncli += 1
        json.dump({"num_clients": ncli, "num_classes": 1, "task": "detect", "dim": DIM,
                   "sigma": SIGMA, "source": seg,
                   "note": "Lesion localization: x=image (3,128,128), y=Gaussian heatmap "
                           "(1,128,128) at lesion centroid. Metric: peak hit-rate + heatmap MSE."},
                  open(os.path.join(out, "config.json"), "w"), indent=2)
        print(f"{det}: {ncli} clients, {total} images (heatmaps from {seg}) -> {out}")


if __name__ == "__main__":
    main()
