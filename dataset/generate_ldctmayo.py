import os, sys, glob, tarfile, shutil, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "_mayo_raw")
TAR = os.path.join(RAW, "ld_5.tar.gz")
OUT = os.path.join(HERE, "ldctmayo")
DIM = 128
DOSE = 0.25
PEAK = 1.0e4
TEST_FRAC = 0.2
RNG = np.random.RandomState(0)
PATIENTS = ["L067", "L096", "L109", "L143", "L192", "L286", "L291", "L310", "L333", "L506"]


def _window(img):
    lo, hi = -160.0, 240.0
    return np.clip((img.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def _resize(img, d=DIM):
    from skimage.transform import resize
    return resize(img, (d, d), order=1, mode="reflect", anti_aliasing=True).astype(np.float32)


def _simulate_qd(clean):
    photons = np.clip(clean, 1e-3, 1.0) * PEAK * DOSE
    noisy = RNG.poisson(photons).astype(np.float32) / (PEAK * DOSE)
    noisy = noisy + RNG.normal(0.0, 0.01, size=noisy.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def main():
    import nibabel as nib
    if not os.path.exists(TAR):
        sys.exit(f"missing {TAR} -- download ld_5.tar.gz first")
    ex = os.path.join(RAW, "ld_5")
    if not os.path.isdir(ex) or len(glob.glob(os.path.join(ex, "*.nii.gz"))) < 100:
        print("extracting tar (incremental)...")
        with tarfile.open(TAR, "r:gz") as t:
            t.extractall(RAW)
    files = sorted(glob.glob(os.path.join(ex, "*.nii.gz")))
    print(f"{len(files)} full-dose slices")


    by_pat = {p: [] for p in PATIENTS}
    for f in files:
        base = os.path.basename(f)
        for p in PATIENTS:
            if base.startswith(p + "_"):
                by_pat[p].append(f); break

    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    stats = []
    for cid, p in enumerate(PATIENTS):
        fs = sorted(by_pat[p])
        if not fs:
            print(f"[warn] no slices for {p}"); continue

        if len(fs) > 180:
            idx = np.linspace(0, len(fs) - 1, 180).astype(int)
            fs = [fs[i] for i in idx]
        X, Y = [], []
        for f in fs:
            arr = np.asarray(nib.load(f).dataobj).squeeze().astype(np.float32)
            if arr.ndim != 2:
                continue
            clean = _resize(_window(arr))
            noisy = _simulate_qd(clean)
            X.append(noisy[None]); Y.append(clean[None])
        X = np.stack(X).astype(np.float32); Y = np.stack(Y).astype(np.float32)
        n = len(X); ntest = max(1, int(n * TEST_FRAC))
        perm = RNG.permutation(n); te, tr = perm[:ntest], perm[ntest:]
        np.savez_compressed(os.path.join(OUT, "train", f"{cid}.npz"),
                            data={"x": X[tr], "y": Y[tr]})
        np.savez_compressed(os.path.join(OUT, "test", f"{cid}.npz"),
                            data={"x": X[te], "y": Y[te]})
        stats.append((p, len(tr), len(te)))
        print(f"  client {cid} ({p}): train {len(tr)}  test {len(te)}")

    json.dump({"num_clients": len(stats), "num_classes": 1, "task": "denoise",
               "dim": DIM, "dose": DOSE, "patients": [s[0] for s in stats],
               "note": "AAPM-Mayo-2016 real full-dose target; simulated quarter-dose input "
                       "(Poisson @25% dose + Gaussian). x=noisy, y=clean, float32 [N,1,128,128]."},
              open(os.path.join(OUT, "config.json"), "w"), indent=2)
    total = sum(s[1] + s[2] for s in stats)
    print(f"done: {len(stats)} clients, {total} slice pairs -> {OUT}")

    shutil.rmtree(ex, ignore_errors=True)
    if os.path.exists(TAR):
        os.remove(TAR)
    print("cleaned raw tar + NIfTI")


if __name__ == "__main__":
    main()
