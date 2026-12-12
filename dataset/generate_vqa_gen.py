import os, re, json
import numpy as np
from PIL import Image
from utils.dataset_utils import save_file

np.random.seed(1)
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = 64
IMG_DIM = 3 * IMG * IMG
QSEQ = 20
QVOCAB = 512
ASEQ = 3
AVOCAB = 256
FEAT_DIM = IMG_DIM + QSEQ


CONFIGS = {
    "vqarad":  dict(hf="flaviagiammarino/vqa-rad",  splits=("train", "test"), clients=8,  cap=0),
    "slake":   dict(hf="mdwiratathya/SLAKE-vqa-english", splits=("train", "validation", "test"), clients=10, cap=0),
    "pathvqa": dict(hf="flaviagiammarino/path-vqa", splits=("train",),        clients=12, cap=6000),
}


def _tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def _img_vec(pil):
    a = np.asarray(pil.convert("RGB").resize((IMG, IMG), Image.BILINEAR), dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1).reshape(-1)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="vqarad", choices=list(CONFIGS))
    name = ap.parse_args().name; cfg = CONFIGS[name]
    OUT = os.path.join(HERE, f"{name}gen"); NUM_CLIENTS = cfg["clients"]

    from datasets import load_dataset, concatenate_datasets
    from collections import Counter
    ds = concatenate_datasets([load_dataset(cfg["hf"], split=s) for s in cfg["splits"]])
    if cfg["cap"] and len(ds) > cfg["cap"]:
        ds = ds.shuffle(seed=1).select(range(cfg["cap"]))
    questions = list(ds["question"]); answers = [str(a).strip().lower() for a in ds["answer"]]


    qw = [w for w, _ in Counter(w for q in questions for w in _tok(q)).most_common(QVOCAB - 1)]
    q2id = {w: i + 1 for i, w in enumerate(qw)}

    aw = [w for w, _ in Counter(w for a in answers for w in _tok(a)).most_common(AVOCAB - 2)]
    a2id = {w: i + 2 for i, w in enumerate(aw)}

    X, Y = [], []
    for i in range(len(ds)):
        words = _tok(answers[i])[:ASEQ]

        if not words or any(w not in a2id for w in words):
            continue
        atoks = [a2id[w] for w in words] + [0] * (ASEQ - len(words))
        qids = [q2id.get(w, 0) for w in _tok(questions[i])][:QSEQ]; qids += [0] * (QSEQ - len(qids))
        img = _img_vec(ds[i]["image"])
        X.append(np.concatenate([img, np.asarray(qids, np.float32)]).astype(np.float32))
        Y.append(atoks)
    X = np.stack(X); Y = np.asarray(Y, np.int64)
    print(f"kept {len(X)} QA | answer vocab {AVOCAB} | x {X.shape[1]} y {Y.shape}")
    assert X.shape[1] == FEAT_DIM and Y.shape[1] == ASEQ


    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    idx_by_client = _partition_indices(Y[:, 0], NUM_CLIENTS, AVOCAB)
    train_data, test_data, stat = [], [], []
    for idxs in idx_by_client:
        xc, yc = X[idxs], Y[idxs]
        perm = np.random.permutation(len(xc)); cut = int(len(xc) * 0.75)
        train_data.append({"x": xc[perm[:cut]], "y": yc[perm[:cut]]})
        test_data.append({"x": xc[perm[cut:]], "y": yc[perm[cut:]]})
        stat.append([(int(k), int((yc[:, 0] == k).sum())) for k in np.unique(yc[:, 0])])
    save_file(os.path.join(OUT, "config.json"), os.path.join(OUT, "train/"), os.path.join(OUT, "test/"),
              train_data, test_data, NUM_CLIENTS, AVOCAB, stat, niid=True, balance=False, partition="dir")

    json.dump({"img": IMG, "img_dim": IMG_DIM, "qseq": QSEQ, "aseq": ASEQ, "avocab": AVOCAB,
               "id2answerword": ["<pad>", "<unk>"] + aw, "id2qword": ["<pad>"] + qw,
               "source": f"{name} (open-ended: answer as word sequence)"},
              open(os.path.join(OUT, f"{name}gen_meta.json"), "w"), indent=2)
    print(f"wrote {OUT} ({NUM_CLIENTS} clients)")


def _partition_indices(labels, n_clients, n_class):
    alpha = float(os.environ.get("FL_ALPHA", 0.1))
    N = len(labels)
    least = int(min(10 / (1 - 0.75), N / n_clients / 2))
    while True:
        idx_batch = [[] for _ in range(n_clients)]
        for k in range(n_class):
            idx_k = np.where(labels == k)[0]
            if len(idx_k) == 0:
                continue
            np.random.shuffle(idx_k)
            prop = np.random.dirichlet(np.repeat(alpha, n_clients))
            prop = (np.cumsum(prop) * len(idx_k)).astype(int)[:-1]
            for j, s in enumerate(np.split(idx_k, prop)):
                idx_batch[j] += s.tolist()
        if min(len(b) for b in idx_batch) >= least:
            return [np.array(sorted(b)) for b in idx_batch]


if __name__ == "__main__":
    main()
