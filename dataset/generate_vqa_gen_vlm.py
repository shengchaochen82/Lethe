import os, re, json, argparse
import numpy as np
from PIL import Image
from utils.dataset_utils import save_file

np.random.seed(1)
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = 96
IMG_DIM = 3 * IMG * IMG
TXT_DIM = 768
ASEQ = 3
AVOCAB = 256
FEAT_DIM = IMG_DIM + TXT_DIM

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


def _bert(questions):
    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    enc = AutoModel.from_pretrained("distilbert-base-uncased").to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(questions), 64):
            t = tok(questions[i:i + 64], padding=True, truncation=True, max_length=32, return_tensors="pt").to(dev)
            out.append(enc(**t).last_hidden_state[:, 0].cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def _partition_indices(labels, n_clients, n_class):
    alpha = float(os.environ.get("FL_ALPHA", 0.1))
    N = len(labels); least = int(min(10 / 0.25, N / n_clients / 2))
    while True:
        idx_batch = [[] for _ in range(n_clients)]
        for k in range(n_class):
            idx_k = np.where(labels == k)[0]
            if len(idx_k) == 0:
                continue
            np.random.shuffle(idx_k)
            prop = (np.cumsum(np.random.dirichlet(np.repeat(alpha, n_clients))) * len(idx_k)).astype(int)[:-1]
            for j, s in enumerate(np.split(idx_k, prop)):
                idx_batch[j] += s.tolist()
        if min(len(b) for b in idx_batch) >= least:
            return [np.array(sorted(b)) for b in idx_batch]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="vqarad", choices=list(CONFIGS))
    name = ap.parse_args().name; cfg = CONFIGS[name]
    OUT = os.path.join(HERE, f"{name}genvlm"); NUM_CLIENTS = cfg["clients"]

    from datasets import load_dataset, concatenate_datasets
    from collections import Counter
    ds = concatenate_datasets([load_dataset(cfg["hf"], split=s) for s in cfg["splits"]])
    if cfg["cap"] and len(ds) > cfg["cap"]:
        ds = ds.shuffle(seed=1).select(range(cfg["cap"]))
    questions = list(ds["question"]); answers = [str(a).strip().lower() for a in ds["answer"]]

    aw = [w for w, _ in Counter(w for a in answers for w in _tok(a)).most_common(AVOCAB - 2)]
    a2id = {w: i + 2 for i, w in enumerate(aw)}

    keep = [i for i in range(len(ds)) if _tok(answers[i])[:ASEQ] and all(w in a2id for w in _tok(answers[i])[:ASEQ])]
    print(f"[{name}] kept {len(keep)}/{len(ds)} QA | encoding questions with DistilBERT ...")
    emb = _bert([questions[i] for i in keep])

    X, Y = [], []
    for j, i in enumerate(keep):
        words = _tok(answers[i])[:ASEQ]
        Y.append([a2id[w] for w in words] + [0] * (ASEQ - len(words)))
        X.append(np.concatenate([_img_vec(ds[i]["image"]), emb[j]]).astype(np.float32))
    X = np.stack(X); Y = np.asarray(Y, np.int64)
    assert X.shape[1] == FEAT_DIM and Y.shape[1] == ASEQ

    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    train_data, test_data, stat = [], [], []
    for idxs in _partition_indices(Y[:, 0], NUM_CLIENTS, AVOCAB):
        xc, yc = X[idxs], Y[idxs]
        perm = np.random.permutation(len(xc)); cut = int(len(xc) * 0.75)
        train_data.append({"x": xc[perm[:cut]], "y": yc[perm[:cut]]})
        test_data.append({"x": xc[perm[cut:]], "y": yc[perm[cut:]]})
        stat.append([(int(k), int((yc[:, 0] == k).sum())) for k in np.unique(yc[:, 0])])
    save_file(os.path.join(OUT, "config.json"), os.path.join(OUT, "train/"), os.path.join(OUT, "test/"),
              train_data, test_data, NUM_CLIENTS, AVOCAB, stat, niid=True, balance=False, partition="dir")
    json.dump({"img": IMG, "img_dim": IMG_DIM, "txt_dim": TXT_DIM, "aseq": ASEQ, "avocab": AVOCAB,
               "id2answerword": ["<pad>", "<unk>"] + aw,
               "backbone": "ResNet18(ImageNet) + frozen DistilBERT [CLS]; open-ended generation",
               "source": name}, open(os.path.join(OUT, f"{name}genvlm_meta.json"), "w"), indent=2)
    print(f"wrote {OUT} ({NUM_CLIENTS} clients)")


if __name__ == "__main__":
    main()
