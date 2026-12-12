import os, re, json, argparse
import numpy as np
from PIL import Image
from utils.dataset_utils import separate_data, split_data, save_file

np.random.seed(1)

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = 64
SEQ = 20
VOCAB = 512
IMG_DIM = 3 * IMG * IMG
FEAT_DIM = IMG_DIM + SEQ


CONFIGS = {
    "vqarad":  dict(hf="flaviagiammarino/vqa-rad",  splits=("train", "test"), k=30, clients=8,  cap=0),
    "pathvqa": dict(hf="flaviagiammarino/path-vqa", splits=("train",),        k=30, clients=12, cap=6000),
    "slake":   dict(hf="mdwiratathya/SLAKE-vqa-english", splits=("train", "validation", "test"), k=30, clients=10, cap=0),
}


def _tokens(q):
    return re.findall(r"[a-z0-9]+", q.lower())


def _img_vec(pil):
    a = np.asarray(pil.convert("RGB").resize((IMG, IMG), Image.BILINEAR), dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="vqarad", choices=list(CONFIGS))
    name = ap.parse_args().name
    cfg = CONFIGS[name]
    OUT = os.path.join(HERE, name)
    K, NUM_CLIENTS = cfg["k"], cfg["clients"]

    from datasets import load_dataset, concatenate_datasets
    ds = concatenate_datasets([load_dataset(cfg["hf"], split=s) for s in cfg["splits"]])
    if cfg["cap"] and len(ds) > cfg["cap"]:
        ds = ds.shuffle(seed=1).select(range(cfg["cap"]))
    questions = list(ds["question"]); answers = [a.strip().lower() for a in ds["answer"]]


    from collections import Counter
    acount = Counter(answers)
    top_ans = [a for a, _ in acount.most_common(K)]
    ans2id = {a: i for i, a in enumerate(top_ans)}


    wcount = Counter(w for q in questions for w in _tokens(q))
    top_words = [w for w, _ in wcount.most_common(VOCAB - 1)]
    word2id = {w: i + 1 for i, w in enumerate(top_words)}

    X, Y = [], []
    for i in range(len(ds)):
        ans = answers[i]
        if ans not in ans2id:
            continue
        ids = [word2id.get(w, 0) for w in _tokens(questions[i])][:SEQ]
        ids += [0] * (SEQ - len(ids))
        img = _img_vec(ds[i]["image"])
        X.append(np.concatenate([img, np.asarray(ids, np.float32)]).astype(np.float32))
        Y.append(ans2id[ans])
    X = np.stack(X); Y = np.asarray(Y, np.int64)
    print(f"kept {len(X)}/{len(ds)} QA pairs | {K} answer classes | feat dim {X.shape[1]} (expect {FEAT_DIM})")
    assert X.shape[1] == FEAT_DIM

    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    Xc, Yc, statistic = separate_data((X, Y), NUM_CLIENTS, K, niid=True, balance=False, partition="dir")
    train_data, test_data = split_data(Xc, Yc)
    save_file(os.path.join(OUT, "config.json"), os.path.join(OUT, "train/"), os.path.join(OUT, "test/"),
              train_data, test_data, NUM_CLIENTS, K, statistic, niid=True, balance=False, partition="dir")


    json.dump({"img": IMG, "seq": SEQ, "vocab": VOCAB, "img_dim": IMG_DIM, "feat_dim": FEAT_DIM,
               "num_answers": K, "id2answer": top_ans,
               "id2word": ["<pad>"] + top_words,
               "source": "VQA-RAD (flaviagiammarino/vqa-rad)",
               "note": "x = image(3,64,64) flattened [0..12288) + question token ids [12288..12308); "
                       "y = answer class in top-%d answers. Vision-language VQA as classification." % K},
              open(os.path.join(OUT, name + "_meta.json"), "w"), indent=2)
    print(f"wrote {OUT} ({NUM_CLIENTS} clients) + {name}_meta.json")


if __name__ == "__main__":
    main()
