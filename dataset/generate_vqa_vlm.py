import os, json
import numpy as np
from PIL import Image
from utils.dataset_utils import separate_data, split_data, save_file

np.random.seed(1)
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = 96
IMG_DIM = 3 * IMG * IMG
TXT_DIM = 768


CONFIGS = {
    "vqarad":  dict(hf="flaviagiammarino/vqa-rad",  splits=("train", "test"), k=30, clients=8,  cap=0),
    "slake":   dict(hf="mdwiratathya/SLAKE-vqa-english", splits=("train", "validation", "test"), k=30, clients=10, cap=0),
    "pathvqa": dict(hf="flaviagiammarino/path-vqa", splits=("train",),        k=30, clients=12, cap=6000),
}


def _img_vec(pil):
    a = np.asarray(pil.convert("RGB").resize((IMG, IMG), Image.BILINEAR), dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1).reshape(-1)


def _bert_embeddings(questions):
    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    enc = AutoModel.from_pretrained("distilbert-base-uncased").to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(questions), 64):
            batch = questions[i:i + 64]
            t = tok(batch, padding=True, truncation=True, max_length=32, return_tensors="pt").to(dev)
            h = enc(**t).last_hidden_state[:, 0]
            out.append(h.cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="vqarad", choices=list(CONFIGS))
    name = ap.parse_args().name; cfg = CONFIGS[name]
    OUT = os.path.join(HERE, f"{name}_vlm"); K, NUM_CLIENTS = cfg["k"], cfg["clients"]

    from datasets import load_dataset, concatenate_datasets
    ds = concatenate_datasets([load_dataset(cfg["hf"], split=s) for s in cfg["splits"]])
    if cfg["cap"] and len(ds) > cfg["cap"]:
        ds = ds.shuffle(seed=1).select(range(cfg["cap"]))
    questions = list(ds["question"]); answers = [str(a).strip().lower() for a in ds["answer"]]

    from collections import Counter
    top_ans = [a for a, _ in Counter(answers).most_common(K)]
    ans2id = {a: i for i, a in enumerate(top_ans)}

    keep = [i for i in range(len(ds)) if answers[i] in ans2id]
    print(f"[{name}] kept {len(keep)}/{len(ds)} QA | encoding questions with DistilBERT ...")
    emb = _bert_embeddings([questions[i] for i in keep])

    X, Y = [], []
    for j, i in enumerate(keep):
        X.append(np.concatenate([_img_vec(ds[i]["image"]), emb[j]]).astype(np.float32))
        Y.append(ans2id[answers[i]])
    X = np.stack(X); Y = np.asarray(Y, np.int64)
    assert X.shape[1] == IMG_DIM + TXT_DIM

    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    Xc, Yc, stat = separate_data((X, Y), NUM_CLIENTS, K, niid=True, balance=False, partition="dir")
    tr, te = split_data(Xc, Yc)
    save_file(os.path.join(OUT, "config.json"), os.path.join(OUT, "train/"), os.path.join(OUT, "test/"),
              tr, te, NUM_CLIENTS, K, stat, niid=True, balance=False, partition="dir")
    json.dump({"img": IMG, "img_dim": IMG_DIM, "txt_dim": TXT_DIM, "num_answers": K, "id2answer": top_ans,
               "backbone": "ResNet18(ImageNet, FL-finetuned) + frozen DistilBERT [CLS]", "source": name},
              open(os.path.join(OUT, f"{name}_vlm_meta.json"), "w"), indent=2)
    print(f"wrote {OUT} ({NUM_CLIENTS} clients)")


if __name__ == "__main__":
    main()
