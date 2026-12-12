import os
import sys
import numpy as np
from utils.dataset_utils import check, separate_data, split_data, save_file

part_seed = int(os.environ.get("FL_PART_SEED", 1))
np.random.seed(part_seed)

num_clients = int(os.environ.get("FL_NUM_CLIENTS", 20))


def _load_medmnist(flag, root):
    try:
        import medmnist
        from medmnist import INFO
    except ImportError as e:
        raise ImportError(
            "The 'medmnist' package is required. Install it with: pip install medmnist"
        ) from e

    if flag not in INFO:
        raise ValueError(f"Unknown MedMNIST flag '{flag}'. Available: {list(INFO.keys())}")

    info = INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    num_classes = len(info["label"])

    os.makedirs(root, exist_ok=True)

    images, labels = [], []
    for split in ("train", "val", "test"):
        ds = DataClass(split=split, download=True, root=root)
        imgs = ds.imgs
        lbls = ds.labels.reshape(-1)
        images.append(imgs)
        labels.append(lbls)
    images = np.concatenate(images, axis=0)
    labels = np.concatenate(labels, axis=0).astype(np.int64)


    if images.ndim == 3:
        images = np.repeat(images[..., None], 3, axis=-1)

    images = images.transpose(0, 3, 1, 2).astype(np.float32)
    images = images / 127.5 - 1.0
    return images, labels, num_classes


def generate_dataset(dir_path, flag, num_clients, niid, balance, partition):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    config_path = dir_path + "config.json"
    train_path = dir_path + "train/"
    test_path = dir_path + "test/"

    if check(config_path, train_path, test_path, num_clients, niid, balance, partition):
        return

    dataset_image, dataset_label, num_classes = _load_medmnist(flag, root=dir_path + "rawdata")
    print(f"MedMNIST '{flag}': {dataset_image.shape[0]} images, "
          f"{num_classes} classes, image shape {dataset_image.shape[1:]}")

    X, y, statistic = separate_data((dataset_image, dataset_label), num_clients, num_classes,
                                    niid, balance, partition, class_per_client=max(2, num_classes // 2))


    hf = os.environ.get("FL_HARDFORGET")
    if hf is not None and hf != "":
        hf = int(hf)
        keep_imgs, keep_lbls = [X[0]], [y[0]]
        for c in range(1, num_clients):
            mask = y[c] != hf
            moved_i, moved_l = X[c][~mask], y[c][~mask]
            keep_imgs.append(np.concatenate([X[c][mask], np.empty((0,)+X[c].shape[1:], X[c].dtype)]))
            keep_lbls.append(y[c][mask])
            if len(moved_i) > 0:
                X[0] = np.concatenate([X[0], moved_i]); y[0] = np.concatenate([y[0], moved_l])
        for c in range(1, num_clients):
            X[c], y[c] = keep_imgs[c], keep_lbls[c]
        print(f"[hard-forget] moved all class {hf} to client 0; client 0 now sole holder.")

    train_data, test_data = split_data(X, y)
    save_file(config_path, train_path, test_path, train_data, test_data, num_clients, num_classes,
              statistic, niid, balance, partition)


if __name__ == "__main__":
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None
    flag = sys.argv[4] if len(sys.argv) > 4 else "bloodmnist"


    alpha = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
    os.environ["FL_ALPHA"] = str(alpha)

    hf_class = sys.argv[6] if len(sys.argv) > 6 else os.environ.get("FL_HARDFORGET", "")
    if hf_class != "":
        os.environ["FL_HARDFORGET"] = str(hf_class)

    folder = flag if abs(alpha - 0.1) < 1e-9 else f"{flag}_a{alpha}"
    if hf_class != "":
        folder = f"{flag}_hf"
    if num_clients != 20:
        folder = f"{flag}_nc{num_clients}" + ("" if abs(alpha - 0.1) < 1e-9 else f"_a{alpha}")
    if part_seed != 1:
        folder = f"{folder}_ps{part_seed}"

    base = os.path.dirname(os.path.abspath(__file__))
    dir_path = os.path.join(base, folder) + os.sep
    print(f"Generating MedMNIST '{flag}' (alpha={alpha}) -> dataset/{folder}/  "
          f"(rawdata under {os.path.join(dir_path, 'rawdata')})")
    generate_dataset(dir_path, flag, num_clients, niid, balance, partition)
