import numpy as np
import os
import torch
from collections import defaultdict


def read_data(dataset, idx, is_train=True):
    if is_train:
        data_dir = os.path.join('../dataset', dataset, 'train/')
    else:
        data_dir = os.path.join('../dataset', dataset, 'test/')

    file = data_dir + str(idx) + '.npz'
    with open(file, 'rb') as f:
        data = np.load(f, allow_pickle=True)['data'].tolist()
    return data


_DATA_CACHE = {}


def read_client_data(dataset, idx, is_train=True, few_shot=0):
    cache_on = os.environ.get("FL_CACHE_DATA", "1") != "0"
    key = (dataset, idx, is_train, few_shot)
    if cache_on and key in _DATA_CACHE:
        return _DATA_CACHE[key]

    data = read_data(dataset, idx, is_train)
    if any(k in dataset for k in ("kvasirseg", "cvcseg", "isicseg", "busiseg", "ldctmayo", "ldct",
                                     "mayo", "ixisynth", "ixireg", "kvasirdet", "cvcdet", "isicdet")):
        data_list = process_segmentation(data)
    elif any(k in dataset for k in ("nodule3d", "organ3d")):
        data_list = process_3d(data)
    else:
        data_list = process_image(data)

    if is_train and few_shot > 0:
        shot_cnt_dict = defaultdict(int)
        data_list_new = []
        for data_item in data_list:
            label = data_item[1].item()
            if shot_cnt_dict[label] < few_shot:
                data_list_new.append(data_item)
                shot_cnt_dict[label] += 1
        data_list = data_list_new

    if cache_on:
        _DATA_CACHE[key] = data_list
    return data_list

def process_image(data):
    X = torch.Tensor(data['x']).type(torch.float32)
    y = torch.Tensor(data['y']).type(torch.int64)
    return [(x, y) for x, y in zip(X, y)]


def process_segmentation(data):
    X = torch.Tensor(data['x']).type(torch.float32)
    y = torch.Tensor(data['y']).type(torch.float32)
    return [(x, m) for x, m in zip(X, y)]


def process_3d(data):
    X = torch.Tensor(data['x']).type(torch.float32)
    y = torch.Tensor(data['y']).type(torch.int64)
    return [(x, int(t)) for x, t in zip(X, y)]
