import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn import metrics


def _is_seg_out(out):
    return out.dim() == 4


class SegLoss(nn.Module):
    def __init__(self, eps=1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        target = target.float()
        if target.dim() == logits.dim() - 1:
            target = target.unsqueeze(1)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (prob * target).sum(dims)
        soft_dice = (2 * inter + self.eps) / (prob.sum(dims) + target.sum(dims) + self.eps)
        return bce + (1.0 - soft_dice.mean())


def _seg_dice_per_sample(logits, target, eps=1.0):
    target = target.float()
    if target.dim() == logits.dim() - 1:
        target = target.unsqueeze(1)
    pred = (torch.sigmoid(logits) > 0.5).float()
    dims = (1, 2, 3)
    inter = (pred * target).sum(dims)
    return (2 * inter + eps) / (pred.sum(dims) + target.sum(dims) + eps)


def _seg_loss_per_sample(logits, target, eps=1.0):
    target = target.float()
    if target.dim() == logits.dim() - 1:
        target = target.unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((1, 2, 3))
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (prob * target).sum(dims)
    soft_dice = (2 * inter + eps) / (prob.sum(dims) + target.sum(dims) + eps)
    return bce + (1.0 - soft_dice)


_DENOISE = False
_DETECT = False
_VQAGEN = False


def set_task(dataset):
    global _DENOISE, _DETECT, _VQAGEN
    _DENOISE = any(k in dataset for k in ("ldctmayo", "ldct", "mayo", "ixisynth", "ixireg", "synth", "reg"))
    _DETECT = any(k in dataset for k in ("kvasirdet", "cvcdet", "isicdet", "det"))
    _VQAGEN = any(k in dataset for k in ("vqaradgen", "slakegen", "pathvqagen"))
    return _DENOISE, _DETECT


def _is_gen_out(out):
    return out.dim() == 3


def _vqagen_token_acc_per_sample(out, y):
    pred = out.argmax(-1)
    mask = (y != 0)
    correct = ((pred == y) & mask).sum(1).float()
    return correct / mask.sum(1).clamp_min(1).float()


def _vqagen_loss_per_sample(out, y):
    b, l, v = out.shape
    ce = F.cross_entropy(out.reshape(-1, v), y.reshape(-1), reduction="none", ignore_index=0).reshape(b, l)
    mask = (y != 0).float()
    return (ce * mask).sum(1) / mask.sum(1).clamp_min(1)


class VQAGenLoss(nn.Module):
    def forward(self, out, y):
        v = out.shape[-1]
        w = torch.ones(v, device=out.device); w[0] = 0.2
        return F.cross_entropy(out.reshape(-1, v), y.reshape(-1), weight=w)


class DetectLoss(nn.Module):
    def forward(self, out, target):
        target = target.float()
        if target.dim() == out.dim() - 1:
            target = target.unsqueeze(1)
        w = 1.0 + 20.0 * target
        return (w * (torch.sigmoid(out) - target) ** 2).mean()


def _detect_hit_per_sample(out, target, radius=14.0):
    target = target.float()
    if target.dim() == out.dim() - 1:
        target = target.unsqueeze(1)
    p = torch.sigmoid(out)
    N, _, H, W = p.shape
    pf = p.reshape(N, -1).argmax(1); tf = target.reshape(N, -1).argmax(1)
    py, px = (pf // W).float(), (pf % W).float()
    ty, tx = (tf // W).float(), (tf % W).float()
    dist = torch.sqrt((py - ty) ** 2 + (px - tx) ** 2)
    hit = (dist <= radius).float()
    empty = target.reshape(N, -1).amax(1) < 1e-4
    hit[empty] = float("nan")
    return hit


def _detect_loss_per_sample(out, target):
    target = target.float()
    if target.dim() == out.dim() - 1:
        target = target.unsqueeze(1)
    return F.mse_loss(torch.sigmoid(out), target, reduction="none").mean((1, 2, 3))


class DenoiseLoss(nn.Module):
    def forward(self, out, target):
        target = target.float()
        if target.dim() == out.dim() - 1:
            target = target.unsqueeze(1)
        pred = torch.sigmoid(out)
        return F.l1_loss(pred, target) + 0.1 * F.mse_loss(pred, target)


def _denoise_psnr_per_sample(out, target):
    target = target.float()
    if target.dim() == out.dim() - 1:
        target = target.unsqueeze(1)
    pred = torch.sigmoid(out)
    mse = ((pred - target) ** 2).mean((1, 2, 3)).clamp_min(1e-8)
    return 10.0 * torch.log10(1.0 / mse)


def _denoise_loss_per_sample(out, target):
    target = target.float()
    if target.dim() == out.dim() - 1:
        target = target.unsqueeze(1)
    return F.l1_loss(torch.sigmoid(out), target, reduction="none").mean((1, 2, 3))


def _gaussian_window(size=11, sigma=1.5, device="cpu"):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    w = g[:, None] @ g[None, :]
    return w[None, None]


def _denoise_ssim_per_sample(out, target, win=None):
    target = target.float()
    if target.dim() == out.dim() - 1:
        target = target.unsqueeze(1)
    x = torch.sigmoid(out)
    if win is None:
        win = _gaussian_window(11, 1.5, x.device)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(x, win, padding=5)
    mu_y = F.conv2d(target, win, padding=5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x = F.conv2d(x * x, win, padding=5) - mu_x2
    sig_y = F.conv2d(target * target, win, padding=5) - mu_y2
    sig_xy = F.conv2d(x * target, win, padding=5) - mu_xy
    ssim_map = ((2 * mu_xy + C1) * (2 * sig_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sig_x + sig_y + C2))
    return ssim_map.mean((1, 2, 3))


@torch.no_grad()
def ssim_on_loader(model, loader, device):
    if loader is None:
        return float("nan")
    model.eval()
    tot, n = 0.0, 0
    win = _gaussian_window(11, 1.5, device)
    for x, y in loader:
        x = x[0].to(device) if isinstance(x, list) else x.to(device)
        y = y.to(device)
        s = _denoise_ssim_per_sample(model(x), y, win)
        tot += s.sum().item(); n += s.shape[0]
    return tot / n if n else float("nan")


def build_run_name(args):
    g = getattr(args, "unlearn_granularity", "client")
    fc = str(getattr(args, "forget_clients", "")).replace(",", "-")
    fcls = str(getattr(args, "forget_classes", "")).replace(",", "-")
    if g == "client":
        target = f"f-c{fc}"
    elif g == "class":
        target = f"f-cls{fcls}"
    elif g == "sample":
        target = f"f-c{fc}r{getattr(args, 'forget_sample_ratio', 0.1)}"
    else:
        target = "f-NA"
    rounds = args.pretrain_rounds if getattr(args, "pretrain_rounds", 0) > 0 else args.global_rounds
    parts = [
        args.dataset, args.algorithm, f"g-{g}", target,
        f"pt{rounds}", f"ue{getattr(args, 'unlearn_epochs', 0)}",
        f"rr{getattr(args, 'recovery_rounds', 0)}", f"nc{args.num_clients}",
        f"a{args.local_learning_rate}", f"s{getattr(args, 'unlearn_seed', 0)}",
    ]
    if getattr(args, "backdoor", False):
        parts.append("bd")
    goal = getattr(args, "goal", "")
    if goal and goal != "test":
        parts.insert(0, goal)
    return "__".join(str(p) for p in parts)


def run_name_from_command(cmd):
    import argparse
    import shlex

    toks = shlex.split(cmd)
    if toks[:1] == ["python"]:
        toks = toks[2:]
    p = argparse.ArgumentParser()
    p.add_argument("-data", dest="dataset")
    p.add_argument("-algo", dest="algorithm")
    p.add_argument("-go", dest="goal", default="test")
    p.add_argument("-ug", dest="unlearn_granularity", default="client")
    p.add_argument("-ufc", dest="forget_clients", default="0")
    p.add_argument("-ufcls", dest="forget_classes", default="0")
    p.add_argument("-usr", dest="forget_sample_ratio", type=float, default=0.1)
    p.add_argument("-nc", dest="num_clients", type=int, default=20)
    p.add_argument("-ptr", dest="pretrain_rounds", type=int, default=0)
    p.add_argument("-gr", dest="global_rounds", type=int, default=2000)
    p.add_argument("-ue", dest="unlearn_epochs", type=int, default=5)
    p.add_argument("-rr", dest="recovery_rounds", type=int, default=5)
    p.add_argument("-lr", dest="local_learning_rate", type=float, default=0.005)
    p.add_argument("-useed", dest="unlearn_seed", type=int, default=0)
    p.add_argument("-bd", dest="backdoor", action="store_true")
    args, _ = p.parse_known_args(toks)
    return build_run_name(args)


def _parse_int_list(s):
    if s is None:
        return []
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    s = str(s).strip()
    if s == "" or s.lower() == "none":
        return []
    return [int(x) for x in s.split(",") if x.strip() != ""]


class ForgetSpec:

    def __init__(self, granularity, forget_clients, forget_classes,
                 sample_ratio=0.1, seed=0):
        self.granularity = granularity
        self.forget_clients = list(forget_clients)
        self.forget_classes = list(forget_classes)
        self.sample_ratio = float(sample_ratio)
        self.seed = int(seed)

    @classmethod
    def from_args(cls, args):
        return cls(
            granularity=getattr(args, "unlearn_granularity", "client"),
            forget_clients=_parse_int_list(getattr(args, "forget_clients", "")),
            forget_classes=_parse_int_list(getattr(args, "forget_classes", "")),
            sample_ratio=getattr(args, "forget_sample_ratio", 0.1),
            seed=getattr(args, "unlearn_seed", 0),
        )

    def client_is_forgotten(self, cid):
        return self.granularity == "client" and cid in self.forget_clients

    def client_in_scope(self, cid):
        if self.granularity == "client":
            return cid in self.forget_clients
        if self.granularity == "sample":
            return (not self.forget_clients) or (cid in self.forget_clients)
        return True

    def __repr__(self):
        return (f"ForgetSpec(granularity={self.granularity}, "
                f"clients={self.forget_clients}, classes={self.forget_classes}, "
                f"sample_ratio={self.sample_ratio})")


def split_forget_retain(data_list, spec, cid, is_train):
    if spec.granularity == "client":
        if cid in spec.forget_clients:
            return [], list(data_list)
        return list(data_list), []

    if spec.granularity == "class":
        retain, forget = [], []
        fset = set(spec.forget_classes)
        for item in data_list:
            label = int(item[1])
            (forget if label in fset else retain).append(item)
        return retain, forget

    if spec.granularity == "sample":
        if not spec.client_in_scope(cid):
            return list(data_list), []
        n = len(data_list)


        rng = np.random.RandomState(spec.seed * 100003 + cid * 17 + (1 if is_train else 2))
        n_forget = int(round(spec.sample_ratio * n))
        forget_idx = set(rng.choice(n, size=min(n_forget, n), replace=False).tolist()) if n > 0 else set()
        retain = [item for i, item in enumerate(data_list) if i not in forget_idx]
        forget = [item for i, item in enumerate(data_list) if i in forget_idx]
        return retain, forget

    raise ValueError(f"Unknown granularity: {spec.granularity}")


def add_trigger(x, value=2.0, size=3):
    x = x.clone()
    if x.dim() == 3:
        c, h, w = x.shape
        s = min(size, h, w)
        x[:, :s, :s] = value
    elif x.dim() == 4:
        n, c, h, w = x.shape
        s = min(size, h, w)
        x[:, :, :s, :s] = value
    return x


def poison_batch(x, y, target_label, trigger_value=2.0, trigger_size=3):
    x_p = add_trigger(x, value=trigger_value, size=trigger_size)
    y_p = torch.full_like(y, int(target_label))
    return x_p, y_p


@torch.no_grad()
def accuracy_on_loader(model, loader, device):
    if loader is None:
        return float("nan"), 0
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x[0].to(device) if isinstance(x, list) else x.to(device)
        y = y.to(device)
        out = model(x)
        if _VQAGEN and _is_gen_out(out):
            correct += _vqagen_token_acc_per_sample(out, y).sum().item(); total += out.shape[0]
        elif _DETECT and _is_seg_out(out):
            h = _detect_hit_per_sample(out, y); h = h[h == h]
            correct += h.sum().item(); total += h.shape[0]
        elif _DENOISE and _is_seg_out(out):
            correct += _denoise_psnr_per_sample(out, y).sum().item()
            total += out.shape[0]
        elif _is_seg_out(out):
            correct += _seg_dice_per_sample(out, y).sum().item()
            total += out.shape[0]
        else:
            correct += (torch.argmax(out, dim=1) == y).sum().item()
            total += y.shape[0]
    if total == 0:
        return float("nan"), 0
    return correct / total, total


@torch.no_grad()
def _per_sample_losses(model, loader, device):
    model.eval()
    losses = []
    for x, y in loader:
        x = x[0].to(device) if isinstance(x, list) else x.to(device)
        y = y.to(device)
        out = model(x)
        if _VQAGEN and _is_gen_out(out):
            l = _vqagen_loss_per_sample(out, y)
        elif _DETECT and _is_seg_out(out):
            l = _detect_loss_per_sample(out, y)
        elif _DENOISE and _is_seg_out(out):
            l = _denoise_loss_per_sample(out, y)
        elif _is_seg_out(out):
            l = _seg_loss_per_sample(out, y)
        else:
            l = F.cross_entropy(out, y, reduction="none")
        losses.append(l.detach().cpu().numpy())
    if len(losses) == 0:
        return np.array([])
    return np.concatenate(losses, axis=0)


@torch.no_grad()
def membership_inference_auc(model, member_loader, nonmember_loader, device):
    member_losses = _per_sample_losses(model, member_loader, device)
    nonmember_losses = _per_sample_losses(model, nonmember_loader, device)
    if len(member_losses) == 0 or len(nonmember_losses) == 0:
        return float("nan")
    scores = np.concatenate([-member_losses, -nonmember_losses])
    labels = np.concatenate([np.ones(len(member_losses)),
                             np.zeros(len(nonmember_losses))])
    try:
        return float(metrics.roc_auc_score(labels, scores))
    except ValueError:
        return float("nan")


@torch.no_grad()
def membership_inference_auc_calibrated(model, ref_model, member_loader, nonmember_loader, device):
    def cal_scores(loader):
        out = []
        for x, y in loader:
            x = x[0].to(device) if isinstance(x, list) else x.to(device)
            y = y.to(device)
            ou, orf = model(x), ref_model(x)
            if _VQAGEN and _is_gen_out(ou):
                lu = _vqagen_loss_per_sample(ou, y)
                lr = _vqagen_loss_per_sample(orf, y)
            elif _DETECT and _is_seg_out(ou):
                lu = _detect_loss_per_sample(ou, y)
                lr = _detect_loss_per_sample(orf, y)
            elif _DENOISE and _is_seg_out(ou):
                lu = _denoise_loss_per_sample(ou, y)
                lr = _denoise_loss_per_sample(orf, y)
            elif _is_seg_out(ou):
                lu = _seg_loss_per_sample(ou, y)
                lr = _seg_loss_per_sample(orf, y)
            else:
                lu = F.cross_entropy(ou, y, reduction="none")
                lr = F.cross_entropy(orf, y, reduction="none")

            out.append((lr - lu).detach().cpu().numpy())
        return np.concatenate(out) if out else np.array([])
    mem, non = cal_scores(member_loader), cal_scores(nonmember_loader)
    if len(mem) == 0 or len(non) == 0:
        return float("nan")
    scores = np.concatenate([mem, non])
    labels = np.concatenate([np.ones(len(mem)), np.zeros(len(non))])
    try:
        return float(metrics.roc_auc_score(labels, scores))
    except ValueError:
        return float("nan")


@torch.no_grad()
def backdoor_asr(model, loader, device, target_label,
                 trigger_value=2.0, trigger_size=3, exclude_target=True):
    if loader is None:
        return float("nan")
    model.eval()
    hit, total = 0, 0
    for x, y in loader:
        x = x[0] if isinstance(x, list) else x
        if exclude_target:
            keep = (y != int(target_label))
            if keep.sum() == 0:
                continue
            x = x[keep]
            y = y[keep]
        x_t = add_trigger(x, value=trigger_value, size=trigger_size).to(device)
        out = model(x_t)
        pred = torch.argmax(out, dim=1).cpu()
        hit += (pred == int(target_label)).sum().item()
        total += pred.shape[0]
    if total == 0:
        return float("nan")
    return hit / total


@torch.no_grad()
def model_l2_distance(model_a, model_b):
    sq = 0.0
    for pa, pb in zip(model_a.parameters(), model_b.parameters()):
        sq += torch.sum((pa.data - pb.data) ** 2).item()
    return float(sq ** 0.5)


@torch.no_grad()
def prediction_kl(model_a, model_b, loader, device):
    if loader is None:
        return float("nan")
    model_a.eval()
    model_b.eval()
    total_kl, n = 0.0, 0
    for x, y in loader:
        x = x[0].to(device) if isinstance(x, list) else x.to(device)
        oa, ob = model_a(x), model_b(x)
        if _is_seg_out(oa):
            pa = torch.sigmoid(oa).clamp(1e-6, 1 - 1e-6)
            pb = torch.sigmoid(ob).clamp(1e-6, 1 - 1e-6)
            kl = (pa * (pa / pb).log() + (1 - pa) * ((1 - pa) / (1 - pb)).log()).mean()
        else:
            log_pa = F.log_softmax(oa, dim=1)
            log_pb = F.log_softmax(ob, dim=1)
            kl = F.kl_div(log_pb, log_pa, reduction="batchmean", log_target=True)
        total_kl += kl.item() * x.shape[0]
        n += x.shape[0]
    if n == 0:
        return float("nan")
    return total_kl / n
