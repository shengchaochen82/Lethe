import copy
import time
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader

from flcore.clients.clientbase import Client
from utils.data_utils import read_client_data
from utils.unlearn_utils import ForgetSpec, split_forget_retain, poison_batch


class clientUnlearn(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.spec = ForgetSpec.from_args(args)
        self.is_forget_client = self.spec.client_is_forgotten(id)


        self.backdoor = getattr(args, "backdoor", False)
        self.backdoor_target = getattr(args, "backdoor_target", 0)
        self.backdoor_ratio = getattr(args, "backdoor_ratio", 0.5)
        self.trigger_value = getattr(args, "trigger_value", 2.0)
        self.trigger_size = getattr(args, "trigger_size", 3)


    def _split(self, is_train):
        data = read_client_data(self.dataset, self.id, is_train=is_train, few_shot=self.few_shot)
        return split_forget_retain(data, self.spec, self.id, is_train)

    def load_retain_data(self, is_train=True, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        retain, _ = self._split(is_train)
        if len(retain) == 0 or self._single_sample_bn(len(retain)):
            return None
        drop_last = len(retain) > batch_size
        return DataLoader(retain, batch_size, drop_last=drop_last, shuffle=True)

    def load_forget_data(self, is_train=True, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        _, forget = self._split(is_train)
        if len(forget) == 0 or self._single_sample_bn(len(forget)):
            return None
        drop_last = len(forget) > batch_size
        return DataLoader(forget, batch_size, drop_last=drop_last, shuffle=True)

    def _single_sample_bn(self, n):
        return n == 1 and self.has_BatchNorm

    def has_forget_data(self, is_train=True):
        _, forget = self._split(is_train)
        return len(forget) > 0

    def num_retain_samples(self, is_train=True):
        retain, _ = self._split(is_train)
        return len(retain)


    def _maybe_poison(self, x, y):
        if not (self.backdoor and self.is_forget_client):
            return x, y
        n = y.shape[0]
        k = max(1, int(self.backdoor_ratio * n))
        idx = torch.randperm(n)[:k]
        xb = x[0] if isinstance(x, list) else x
        xb = xb.clone()
        x_p, y_p = poison_batch(xb[idx], y[idx], self.backdoor_target,
                                self.trigger_value, self.trigger_size)
        xb[idx] = x_p
        y = y.clone()
        y[idx] = y_p
        if isinstance(x, list):
            x[0] = xb
            return x, y
        return xb, y

    def train(self):
        trainloader = self.load_train_data()
        self.model.train()
        start_time = time.time()

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max(2, max_local_epochs // 2))

        for epoch in range(max_local_epochs):
            for x, y in trainloader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                x, y = self._maybe_poison(x, y)
                output = self.model(x)
                loss = self.loss(output, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()
        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def train_retain(self, local_epochs=None):
        loader = self.load_retain_data(is_train=True)
        if loader is None:
            return
        self.model.train()
        epochs = local_epochs if local_epochs is not None else self.local_epochs
        opt = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        for epoch in range(epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                loss = self.loss(output, y)
                opt.zero_grad()
                loss.backward()
                opt.step()

    def unlearn_grad_ascent(self, epochs, lr):
        loader = self.load_forget_data(is_train=True)
        if loader is None:
            return 0
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=lr)
        seen = 0
        for epoch in range(epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)

                loss = -self.loss(output, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                seen += y.shape[0]
        return seen

    def unlearn_bfu(self, ref_params, epochs, lr, beta, unlearn_rate=0.1, ss_rate=1.0):
        floader = self.load_forget_data(is_train=True)
        if floader is None:
            return 0
        rloader = self.load_retain_data(is_train=True)
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=lr)
        ref = [rp.detach() for rp in ref_params]
        seen = 0
        for epoch in range(epochs):
            rit = iter(rloader) if rloader is not None else None
            for x, y in floader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                ce_forget = self.loss(self.model(x), y)
                anchor = sum(((p - rp) ** 2).sum()
                             for p, rp in zip(self.model.parameters(), ref))

                loss = beta * anchor - unlearn_rate * ce_forget
                if rit is not None:
                    try:
                        xr, yr = next(rit)
                    except StopIteration:
                        rit = iter(rloader)
                        xr, yr = next(rit)
                    xr = xr[0].to(self.device) if isinstance(xr, list) else xr.to(self.device)
                    yr = yr.to(self.device)
                    loss = loss + ss_rate * self.loss(self.model(xr), yr)
                opt.zero_grad()
                loss.backward()
                opt.step()
                seen += y.shape[0]
        return seen

    @torch.no_grad()
    def _project_to_ball(self, reference_params, radius):
        diff_sq = 0.0
        for p, rp in zip(self.model.parameters(), reference_params):
            diff_sq += torch.sum((p.data - rp.data) ** 2).item()
        dist = diff_sq ** 0.5
        if dist > radius and dist > 0:
            scale = radius / dist
            for p, rp in zip(self.model.parameters(), reference_params):
                p.data = rp.data + (p.data - rp.data) * scale


    def _base_params(self):
        return list(self.model.base.parameters()) if hasattr(self.model, "base") \
            else list(self.model.parameters())

    def _head_params(self):
        return list(self.model.head.parameters()) if hasattr(self.model, "head") else []

    def set_backbone(self, model):
        if hasattr(self.model, "base") and hasattr(model, "base"):
            for new_p, old_p in zip(model.base.parameters(), self.model.base.parameters()):
                old_p.data = new_p.data.clone()
        else:
            self.set_parameters(model)

    def train_head_only(self, epochs=None):
        loader = self.load_retain_data(is_train=True)
        if loader is None or not self._head_params():
            return
        self.model.train()
        for p in self._base_params():
            p.requires_grad_(False)
        opt = torch.optim.SGD(self._head_params(), lr=self.learning_rate)
        ep = epochs if epochs is not None else self.local_epochs
        for _ in range(ep):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                loss = self.loss(self.model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
        for p in self._base_params():
            p.requires_grad_(True)

    @torch.no_grad()
    def _project_backbone_to_ball(self, reference_base, radius):
        diff_sq = sum(torch.sum((p.data - rp.data) ** 2).item()
                      for p, rp in zip(self._base_params(), reference_base))
        dist = diff_sq ** 0.5
        if dist > radius and dist > 0:
            scale = radius / dist
            for p, rp in zip(self._base_params(), reference_base):
                p.data = rp.data + (p.data - rp.data) * scale

    def unlearn_pga_backbone(self, reference_base, radius, epochs, lr, full_theta=False):
        loader = self.load_train_data()
        self.model.train()
        if not full_theta:
            for p in self._head_params():
                p.requires_grad_(False)
            params = self._base_params()
        else:
            params = list(self.model.parameters())
        opt = torch.optim.SGD(params, lr=lr)
        for _ in range(epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                loss = -self.loss(self.model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                self._project_backbone_to_ball(reference_base, radius)
        if not full_theta:
            for p in self._head_params():
                p.requires_grad_(True)


    def unlearn_fedquit(self, teacher, epochs, lr, T=4.0, mask=None):
        loader = self.load_forget_data(is_train=True)
        if loader is None:
            return
        teacher.eval()
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=lr)
        for _ in range(epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                _img = getattr(self, "is_denoise", False) or getattr(self, "is_detect", False)
                with torch.no_grad():
                    t = teacher(x)
                    t_mod = t.clone()
                    if _img:
                        pass
                    elif getattr(self, "is_seg", False):
                        yb = y if y.dim() == t.dim() else y.unsqueeze(1)
                        t_mod = torch.where(yb > 0.5, torch.full_like(t_mod, -10.0), t_mod)
                    elif getattr(self, "is_vqagen", False):
                        b, l, v = t_mod.shape
                        flat = t_mod.reshape(b * l, v); yf = y.reshape(-1)
                        rowmin = flat.min(dim=1, keepdim=True).values.squeeze(1)
                        nonpad = yf != 0
                        flat[torch.arange(b * l, device=flat.device)[nonpad], yf[nonpad]] = rowmin[nonpad]
                        t_mod = flat.reshape(b, l, v)
                    else:
                        rowmin = t_mod.min(dim=1, keepdim=True).values.squeeze(1)
                        t_mod[torch.arange(t_mod.size(0)), y] = rowmin
                s = self.model(x)
                if getattr(self, "is_detect", False):
                    loss = F.mse_loss(torch.sigmoid(s), torch.zeros_like(s))
                elif getattr(self, "is_denoise", False):
                    xb = x if x.dim() == s.dim() else x.unsqueeze(1)
                    xb = xb[:, :s.shape[1]]
                    loss = F.mse_loss(torch.sigmoid(s), xb)
                elif getattr(self, "is_seg", False):
                    loss = F.mse_loss(torch.sigmoid(s / T), torch.sigmoid(t_mod / T)) * (T * T)
                elif getattr(self, "is_vqagen", False):
                    loss = F.kl_div(F.log_softmax(s.reshape(-1, s.shape[-1]) / T, dim=1),
                                    F.softmax(t_mod.reshape(-1, t_mod.shape[-1]) / T, dim=1),
                                    reduction="batchmean") * (T * T)
                else:
                    loss = F.kl_div(F.log_softmax(s / T, dim=1),
                                    F.softmax(t_mod / T, dim=1),
                                    reduction="batchmean") * (T * T)
                opt.zero_grad()
                loss.backward()
                if mask is not None:
                    for p, m in zip(self.model.parameters(), mask):
                        if p.grad is not None:
                            p.grad.mul_(m)
                opt.step()

    def unlearn_masked_ascent(self, mask, epochs, lr):
        loader = self.load_forget_data(is_train=True)
        if loader is None:
            return
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=lr)
        for _ in range(epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                loss = -self.loss(self.model(x), y)
                opt.zero_grad()
                loss.backward()
                for p, m in zip(self.model.parameters(), mask):
                    if p.grad is not None:
                        p.grad.mul_(m)
                opt.step()

    def grad_on_batch(self, which="retain", n_batches=1):
        loader = self.load_retain_data(True) if which == "retain" else self.load_forget_data(True)
        if loader is None:
            return None
        self.model.train()
        grads = [torch.zeros_like(p) for p in self.model.parameters()]
        nb = 0
        for x, y in loader:
            if nb >= n_batches:
                break
            x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
            y = y.to(self.device)
            self.model.zero_grad()
            loss = self.loss(self.model(x), y)
            loss.backward()
            for g, p in zip(grads, self.model.parameters()):
                if p.grad is not None:
                    g += p.grad.detach()
            nb += 1
        if nb == 0:
            return None
        return [g / nb for g in grads]

    def unlearn_pga(self, reference_params, radius, epochs, lr):
        loader = self.load_train_data()
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=lr)
        for epoch in range(epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                loss = -self.loss(output, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                self._project_to_ball(reference_params, radius)
