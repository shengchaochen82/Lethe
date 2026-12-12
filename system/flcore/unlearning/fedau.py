import os
import copy
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import unlearn_utils as U
from flcore.unlearning.base import UnlearnServer


def _forget_target(args):
    g = getattr(args, "unlearn_granularity", "client")
    fc = str(getattr(args, "forget_clients", "")).replace(",", "-")
    if g == "client":
        return f"c{fc}"
    if g == "class":
        return "cls" + str(getattr(args, "forget_classes", "")).replace(",", "-")
    return f"c{fc}r{getattr(args, 'forget_sample_ratio', 0.1)}"


class FedUnlearnFedAU(UnlearnServer):

    def __init__(self, args, times):
        args.cache_tag = f"_fedau_{self._gran(args)}_{_forget_target(args)}"
        super().__init__(args, times)
        self.alpha, self.gamma = args.fedau_alpha, args.fedau_gamma
        self.recover = args.fedau_recovery
        self.aux = {}

    @staticmethod
    def _gran(args):
        return getattr(args, "unlearn_granularity", "client")

    def _ul_clients(self):
        if self.spec.granularity == "class":
            return [c for c in self.clients if c.has_forget_data(is_train=True)]
        return [c for c in self.clients if c.id in self.spec.forget_clients]

    def _aux_items(self, c):
        retain, forget = c._split(True)
        if self.spec.granularity == "class":
            k = self.spec.forget_classes[0]
            return [(x, y, torch.tensor(k)) for x, y in retain + forget]
        rng = np.random.RandomState(getattr(self.args, "seed", 0) * 1000 + c.id)
        wrong = [(int(y) + 1 + rng.randint(self.num_classes - 1)) % self.num_classes for _, y in forget]
        return [(x, y, y) for x, y in retain] + [(x, y, torch.tensor(w)) for (x, y), w in zip(forget, wrong)]

    def _train_ul(self, c):
        aux = self.aux[c.id]
        if self.spec.granularity == "client":
            with torch.no_grad():
                aux.weight.copy_((1 - self.gamma) * c.model.head.weight + self.gamma * aux.weight)
                aux.bias.copy_((1 - self.gamma) * c.model.head.bias + self.gamma * aux.bias)
        loader = DataLoader(self._items[c.id], c.batch_size, drop_last=True, shuffle=True)
        opt = torch.optim.SGD(list(c.model.parameters()) + list(aux.parameters()), lr=c.learning_rate)
        c.model.train()
        for _ in range(c.local_epochs):
            for x, y, ya in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y, ya = y.to(self.device), ya.to(self.device)
                h = c.model.base(x)
                loss = c.loss(c.model.head(h), y) + c.loss(aux(h), ya)
                opt.zero_grad()
                loss.backward()
                opt.step()

    def pretrain(self):
        ul = self._ul_clients()
        if self.use_pretrain_cache and self._load_pretrain_cache():
            payload = torch.load(self._cache_path(), map_location=self.device)
            for cid, sd in payload["fedau_aux"].items():
                m = torch.nn.Linear(sd["weight"].shape[1], sd["weight"].shape[0]).to(self.device)
                m.load_state_dict(sd)
                self.aux[int(cid)] = m
            assert sorted(self.aux) == sorted(c.id for c in ul), (sorted(self.aux), [c.id for c in ul])
            self.timings['pretrain'] = 0.0
            return
        print(f"\n========== Pre-training (FedAvg + FedAU auxiliary heads on clients {[c.id for c in ul]}) ==========")
        d = self.global_model.head.in_features
        self.aux = {c.id: torch.nn.Linear(d, self.num_classes).to(self.device) for c in ul}
        self._items = {c.id: self._aux_items(c) for c in ul}
        t0 = time.time()
        for r in range(self.pretrain_rounds + 1):
            self.selected_clients = self.select_clients()
            self.send_models()
            if r % self.eval_gap == 0:
                acc, _ = U.accuracy_on_loader(self.global_model, self._full_test_loader(), self.device)
                print(f"[pretrain] round {r:>3}  global test acc = {acc:.4f}")
            round_start = self._params_clone(self.global_model)
            for c in self.selected_clients:
                self._train_ul(c) if c.id in self.aux else c.train()
            for c in self.selected_clients:
                self.last_delta[c.id] = [cp.data.detach().clone() - rp
                                         for cp, rp in zip(c.model.parameters(), round_start)]
            self.receive_models()
            self.aggregate_parameters()
        self.timings['pretrain'] = time.time() - t0
        self.pre_model = copy.deepcopy(self.global_model)
        print(f"Pre-training done in {self.timings['pretrain']:.1f}s.")
        if self.use_pretrain_cache:
            self._save_pretrain_cache()

    def _save_pretrain_cache(self):
        payload = {"global": self.global_model.state_dict(),
                   "clients": [c.model.state_dict() for c in self.clients],
                   "last_delta": {cid: [t.cpu() for t in d] for cid, d in self.last_delta.items()},
                   "fedau_aux": {cid: m.state_dict() for cid, m in self.aux.items()}}
        final = self._cache_path()
        tmp = f"{final}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, final)
        print(f"[cache] saved pretrain (+{len(self.aux)} FedAU aux heads) -> {final}")

    def unlearn(self):
        assert self.aux, "FedAU needs the auxiliary heads trained during pre-training"
        self.global_model = copy.deepcopy(self.pre_model)
        W = self.global_model.head
        w2 = torch.stack([self.aux[k].weight.detach() for k in sorted(self.aux)]).mean(0)
        b2 = torch.stack([self.aux[k].bias.detach() for k in sorted(self.aux)]).mean(0)
        with torch.no_grad():
            if self.spec.granularity == "class":
                W.weight.sub_(w2)
                W.bias.sub_(b2)
            else:
                W.weight.copy_((1 - self.alpha) * W.weight + self.alpha * w2)
                W.bias.copy_((1 - self.alpha) * W.bias + self.alpha * b2)
        print(f"[FedAU] linear unlearning on the head with {len(self.aux)} aux head(s) "
              f"({self.spec.granularity}-level, alpha={self.alpha}).")
        if self.recover:
            self._fedavg_retain(self.recovery_rounds, self.retain_clients(), tag="recover")
        n_aux = sum(p.numel() for m in self.aux.values() for p in m.parameters())
        self.extra_report.update(
            fedau_alpha=self.alpha, fedau_gamma=self.gamma, fedau_recovery=bool(self.recover),
            fedau_ul_clients=sorted(self.aux), fedau_aux_params=n_aux, fedau_aux_bytes=4 * n_aux,
            fedau_aux_params_per_head=n_aux // max(len(self.aux), 1),
            fedau_access="unlearning: no data (stored aux heads only); training: each UL client trains "
                         "its aux head on its own data" + ("; recovery: retain data" if self.recover else ""))
