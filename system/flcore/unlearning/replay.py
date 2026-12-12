import copy
import torch

from utils import unlearn_utils as U
from flcore.unlearning.base import UnlearnServer


class FedEraser(UnlearnServer):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.store_history = True

    def _calibrate_step(self, retained, old_deltas_by_cid):
        for c in retained:
            c.set_parameters(self.global_model)
        base_params = self._params_clone(self.global_model)
        cali_models, weights = [], []
        for c in retained:
            c.train_retain(max(1, self.unlearn_epochs))
            new_delta = [cp.data.detach() - bp for cp, bp in zip(c.model.parameters(), base_params)]
            old_delta = old_deltas_by_cid.get(c.id)
            if old_delta is None:
                continue
            new_norm = sum(torch.sum(d ** 2).item() for d in new_delta) ** 0.5
            old_norm = sum(torch.sum(d ** 2).item() for d in old_delta) ** 0.5
            scale = (old_norm / new_norm) if new_norm > 0 else 0.0

            for p, bp, nd in zip(c.model.parameters(), base_params, new_delta):
                p.data = bp + scale * nd
            cali_models.append(c)
            weights.append(c.train_samples)
        if cali_models:
            self._aggregate(cali_models, weights)

    def unlearn(self):
        assert self.spec.granularity == "client" and self.spec.forget_clients, \
            "FedEraser is a client-level method; set --unlearn_granularity client and --forget_clients."
        if not self.history:
            raise RuntimeError("No stored history; FedEraser needs pretrain history.")
        forget_ids = set(self.spec.forget_clients)
        retained = [c for c in self.clients if c.id not in forget_ids]
        retained_by_id = {c.id: c for c in retained}


        self.global_model = copy.deepcopy(self.args.model)
        for round_updates in self.history:
            old_deltas = {cid: [d.to(self.device) for d in delta]
                          for (cid, _, delta) in round_updates if cid not in forget_ids}
            if not old_deltas:
                continue
            step_clients = [retained_by_id[cid] for cid in old_deltas if cid in retained_by_id]
            if step_clients:
                self._calibrate_step(step_clients, old_deltas)
        acc, _ = U.accuracy_on_loader(self.global_model, self._full_test_loader(), self.device)
        print(f"[federaser] after calibration  global test acc = {acc:.4f}")


class FedUnlearnFedRecovery(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.store_history = True
        self.fr_sigma = getattr(args, "fr_sigma", 0.01)

    def unlearn(self):
        assert self.spec.granularity == "client" and self.spec.forget_clients, \
            "FedRecovery is a client-level method; set --unlearn_granularity client and --forget_clients."
        if not self.history:
            raise RuntimeError("No stored history; FedRecovery needs pretrain history.")
        forget_ids = set(self.spec.forget_clients)
        total = float(sum(c.train_samples for c in self.clients))
        self.global_model = copy.deepcopy(self.pre_model)
        params = list(self.global_model.parameters())
        accum = [torch.zeros_like(p) for p in params]


        T = len(self.history)
        norm = T * (T + 1) / 2.0
        for t, round_updates in enumerate(self.history):
            p_t = (t + 1) / norm
            for (cid, w, delta) in round_updates:
                if cid in forget_ids:
                    agg_w = w / total
                    for a, d in zip(accum, delta):
                        a += p_t * agg_w * d.to(self.device)
        with torch.no_grad():
            for p, a in zip(params, accum):
                p.data -= a

            for p in params:
                if p.numel() > 1:
                    p.add_(torch.randn_like(p) * self.fr_sigma * p.data.std().clamp(min=1e-6))
        print(f"[FedRecovery] removed weighted residual influence of clients "
              f"{self.spec.forget_clients} + DP noise (sigma={self.fr_sigma}).")
        retained = [c for c in self.clients if c.id not in forget_ids]
        self._fedavg_retain(max(self.recovery_rounds, 1), retained, tag="recover")
