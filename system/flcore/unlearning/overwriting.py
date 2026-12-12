import copy
import torch

from flcore.unlearning.base import UnlearnServer


class FedUnlearnNoT(UnlearnServer):

    def unlearn(self):
        self.global_model = copy.deepcopy(self.pre_model)
        base = self.global_model.base if hasattr(self.global_model, "base") else self.global_model
        negated = False
        for p in base.parameters():
            if p.dim() >= 2:
                p.data.mul_(-1.0)
                negated = True
                break
        print(f"[NoT] first-layer weight negation applied: {negated}.")
        if self.spec.granularity == "client":
            forget_ids = set(self.spec.forget_clients)
            retained = [c for c in self.clients if c.id not in forget_ids]
        else:
            retained = self.retain_clients()
        self._fedavg_retain(max(self.recovery_rounds, 1), retained, tag="recover")


class FedUnlearnFUSED(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.kd_T = args.kd_temperature
        self.fused_layers = getattr(args, "fused_layers", 2)

    def _critical_layer_mask(self, forget_ids):
        params = list(self.global_model.parameters())
        if any(cid not in self.last_delta for cid in forget_ids):
            raise RuntimeError("FUSED needs stored per-client deltas; run with pretrain (cache stores them).")
        sens = []
        for i, p in enumerate(params):
            acc = torch.zeros_like(p)
            for cid in forget_ids:
                acc += self.last_delta[cid][i].abs().to(self.device)
            sens.append(acc.mean().item())
        k = min(self.fused_layers, len(params))
        crit = set(sorted(range(len(params)), key=lambda i: -sens[i])[:k])
        mask = [torch.ones_like(p) if i in crit else torch.zeros_like(p)
                for i, p in enumerate(params)]
        frac = float(torch.cat([m.flatten() for m in mask]).mean())
        print(f"[FUSED] critical layers {sorted(crit)} selected (~{frac*100:.1f}% of params); base frozen.")
        return mask

    def unlearn(self):
        assert self.spec.granularity == "client" and self.spec.forget_clients, \
            "FUSED is a client-level method; set --unlearn_granularity client and --forget_clients."
        forget_ids = set(self.spec.forget_clients)
        mask = self._critical_layer_mask(forget_ids)
        teacher = copy.deepcopy(self.pre_model)
        self._erase_and_recover(
            lambda c: c.unlearn_fedquit(teacher, self.unlearn_epochs, self.unlearn_lr, self.kd_T, mask=mask))
        print(f"[FUSED] critical-layer adapter overwrite done (layers={self.fused_layers}, T={self.kd_T}).")
