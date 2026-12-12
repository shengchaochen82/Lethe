import copy
import torch

from flcore.unlearning.base import UnlearnServer


class FedUnlearnDNI(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.dni_sigma = getattr(args, "dni_sigma", 0.1)

    def unlearn(self):
        self.global_model = copy.deepcopy(self.pre_model)
        with torch.no_grad():
            for p in self.global_model.parameters():
                if p.numel() > 1:
                    p.add_(torch.randn_like(p) * self.dni_sigma * p.data.std().clamp(min=1e-6))
        print(f"[DNI] diffusive noise injected (sigma={self.dni_sigma}); healing on retained clients.")
        if self.spec.granularity == "client":
            forget_ids = set(self.spec.forget_clients)
            retained = [c for c in self.clients if c.id not in forget_ids]
        else:
            retained = self.retain_clients()
        self._fedavg_retain(max(self.recovery_rounds, 1), retained, tag="recover")


class FedUnlearnBFU(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.bfu_beta = getattr(args, "bfu_beta", 0.05)
        self.bfu_unlearn_rate = getattr(args, "bfu_unlearn_rate", 0.05)

    def unlearn(self):
        ref_params = [p.detach().clone() for p in self.pre_model.parameters()]
        self._erase_and_recover(
            lambda c: c.unlearn_bfu(ref_params, self.unlearn_epochs, self.unlearn_lr,
                                    self.bfu_beta, unlearn_rate=self.bfu_unlearn_rate))
        print(f"[BFU] variational forgetting done ({self.spec.granularity}-level, beta={self.bfu_beta}).")
