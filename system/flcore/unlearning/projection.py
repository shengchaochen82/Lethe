import copy
import torch

from flcore.unlearning.base import UnlearnServer


class FedUnlearnFedCARE(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.ref_max_clients = max(1, min(8, self.num_clients - len(self.spec.forget_clients)))

    @staticmethod
    def _vdot(a, b):
        return float(sum((x * y).sum().item() for x, y in zip(a, b)))

    @staticmethod
    def _mean_grads(glist):
        glist = [g for g in glist if g is not None]
        if not glist:
            return None
        out = [torch.zeros_like(p) for p in glist[0]]
        for g in glist:
            for o, gi in zip(out, g):
                o += gi
        return [o / len(glist) for o in out]

    def unlearn(self):
        forget = self._forget_holders()
        remaining = self.retain_clients()
        ref_clients = remaining[:self.ref_max_clients]

        self.global_model = copy.deepcopy(self.pre_model)
        for step in range(max(self.unlearn_epochs, 1)):
            for c in ref_clients + forget:
                c.set_parameters(self.global_model)
            g_ref = self._mean_grads([c.grad_on_batch("retain", 1) for c in ref_clients])
            g_tar = self._mean_grads([c.grad_on_batch("forget", 1) for c in forget])
            if g_ref is None or g_tar is None:
                break
            dot = self._vdot(g_tar, g_ref)
            nrm = self._vdot(g_ref, g_ref) + 1e-12
            scale = max(0.0, dot / nrm)
            for p, gt, gr in zip(self.global_model.parameters(), g_tar, g_ref):
                p.data += self.unlearn_lr * (gt - scale * gr)
        print(f"[FedCARE*] conflict-aware projected ascent done "
              f"({self.unlearn_epochs} steps, {len(ref_clients)} ref clients).")

        for _ in range(max(self.recovery_rounds, 1)):
            for c in remaining:
                c.set_parameters(self.global_model)
            for c in remaining:
                c.train_head_only(self.local_epochs)
            self._aggregate(remaining, [c.train_samples for c in remaining])
