import copy

from flcore.unlearning.base import UnlearnServer


class FedUnlearnGA(UnlearnServer):
    def unlearn(self):
        self.send_models()

        for c in self.clients:
            c.unlearn_grad_ascent(self.unlearn_epochs, self.unlearn_lr)

        weights = [c.train_samples for c in self.clients]
        self._aggregate(self.clients, weights)

        self._fedavg_retain(self.recovery_rounds, self.retain_clients(), tag="recover")


class FedUnlearnPGA(UnlearnServer):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.pga_radius = args.pga_radius

    def unlearn(self):
        assert self.spec.granularity == "client" and self.spec.forget_clients, \
            "PGA (Halimi) is a client-level method; set --unlearn_granularity client and --forget_clients."
        remaining = [c for c in self.clients if not c.is_forget_client]
        forget = [c for c in self.clients if c.is_forget_client]


        weights = [c.train_samples for c in remaining]
        self._aggregate(remaining, weights)
        reference_params = self._params_clone(self.global_model)


        for c in forget:
            c.set_parameters(self.pre_model)
            c.unlearn_pga(reference_params, self.pga_radius, self.unlearn_epochs, self.unlearn_lr)


        fw = [c.train_samples for c in forget]
        self._aggregate(forget, fw)


        self._fedavg_retain(self.recovery_rounds, remaining, tag="recover")


class FedUnlearnPUF(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.store_last_delta = True
        self.puf_eta = args.puf_eta

    def unlearn(self):
        assert self.spec.granularity == "client" and self.spec.forget_clients, \
            "PUF is a client-level method; set --unlearn_granularity client and --forget_clients."
        total = float(sum(c.train_samples for c in self.clients))
        self.global_model = copy.deepcopy(self.pre_model)
        for cid in self.spec.forget_clients:
            delta = self.last_delta.get(cid)
            if delta is None:
                print(f"[PUF] no cached delta for client {cid}; skipping negation.")
                continue
            w = self.clients[cid].train_samples / total
            for p, d in zip(self.global_model.parameters(), delta):
                p.data -= self.puf_eta * w * d.to(self.device)
        print(f"[PUF] negated last pseudo-gradients of clients {self.spec.forget_clients} (eta={self.puf_eta}).")
        self._fedavg_retain(self.recovery_rounds, self.retain_clients(), tag="recover")
