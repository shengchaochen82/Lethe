import copy
import time

from flcore.unlearning.base import UnlearnServer


class FedUnlearnRetrain(UnlearnServer):
    def train(self):
        self.pretrain()
        t0 = time.time()
        self.global_model = copy.deepcopy(self.args.model)
        self._fedavg_retain(self.pretrain_rounds, self.retain_clients(), tag="retrain")
        self.timings['unlearn'] = time.time() - t0
        self.timings['retrain'] = self.timings['unlearn']
        self.evaluate_unlearning()
        print("\nAll done!")

    def unlearn(self):  # pragma: no cover - train() overridden
        pass


class FedUnlearnFinetune(UnlearnServer):

    def unlearn(self):
        self.global_model = copy.deepcopy(self.pre_model)
        self._fedavg_retain(self.recovery_rounds, self.retain_clients(), tag="recover")
