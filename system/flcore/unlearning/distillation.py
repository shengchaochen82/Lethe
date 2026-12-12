import copy

from flcore.unlearning.base import UnlearnServer


class FedUnlearnFedQUIT(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.kd_T = args.kd_temperature

    def unlearn(self):
        teacher = copy.deepcopy(self.pre_model)
        self._erase_and_recover(
            lambda c: c.unlearn_fedquit(teacher, self.unlearn_epochs, self.unlearn_lr, self.kd_T))
        print(f"[FedQUIT] distilled away forget data ({self.spec.granularity}-level, T={self.kd_T}).")
