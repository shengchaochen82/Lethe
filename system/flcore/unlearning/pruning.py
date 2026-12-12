import torch

from flcore.unlearning.base import UnlearnServer


class FedUnlearnPrune(UnlearnServer):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.prune_ratio = args.prune_ratio

    @torch.no_grad()
    def _feature_discrimination(self):
        model = self.global_model
        base = model.base if hasattr(model, "base") else model
        model.eval()

        def feats(loader):
            acc = None
            n = 0
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                f = base(x)
                f = torch.relu(f)
                s = f.sum(dim=0)
                acc = s if acc is None else acc + s
                n += x.shape[0]
            return (acc / max(n, 1)) if acc is not None else None

        forget_feat = feats(self._forget_train_loader())
        all_items = self._gather("retain", True) + self._gather("forget", True)
        all_feat = feats(self._loader(all_items))
        if forget_feat is None or all_feat is None:
            return None


        score = forget_feat / (all_feat + 1e-8)
        return score

    def unlearn(self):
        assert self.spec.granularity == "class" and self.spec.forget_classes, \
            "Class-discriminative pruning is a class-level method; set --unlearn_granularity class and --forget_classes."
        score = self._feature_discrimination()
        model = self.global_model
        if score is not None and hasattr(model, "head") and isinstance(model.head, torch.nn.Linear):
            d = score.shape[0]
            k = max(1, int(self.prune_ratio * d))
            prune_dims = torch.topk(score, k).indices

            with torch.no_grad():
                model.head.weight.data[:, prune_dims] = 0.0
            print(f"[prune] zeroed {k}/{d} discriminative representation dims for "
                  f"classes {self.spec.forget_classes}.")
        else:
            print("[prune] could not locate a linear head; skipping structural prune, "
                  "relying on retain fine-tuning.")

        self._fedavg_retain(max(self.recovery_rounds, 1), self.retain_clients(), tag="recover")
