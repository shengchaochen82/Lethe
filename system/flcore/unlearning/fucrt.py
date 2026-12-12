import copy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import unlearn_utils as U
from flcore.unlearning.base import UnlearnServer


class FedUnlearnFUCRT(UnlearnServer):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.R = args.fucrt_rounds
        self.l1, self.l2 = args.fucrt_lambda1, args.fucrt_lambda2
        self.tau = args.fucrt_tau
        self.tp = args.fucrt_tp

    def _model_probs(self, model, items):
        loader = DataLoader(items, 256, shuffle=False)
        model.eval()
        out = []
        with torch.no_grad():
            for x, _ in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                out.append(torch.softmax(model(x), dim=1))
        return torch.cat(out) if out else torch.zeros(0, self.num_classes, device=self.device)

    def _tci(self, splits):
        fset = set(self.spec.forget_classes)
        keep = [c for c in range(self.num_classes) if c not in fset]
        local_sets, mass = [], torch.zeros(self.num_classes, device=self.device)
        fallback = not any(
            (self._model_probs(self.pre_model, f).argmax(1).cpu()
             == torch.tensor([int(y) for _, y in f])).any().item()
            for _, f in splits.values() if f)
        for cid, (_, f) in splits.items():
            if not f:
                continue
            p = self._model_probs(self.pre_model, f)
            y = torch.tensor([int(t) for _, t in f], device=self.device)
            sel = p.argmax(1) == y if not fallback else torch.ones_like(y, dtype=torch.bool)
            if sel.sum() < 1:
                continue
            s = p[sel].sum(0)
            s[list(fset)] = 0.0
            mass += s
            local_sets.append({c for c in keep if s[c] >= self.tp * s[keep].max()})
        if not local_sets:
            raise RuntimeError("FUCRT: no client holds forget-class training data")
        sizes = [len(t) for t in local_sets]
        size = min(sizes, key=lambda k: (-sizes.count(k), k))
        freq = {c: sum(c in t for t in local_sets) for c in keep}
        tglob = sorted(keep, key=lambda c: (-freq[c], -float(mass[c])))[:size]
        self.extra_report.update(fucrt_T_global=tglob, fucrt_local_sets=[sorted(t) for t in local_sets],
                                 fucrt_tci_fallback=fallback)
        print(f"[FUCRT] TCI: {len(local_sets)} local sets (sizes {sizes}) -> T_global = {tglob}"
              + (" [fallback: no correctly classified forget sample]" if fallback else ""))
        return tglob

    def _relabel(self, model, forget_items, tglob):
        if not forget_items:
            return []
        p = self._model_probs(model, forget_items)[:, tglob]
        new = [tglob[i] for i in p.argmax(1).tolist()]
        return [(x, torch.tensor(c, dtype=torch.long)) for (x, _), c in zip(forget_items, new)]

    def _prototypes(self, model, items):
        s = torch.zeros(self.num_classes, model.head.in_features, device=self.device)
        n = torch.zeros(self.num_classes, device=self.device)
        model.eval()
        with torch.no_grad():
            for x, y in DataLoader(items, 256, shuffle=False):
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                z = F.normalize(model.base(x), dim=1)
                y = y.to(self.device)
                s.index_add_(0, y, z)
                n.index_add_(0, y, torch.ones_like(y, dtype=torch.float))
        return s, n

    def _losses(self, z, yhat, is_f, protos, valid):
        tau = self.tau
        sim = z @ z.t() / tau
        n = z.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        logprob = sim - torch.logsumexp(sim.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
        pos = (yhat[:, None] == yhat[None, :]) & ~eye
        cross = pos & (is_f[:, None] ^ is_f[None, :])
        npos = pos.sum(1)
        w = pos.float() + cross.float()
        l_fus = -((w * logprob).sum(1) / npos.clamp(min=1))[npos > 0].sum() / n
        l_aux = z.new_zeros(())
        has = valid[yhat]
        if has.any() and valid.sum() >= 2:
            ps = z[has] @ protos.t() / tau
            ps = ps.masked_fill(~valid[None, :], float("-inf"))
            tgt = yhat[has]
            pos_logit = ps.gather(1, tgt[:, None]).squeeze(1)
            den = torch.logsumexp(ps.scatter(1, tgt[:, None], float("-inf")), dim=1)
            l_aux = -(pos_logit - den).sum() / n
        return l_fus, l_aux

    def _local_round(self, c, items, n_forget, protos, valid):
        flags = [True] * n_forget + [False] * (len(items) - n_forget)
        data = [(x, y, torch.tensor(f)) for (x, y), f in zip(items, flags)]
        loader = DataLoader(data, self.batch_size, shuffle=True, drop_last=len(data) > self.batch_size)
        c.model.train()
        opt = torch.optim.SGD(c.model.parameters(), lr=c.learning_rate)
        for x, y, f in loader:
            x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
            y, f = y.to(self.device), f.to(self.device)
            h = c.model.base(x)
            loss = c.loss(c.model.head(h), y)
            l_fus, l_aux = self._losses(F.normalize(h, dim=1), y, f, protos, valid)
            loss = loss + self.l1 * l_fus + self.l2 * l_aux
            opt.zero_grad()
            loss.backward()
            opt.step()

    def unlearn(self):
        assert self.spec.granularity == "class" and self.spec.forget_classes, \
            "FUCRT is a class-level method; set --unlearn_granularity class and --forget_classes."
        fset = list(self.spec.forget_classes)
        splits = {c.id: c._split(True) for c in self.clients}
        tglob = self._tci(splits)
        self.global_model = copy.deepcopy(self.pre_model)

        def build(model):
            return {c.id: (self._relabel(model, splits[c.id][1], tglob), splits[c.id][0]) for c in self.clients}

        def global_protos(sums):
            s = torch.stack([a for a, _ in sums]).sum(0)
            k = torch.stack([(b > 0).float() for _, b in sums]).sum(0)
            mean = torch.stack([a / b.clamp(min=1)[:, None] for a, b in sums]).sum(0) / k.clamp(min=1)[:, None]
            valid = k > 0
            valid[fset] = False
            return F.normalize(mean, dim=1), valid

        data = build(self.global_model)
        protos, valid = global_protos([self._prototypes(self.global_model, f + r) for f, r in data.values()])
        for rnd in range(self.R):
            if rnd:
                data = build(self.global_model)
            sums = []
            for c in self.clients:
                c.set_parameters(self.global_model)
                f, r = data[c.id]
                self._local_round(c, f + r, len(f), protos, valid)
                sums.append(self._prototypes(c.model, f + r))
            self._aggregate(self.clients, [c.train_samples for c in self.clients])
            protos, valid = global_protos(sums)
            if (rnd + 1) % 5 == 0 or rnd == self.R - 1:
                acc, _ = U.accuracy_on_loader(self.global_model, self._forget_test_loader(), self.device)
                print(f"[FUCRT] round {rnd + 1}/{self.R}  forget-class test acc = {acc:.4f}")
        d = self.global_model.head.in_features
        self.extra_report.update(
            fucrt_rounds=self.R, fucrt_lambda1=self.l1, fucrt_lambda2=self.l2, fucrt_tau=self.tau,
            fucrt_tp=self.tp, fucrt_proto_floats_per_client_round=self.num_classes * d,
            fucrt_access="forget data (relabelled every round) + all retain data, every client, every round; "
                         "no stored updates")
