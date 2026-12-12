import os
import copy
import json
import time
import torch
from torch.utils.data import DataLoader

from flcore.servers.serverbase import Server
from flcore.clients.clientunlearn import clientUnlearn
from utils import unlearn_utils as U


class UnlearnServer(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_slow_clients()
        self.set_clients(clientUnlearn)

        self.spec = U.ForgetSpec.from_args(args)
        self.is_seg = any(k in self.dataset for k in ("kvasirseg", "cvcseg", "isicseg", "busiseg"))
        self.is_denoise = any(k in self.dataset for k in ("ldctmayo", "ldct", "mayo", "ixisynth", "ixireg"))
        self.is_detect = any(k in self.dataset for k in ("kvasirdet", "cvcdet", "isicdet"))
        self.pretrain_rounds = (args.pretrain_rounds if args.pretrain_rounds > 0
                                else args.global_rounds)
        self.unlearn_epochs = args.unlearn_epochs
        self.unlearn_lr = (args.unlearn_lr if args.unlearn_lr > 0
                           else args.local_learning_rate)
        self.recovery_rounds = args.recovery_rounds
        self.compute_retrain_reference = args.compute_retrain_reference
        self.backdoor = args.backdoor
        self.backdoor_target = args.backdoor_target
        self.trigger_value = args.trigger_value
        self.trigger_size = args.trigger_size


        self.pre_model = None
        self.retrain_model = None
        self.timings = {}
        self.history = []
        self.store_history = False
        self.store_last_delta = True
        self.last_delta = {}
        self.extra_report = {}
        self.run_name = U.build_run_name(args)


        self.use_pretrain_cache = getattr(args, "pretrain_cache", True)
        self.cache_family = "fedavg"


        self.relearn_eval = getattr(args, "relearn_eval", False)
        self.relearn_epochs = getattr(args, "relearn_epochs", 3)
        self.sequential_clients = U._parse_int_list(getattr(args, "sequential_clients", ""))

        print(f"\nRun name: {self.run_name}")
        print(f"Unlearning setup: {self.spec}")
        print(f"Join ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating unlearning server and clients.")


    def _aggregate(self, client_list, weights):
        total = float(sum(weights))
        assert total > 0
        self.global_model = copy.deepcopy(client_list[0].model)
        for p in self.global_model.parameters():
            p.data.zero_()
        for w, c in zip(weights, client_list):
            for sp, cp in zip(self.global_model.parameters(), c.model.parameters()):
                sp.data += cp.data.clone() * (w / total)

    def _params_clone(self, model):
        return [p.data.clone() for p in model.parameters()]


    def _cache_path(self):
        nparams = sum(p.numel() for p in self.global_model.parameters())
        extra = ""
        if self.backdoor:
            extra = f"_bd{self.backdoor_target}_c{'-'.join(map(str, self.spec.forget_clients))}"
        a = self.args
        train = (f"_bs{getattr(a, 'batch_size', 0)}_ls{getattr(a, 'local_epochs', 0)}"
                 f"_lr{getattr(a, 'local_learning_rate', 0)}")
        key = (f"{self.dataset}_np{nparams}_nc{self.num_clients}"
               f"_pt{self.pretrain_rounds}{train}_s{getattr(a, 'seed', 0)}_{self.cache_family}{extra}"
               f"{getattr(a, 'cache_tag', '')}")
        d = os.path.join("models", "pretrain_cache")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, key + ".pt")

    def _save_pretrain_cache(self):
        payload = {
            "global": self.global_model.state_dict(),
            "clients": [c.model.state_dict() for c in self.clients],
            "last_delta": {cid: [t.cpu() for t in d] for cid, d in self.last_delta.items()},
        }


        final = self._cache_path()
        tmp = f"{final}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, final)
        print(f"[cache] saved pretrain -> {final}")

    def _load_pretrain_cache(self):
        path = self._cache_path()
        if not os.path.exists(path):
            return False
        payload = torch.load(path, map_location=self.device)
        self.global_model.load_state_dict(payload["global"])
        for c, sd in zip(self.clients, payload["clients"]):
            c.model.load_state_dict(sd)
        self.last_delta = {cid: [t.to(self.device) for t in d]
                           for cid, d in payload.get("last_delta", {}).items()}
        self.pre_model = copy.deepcopy(self.global_model)
        print(f"[cache] loaded pretrain <- {path} (skipped {self.pretrain_rounds} rounds)")
        return True

    def pretrain(self):
        if self.use_pretrain_cache and not self.store_history and self._load_pretrain_cache():
            self.timings['pretrain'] = 0.0
            return
        print("\n========== Pre-training (FedAvg) ==========")
        t0 = time.time()
        for r in range(self.pretrain_rounds + 1):
            self.selected_clients = self.select_clients()
            self.send_models()
            if r % self.eval_gap == 0:
                acc, _ = U.accuracy_on_loader(self.global_model, self._full_test_loader(), self.device)
                print(f"[pretrain] round {r:>3}  global test acc = {acc:.4f}")

            round_start = None
            if self.store_history or self.store_last_delta:
                round_start = self._params_clone(self.global_model)

            for c in self.selected_clients:
                c.train()

            if self.store_history:
                updates = []
                for c in self.selected_clients:
                    delta = [cp.data.detach().cpu() - gp.cpu()
                             for cp, gp in zip(c.model.parameters(), round_start)]
                    updates.append((c.id, c.train_samples, delta))
                self.history.append(updates)

            if self.store_last_delta:
                for c in self.selected_clients:
                    self.last_delta[c.id] = [cp.data.detach().clone() - rp
                                             for cp, rp in zip(c.model.parameters(), round_start)]

            self.receive_models()
            self.aggregate_parameters()
        self.timings['pretrain'] = time.time() - t0
        self.pre_model = copy.deepcopy(self.global_model)
        print(f"Pre-training done in {self.timings['pretrain']:.1f}s.")
        if self.use_pretrain_cache and not self.store_history:
            self._save_pretrain_cache()

    def _fedavg_retain(self, rounds, clients_subset, tag="recover"):
        if rounds <= 0 or len(clients_subset) == 0:
            return
        for r in range(rounds):
            for c in clients_subset:
                c.set_parameters(self.global_model)
            for c in clients_subset:
                c.train_retain(self.local_epochs)
            weights = [c.num_retain_samples(is_train=True) for c in clients_subset]

            pairs = [(w, c) for w, c in zip(weights, clients_subset) if w > 0]
            if not pairs:
                return
            self._aggregate([c for _, c in pairs], [w for w, _ in pairs])
        acc, _ = U.accuracy_on_loader(self.global_model, self._full_test_loader(), self.device)
        print(f"[{tag}] after {rounds} rounds  global test acc = {acc:.4f}")

    def retain_clients(self):
        return [c for c in self.clients if c.num_retain_samples(is_train=True) > 0]

    def _forget_holders(self):
        return [c for c in self.clients if c.has_forget_data(is_train=True)]

    def _erase_and_recover(self, erase_fn):
        holders = self._forget_holders()
        for c in self.clients:
            c.set_parameters(self.pre_model)
        for c in holders:
            erase_fn(c)
        if self.spec.granularity == "client":
            self._aggregate(holders, [c.train_samples for c in holders])
        else:
            self._aggregate(self.clients, [c.train_samples for c in self.clients])
        self._fedavg_retain(self.recovery_rounds, self.retain_clients(), tag="recover")


    def _gather(self, which, is_train):
        items = []
        for c in self.clients:
            retain, forget = c._split(is_train)
            items.extend(retain if which == "retain" else forget)
        return items

    def _loader(self, items):
        if len(items) == 0:
            return None
        return DataLoader(items, self.batch_size, drop_last=False, shuffle=False)

    def _full_test_loader(self):
        if not hasattr(self, "_cache_full_test"):
            items = self._gather("retain", False) + self._gather("forget", False)
            self._cache_full_test = self._loader(items)
        return self._cache_full_test

    def _retain_test_loader(self):
        if not hasattr(self, "_cache_retain_test"):
            self._cache_retain_test = self._loader(self._gather("retain", False))
        return self._cache_retain_test

    def _forget_test_loader(self):
        if not hasattr(self, "_cache_forget_test"):
            self._cache_forget_test = self._loader(self._gather("forget", False))
        return self._cache_forget_test

    def _forget_train_loader(self):
        if not hasattr(self, "_cache_forget_train"):
            self._cache_forget_train = self._loader(self._gather("forget", True))
        return self._cache_forget_train


    def _evaluate_model(self, model, ref_model=None):
        m = {}
        m["test_acc"], _ = U.accuracy_on_loader(model, self._full_test_loader(), self.device)
        m["retain_test_acc"], _ = U.accuracy_on_loader(model, self._retain_test_loader(), self.device)
        m["forget_test_acc"], _ = U.accuracy_on_loader(model, self._forget_test_loader(), self.device)
        if getattr(self, "is_denoise", False):
            m["test_ssim"] = U.ssim_on_loader(model, self._full_test_loader(), self.device)
            m["retain_ssim"] = U.ssim_on_loader(model, self._retain_test_loader(), self.device)
            m["forget_ssim"] = U.ssim_on_loader(model, self._forget_test_loader(), self.device)

        m["mia_auc"] = U.membership_inference_auc(
            model, self._forget_train_loader(), self._forget_test_loader(), self.device)
        if self.backdoor:
            m["backdoor_asr"] = U.backdoor_asr(
                model, self._full_test_loader(), self.device, self.backdoor_target,
                self.trigger_value, self.trigger_size)
        if ref_model is not None:
            m["l2_to_retrain"] = U.model_l2_distance(model, ref_model)
            m["kl_to_retrain"] = U.prediction_kl(model, ref_model, self._full_test_loader(), self.device)
            m["mia_auc_calibrated"] = U.membership_inference_auc_calibrated(
                model, ref_model, self._forget_train_loader(), self._forget_test_loader(), self.device)
        return m

    def evaluate_unlearning(self):
        print("\n========== Unlearning evaluation ==========")
        ref = self.retrain_model
        report = {
            "run_name": self.run_name,
            "dataset": self.dataset,
            "algorithm": self.algorithm,
            "granularity": self.spec.granularity,
            "forget_clients": self.spec.forget_clients,
            "forget_classes": self.spec.forget_classes,
            "forget_sample_ratio": self.spec.sample_ratio,
            "timings": self.timings,
            "metrics": {},
        }
        if "unlearn" in self.timings and self.timings.get("retrain"):
            report["speedup_vs_retrain"] = self.timings["retrain"] / max(self.timings["unlearn"], 1e-9)

        models = {"pre_unlearn": self.pre_model, "unlearned": self.global_model}
        if ref is not None:
            models["retrain_ref"] = ref
        for name, model in models.items():
            r = None if name == "retrain_ref" else ref
            report["metrics"][name] = self._evaluate_model(model, ref_model=r)

        self._relearn_durability()
        report.update(self.extra_report)
        self._print_report(report)
        self._save_report(report)
        if getattr(self.args, "save_model_seg", False):
            self._save_models()
        return report

    def _save_models(self):
        d = ("../results/detect_models" if getattr(self, "is_detect", False)
             else "../results/denoise_models" if self.is_denoise
             else "../results/seg_models" if self.is_seg else "../results/cls_models")
        os.makedirs(d, exist_ok=True)
        torch.save(self.global_model.state_dict(), os.path.join(d, f"{self.run_name}.pt"))
        seed = getattr(self.args, "seed", 0)
        pre_path = os.path.join(d, f"_pre_{self.dataset}_s{seed}.pt")
        if not os.path.exists(pre_path):
            torch.save(self.pre_model.state_dict(), pre_path)
        print(f"[savemodel] saved unlearned model -> {d}/{self.run_name}.pt")

    def _print_report(self, report):
        cols = ["test_acc", "retain_test_acc", "forget_test_acc", "mia_auc"]
        if self.backdoor:
            cols.append("backdoor_asr")
        if self.retrain_model is not None:
            cols += ["l2_to_retrain", "kl_to_retrain"]
        header = "model".ljust(14) + "".join(c.rjust(17) for c in cols)
        print(header)
        print("-" * len(header))
        for name, m in report["metrics"].items():
            row = name.ljust(14)
            for c in cols:
                v = m.get(c, float("nan"))
                row += (f"{v:.4f}".rjust(17))
            print(row)
        print("\nGoal of unlearning: forget_test_acc and mia_auc (and backdoor_asr) of "
              "'unlearned' should approach those of 'retrain_ref' (or ~random / ~0.5 / ~0), "
              "while retain_test_acc stays close to 'pre_unlearn'.")
        if "speedup_vs_retrain" in report:
            print(f"Unlearning speed-up vs full retrain: {report['speedup_vs_retrain']:.2f}x")

    def _save_report(self, report):
        result_path = "../results/"
        os.makedirs(result_path, exist_ok=True)

        fname = f"{self.run_name}__t{self.times}.json"
        path = os.path.join(result_path, fname)
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved unlearning report to {path}")
        self._append_manifest(report)

    def _append_manifest(self, report):
        import csv
        result_path = "../results/"
        manifest = os.path.join(result_path, "unlearn_manifest.csv")
        um = report["metrics"].get("unlearned", {})
        rr = report["metrics"].get("retrain_ref", {})
        row = {
            "run_name": self.run_name,
            "times": self.times,
            "dataset": self.dataset,
            "algorithm": self.algorithm,
            "granularity": self.spec.granularity,
            "forget_clients": "|".join(map(str, self.spec.forget_clients)),
            "forget_classes": "|".join(map(str, self.spec.forget_classes)),
            "sample_ratio": self.spec.sample_ratio,
            "num_clients": self.num_clients,
            "pretrain_rounds": self.pretrain_rounds,
            "unlearn_epochs": self.unlearn_epochs,
            "recovery_rounds": self.recovery_rounds,
            "backdoor": int(self.backdoor),
            "seed": getattr(self.args, "seed", 0),
            "pretrain_sec": round(self.timings.get("pretrain", float("nan")), 2),
            "unlearn_sec": round(self.timings.get("unlearn", float("nan")), 2),
            "u_test_acc": round(um.get("test_acc", float("nan")), 4),
            "u_retain_acc": round(um.get("retain_test_acc", float("nan")), 4),
            "u_forget_acc": round(um.get("forget_test_acc", float("nan")), 4),
            "u_mia_auc": round(um.get("mia_auc", float("nan")), 4),
            "u_backdoor_asr": round(um.get("backdoor_asr", float("nan")), 4) if "backdoor_asr" in um else "",
            "ref_forget_acc": round(rr.get("forget_test_acc", float("nan")), 4) if rr else "",
            "speedup": round(report.get("speedup_vs_retrain", float("nan")), 3) if "speedup_vs_retrain" in report else "",
            "extra": json.dumps({k: round(v, 4) for k, v in self.extra_report.items()
                                 if isinstance(v, (int, float))}),
        }
        import fcntl, io

        with open(manifest, "a", newline="") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0, os.SEEK_END)
                need_header = f.tell() == 0
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=list(row.keys()))
                if need_header:
                    w.writeheader()
                w.writerow(row)
                f.write(buf.getvalue())
                f.flush()
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        print(f"Appended to manifest {manifest}")


    def _retrain_from_scratch(self):
        print("\n========== Retrain-from-scratch reference ==========")
        t0 = time.time()
        self.global_model = copy.deepcopy(self.args.model)
        self._fedavg_retain(self.pretrain_rounds, self.retain_clients(), tag="retrain")
        self.timings['retrain'] = time.time() - t0
        return copy.deepcopy(self.global_model)


    def _relearn_durability(self):
        if not self.relearn_eval:
            return
        loader = self._forget_train_loader()
        if loader is None:
            return
        m = copy.deepcopy(self.global_model)
        m.train()
        opt = torch.optim.SGD(m.parameters(), lr=self.learning_rate)
        ce = (U.DetectLoss() if getattr(self, "is_detect", False)
              else U.DenoiseLoss() if getattr(self, "is_denoise", False)
              else U.SegLoss() if getattr(self, "is_seg", False) else torch.nn.CrossEntropyLoss())
        for ep in range(1, self.relearn_epochs + 1):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                opt.zero_grad()
                ce(m(x), y).backward()
                opt.step()
            acc, _ = U.accuracy_on_loader(m, self._forget_test_loader(), self.device)
            self.extra_report[f"relearn_ep{ep}_forget_acc"] = acc
            if self.backdoor:
                self.extra_report[f"relearn_ep{ep}_backdoor_asr"] = U.backdoor_asr(
                    m, self._full_test_loader(), self.device, self.backdoor_target,
                    self.trigger_value, self.trigger_size)
        print(f"[relearn] forget-acc after {self.relearn_epochs} relearn epochs: "
              f"{self.extra_report.get(f'relearn_ep{self.relearn_epochs}_forget_acc', float('nan')):.4f} "
              f"(higher => shallower forgetting)")

    def _invalidate_eval_cache(self):
        for attr in ("_cache_full_test", "_cache_retain_test",
                     "_cache_forget_test", "_cache_forget_train"):
            if hasattr(self, attr):
                delattr(self, attr)

    def _retarget(self, cid):
        self.spec.forget_clients = [cid]
        for c in self.clients:
            c.spec.forget_clients = [cid]
            c.is_forget_client = (c.id == cid)
        self._invalidate_eval_cache()


    def unlearn(self):
        raise NotImplementedError

    def _train_sequential(self):
        self.pretrain()
        base_run_name = self.run_name
        for step, cid in enumerate(self.sequential_clients):
            print(f"\n########## Sequential step {step}: forget client {cid} ##########")
            self._retarget(cid)
            t0 = time.time()
            self.unlearn()
            self.timings['unlearn'] = time.time() - t0
            self.run_name = f"{base_run_name}__seq{step}_c{cid}"
            self.extra_report = {}
            self.evaluate_unlearning()

            self.clients = [c for c in self.clients if c.id != cid]
            self.pre_model = copy.deepcopy(self.global_model)
        print("\nAll done (sequential)!")

    def train(self):
        if self.sequential_clients:
            return self._train_sequential()
        self.pretrain()


        if self.compute_retrain_reference:
            saved_global = copy.deepcopy(self.global_model)
            self.retrain_model = self._retrain_from_scratch()
            self.global_model = saved_global


        print(f"\n========== Unlearning method: {self.algorithm} ==========")
        t0 = time.time()
        self.unlearn()
        self.timings['unlearn'] = time.time() - t0
        print(f"Unlearning done in {self.timings['unlearn']:.1f}s.")

        self.evaluate_unlearning()
        print("\nAll done!")
