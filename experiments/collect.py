#!/usr/bin/env python
import os, json, csv, glob, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

FIELDS = ["run_name", "goal", "dataset", "algorithm", "granularity",
          "forget_clients", "forget_classes", "forget_sample_ratio",
          "num_clients", "pretrain_rounds", "unlearn_epochs", "recovery_rounds",
          "pretrain_sec_unlearn", "u_test_acc", "u_retain_acc", "u_forget_acc",
          "u_mia_auc", "u_backdoor_asr", "ref_forget_acc", "speedup",
          "personalized_retain_acc"]


def row_from(report):
    m = report.get("metrics", {})
    um = m.get("unlearned", {})
    rr = m.get("retrain_ref", {})
    t = report.get("timings", {})
    return {
        "run_name": report.get("run_name", ""),
        "goal": report.get("run_name", "").split("__")[0] if "__" in report.get("run_name", "") else "",
        "dataset": report.get("dataset", ""),
        "algorithm": report.get("algorithm", ""),
        "granularity": report.get("granularity", ""),
        "forget_clients": "|".join(map(str, report.get("forget_clients", []))),
        "forget_classes": "|".join(map(str, report.get("forget_classes", []))),
        "forget_sample_ratio": report.get("forget_sample_ratio", ""),
        "num_clients": report.get("num_clients", ""),
        "pretrain_rounds": report.get("pretrain_rounds", ""),
        "unlearn_epochs": report.get("unlearn_epochs", ""),
        "recovery_rounds": report.get("recovery_rounds", ""),
        "pretrain_sec_unlearn": f"{t.get('pretrain','')}/{t.get('unlearn','')}",
        "u_test_acc": um.get("test_acc", ""),
        "u_retain_acc": um.get("retain_test_acc", ""),
        "u_forget_acc": um.get("forget_test_acc", ""),
        "u_mia_auc": um.get("mia_auc", ""),
        "u_backdoor_asr": um.get("backdoor_asr", ""),
        "ref_forget_acc": rr.get("forget_test_acc", "") if rr else "",
        "speedup": report.get("speedup_vs_retrain", ""),
        "personalized_retain_acc": report.get("personalized_retain_acc_unlearned", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pivot", action="store_true")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        try:
            rep = json.load(open(path))
            if "run_name" in rep or "metrics" in rep:
                rows.append(row_from(rep))
        except Exception as e:
            print(f"skip {os.path.basename(path)}: {e}")

    out = os.path.join(RESULTS, "unlearn_manifest.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Rebuilt {out} from {len(rows)} JSON reports.")

    if args.pivot:
        try:
            import pandas as pd
            df = pd.DataFrame(rows)
            for c in ["u_forget_acc", "u_retain_acc", "u_mia_auc"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            piv = df.groupby(["goal", "dataset", "algorithm"])[
                ["u_forget_acc", "u_retain_acc", "u_mia_auc"]].mean().round(4)
            print("\n=== mean over seeds (forget_acc / retain_acc / mia_auc) ===")
            print(piv.to_string())
        except ImportError:
            print("(install pandas for --pivot)")


if __name__ == "__main__":
    main()
