"""STEP 7 - Thesis tables (CSV + LaTeX) and figures from results/.

    python scripts/07_make_tables.py
Outputs go to results/tables/ and results/figures/.
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dtfl.utils import add_common_args, load_config, log, resolve  # noqa: E402

ORDER = ["fedavg", "krum", "krum_misf", "multikrum", "bulyan", "trimmed_mean", "median", "normclip", "normthr",
         "fltrust", "foolsgold",
         "fl_dt6", "fl_dt", "full", "full_t"]
LABEL = {"fedavg": "FedAvg (no defense)", "krum": "Krum", "krum_misf": "Krum (f mis-estimated)",
         "trimmed_mean": "Trimmed Mean", "normclip": "Norm clipping", "normthr": "Norm filter",
         "fltrust": "FLTrust", "multikrum": "Multi-Krum", "bulyan": "Bulyan", "foolsgold": "FoolsGold",
         "median": "Median", "fl_dt6": "FL + DT (6 features)", "fl_dt": "FL + DT", "full": "Full framework (DT+Rep+Ledger)",
         "full_t": "Full + temporal + re-admission",
         "clean": "FedAvg (no attack)"}


def pm(mean, std, digits=4):
    if pd.isna(mean):
        return "--"
    return f"{mean:.{digits}f} $\\pm$ {0 if pd.isna(std) else std:.{digits}f}"


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    lines = ["\\begin{table}[htbp]", "\\centering", "\\scriptsize", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", "\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(str(c).replace("_", "\\_") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v).replace("_", "\\_") if "$" not in str(v) else str(v) for v in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config, args.set)
    out = resolve(cfg["experiment"]["output_dir"])
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(exist_ok=True); fdir.mkdir(exist_ok=True)
    s = pd.read_csv(out / "summary.csv")
    # standard tables use the main grid; the clean baseline is shared by all grids
    if "grid" in s.columns:
        main_d = set(s.loc[s["grid"] == "main", "distribution"])
        s = s[(s["grid"] == "main") | ((s["attack"] == "none") & s["distribution"].isin(main_d))]
    s["method_label"] = np.where(s["attack"] == "none", "clean", s["method"])

    # ---------------- Table: robustness (accuracy / F1)
    attacked = s[s["attack"] != "none"]
    g = attacked.groupby(["distribution", "attack", "ratio", "method"])
    acc = g.agg(acc_mean=("final_accuracy", "mean"), acc_std=("final_accuracy", "std"),
                f1_mean=("final_f1", "mean"), f1_std=("final_f1", "std"), runs=("seed", "count")).reset_index()
    acc["method"] = pd.Categorical(acc["method"], ORDER, ordered=True)
    acc = acc.sort_values(["distribution", "attack", "ratio", "method"])
    acc.to_csv(tdir / "robustness_raw.csv", index=False)
    clean = s[s["attack"] == "none"].groupby("distribution").agg(
        clean_acc=("final_accuracy", "mean"), clean_acc_std=("final_accuracy", "std"),
        clean_f1=("final_f1", "mean")).reset_index()
    clean.to_csv(tdir / "clean_baseline.csv", index=False)

    for dist, gd in acc.groupby("distribution"):
        tab = gd.assign(Method=gd["method"].map(LABEL),
                        Accuracy=[pm(m, sd) for m, sd in zip(gd["acc_mean"], gd["acc_std"])],
                        F1=[pm(m, sd) for m, sd in zip(gd["f1_mean"], gd["f1_std"])],
                        Attack=gd["attack"], Ratio=(gd["ratio"] * 100).round().astype(int).astype(str) + "\\%")
        tab = tab[["Attack", "Ratio", "Method", "Accuracy", "F1"]]
        (tdir / f"robustness_{dist}.tex").write_text(
            to_latex(tab, f"Final global-model performance under poisoning ({dist.upper()}), mean $\\pm$ std over seeds.",
                     f"tab:robustness_{dist}"), encoding="utf-8")

    # ---------------- Table: detection + exclusion
    det = attacked[attacked["method"].isin(["normthr", "fl_dt6", "fl_dt", "full", "full_t"])]
    if len(det):
        cols = {"DR": ("DR", "mean"), "DR_std": ("DR", "std"), "FPR": ("FPR", "mean"), "FPR_std": ("FPR", "std")}
        if "excluded_malicious" in det:
            cols |= {"excl_mal": ("excluded_malicious", "mean"), "excl_benign": ("excluded_benign", "mean"),
                     "excl_round": ("mean_exclusion_round_malicious", "mean")}
        dt = det.groupby(["distribution", "attack", "ratio", "method"]).agg(**cols).reset_index()
        dt.to_csv(tdir / "detection_exclusion.csv", index=False)
        tab = dt.assign(Method=dt["method"].map(LABEL), Ratio=(dt["ratio"] * 100).round().astype(int).astype(str) + "\\%",
                        DR_=[pm(m, sd, 3) for m, sd in zip(dt["DR"], dt["DR_std"])],
                        FPR_=[pm(m, sd, 3) for m, sd in zip(dt["FPR"], dt["FPR_std"])])
        keep = ["distribution", "attack", "Ratio", "Method", "DR_", "FPR_"] + \
               [c for c in ("excl_mal", "excl_benign") if c in tab]
        tab = tab[keep].rename(columns={"DR_": "DR", "FPR_": "FPR", "excl_mal": "Excl. malicious",
                                        "excl_benign": "Excl. benign"})
        (tdir / "detection_exclusion.tex").write_text(
            to_latex(tab.round(2), "Detection rate, false-positive rate and client exclusion.", "tab:detection"),
            encoding="utf-8")

    # ---------------- Table: overhead
    s["rounds"] = s["rounds"].astype(float)
    ov = s[s["attack"] != "none"].groupby("method").agg(
        total_s_per_round=("time_total_s", lambda x: (x / s.loc[x.index, "rounds"]).mean()),
        detection_ms_per_round=("time_detection_s", lambda x: 1000 * (x / s.loc[x.index, "rounds"]).mean()),
        ledger_ms_per_round=("time_ledger_s", lambda x: 1000 * (x / s.loc[x.index, "rounds"]).mean()),
        aggregation_ms_per_round=("time_aggregation_s", lambda x: 1000 * (x / s.loc[x.index, "rounds"]).mean()),
        comm_MB_per_round=("comm_bytes_total", lambda x: (x / s.loc[x.index, "rounds"]).mean() / 1e6),
    ).reindex(ORDER).dropna(how="all").reset_index()
    if "ledger_bytes" in s:
        lb = s[s["method"] == "full"]
        ov.loc[ov["method"] == "full", "ledger_KB_total"] = (lb["ledger_bytes"] / 1024).mean()
    base = ov.loc[ov["method"] == "fedavg", "total_s_per_round"]
    if len(base):
        ov["time_overhead_vs_fedavg_%"] = 100 * (ov["total_s_per_round"] / float(base.iloc[0]) - 1)
    ov.to_csv(tdir / "overhead.csv", index=False)
    (tdir / "overhead.tex").write_text(
        to_latex(ov.assign(method=ov["method"].map(LABEL)).round(3),
                 "Computational and communication overhead per round.", "tab:overhead"), encoding="utf-8")

    # ---------------- Figures: accuracy vs round
    r = pd.read_csv(out / "rounds.csv")
    r = r[r["run_id"].isin(s["run_id"])]
    for (dist, atk, ratio), gr in r[r["attack"] != "none"].groupby(["distribution", "attack", "ratio"]):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        cl = r[(r["attack"] == "none") & (r["distribution"] == dist)].groupby("round")["accuracy"].mean()
        if len(cl):
            ax.plot(cl.index, cl.values, "k--", lw=1.2, label=LABEL["clean"])
        for m in ORDER:
            gm = gr[gr["method"] == m].groupby("round")["accuracy"]
            if gm.ngroups == 0:
                continue
            mean, std = gm.mean(), gm.std().fillna(0)
            ax.plot(mean.index, mean.values, lw=1.6, label=LABEL[m])
            ax.fill_between(mean.index, mean - std, mean + std, alpha=0.15)
        ax.set_xlabel("Communication round"); ax.set_ylabel("Test accuracy")
        ax.set_title(f"{atk} attack, {int(round(ratio * 100))}% malicious ({dist.upper()})")
        ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(fdir / f"acc_rounds_{dist}_{atk}_{int(round(ratio * 100))}.png", dpi=200)
        plt.close(fig)

    # ---------------- Figure: final accuracy vs malicious ratio
    for (dist, atk), ga in acc.groupby(["distribution", "attack"]):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for m in ORDER:
            gm = ga[ga["method"] == m]
            if len(gm):
                ax.errorbar(gm["ratio"] * 100, gm["acc_mean"], yerr=gm["acc_std"].fillna(0),
                            marker="o", capsize=3, label=LABEL[m])
        ax.set_xlabel("Malicious clients (%)"); ax.set_ylabel("Final accuracy")
        ax.set_title(f"{atk} attack ({dist.upper()})"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fdir / f"acc_vs_ratio_{dist}_{atk}.png", dpi=200); plt.close(fig)

    print("\n=== Clean baseline ===")
    print(clean.round(4).to_string(index=False))
    print("\n=== Robustness (final accuracy) ===")
    print(acc.pivot_table(index=["distribution", "attack", "ratio"], columns="method", values="acc_mean",
                          observed=True).round(4).to_string())
    log(f"Tables -> {tdir}\nFigures -> {fdir}")


if __name__ == "__main__":
    main()
