"""STEP 8 - Thesis-ready LaTeX tables and figures for Chapter 5.

Reads results/ and writes:
    results/thesis/tables/*.tex     (\\input{...} these in main.tex)
    results/thesis/figures/*.pdf    (vector figures for the thesis)
    results/thesis/numbers.txt      (key numbers quoted in the text)

    python scripts/08_thesis_assets.py
Copy the folder results/thesis/ into your Overleaf project as  results_thesis/
"""
from __future__ import annotations
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E401,E702

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dtfl.utils import add_common_args, load_config, log, resolve  # noqa: E402

ORDER = ["fedavg", "krum", "krum_misf", "multikrum", "bulyan", "trimmed_mean", "median", "normclip", "normthr",
         "fltrust", "foolsgold", "fl_dt6", "fl_dt", "full", "full_t", "fl_dt_adv", "full_adv"]
SHORT = {"fedavg": "FedAvg", "krum": "Krum", "krum_misf": "Krum ($\\hat f{=}2$)", "trimmed_mean": "Trim.\\ Mean",
         "median": "Median", "normclip": "Norm clip", "normthr": "Norm filter", "fltrust": "FLTrust",
         "multikrum": "M-Krum", "bulyan": "Bulyan", "foolsgold": "FoolsGold",
         "fl_dt6": "FL+DT$_6$", "fl_dt": "FL+DT", "fl_dt_adv": "FL+DT$_{adv}$", "full_adv": "Full$_{adv}$", "full": "Full", "full_t": "Full-T"}
LONG = {"fedavg": "FedAvg (no defense)", "krum": "Krum", "krum_misf": "Krum (mis-estimated $f$)",
        "trimmed_mean": "Trimmed Mean", "median": "Median", "normclip": "Norm clipping",
        "normthr": "Norm-threshold filter", "fltrust": "FLTrust", "multikrum": "Multi-Krum", "bulyan": "Bulyan",
        "foolsgold": "FoolsGold", "fl_dt6": "FL + DT (no prediction)", "fl_dt": "FL + DT",
        "fl_dt_adv": "FL + DT (collusion-aware)", "full_adv": "Full framework (collusion-aware)", "full": "Full framework",
        "full_t": "Full framework + temporal/re-admission"}
FIG_M = ["fedavg", "krum", "median", "normthr", "fltrust", "fl_dt", "full"]   # methods drawn in figures
DT_M = ("fl_dt6", "fl_dt", "full", "full_t", "fl_dt_adv", "full_adv")
FILT_M = ("normthr",) + DT_M            # methods that block individual updates -> DR / FPR
GOV_M = ("full", "full_t", "full_adv")
ATK = {"signflip": "Sign-Flip", "gaussian": "Gaussian", "signflip_weak": "Weak Sign-Flip",
       "normnoise": "Norm-matched noise", "labelflip": "Label flipping", "alie": "ALIE", "ipm": "IPM", "minmax": "Min-Max", "alie_noisy": "ALIE + noise",
       "signflip_onoff": "On-off Sign-Flip", "gaussian_onoff": "On-off Gaussian"}
DIST = {"iid": "IID", "noniid": "Non-IID", "noniid_a0.1": "Non-IID ($\\alpha=0.1$)",
        "noniid_a1.0": "Non-IID ($\\alpha=1.0$)"}
COLORS = {"fedavg": "#d62728", "krum": "#ff7f0e", "trimmed_mean": "#2ca02c", "median": "#9467bd",
          "fl_dt": "#1f77b4", "full": "#17becf", "full_t": "#8c564b", "clean": "black",
          "multikrum": "#ffbb78", "bulyan": "#98df8a", "foolsgold": "#c5b0d5", "krum_misf": "#bcbd22", "fl_dt6": "#aec7e8", "normclip": "#e377c2", "normthr": "#7f7f7f", "fltrust": "#000080"}


def main_only(df):
    """Rows of the main grid (+ the clean baseline of its distributions)."""
    if "grid" not in df.columns:
        return df
    md = set(df.loc[df["grid"] == "main", "distribution"])
    return df[(df["grid"] == "main") | ((df["attack"] == "none") & df["distribution"].isin(md))]


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def pm(m, s, d=3):
    return "--" if pd.isna(m) else f"{m:.{d}f}$\\pm${(0 if pd.isna(s) else s):.{d}f}"


def table(path, caption, label, header, rows, colspec, note=None, resize=True):
    lines = ["\\begin{table}[htbp]", "\\centering", "\\scriptsize" if resize else "\\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if resize:
        lines.append("\\resizebox{\\textwidth}{!}{%")
    lines += [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for r in rows:
        is_rule = r.startswith("\\midrule") or r.startswith("\\cmidrule") or r.startswith("\\addlinespace")
        lines.append(r if is_rule else r + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if resize:
        lines.append("}")
    if note:
        lines.append(f"\\par\\vspace{{2pt}}{{\\scriptsize {note}}}")
    lines.append("\\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--large-dir", dest="large_dir", default="results_large",
                    help="results folder of the larger-model profile (optional)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    res = resolve(cfg["experiment"]["output_dir"])
    out = res / "thesis"
    td, fd = out / "tables", out / "figures"
    td.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    nums = {}
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # ------------------------------------------------ 1. centralized baseline
    cb = pd.read_csv(res / "centralized_baseline.csv")
    last_ep = cb[cb["model"].str.startswith("MLP")]["model"].iloc[-1]
    rows = []
    for setting in cb["setting"].unique():
        for model in [last_ep, "RandomForest"]:
            r = cb[(cb["setting"] == setting) & (cb["model"] == model)]
            if len(r):
                r = r.iloc[0]
                name = "MLP" if model.startswith("MLP") else "Random Forest"
                rows.append(f"{setting.capitalize()} & {name} & {f(r.accuracy)} & {f(r.precision)} & "
                            f"{f(r.recall)} & {f(r.f1)} & {f(r.auc)}")
                nums[f"central_{setting}_{name}"] = dict(acc=r.accuracy, f1=r.f1, auc=r.auc)
    table(td / "centralized_baseline.tex",
          "Centralized reference performance on the VeReMi Extension test set (no federated learning, no poisoning).",
          "tab:central_baseline",
          "\\textbf{Input features} & \\textbf{Model} & \\textbf{Accuracy} & \\textbf{Precision} & "
          "\\textbf{Recall} & \\textbf{F1} & \\textbf{AUC}", rows, "@{}llccccc@{}", resize=False)

    # ------------------------------------------------ 2. per attack type
    pa = pd.read_csv(res / "centralized_per_attack_type.csv")
    settings = list(pa["setting"].unique())
    piv = pa.pivot_table(index="attack_type", columns="setting", values=["MLP_flagged", "RF_flagged"])
    n = pa.groupby("attack_type")["n"].first()
    final = settings[-1]
    order = piv[("RF_flagged", final)].sort_values().index.tolist()
    order = (["Genuine"] if "Genuine" in order else []) + [a for a in order if a != "Genuine"]
    rows = []
    for a in order:
        cells = [f(piv.loc[a, (m, s)]) for s in settings for m in ("MLP_flagged", "RF_flagged")]
        name = "Genuine (FPR)" if a == "Genuine" else a
        rows.append(f"{name} & {int(n[a])} & " + " & ".join(cells))
        if a == "Genuine":
            rows.append("\\midrule")
    hdr = "\\textbf{Message class} & \\textbf{$n$}"
    for s in settings:
        hdr += f" & \\multicolumn{{2}}{{c}}{{\\textbf{{{s.capitalize()}}}}}"
    sub = " & " + " & ".join(["MLP", "RF"] * len(settings))
    rows = [sub[3:] if False else " & " + " & ".join(["MLP", "RF"] * len(settings)), "\\midrule"] + rows
    rows[0] = " &" + rows[0]
    table(td / "per_attack_type.tex",
          "Share of test messages classified as malicious per VeReMi Extension message class "
          "(detection rate for attack classes; false-positive rate for genuine messages).",
          "tab:per_attack", hdr, rows, "@{}lr" + "cc" * len(settings) + "@{}", resize=False)

    # ------------------------------------------------ 3. detector validation + cross attack
    rep = json.loads((res / "detector_report.json").read_text(encoding="utf-8"))
    summ_all = pd.read_csv(res / "summary.csv")
    summ = main_only(summ_all)
    thr = float(summ.loc[summ.method == "fl_dt", "threshold"].dropna().iloc[0])
    nums["threshold"] = thr
    rows = []
    v = rep["validation"]
    rows.append(f"All attacks & {v['TP'] + v['FN']} & {v['FP'] + v['TN']} & {f(v['DR'])} & {f(v['FPR'], 4)}")
    for a, v in rep["validation_per_attack"].items():
        rows.append(f"{ATK.get(a, a)} only & {v['TP'] + v['FN']} & {v['FP'] + v['TN']} & {f(v['DR'])} & {f(v['FPR'], 4)}")
    vb = rep.get("validation_base6")
    if vb:
        rows.append(f"All attacks, six round features only ($\\tau={vb['threshold']:.3f}$) & {vb['TP'] + vb['FN']} & "
                    f"{vb['FP'] + vb['TN']} & {f(vb['DR'])} & {f(vb['FPR'], 4)}")
        nums["validation_base6"] = vb
    nf_ = rep.get("norm_filter")
    if nf_:
        v = nf_["validation"]
        rows.append(f"Norm filter ($k={nf_['k']:.2f}$) & {v['TP'] + v['FN']} & {v['FP'] + v['TN']} & {f(v['DR'])} & {f(v['FPR'], 4)}")
        nums["norm_filter"] = nf_
    adv_rep_p = resolve("results_adv") / "detector_report.json"
    if adv_rep_p.exists():
        ar_ = json.loads(adv_rep_p.read_text(encoding="utf-8"))
        v = ar_["validation"]
        rows.append(f"Collusion-aware detector, 10 features ($\\tau={ar_.get('threshold', v.get('threshold', float('nan'))):.3f}$) & "
                    f"{v['TP'] + v['FN']} & {v['FP'] + v['TN']} & {f(v['DR'])} & {f(v['FPR'], 4)}")
        nums["adv_detector"] = {"validation": v, "importances": ar_.get("feature_importances"),
                                "per_attack": ar_.get("validation_per_attack")}
    ca = pd.read_csv(res / "detector_cross_attack.csv")
    rows.append("\\midrule")
    rows.append("\\multicolumn{5}{@{}l}{\\textit{Cross-attack generalization (train on one attack, test on the other)}}")
    for _, r in ca.iterrows():
        rows.append(f"Train {ATK.get(r.train_attack)} $\\rightarrow$ test {ATK.get(r.test_attack)} & "
                    f"{int(r.TP + r.FN)} & {int(r.FP + r.TN)} & {f(r.DR)} & {f(r.FPR, 4)}")
    table(td / "detector_validation.tex",
          f"Digital Twin detector performance on the held-out validation seed (threshold $\\tau={thr:.3f}$).",
          "tab:detector_validation",
          "\\textbf{Evaluation} & \\textbf{Malicious} & \\textbf{Benign} & \\textbf{DR} & \\textbf{FPR}",
          rows, "@{}lrrcc@{}", resize=False)
    imp = rep["feature_importances"]
    rows = [f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & {v:.3f}" for k, v in
            sorted(imp.items(), key=lambda x: -x[1])]
    table(td / "feature_importance.tex", "Feature importances of the Extra Trees detector.",
          "tab:feature_importance", "\\textbf{Feature} & \\textbf{Importance}", rows, "@{}lc@{}", resize=False)

    # ------------------------------------------------ 4. robustness tables
    rr = pd.read_csv(res / "tables" / "robustness_raw.csv")
    cl = pd.read_csv(res / "tables" / "clean_baseline.csv").set_index("distribution")
    for dist in ["iid", "noniid"]:
        g = rr[rr["distribution"] == dist]
        if g.empty:
            continue
        rows = []
        for atk in ["gaussian", "signflip"]:
            for ratio in sorted(g["ratio"].unique()):
                cells = []
                sub = g[(g.attack == atk) & (g.ratio == ratio)].set_index("method")
                best = sub.loc[[m for m in ORDER if m != "fedavg" and m in sub.index], "acc_mean"].max()
                for m in ORDER:
                    if m not in sub.index:
                        cells.append("--"); continue
                    c = pm(sub.loc[m, "acc_mean"], sub.loc[m, "acc_std"])
                    if m != "fedavg" and np.isclose(sub.loc[m, "acc_mean"], best):
                        c = "\\textbf{" + c.replace("$\\pm$", "}$\\pm$")
                    cells.append(c)
                rows.append(f"{ATK[atk]} & {int(round(ratio * 100))}\\% & " + " & ".join(cells))
            rows.append("\\midrule")
        rows = rows[:-1]
        c = cl.loc[dist]
        nums[f"clean_{dist}"] = dict(acc=c.clean_acc, std=c.clean_acc_std, f1=c.clean_f1)
        table(td / f"robustness_{dist}.tex",
              f"Final test accuracy (mean $\\pm$ standard deviation over seeds) under model poisoning, "
              f"{DIST[dist]} client data. Clean FedAvg reference without attack: "
              f"{pm(c.clean_acc, c.clean_acc_std)}. Bold: best defended method.",
              f"tab:robust_{dist}",
              "\\textbf{Attack} & \\textbf{Ratio} & " + " & ".join(f"\\textbf{{{SHORT[m]}}}" for m in ORDER),
              rows, "@{}ll" + "c" * len(ORDER) + "@{}")
        # F1 version
        rows = []
        for atk in ["gaussian", "signflip"]:
            for ratio in sorted(g["ratio"].unique()):
                sub = g[(g.attack == atk) & (g.ratio == ratio)].set_index("method")
                rows.append(f"{ATK[atk]} & {int(round(ratio * 100))}\\% & " + " & ".join(
                    pm(sub.loc[m, "f1_mean"], sub.loc[m, "f1_std"]) if m in sub.index else "--" for m in ORDER))
        table(td / f"robustness_f1_{dist}.tex",
              f"Final F1-score (mean $\\pm$ standard deviation over seeds) under model poisoning, {DIST[dist]} "
              f"client data. Clean FedAvg reference: F1 = {f(c.clean_f1)}.",
              f"tab:robust_f1_{dist}",
              "\\textbf{Attack} & \\textbf{Ratio} & " + " & ".join(f"\\textbf{{{SHORT[m]}}}" for m in ORDER),
              rows, "@{}ll" + "c" * len(ORDER) + "@{}")

    # accuracy gap to clean, averaged over attacks and ratios
    rows = []
    for m in ORDER:
        cells = []
        for dist in ["iid", "noniid"]:
            g = rr[(rr.distribution == dist) & (rr.method == m)]
            gap = (cl.loc[dist, "clean_acc"] - g["acc_mean"])
            cells += [f(gap.mean() * 100, 1), f(gap.max() * 100, 1), f(g["acc_std"].mean() * 100, 1)]
            nums[f"gap_{dist}_{m}"] = dict(mean=gap.mean(), worst=gap.max(), std=g["acc_std"].mean())
        rows.append(f"{LONG[m]} & " + " & ".join(cells))
    table(td / "accuracy_gap.tex",
          "Accuracy loss relative to clean FedAvg, in percentage points, averaged over both attacks and all "
          "malicious ratios (lower is better). Seed std.: mean standard deviation across seeds.",
          "tab:accuracy_gap",
          "\\textbf{Method} & \\multicolumn{3}{c}{\\textbf{IID}} & \\multicolumn{3}{c}{\\textbf{Non-IID}} \\\\ "
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7} & Mean loss & Worst loss & Seed std. & Mean loss & Worst loss & Seed std.",
          rows, "@{}lcccccc@{}", resize=False)

    # ------------------------------------------------ 4b. security + learning summary
    sm = summ
    rows = []
    for dist in ["iid", "noniid"]:
        cacc, cf1 = cl.loc[dist, "clean_acc"], cl.loc[dist, "clean_f1"]
        rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{DIST[dist]} data -- clean FedAvg: accuracy {f(cacc)}, F1 {f(cf1)}}}}}")
        for m in ORDER:
            g = rr[(rr.distribution == dist) & (rr.method == m)]
            acc, f1v = g["acc_mean"].mean(), g["f1_mean"].mean()
            s_ = sm[(sm.distribution == dist) & (sm.method == m) & (sm.attack != "none")]
            if m in FILT_M:
                tp, fn, fp, tn = (s_[c].sum() for c in ("TP", "FN", "FP", "TN"))
                dr, fpr = f(tp / (tp + fn)), f(fp / (fp + tn), 4)
            else:
                dr = fpr = "n/a"
            if m in GOV_M:
                excl = f"{int(s_['excluded_malicious'].sum())}/{int(s_['n_malicious'].sum())} / {int(s_['excluded_benign'].sum())}"
            else:
                excl = "--"
            rows.append(f"\\quad {LONG[m]} & {dr} & {fpr} & {f(acc)} & {f(f1v)} & {f((cacc - acc) * 100, 1)} & "
                        f"{f((cf1 - f1v) * 100, 1)} & {excl}")
            nums[f"summary_{dist}_{m}"] = dict(acc=acc, f1=f1v)
        rows.append("\\midrule")
    rows = rows[:-1]
    table(td / "security_learning_summary.tex",
          "Security and learning performance together, averaged over both attacks, all malicious ratios, and all seeds. DR and FPR are pooled over all client updates; aggregation rules that do not block "
          "individual updates have no DR or FPR (n/a). Loss: drop relative to clean FedAvg in percentage points. "
          "Excluded: malicious clients excluded / malicious clients present / benign clients excluded, at the end of training.",
          "tab:security_learning",
          "\\textbf{Method} & \\textbf{DR} & \\textbf{FPR} & \\textbf{Accuracy} & \\textbf{F1} & "
          "\\textbf{Acc.\\ loss} & \\textbf{F1 loss} & \\textbf{Excluded}",
          rows, "@{}lccccccc@{}")

    # ------------------------------------------------ 5. detection and exclusion
    de = pd.read_csv(res / "tables" / "detection_exclusion.csv")
    rows = []
    for dist in ["iid", "noniid"]:
        for atk in ["gaussian", "signflip"]:
            for ratio in sorted(de["ratio"].unique()):
                a = de[(de.distribution == dist) & (de.attack == atk) & (de.ratio == ratio)].set_index("method")
                if a.empty:
                    continue
                d1, d2 = a.loc["fl_dt"], a.loc["full"]
                nmal = int(round(ratio * cfg["fl"]["n_clients"]))
                rows.append(f"{DIST[dist]} & {ATK[atk]} & {int(round(ratio * 100))}\\% & "
                            f"{pm(d1.DR, d1.DR_std, 2)} & {pm(d1.FPR, d1.FPR_std, 3)} & "
                            f"{pm(d2.DR, d2.DR_std, 2)} & {pm(d2.FPR, d2.FPR_std, 3)} & "
                            f"{f(d2.excl_mal, 2)}/{nmal} & {f(d2.excl_benign, 1)} & {f(d2.excl_round, 1)}")
        rows.append("\\midrule")
    rows = rows[:-1]
    table(td / "detection_exclusion.tex",
          "Update-level detection (DR, FPR) and reputation-based exclusion (mean $\\pm$ std over seeds). "
          "Excluded: malicious clients excluded / malicious clients present; benign: benign clients excluded; "
          "round: mean exclusion round of malicious clients.",
          "tab:detection_exclusion",
          "\\textbf{Data} & \\textbf{Attack} & \\textbf{Ratio} & \\multicolumn{2}{c}{\\textbf{FL+DT}} & "
          "\\multicolumn{2}{c}{\\textbf{Full framework}} & \\multicolumn{3}{c}{\\textbf{Exclusion}} \\\\ "
          "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10} &&& DR & FPR & DR & FPR & Excluded & Benign & Round",
          rows, "@{}lllccccccc@{}")
    nums["benign_excluded_total"] = float(de["excl_benign"].fillna(0).sum())

    # ------------------------------------------------ 6. threshold sensitivity (offline replay)
    c_all = pd.read_csv(res / "clients.csv", low_memory=False)
    c = main_only(c_all)
    c = c[c["method"] == "fl_dt"].dropna(subset=["prob"])
    c["malicious"] = c["malicious"].astype(str).str.lower().eq("true")
    rows = []
    for t in sorted({0.5, 0.6, 0.7, 0.8, round(thr, 3)}):
        cells = []
        for dist in ["iid", "noniid"]:
            for atk in ["gaussian", "signflip"]:
                g = c[(c.distribution == dist) & (c.attack == atk)]
                b, y = g["prob"] >= t, g["malicious"]
                dr = (b & y).sum() / max(y.sum(), 1)
                fpr = (b & ~y).sum() / max((~y).sum(), 1)
                cells.append(f"{dr:.3f} / {fpr:.4f}")
        mark = " (used)" if np.isclose(t, thr) else ""
        rows.append(f"{t:.3f}{mark} & " + " & ".join(cells))
    table(td / "threshold_sensitivity.tex",
          "Offline threshold sensitivity: DR / FPR obtained by re-applying different thresholds to the detector "
          "probabilities recorded in the FL+DT runs (pooled over seeds and malicious ratios).",
          "tab:threshold_sensitivity",
          "\\textbf{Threshold} & \\textbf{IID Gaussian} & \\textbf{IID Sign-Flip} & "
          "\\textbf{Non-IID Gaussian} & \\textbf{Non-IID Sign-Flip}", rows, "@{}lcccc@{}")

    # ------------------------------------------------ 7. tamper test
    tt = pd.read_csv(res / "tamper_test.csv")
    def rate(col):
        return f"{tt[col].astype(str).str.lower().eq('true').mean() * 100:.0f}\\%"
    rows = [f"Unmodified chain validates & {rate('original_valid')}",
            f"Edit of a recorded decision/reputation detected & {rate('edit_detected')}",
            f"Edit followed by re-hashing of the block detected & {rate('edit_rehash_detected')}",
            f"Deletion of a block detected & {rate('deletion_detected')}"]
    table(td / "tamper_test.tex",
          f"Audit-ledger integrity test over {len(tt)} ledgers ({int(tt['blocks'].iloc[0])} blocks each).",
          "tab:tamper", "\\textbf{Test} & \\textbf{Result}", rows, "@{}lc@{}", resize=False)
    nums["ledgers"] = len(tt)

    # ------------------------------------------------ 8. overhead
    ov = pd.read_csv(res / "tables" / "overhead.csv").set_index("method")
    rows = []
    for m in ORDER:
        if m not in ov.index:
            continue
        r = ov.loc[m]
        rows.append(f"{LONG[m]} & {f(r.total_s_per_round, 3)} & {f(r.aggregation_ms_per_round, 2)} & "
                    f"{f(r.detection_ms_per_round, 2)} & {f(r.ledger_ms_per_round, 2)} & {f(r.comm_MB_per_round, 3)}")
    led = ov.loc["full", "ledger_KB_total"] if "ledger_KB_total" in ov.columns else np.nan
    table(td / "overhead.tex",
          "Mean per-round cost on the experimental machine (CPU). Aggregation time includes detection for FL+DT "
          "and the full framework. Communication is the simulated model download and upload volume per round. "
          f"Total ledger size per full-framework run: {f(led, 1)} KB.",
          "tab:overhead",
          "\\textbf{Method} & \\textbf{Round time (s)} & \\textbf{Aggregation (ms)} & \\textbf{Detection (ms)} & "
          "\\textbf{Ledger (ms)} & \\textbf{Comm.\\ (MB)}", rows, "@{}lccccc@{}")
    nums["overhead"] = ov.round(4).to_dict(orient="index")

    # ------------------------------------------------ 9. temporal replay
    tr = pd.read_csv(res / "temporal_replay.csv")
    rows = [f"{DIST[r.distribution]} & {ATK[r.attack]} & {int(round(r.ratio * 100))}\\% & {f(r.DR_current)} & "
            f"{f(r.FPR_current, 4)} & {f(r.DR_temporal)} & {f(r.FPR_temporal, 4)}" for _, r in tr.iterrows()]
    table(td / "temporal_replay.tex",
          "Offline replay of the Temporal Risk Assessment against the current-probability rule (same threshold).",
          "tab:temporal_replay",
          "\\textbf{Data} & \\textbf{Attack} & \\textbf{Ratio} & \\textbf{DR (current)} & \\textbf{FPR (current)} & "
          "\\textbf{DR (temporal)} & \\textbf{FPR (temporal)}", rows, "@{}lllcccc@{}", resize=False)

    # ------------------------------------------------ figures
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True)
    for i, dist in enumerate(["iid", "noniid"]):
        for j, atk in enumerate(["gaussian", "signflip"]):
            ax = axes[i, j]
            ax.axhline(cl.loc[dist, "clean_acc"], color="black", ls="--", lw=1, label="FedAvg (no attack)")
            for m in FIG_M:
                g = rr[(rr.distribution == dist) & (rr.attack == atk) & (rr.method == m)].sort_values("ratio")
                ax.errorbar(g["ratio"] * 100, g["acc_mean"], yerr=g["acc_std"], marker="o", ms=3.5, lw=1.3,
                            capsize=2.5, color=COLORS[m], label=LONG[m])
            ax.set_title(f"{ATK[atk]}, {DIST[dist]}")
            ax.set_xticks([5, 10, 20])
            if i == 1:
                ax.set_xlabel("Malicious clients (%)")
            if j == 0:
                ax.set_ylabel("Final test accuracy")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(fd / "acc_vs_ratio.pdf"); plt.close(fig)

    rd = pd.read_csv(res / "rounds.csv")
    rd = rd[rd["run_id"].isin(summ["run_id"])]
    for dist, atk, ratio in [("noniid", "signflip", 0.2), ("noniid", "gaussian", 0.1), ("iid", "signflip", 0.2)]:
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        cr = rd[(rd.attack == "none") & (rd.distribution == dist)].groupby("round")["accuracy"].mean()
        ax.plot(cr.index, cr.values, "k--", lw=1.1, label="FedAvg (no attack)")
        for m in FIG_M:
            g = rd[(rd.distribution == dist) & (rd.attack == atk) & np.isclose(rd.ratio, ratio) & (rd.method == m)]
            mm, ss = g.groupby("round")["accuracy"].mean(), g.groupby("round")["accuracy"].std().fillna(0)
            ax.plot(mm.index, mm.values, lw=1.4, color=COLORS[m], label=LONG[m])
            ax.fill_between(mm.index, mm - ss, mm + ss, color=COLORS[m], alpha=0.12)
        ax.set_xlabel("Communication round"); ax.set_ylabel("Test accuracy")
        ax.set_title(f"{ATK[atk]}, {int(ratio * 100)}% malicious clients, {DIST[dist]}")
        ax.legend(fontsize=7, ncol=2, loc="lower right")
        fig.tight_layout()
        fig.savefig(fd / f"rounds_{dist}_{atk}_{int(ratio * 100)}.pdf"); plt.close(fig)


    # ================================================= NEW: improvements
    from scipy.stats import wilcoxon

    def present(df):
        return [m for m in ORDER if m in set(df.method)]

    def hdr_of(ms):
        return " & ".join(f"\\textbf{{{SHORT[m]}}}" for m in ms)

    def acc_table_rows(df, dists, attacks, ratio=None, extra_det=True):
        rows = []
        ms = present(df)
        for dist in dists:
            for atk in attacks:
                g = df[(df.distribution == dist) & (df.attack == atk)]
                if ratio is not None:
                    g = g[np.isclose(g.ratio, ratio)]
                if g.empty:
                    continue
                cells = []
                means = g.groupby("method")["final_accuracy"].mean()
                best = means.drop("fedavg", errors="ignore").max()
                for m in ms:
                    gm = g[g.method == m]["final_accuracy"]
                    c_ = pm(gm.mean(), gm.std()) if len(gm) else "--"
                    if len(gm) and m != "fedavg" and np.isclose(gm.mean(), best):
                        c_ = "\\textbf{" + c_.replace("$\\pm$", "}$\\pm$")
                    cells.append(c_)
                det = ""
                if extra_det:
                    gd = g[g.method == "fl_dt"]
                    tp, fn, fp, tn = (gd[k].sum() for k in ("TP", "FN", "FP", "TN"))
                    det = f" & {f(tp / max(tp + fn, 1), 2)} / {f(fp / max(fp + tn, 1), 3)}"
                rows.append(f"{DIST.get(dist, dist)} & {ATK.get(atk, atk)} & " + " & ".join(cells) + det)
        return rows

    hdr_methods = hdr_of(ORDER)
    clean_all = summ_all[summ_all.attack == "none"].groupby("distribution")["final_accuracy"].agg(["mean", "std"])

    # ---- unseen attacks
    if "grid" in summ_all.columns and (summ_all.grid == "unseen").any():
        un = summ_all[summ_all.grid == "unseen"]
        rows = acc_table_rows(un, ["iid", "noniid"], ["signflip_weak", "normnoise", "labelflip"])
        ratio_u = int(round(un[un.attack != "none"].ratio.iloc[0] * 100))
        cl_txt = "; ".join(f"{DIST[d]} {pm(clean_all.loc[d, 'mean'], clean_all.loc[d, 'std'])}"
                           for d in ["iid", "noniid"] if d in clean_all.index)
        table(td / "unseen_attacks.tex",
              f"Attacks not used to train the detector ({ratio_u}\\% malicious clients): final accuracy "
              f"(mean $\\pm$ std over seeds) and the DR / FPR of FL+DT. Clean FedAvg: {cl_txt}.",
              "tab:unseen_attacks",
              "\\textbf{Data} & \\textbf{Attack} & " + hdr_of(present(un)) + " & \\textbf{DR / FPR}",
              rows, "@{}ll" + "c" * len(present(un)) + "c@{}")

    # ---- heterogeneity levels (alpha = 0.1, 0.5 from the main grid, 1.0)
    if "grid" in summ_all.columns and (summ_all.grid == "hetero").any():
        he = summ_all[summ_all.grid == "hetero"]
        ratio_h = float(he[he.attack != "none"].ratio.iloc[0])
        mid = summ[(summ.distribution == "noniid") & np.isclose(summ.ratio, ratio_h)
                   & summ.method.isin(set(he.method))].assign(distribution="noniid")
        both = pd.concat([he, mid])
        dists_h = [d for d in ["noniid_a0.1", "noniid", "noniid_a1.0"] if d in set(both.distribution)]
        rows = acc_table_rows(both, dists_h, ["signflip", "gaussian"], ratio=ratio_h)
        rows = [r.replace("Non-IID &", "Non-IID ($\\alpha=0.5$) &", 1) if r.startswith("Non-IID &") else r for r in rows]
        cl_txt = "; ".join(f"$\\alpha$={d.split('_a')[1] if '_a' in d else '0.5'}: {f(clean_all.loc[d, 'mean'])}"
                           for d in dists_h if d in clean_all.index)
        table(td / "heterogeneity.tex",
              f"Effect of data heterogeneity ({int(round(ratio_h * 100))}\\% malicious clients; smaller $\\alpha$ = more "
              f"heterogeneous clients): final accuracy and DR / FPR of FL+DT. Clean FedAvg accuracy: {cl_txt}.",
              "tab:heterogeneity",
              "\\textbf{Data} & \\textbf{Attack} & " + hdr_of(present(he)) + " & \\textbf{DR / FPR}",
              rows, "@{}ll" + "c" * len(present(he)) + "c@{}")

    # ---- governance: full vs full_t (false exclusion and re-admission); all-zero columns are dropped
    def governance_table(gv, path, caption, label):
        cols = [("Malicious excl.", lambda g: f"{int(g['excluded_malicious'].sum())}/{int(g['n_malicious'].sum())}", None),
                ("Benign excl.", lambda g: str(int(g["ever_excluded_benign"].sum())), "ever_excluded_benign"),
                ("Re-admitted", lambda g: str(int(g["readmitted_benign"].sum())), "readmitted_benign"),
                ("Still excl.", lambda g: str(int(g["excluded_benign"].sum())), "excluded_benign"),
                ("Mal.\\ re-adm.", lambda g: str(int(g["readmitted_malicious"].sum())), "readmitted_malicious")]
        keep = [c for c in cols if c[2] is None or gv[c[2]].fillna(0).sum() > 0]
        dropped = [c[0].replace("\\ ", " ") for c in cols if c not in keep]
        rows = []
        for dist in [d for d in ["iid", "noniid", "noniid_a0.1", "noniid_a1.0"] if d in set(gv.distribution)]:
            for m in GOV_M:
                g = gv[(gv.distribution == dist) & (gv.method == m)]
                if g.empty:
                    continue
                tp, fn, fp, tn = (g[k].sum() for k in ("TP", "FN", "FP", "TN"))
                rows.append(f"{DIST[dist]} & {LONG[m]} & {f(tp / max(tp + fn, 1), 3)} & {f(fp / max(fp + tn, 1), 4)} & "
                            + " & ".join(c[1](g) for c in keep) + f" & {f(g['final_accuracy'].mean())}")
            rows.append("\\midrule")
        rows = rows[:-1]
        note = (" Columns that were zero in every setting are omitted: " + ", ".join(dropped) + ".") if dropped else ""
        table(path, caption + note, label,
              "\\textbf{Data} & \\textbf{Method} & \\textbf{DR} & \\textbf{FPR} & "
              + " & ".join(f"\\textbf{{{c[0]}}}" for c in keep) + " & \\textbf{Accuracy}",
              rows, "@{}ll" + "c" * (len(keep) + 3) + "@{}")
        return dropped

    gv = summ[summ.method.isin(GOV_M) & (summ.attack != "none")]
    if len(gv):
        nums["governance_dropped_columns"] = governance_table(
            gv, td / "governance_comparison.tex",
            "Governance with and without temporal blocking and re-admission (main experiments, all attacks, ratios and "
            "seeds). Benign excl.: benign clients excluded at least once; re-admitted: benign clients returned after "
            "probation; still excl.: benign clients excluded at the end of training; mal. re-adm.: re-admitted attackers.",
            "tab:governance")

    # ---- statistical tests: effect size first, 95% CI, Wilcoxon signed-rank with Holm correction
    from scipy.stats import t as tdist

    def paired_tests(df, pairs, key=("attack", "ratio", "seed")):
        out_rows = []
        for dist in [d for d in ["iid", "noniid"] if d in set(df.distribution)]:
            piv = df[df.distribution == dist].pivot_table(index=list(key), columns="method", values="final_accuracy")
            for a, b in pairs:
                if a not in piv or b not in piv:
                    continue
                d = (piv[a] - piv[b]).dropna() * 100
                n_ = len(d)
                half = tdist.ppf(0.975, n_ - 1) * d.std(ddof=1) / np.sqrt(n_) if n_ > 1 else np.nan
                p = wilcoxon(d).pvalue if n_ >= 6 and not np.allclose(d, 0) else np.nan
                out_rows.append(dict(dist=dist, a=a, b=b, n=n_, diff=d.mean(), lo=d.mean() - half, hi=d.mean() + half,
                                     wins=int((d > 0).sum()), p=p))
        # Holm correction over all tests of the table
        ps = [(i, r["p"]) for i, r in enumerate(out_rows) if not pd.isna(r["p"])]
        ps.sort(key=lambda x: x[1])
        m_ = len(ps)
        running = 0.0
        for rank, (i, p) in enumerate(ps):
            running = max(running, min(1.0, (m_ - rank) * p))
            out_rows[i]["p_holm"] = running
        return out_rows

    def fmt_p(p):
        return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f(p, 3))

    att = summ[summ.attack != "none"]
    pairs = [("fl_dt", m) for m in ["fedavg", "krum", "krum_misf", "multikrum", "bulyan", "trimmed_mean", "median",
                                    "normclip", "normthr", "fltrust", "foolsgold"]] + [("fl_dt", "fl_dt6"), ("full", "fl_dt"), ("full_t", "full"),
                                                    ("fl_dt_adv", "fl_dt"), ("fl_dt_adv", "normthr")]
    tests = paired_tests(att, pairs)
    rows, last = [], None
    for r in tests:
        if last and r["dist"] != last:
            rows.append("\\midrule")
        last = r["dist"]
        rows.append(f"{DIST[r['dist']]} & {SHORT[r['a']]} vs {SHORT[r['b']]} & {f(r['diff'], 2)} & "
                    f"[{f(r['lo'], 2)}, {f(r['hi'], 2)}] & {r['wins']}/{r['n']} & {fmt_p(r.get('p_holm', np.nan))}")
        nums[f"test_{r['dist']}_{r['a']}_vs_{r['b']}"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                                         for k, v in r.items()}
    if rows:
        table(td / "significance.tex",
              "Paired comparison of final accuracy in the main experiments (pairs matched by attack, malicious ratio, and "
              "seed). Difference: mean accuracy difference in percentage points (first minus second method) with its 95\\% "
              "confidence interval; wins: pairs in which the first method is more accurate; $p$: Wilcoxon signed-rank test "
              "with Holm correction over all comparisons in the table. Pairs share seeds, so $p$-values are indicative.",
              "tab:significance",
              "\\textbf{Data} & \\textbf{Comparison} & \\textbf{Difference (pp)} & \\textbf{95\\% CI} & \\textbf{Wins} & "
              "\\textbf{$p$ (Holm)}", rows, "@{}llcccc@{}", resize=False)

    # ---- attack size: L2 norm of malicious updates relative to the median honest update
    ar = summ_all[(summ_all.attack != "none")].dropna(subset=["norm_ratio"]) if "norm_ratio" in summ_all else pd.DataFrame()
    if len(ar):
        ar = ar[~ar.distribution.str.startswith("noniid_a")]
        rows = []
        for atk in [a for a in ATK if a in set(ar.attack)]:
            g = ar[ar.attack == atk]
            cells = []
            for dist in ["iid", "noniid"]:
                gd = g[g.distribution == dist]["norm_ratio"]
                cells.append(f"{gd.median():.2f} [{gd.quantile(0.25):.2f}, {gd.quantile(0.75):.2f}]" if len(gd) else "--")
            seen = "yes" if atk in ("signflip", "gaussian") else "no"
            rows.append(f"{ATK[atk]} & {seen} & " + " & ".join(cells))
            nums[f"norm_ratio_{atk}"] = float(g["norm_ratio"].median())
        table(td / "attack_size.tex",
              "Attack size: L2 norm of a malicious update divided by the median norm of the honest updates of the same "
              "round (median over runs, interquartile range in brackets). A value near 1 means the attack is not "
              "visible in the update size. Seen: attack used to train the detector.",
              "tab:attack_size", "\\textbf{Attack} & \\textbf{Seen} & \\textbf{IID} & \\textbf{Non-IID}",
              rows, "@{}lccc@{}", resize=False)

    # ---- adaptive attack (ALIE) and intermittent (on-off) attackers
    for grid, attacks, name, cap in [
            ("adaptive", ["alie", "ipm", "minmax", "alie_noisy"], "adaptive_attack",
             "Adaptive attacks (ALIE, IPM, Min-Max, and ALIE with per-attacker noise; colluding attackers that use their own honest updates)"),
            ("intermittent", ["signflip_onoff", "gaussian_onoff"], "intermittent_attack",
             "Intermittent (on-off) attackers that attack in about half of the rounds")]:
        if "grid" not in summ_all.columns or not (summ_all.grid == grid).any():
            continue
        gg = summ_all[summ_all.grid == grid]
        ratio_g = int(round(gg[gg.attack != "none"].ratio.iloc[0] * 100))
        rows = acc_table_rows(gg, ["iid", "noniid"], attacks)
        cl_txt = "; ".join(f"{DIST[d]} {f(clean_all.loc[d, 'mean'])}" for d in ["iid", "noniid"] if d in clean_all.index)
        table(td / f"{name}.tex",
              f"{cap}, {ratio_g}\\% malicious clients: final accuracy (mean $\\pm$ std over seeds) and the DR / FPR of "
              f"FL+DT. Clean FedAvg: {cl_txt}.",
              f"tab:{name}",
              "\\textbf{Data} & \\textbf{Attack} & " + hdr_of(present(gg)) + " & \\textbf{DR / FPR}",
              rows, "@{}ll" + "c" * len(present(gg)) + "c@{}")
        gvg = gg[gg.method.isin(GOV_M) & (gg.attack != "none")]
        if len(gvg):
            nums[f"governance_{grid}_dropped"] = governance_table(
                gvg, td / f"governance_{grid}.tex",
                f"Exclusion and re-admission under the {cap[0].lower() + cap[1:]} ({ratio_g}\\% malicious clients, all "
                "seeds). Columns as in Table~\\ref{tab:governance}.", f"tab:governance_{grid}")
        # norm filter and DT detection on the same attacks
        for m in ("normthr", "fl_dt", "fl_dt_adv"):
            for atk_ in attacks:
                gm = gg[(gg.method == m) & (gg.attack == atk_)]
                if len(gm):
                    tp, fn, fp, tn = (gm[k].sum() for k in ("TP", "FN", "FP", "TN"))
                    for dist_ in ["iid", "noniid"]:
                        gd_ = gm[gm.distribution == dist_]
                        tp, fn, fp, tn = (gd_[k].sum() for k in ("TP", "FN", "FP", "TN"))
                        nums[f"{grid}_{atk_}_{dist_}_{m}_DR_FPR"] = [float(tp / max(tp + fn, 1)), float(fp / max(fp + tn, 1))]
        # detection by the collusion-aware detector (shown in its own table)
        ga = gg[(gg.method == "fl_dt_adv") & (gg.attack != "none")]
        if len(ga):
            rows = []
            for dist_ in ["iid", "noniid"]:
                for atk_ in attacks:
                    cells = []
                    for m in ("normthr", "fl_dt", "fl_dt_adv"):
                        gd_ = gg[(gg.method == m) & (gg.attack == atk_) & (gg.distribution == dist_)]
                        tp, fn, fp, tn = (gd_[k].sum() for k in ("TP", "FN", "FP", "TN"))
                        cells.append(f"{f(tp / max(tp + fn, 1), 2)} / {f(fp / max(fp + tn, 1), 3)}" if len(gd_) else "--")
                    rows.append(f"{DIST[dist_]} & {ATK[atk_]} & " + " & ".join(cells))
            table(td / f"{name}_detection.tex",
                  f"Detection under the {cap[0].lower() + cap[1:]}: DR / FPR of the norm filter, the DT detector, and the "
                  "collusion-aware DT detector (FL+DT$_{adv}$).", f"tab:{name}_detection",
                  "\\textbf{Data} & \\textbf{Attack} & \\textbf{Norm filter} & \\textbf{FL+DT} & \\textbf{FL+DT$_{adv}$}",
                  rows, "@{}llccc@{}", resize=False)

    # ---- data construction report
    drp = res / "data_report.json"
    if drp.exists():
        dr_ = json.loads(drp.read_text(encoding="utf-8"))
        nums["data_report"] = dr_
        rows = []
        def add(label_, key, fmt="{:,}"):
            if key in dr_:
                rows.append(f"{label_} & {fmt.format(dr_[key])}")
        add("Received-beacon rows", "rows")
        add("Unique beacons (simulation run, sender, message ID)", "unique_beacons")
        add("Rows that are copies of an already counted beacon", "duplicate_rows")
        add("Share of duplicate rows", "duplicate_share", "{:.1%}")
        add("Mean receivers per beacon", "mean_receivers_per_beacon", "{:.2f}")
        add("Mean copies per genuine / per malicious beacon", "mean_copies_genuine", "{:.2f}")
        if "mean_copies_malicious" in dr_:
            rows[-1] += f" / {dr_['mean_copies_malicious']:.2f}"
        add("Simulation runs", "scenarios")
        add("Genuine share, all rows", "genuine_share_rows", "{:.1%}")
        add("Genuine share, unique beacons", "genuine_share_unique", "{:.1%}")
        add("Genuine share, 100{,}000-message sample", "sample_genuine_share", "{:.1%}")
        add("Genuine share, training split", "train_genuine_share", "{:.1%}")
        add("Genuine share, test split", "test_genuine_share", "{:.1%}")
        add("Class weight (rows / unique beacons)", "pos_weight_rows", "{:.3f}")
        if "pos_weight_unique" in dr_:
            rows[-1] += f" / {dr_['pos_weight_unique']:.3f}"
        table(td / "data_report.tex", "Construction of the dataset: duplicate beacons and class balance at each step.",
              "tab:data_report", "\\textbf{Quantity} & \\textbf{Value}", [r.replace("%", "\\%") for r in rows],
              "@{}lr@{}", resize=False)
        if "runs_per_attack_type" in dr_:
            rp = dr_["runs_per_attack_type"]
            nums["runs_per_attack_type_range"] = [min(rp.values()), max(rp.values())]

    # ---- larger model
    large = resolve(getattr(args, "large_dir", "results_large"))
    if (large / "summary.csv").exists():
        lg = pd.read_csv(large / "summary.csv")
        lg_ratio = float(lg[lg.attack != "none"].ratio.iloc[0])
        ms_l = present(lg)
        small = summ[(np.isclose(summ.ratio, lg_ratio) | (summ.attack == "none")) & summ.method.isin(ms_l)]
        rows = []
        for name, df in [("Small (64--32), SGD", small), ("Large (128--64--32), Adam", lg)]:
            cl_ = df[df.attack == "none"].groupby("distribution")["final_accuracy"].mean()
            for dist in ["iid", "noniid"]:
                for atk in ["signflip", "gaussian"]:
                    g = df[(df.distribution == dist) & (df.attack == atk) & np.isclose(df.ratio, lg_ratio)]
                    if g.empty:
                        continue
                    cells = [f(g[g.method == m]["final_accuracy"].mean()) for m in ms_l]
                    gd = g[g.method == "fl_dt"]
                    tp, fn, fp, tn = (gd[k].sum() for k in ("TP", "FN", "FP", "TN"))
                    rows.append(f"{name} & {DIST[dist]} & {ATK[atk]} & {f(cl_.get(dist, np.nan))} & " + " & ".join(cells)
                                + f" & {f(tp / max(tp + fn, 1), 2)} / {f(fp / max(fp + tn, 1), 3)}")
            rows.append("\\midrule")
        rows = rows[:-1]
        table(td / "large_model.tex",
              f"Model-size check ({int(round(lg_ratio * 100))}\\% malicious clients): final accuracy of each method with the "
              "original and a larger model (each with its own detector), clean FedAvg accuracy, and DR / FPR of FL+DT.",
              "tab:large_model",
              "\\textbf{Model} & \\textbf{Data} & \\textbf{Attack} & \\textbf{Clean} & " + hdr_of(ms_l) + " & \\textbf{DR / FPR}",
              rows, "@{}lll" + "c" * (len(ms_l) + 2) + "@{}")
        nums["large_model_params"] = int(lg["n_params"].iloc[0])

        # overhead of both models
        def per_round(df, col):
            d = df[df.attack != "none"]
            return (d[col] / d["rounds"]).mean()
        rows = []
        for name, df in [("Small", summ), ("Large", lg)]:
            npar = int(df["n_params"].iloc[0])
            for m in ["fedavg", "fl_dt", "full", "full_t"]:
                g = df[df.method == m]
                if g.empty:
                    continue
                rows.append(f"{name} ({npar:,} param.) & {LONG[m]} & {f(per_round(g, 'time_total_s'), 3)} & "
                            f"{f(1000 * per_round(g, 'time_detection_s'), 1)} & {f(1000 * per_round(g, 'time_ledger_s'), 2)} & "
                            f"{f(per_round(g, 'comm_bytes_total') / 1e6, 3)}")
            rows.append("\\midrule")
        rows = rows[:-1]
        table(td / "overhead_models.tex",
              "Per-round cost for the original and the larger model (20 clients, CPU). Detection includes feature "
              "extraction for all participating clients.",
              "tab:overhead_models",
              "\\textbf{Model} & \\textbf{Method} & \\textbf{Round time (s)} & \\textbf{Detection (ms)} & "
              "\\textbf{Ledger (ms)} & \\textbf{Comm.\\ (MB)}", rows, "@{}llcccc@{}")

        # tamper test of both profiles
        tl = large / "tamper_test.csv"
        if tl.exists():
            tt2 = pd.concat([pd.read_csv(res / "tamper_test.csv").assign(profile="main"),
                             pd.read_csv(tl).assign(profile="large")])
            def rate2(col):
                return f"{tt2[col].astype(str).str.lower().eq('true').mean() * 100:.0f}\\%"
            n_main, n_large = int((tt2.profile == "main").sum()), int((tt2.profile == "large").sum())
            rows = [f"Unmodified chain validates & {rate2('original_valid')}",
                    f"Edit of a recorded decision/reputation detected & {rate2('edit_detected')}",
                    f"Edit followed by re-hashing of the block detected & {rate2('edit_rehash_detected')}",
                    f"Deletion of a block detected & {rate2('deletion_detected')}"]
            table(td / "tamper_test.tex",
                  f"Audit-ledger integrity test over all {len(tt2)} ledgers of the governance methods (Full and Full-T): "
                  f"{n_main} from the experiments with the original model and {n_large} from the model-size check, "
                  f"{int(tt2['blocks'].iloc[0])} blocks each.",
                  "tab:tamper", "\\textbf{Test} & \\textbf{Result}", rows, "@{}lc@{}", resize=False)
            nums["ledgers"] = dict(total=len(tt2), main=n_main, large=n_large)

    (out / "numbers.txt").write_text(json.dumps(nums, indent=2, default=float), encoding="utf-8")
    log(f"Thesis tables -> {td}\nThesis figures -> {fd}")


if __name__ == "__main__":
    main()
