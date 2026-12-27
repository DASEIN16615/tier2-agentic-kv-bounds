# /// script
# requires-python = ">=3.11"
# dependencies = []
# [tool.uv]
# exclude-newer = "2026-12-26"
# ///
"""Generate all LaTeX tables directly from records/*.json (zero manual backfilling)."""

from __future__ import annotations

import json
import os


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def main() -> None:
    os.makedirs("tables", exist_ok=True)
    with open("records/verify_results.json", "r", encoding="utf-8") as f:
        ver = json.load(f)
    with open("records/sim_results.json", "r", encoding="utf-8") as f:
        sim = json.load(f)
    with open("records/gpu/calib_cost_curve.json", "r", encoding="utf-8") as f:
        gpu = json.load(f)

    # Table 1: Trace Simulation Summary ([TRACE-SIM:uncalibrated], 5 seeds + bootstrap 95% CI)
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Literature-parameterized synthetic discrete-event simulation across four pre-registered traces (5 independent seeds, bootstrap 95\% CIs; \texttt{[TRACE-SIM:uncalibrated]}).}",
        r"\label{tab:sim_traces}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Trace & Policy & SLO [95\% CI] & Post-Burst & P99 TTFT (s) [95\% CI] & Recomp. \\",
        r"\midrule",
    ]
    trace_labels = {
        "T1_synthetic_heavy_tail": "T1 (Synth. Heavy-Tail)",
        "T2_agentic_burst": "T2 (Agentic Burst)",
        "T3_neg_ctrl_zero_reuse": "T3 (Neg: Zero Reuse)",
        "T4_neg_ctrl_pcie_sat": "T4 (Neg: PCIe Sat.)",
    }
    pol_labels = {
        "B1_LRU": "Two-Tier LRU",
        "B2_Penelope_HeadFirst": "Penelope Head-First",
        "B3_Premix_Heuristic": "Premix Heuristic",
        "Ours_TieredGD_Hysteresis": r"\textbf{TieredGD + Hyst.}",
    }
    for tkey, tlabel in trace_labels.items():
        first = True
        for pkey, plabel in pol_labels.items():
            d = sim["traces"][tkey][pkey]
            tl = tlabel if first else ""
            first = False
            slo_lo, slo_hi = d["slo_ci95"]
            p99_lo, p99_hi = d["p99_ttft_ci95"]
            t1_lines.append(
                f"{tl} & {plabel} & "
                f"{d['mean_slo']*100:.1f}\\% [{slo_lo*100:.1f}, {slo_hi*100:.1f}] & "
                f"{d['mean_post_burst_slo']*100:.1f}\\% & "
                f"{d['p99_ttft_s']:.1f} [{p99_lo:.1f}, {p99_hi:.1f}] & "
                f"{d['recompute_share']*100:.1f}\\% \\\\"
            )
        t1_lines.append(r"\midrule")
    t1_lines[-1] = r"\bottomrule"
    t1_lines += [r"\end{tabular}", r"\end{table}"]
    with open("tables/tab_sim_traces.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(t1_lines) + "\n")

    # Table 2: Offline Exact MILP Oracle & Exact Rational LP Certificates ([ORACLE:opt] & [CERT-EXACT])
    ora = sim["offline_oracle"]
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Offline exact MILP Oracle (\texttt{[ORACLE:opt]}, HiGHS) and exact rational LP dual certificates (\texttt{[CERT-EXACT]}).}",
        r"\label{tab:oracle_cert}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Instance & Status / Tag & LB / OPT & LRU Cost & TieredGD Cost & Gap Reduction \\",
        r"\midrule",
    ]
    for cert in ver["theorem2"]["lp_certificates"]:
        lb = cert["opt_lp_dual_lb_float"]
        lru = cert["lru_cost"]
        tgd = cert["tiered_gd_cost"]
        red = 100.0 * (lru - tgd) / max(1e-9, lru - lb)
        t2_lines.append(
            f"{esc(cert['instance_id'])} & \\texttt{{[CERT-EXACT]}} & {lb:.1f} & {lru:.1f} & {tgd:.1f} & {red:.1f}\\% \\\\"
        )
    red_ora = 100.0 * (ora["lru_cost"] - ora["tiered_gd_cost"]) / max(1e-9, ora["lru_cost"] - ora["milp_exact_opt"])
    t2_lines.append(
        f"milp\\_agentic\\_80 & \\texttt{{[ORACLE:opt]}} & {ora['milp_exact_opt']:.1f} & "
        f"{ora['lru_cost']:.1f} & {ora['tiered_gd_cost']:.1f} & {red_ora:.1f}\\% \\\\"
    )
    t2_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open("tables/tab_oracle_cert.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(t2_lines) + "\n")

    # Table 3: +/-30% Sensitivity Sweep on T2 ([TRACE-SIM:uncalibrated])
    t3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{$\pm 30\%$ cost-model sensitivity sweep on T2 (Agentic Burst; \texttt{[TRACE-SIM:uncalibrated]}). Note the honest reversal at \texttt{rec\_minus30} below the metastability threshold.}",
        r"\label{tab:sensitivity}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrc}",
        r"\toprule",
        r"Perturbation & LRU SLO & Premix SLO & TieredGD+Hyst. SLO & Ours $>$ LRU \\",
        r"\midrule",
    ]
    for row in sim["sensitivity_sweep_T2"]:
        mark = "Yes" if row["ours_beats_lru"] else r"\textbf{No (Reversal)}"
        t3_lines.append(
            f"{esc(row['scenario'])} & {row['lru_slo']*100:.1f}\\% & "
            f"{row['premix_slo']*100:.1f}\\% & {row['ours_slo']*100:.1f}\\% & {mark} \\\\"
        )
    t3_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open("tables/tab_sensitivity.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(t3_lines) + "\n")

    # Table 4: Colab Single-GPU Calibration Status ([GPU-PENDING] or [GPU-BENCH])
    t4_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Single-GPU Qwen2.5-7B cost-curve calibration records (\texttt{" + esc(gpu["evidence_tag"]) + r"}).}",
        r"\label{tab:gpu_calib}",
        r"\footnotesize",
        r"\begin{tabular}{rrrrl}",
        r"\toprule",
        r"Context $L$ & KV Size (MiB) & PCIe H2D (ms) & Prefill Recomp. (ms) & Status \\",
        r"\midrule",
    ]
    for m in gpu["measurements"]:
        kv_mib = m["kv_bytes"] / (1024.0 * 1024.0)
        p_str = f"{m['pcie_h2d_ms_median']:.2f}" if m["pcie_h2d_ms_median"] is not None else "GPU-PENDING"
        r_str = f"{m['prefill_recompute_ms_median']:.2f}" if m["prefill_recompute_ms_median"] is not None else "GPU-PENDING"
        t4_lines.append(
            f"{m['context_tokens']} & {kv_mib:.1f} & {p_str} & {r_str} & {esc(m['status'])} \\\\"
        )
    t4_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open("tables/tab_gpu_calib.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(t4_lines) + "\n")

    print("Generated 4 LaTeX tables in tables/ from records/*.json")


if __name__ == "__main__":
    main()
