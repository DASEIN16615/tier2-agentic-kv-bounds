# Changelog

## v1.0.1 (2026-12-27) — R2 Remediation (Zero-Trust Audit Fixes)
- **[Blocker-1] Full Lean 4.14.0 operational state-machine formalization (Plan A)**: Replaced arithmetic-only shells in `Tier2AgenticKV/Bounds.lean` with explicit executable state machines (`TwoTierLRU`/`lruStep`/`lruRun`, `GDEntry`/`gdSubtract`, `HystState`/`hystStep`/`hystRun`) and 3 non-vacuous witnesses (`non_vacuous_witness_T1/T2/T3`), registering all 15 audited items in `Audit.lean` (zero warnings, `[propext, Quot.sound]` only).
- **[Blocker-2] Honest evidence tags & trace naming**: Downgraded all simulation tags from `[TRACE-SIM:calibrated]` to `[TRACE-SIM:uncalibrated]` pending Colab GPU calibration (Table 4 `[GPU-PENDING]`), and renamed `T1_burstgpt_multiturn` / `T1 (BurstGPT)` to `T1_synthetic_heavy_tail` / `T1 (Synth. Heavy-Tail)`.
- **[Major-1] Isolated `sim.py` execution**: Removed `from verify import ...` in `sim.py` (inlining exact helpers so `uv run sim.py` runs cleanly without `z3`) and applied $O(1)$ Young GreedyDual inflation + per-turn batch eviction (12x faster runtime).
- **[Major-2] 5-seed bootstrap 95% CIs & honest Abstract tail-latency disclosure**: Expanded `sim.py` to 5 independent seeds with 2,000-resample bootstrap 95% CIs rendered in `tab_sim_traces.tex`, and explicitly disclosed the $12.5\times$ turn-0 admission-queueing P99 TTFT trade-off (`435.5 s` vs LRU `34.8 s`) in the paper Abstract.
- **[Major-3] Unified authorship, full citations, zero Overfull, LICENSE/CITATION.cff & CI order**: Replaced placeholders with `Chengyuan Liu` / `Capital Normal University, Beijing, China`; completed all 4 authors of `\bibitem{meta2}` (`C. Lu, B. Zhou, Y. Lin, D. Ustiugov`); eliminated all LaTeX Overfull `\hbox` and font warnings; added MIT `LICENSE` and `CITATION.cff`; moved `sha256sum -c SHA256SUMS` before script runs in `.github/workflows/verify.yml`.

## v1.0.0 (2026-12-26)
- Initial Stage 4 release of `tier2_agentic_kv_bounds` (Series `2-2`).
