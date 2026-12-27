# Verification Audit Report (`tier2_agentic_kv_bounds`)

- **Author**: Chengyuan Liu (Capital Normal University, Beijing, China)
- **Date**: 2026-12-27
- **Track**: Track T (Primary: Lean 4 Operational State Machines / Z3 / Exact Rational LP) + Track S (Literature-Parameterized Synthetic Simulation `[TRACE-SIM:uncalibrated]` + HiGHS MILP Oracle) + Optional Colab Single-GPU Calibration (`[GPU-PENDING]`, 12 min est.)

## 1. Lean 4.14.0 Kernel Audit (`[PROOF-LEAN]`)
- **Toolchain**: `leanprover/lean4:v4.14.0` (pure Lean 4 core, zero external packages).
- **Commands executed**:
  - `lake clean && lake build -- -DwarningAsError=true` -> **PASSED (0 warnings, 0 errors)**
  - `lake env lean -DwarningAsError=true Audit.lean` -> **PASSED**
- **Forbidden token scan** (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `partial`): **0 matches**.
- **Axiom check (`#print axioms`, 15 audited operational theorems & non-vacuous witnesses)**:
  - `Tier2AgenticKV.lruStep_full_miss`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.lruRun_cyclic_step_miss`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.lruRun_cyclic_total_cost`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.thm1a_lru_unbounded_in_rho`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.thm1b_universal_lb_monotone`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.gdSubtract_preserves_nonneg`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.thm2a_gd_eviction_non_increasing`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.thm2b_gd_opt_load_evict_bounded`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.thm2c_two_tier_composition`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.thm3a_bistable_window_nonempty`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.hystStep_preserves_cap`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.hystRun_preserves_working_set_cap`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.non_vacuous_witness_T1`: `[propext, Quot.sound]`
  - `Tier2AgenticKV.non_vacuous_witness_T2`: `[]` (no axioms)
  - `Tier2AgenticKV.non_vacuous_witness_T3`: `[]` (no axioms)

## 2. Z3 SMT & Exact Rational LP Dual Certificates (`[PROOF-SMT]` + `[CERT-EXACT]`)
- `python3 verify.py` passed (exit 0), Z3 `4.13.4`: all 6 SMT checks returned `unsat`; exact Python `fractions.Fraction` dual certificates verified (`dual_feasible_exact_rational: true`).

## 3. Literature-Parameterized Synthetic Simulation & Offline MILP Oracle (`[TRACE-SIM:uncalibrated]` + `[ORACLE:opt]`)
- `python3 sim.py` passed independently (exit 0, decoupled from `verify.py`/`z3`, 5 independent seeds `[101..505]`, 2,000-resample bootstrap 95% CIs).
- **Baseline reproduction gate ($\le 15\%$ error)**: Premix recompute share `80.05%` vs `79.0%` (`1.33%` rel err); RampMeter post-burst recovery `86.33%` vs `90.0%` (`4.08%` rel err; LRU collapses to `7.65%`).
- **Offline Exact MILP Oracle (`[ORACLE:opt]`, HiGHS, 128 binary vars)**: `status = OPTIMAL` (0% MIP gap), exact OPT = `253.0`; `TieredGD-Prefix` = `302.0` (`+19.37%`), `LRU` = `436.0` (`+72.33%`).
- **Explicit Trade-offs & Reversals**: T2 turn-0 admission-queueing tail (`435.5 s` vs LRU `34.8 s`, $12.5\times$) and `rec_minus30` reversal (`88.0%` vs LRU `91.1%`) are explicitly disclosed in Abstract, §3, and Non-Claims.

## 4. Colab Single-GPU Calibration Harness (`[GPU-PENDING]`)
- `bench_gpu.py --smoke --dry-run` and `--job calib_cost_curve --dry-run` passed on CPU; Table 4 strictly retains `GPU-PENDING`.
