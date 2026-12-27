# Originality & Collision Review (`tier2_agentic_kv_bounds`)

- **Date**: 2026-12-26
- **Scope**: No-time-window literature & open-source stack check across arXiv, OpenReview, OSDI/SOSP/MLSys/SIGMETRICS/SPAA, and vLLM/SGLang/LMCache/Mooncake.

## 1. Closest Prior Works & Strict Separation

| Prior Work | Exact Contribution | How `tier2_agentic_kv_bounds` Differs (Non-Collision) |
| :--- | :--- | :--- |
| **Premix** (`arXiv:2612.17776`, Dec 2026) | Proves unit-cost LRU optimality (Prop. 1) and $9/8$-near-optimal single-tier RadixGraph eviction (Thm. 3); explicitly notes in §3.3 that tiered GPU+Host memory in §4 is heuristic without competitive proof. | Directly closes Premix §3.3's single-tier theory gap by proving tight two-tier lower/upper bounds eliminating the $\Omega(\rho)$ multiplicative blowup of tier-blind policies. |
| **Penelope** (`arXiv:2611.00391v2`, Dec 2026) | Empirical head-first position-aware two-tier GPU–CPU KV eviction in SGLang; no competitive ratio, no offline MILP Oracle, no metastability proof. | Establishes machine-checked competitive bounds (`[PROOF-LEAN]` / `[PROOF-SMT]`), exact HiGHS MILP Oracle gaps (`[ORACLE:opt]`), and metastability phase boundaries. |
| **Agentic KV Metastability** (`arXiv:2612.38927` Dec 2026; `arXiv:2611.02543v1` Nov 2026) | Fluid/empirical characterization of KV-eviction metastability and RampMeter admission control. | Formalizes the coupled two-tier eviction-queueing bistability window $(\lambda_{\text{low}}, \lambda_{\text{high}})$ in Lean 4 & Z3 and proves hysteresis elimination of the collapsed fixed point. |
| **Online KV-Cache Batching** (`arXiv:2502.07115`, `2601.22996`, `2608.16944`) | Competitive ratios for non-preemptive growing KV-cache request batching. | Orthogonal problem (single-tier request scheduling vs. two-tier prefix-tree eviction + multi-turn metastability). |
| **Classic Weighted Paging** (Chrobak 1991, Young 1994, Bansal 2012) | Independent pages with static fetch weights in a single cache level. | Extends GreedyDual potential analysis to coupled two-tier (HBM + DRAM) prefix-dependency costs and closed-loop queueing metastability. |
| **Mooncake RFC #2801** (Jul 2026) & vLLM/SGLang | Production hierarchical eviction uses heuristic ratio/lease policies. | Provides provable two-tier primal-dual eviction and explicit metastability admission bounds. |

## 2. Reverse Search & Negative Results Checked
- Verified PCIe saturation and long idle gaps (`14 s` median, `16.8% > 60 s` `[LIT: arXiv:2612.17776]`) can negate offload gains under tiny DRAM or throttled PCIe — reproduced in Negative Control 2 (`T4_neg_ctrl_pcie_sat`).
- Verified that below the bistable recompute threshold (`rec_minus30`), conservative admission control incurs a ~3.2pp turn-0 queueing tax relative to work-conserving LRU — explicitly reported in our $\pm 30\%$ sensitivity table and Non-Claims.
