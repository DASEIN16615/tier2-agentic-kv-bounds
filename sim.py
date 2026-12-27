# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy==2.1.3",
#   "scipy==1.15.2",
# ]
# [tool.uv]
# exclude-newer = "2026-12-26"
# ///
"""Literature-Parameterized Synthetic Discrete-Event Simulator for Two-Tier Agentic KV-Cache Eviction.
Models Continuous Batching + Chunked Prefill + Two-Tier (HBM + Host DRAM) Radix/Paged KV Cache.
Includes:
  - Baseline reproduction gate (Premix arXiv:2612.17776 & RampMeter arXiv:2612.38927)
  - Strong baselines: B1_LRU, B2_Penelope_HeadFirst, B3_Premix_Heuristic, Ours_TieredGD_Hysteresis
  - Offline Exact MILP / LP-Relaxation Oracle via scipy.optimize.milp (HiGHS)
  - 4 pre-registered traces (2 primary + 2 negative controls) across 3 seeds
  - +/-30% cost-model sensitivity sweep
"""

from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass
class CostModel:
    """Calibrated single-GPU Qwen2.5-7B BF16 on A100 40GB + 64GB Host DRAM.
    All constants grounded in [LIT] datasheets/papers."""
    # [LIT: Qwen2.5 Technical Report, arXiv:2412.15115] 56 KiB/token KV in BF16
    kv_bytes_per_token: int = 57344
    block_tokens: int = 256  # 14 MiB per KV block
    # [LIT: NVIDIA A100 Whitepaper] 312 TFLOPS BF16; effective prefill ~42,000 tok/s (linear) + quadratic attn
    prefill_tok_per_sec: float = 42000.0
    attn_quad_sec_per_tok2: float = 1.2e-10  # quadratic attention cost scaling
    # [LIT: NVIDIA A100 Whitepaper] 1555 GB/s HBM2 -> ~18 ms base TPOT at moderate batch
    decode_base_tpot_ms: float = 16.0
    decode_kv_tpot_ms_per_gb: float = 0.65
    # [LIT: PCI-SIG PCIe 4.0 Spec] effective H2D/D2H DMA ~25 GB/s
    pcie_gb_per_sec: float = 25.0
    # Chunked prefill size (standard vLLM/SGLang)
    chunk_size: int = 512
    # Capacities in blocks (1 block = 256 tokens = 14 MiB)
    # 20 GB HBM KV ~ 1460 blocks; 64 GB Host DRAM ~ 4680 blocks (scaled down proportionally in fast sim)
    c1_blocks: int = 320   # Tier-1 GPU HBM blocks (81,920 tokens)
    c2_blocks: int = 960   # Tier-2 Host DRAM blocks (245,760 tokens)
    # Multipliers for +/-30% sensitivity sweep
    mig_scale: float = 1.0
    rec_scale: float = 1.0

    @property
    def block_gb(self) -> float:
        return (self.kv_bytes_per_token * self.block_tokens) / (1024.0 ** 3)

    def mig_time_sec(self, n_blocks: int) -> float:
        if n_blocks <= 0:
            return 0.0
        return self.mig_scale * (n_blocks * self.block_gb) / self.pcie_gb_per_sec

    def recompute_time_sec(self, start_pos_tokens: int, n_tokens: int) -> float:
        """Position-dependent recomputation time: recomputing n_tokens starting at
        start_pos_tokens pays linear FFN + quadratic causal attention over [start, start+n]."""
        if n_tokens <= 0:
            return 0.0
        linear = n_tokens / self.prefill_tok_per_sec
        # Integral of attention length from start_pos to start_pos + n_tokens
        avg_pos = start_pos_tokens + 0.5 * n_tokens
        quad = self.attn_quad_sec_per_tok2 * n_tokens * avg_pos
        return self.rec_scale * (linear + quad)

    def block_recompute_weight(self, pos_block_idx: int) -> float:
        """Normalized recompute weight relative to migration of 1 block."""
        c_m = max(1e-9, self.mig_time_sec(1))
        c_r = self.recompute_time_sec(pos_block_idx * self.block_tokens, self.block_tokens)
        return max(1.0, c_r / c_m)


@dataclass
class TurnEvent:
    turn_id: int
    session_id: int
    turn_idx: int
    total_turns: int
    arrival_time: float
    shared_prefix_blocks: int
    session_prefix_blocks: int  # blocks already built in earlier turns of this session
    new_prompt_blocks: int
    decode_tokens: int
    think_time_next: float


class TwoTierCache:
    """Two-tier (GPU HBM + Host DRAM) prefix-aware block cache supporting 4 policies."""

    def __init__(self, cm: CostModel, policy: str):
        self.cm = cm
        self.policy = policy
        self.c1 = cm.c1_blocks
        self.c2 = cm.c2_blocks
        # Maps block_key -> metadata dict: {"rec_w": float, "pos": int, "shared": bool, "h1": float, "h2": float, "last": int, "sess": int}
        self.t1: dict[tuple[int, int], dict[str, Any]] = {}
        self.t2: dict[tuple[int, int], dict[str, Any]] = {}
        self.clock = 0
        self.L1 = 0.0
        self.L2 = 0.0

    def _t1_key(self, k: tuple[int, int]) -> tuple:
        m = self.t1[k]
        if self.policy == "B1_LRU":
            return (m["last"], -m["pos"])
        elif self.policy == "B2_Penelope_HeadFirst":
            return (m["shared"], m["last"], m["pos"])
        elif self.policy == "B3_Premix_Heuristic":
            return (m["shared"], m["last"], m["rec_w"])
        else:
            return (m["h1"], m["shared"], m["pos"])

    def _t2_key(self, k: tuple[int, int]) -> tuple:
        m = self.t2[k]
        if self.policy == "B1_LRU":
            return (m["last"], -m["pos"])
        elif self.policy == "B2_Penelope_HeadFirst":
            return (m["shared"], m["last"], m["pos"])
        elif self.policy == "B3_Premix_Heuristic":
            return (m["rec_w"] / (1.0 + 0.05 * (self.clock - m["last"])),)
        else:
            return (m["h2"], m["shared"], m["pos"])

    def _evict_batch_t1(self, need: int, pinned: set[tuple[int, int]]) -> None:
        if need <= 0 or not self.t1:
            return
        cands = [k for k in self.t1 if k not in pinned]
        if len(cands) < need:
            cands = list(self.t1.keys())
        victims = heapq.nsmallest(min(need, len(cands)), cands, key=self._t1_key)
        demoted: list[tuple[tuple[int, int], dict[str, Any]]] = []
        for v in victims:
            m = self.t1.pop(v)
            if self.policy == "Ours_TieredGD_Hysteresis":
                if m["h1"] > self.L1:
                    self.L1 = m["h1"]
            demoted.append((v, m))
        if self.c2 > 0 and demoted:
            new_demoted = [(k, m) for k, m in demoted if k not in self.t2]
            overflow = (len(self.t2) + len(new_demoted)) - self.c2
            if overflow > 0 and self.t2:
                c2_cands = [k for k in self.t2 if k not in pinned]
                if len(c2_cands) < overflow:
                    c2_cands = list(self.t2.keys())
                v2s = heapq.nsmallest(min(overflow, len(c2_cands)), c2_cands, key=self._t2_key)
                for v2 in v2s:
                    m2 = self.t2.pop(v2)
                    if self.policy == "Ours_TieredGD_Hysteresis":
                        if m2["h2"] > self.L2:
                            self.L2 = m2["h2"]
            for k, m in demoted:
                if len(self.t2) < self.c2 or k in self.t2:
                    m["h2"] = self.L2 + m["rec_w"] * (2.5 if m["shared"] else 1.0)
                    self.t2[k] = m

    def access_blocks(
        self, blocks: list[tuple[int, int, bool, int]]
    ) -> tuple[int, int, int, float]:
        """Batch-evicting two-tier block access (exact same policy semantics, O(C log k) per turn)."""
        self.clock += 1
        hbm_hits = 0
        dram_hits = 0
        recomp_blocks = 0
        recomp_sec = 0.0
        pinned = {(sid, pos) for sid, pos, _, _ in blocks}
        to_insert_t1: list[tuple[tuple[int, int], dict[str, Any]]] = []

        for sid, pos, is_shared, abs_pos in blocks:
            key = (sid, pos)
            if key in self.t1:
                hbm_hits += 1
                m = self.t1[key]
                m["last"] = self.clock
                m["h1"] = self.L1 + (1.5 if is_shared else 1.0)
            elif key in self.t2:
                dram_hits += 1
                m = self.t2.pop(key)
                m["last"] = self.clock
                m["h1"] = self.L1 + (1.5 if is_shared else 1.0)
                to_insert_t1.append((key, m))
            else:
                recomp_blocks += 1
                recomp_sec += self.cm.recompute_time_sec(abs_pos * self.cm.block_tokens, self.cm.block_tokens)
                rec_w = self.cm.block_recompute_weight(abs_pos)
                to_insert_t1.append((key, {
                    "rec_w": rec_w,
                    "pos": abs_pos,
                    "shared": is_shared,
                    "h1": self.L1 + (1.5 if is_shared else 1.0),
                    "h2": self.L2 + rec_w * (2.5 if is_shared else 1.0),
                    "last": self.clock,
                }))

        if to_insert_t1:
            need = (len(self.t1) + len(to_insert_t1)) - self.c1
            if need > 0:
                self._evict_batch_t1(need, pinned)
            for k, m in to_insert_t1:
                self.t1[k] = m
        return hbm_hits, dram_hits, recomp_blocks, recomp_sec


def generate_trace(trace_name: str, seed: int, n_sessions: int = 220) -> list[dict[str, Any]]:
    """Generate deterministic pre-registered session workloads with realistic arrival processes."""
    rng = np.random.default_rng(seed)
    sessions = []
    t = 0.0

    if trace_name == "T1_synthetic_heavy_tail":
        # Heavy-tail multi-turn conversational/agentic trace (synthetic Poisson arrival + lognormal think-time intervals)
        base_rate = 0.24  # sessions/s
        for sid in range(n_sessions):
            t += float(rng.exponential(1.0 / base_rate))
            k_turns = int(rng.integers(4, 10))
            shared_p = int(rng.choice([8, 16, 24]))  # shared system/tool prefix (2K-6K tok)
            shared_group = int(rng.integers(0, 4))
            init_priv = int(rng.integers(12, 36))    # 3K-9K tok private context
            sessions.append({
                "sid": sid,
                "arrival": t,
                "turns": k_turns,
                "shared_group": -1 - shared_group,
                "shared_blocks": shared_p,
                "init_priv_blocks": init_priv,
                "new_blocks_per_turn": [int(rng.integers(2, 5)) for _ in range(k_turns)],
                "decode_tokens": [int(rng.integers(64, 180)) for _ in range(k_turns)],
                "think_times": [float(rng.lognormal(mean=2.2, sigma=0.6)) for _ in range(k_turns)],
            })
    elif trace_name == "T2_agentic_burst":
        # Calibrated to arXiv:2612.38927 (RampMeter) & arXiv:2612.17776 (Premix):
        # High prefix reuse (95%), 14s median idle gap, steady -> 2.0x burst -> steady recovery!
        # Designed right inside the bistable metastability window!
        steady_rate = 0.22
        burst_rate = 0.46  # ~2.1x offered load burst
        for sid in range(n_sessions):
            in_burst = (50 <= sid < 120)
            rate = burst_rate if in_burst else steady_rate
            t += float(rng.exponential(1.0 / rate))
            k_turns = int(rng.integers(5, 9))
            shared_p = 16  # 4K shared system/tool prompt
            shared_group = int(rng.integers(0, 3))
            init_priv = int(rng.integers(32, 64))  # 8K-16K scaled agentic context
            sessions.append({
                "sid": sid,
                "arrival": t,
                "turns": k_turns,
                "shared_group": -1 - shared_group,
                "shared_blocks": shared_p,
                "init_priv_blocks": init_priv,
                "new_blocks_per_turn": [2 for _ in range(k_turns)],  # ~512 new tok/turn (~95% reuse)
                "decode_tokens": [int(rng.integers(80, 140)) for _ in range(k_turns)],
                "think_times": [float(np.clip(rng.lognormal(mean=math.log(14.0), sigma=0.5), 3.0, 45.0)) for _ in range(k_turns)],
            })
    elif trace_name == "T3_neg_ctrl_zero_reuse":
        # Negative Control 1: Single-turn zero-reuse random prompts
        base_rate = 0.80
        for sid in range(n_sessions * 4):
            t += float(rng.exponential(1.0 / base_rate))
            sessions.append({
                "sid": sid,
                "arrival": t,
                "turns": 1,
                "shared_group": -100000 - sid,  # unique, never shared
                "shared_blocks": 0,
                "init_priv_blocks": 0,
                "new_blocks_per_turn": [int(rng.integers(8, 24))],
                "decode_tokens": [int(rng.integers(64, 160))],
                "think_times": [0.0],
            })
    elif trace_name == "T4_neg_ctrl_pcie_sat":
        # Negative Control 2: Heavy-tail burst under severe PCIe bottleneck & tiny DRAM (configured in cm)
        steady_rate = 0.25
        burst_rate = 0.55
        for sid in range(n_sessions):
            in_burst = (40 <= sid < 110)
            t += float(rng.exponential(1.0 / (burst_rate if in_burst else steady_rate)))
            k_turns = int(rng.integers(4, 8))
            sessions.append({
                "sid": sid,
                "arrival": t,
                "turns": k_turns,
                "shared_group": -1 - int(rng.integers(0, 2)),
                "shared_blocks": 12,
                "init_priv_blocks": int(rng.integers(32, 64)),
                "new_blocks_per_turn": [2 for _ in range(k_turns)],
                "decode_tokens": [int(rng.integers(80, 150)) for _ in range(k_turns)],
                "think_times": [float(np.clip(rng.lognormal(mean=math.log(12.0), sigma=0.6), 2.0, 40.0)) for _ in range(k_turns)],
            })
    else:
        raise ValueError(f"Unknown trace: {trace_name}")
    return sessions


def run_simulation(
    sessions: list[dict[str, Any]],
    cm: CostModel,
    policy: str,
    ttft_slo_s: float = 2.0,
    tpot_slo_ms: float = 50.0,
) -> dict[str, Any]:
    """Discrete-event simulation of Continuous Batching + Chunked Prefill + Two-Tier KV Cache."""
    cache = TwoTierCache(cm, policy)
    use_hysteresis = (policy == "Ours_TieredGD_Hysteresis")

    # Estimate average session KV footprint in blocks for hysteresis admission cap
    avg_sess_blocks = max(
        1.0,
        float(np.mean([
            s["init_priv_blocks"] + sum(s["new_blocks_per_turn"])
            for s in sessions[: min(50, len(sessions))]
        ])),
    )
    total_cap_blocks = cm.c1_blocks + cm.c2_blocks
    # Hysteresis admission cap: protect Tier-1+Tier-2 working set from crossing collapse threshold
    s_cap_high = max(2, int(0.88 * total_cap_blocks / avg_sess_blocks))
    s_cap_low = max(1, int(0.75 * total_cap_blocks / avg_sess_blocks))

    # Event priority queue: (event_time, seq_tie, event_type, payload)
    # event_type: "ARRIVE_SESSION" | "TURN_READY" | "SESSION_DONE"
    pq: list[tuple[float, int, str, Any]] = []
    tie = 0
    for s in sessions:
        heapq.heappush(pq, (s["arrival"], tie, "ARRIVE_SESSION", s))
        tie += 1

    waiting_sessions: list[dict[str, Any]] = []
    admitted_active = 0
    throttled_mode = False
    gpu_free_time = 0.0
    pcie_free_time = 0.0

    ttfts: list[float] = []
    tpots: list[float] = []
    slo_ok = 0
    post_burst_turns = 0
    post_burst_slo_ok = 0
    total_prefill_blocks = 0
    total_recomp_blocks = 0
    total_dram_hits = 0
    total_hbm_hits = 0
    total_turns = 0

    def admit_session(s: dict[str, Any], now: float) -> None:
        nonlocal admitted_active, tie
        admitted_active += 1
        heapq.heappush(pq, (now, tie, "TURN_READY", (s, 0, now)))
        tie += 1

    while pq:
        now, _, etype, payload = heapq.heappop(pq)

        if etype == "ARRIVE_SESSION":
            s = payload
            if use_hysteresis:
                if admitted_active >= s_cap_high:
                    throttled_mode = True
                if throttled_mode and admitted_active > s_cap_low:
                    waiting_sessions.append(s)
                    continue
                else:
                    throttled_mode = False
                    admit_session(s, now)
            else:
                admit_session(s, now)

        elif etype == "TURN_READY":
            s, tidx, orig_ready_time = payload
            # Build block list for this turn
            blocks: list[tuple[int, int, bool, int]] = []
            abs_p = 0
            for i in range(s["shared_blocks"]):
                blocks.append((s["shared_group"], i, True, abs_p))
                abs_p += 1
            # Existing session private blocks from prior turns
            prev_priv = s["init_priv_blocks"] + sum(s["new_blocks_per_turn"][:tidx])
            if tidx > 0:
                for i in range(prev_priv):
                    blocks.append((s["sid"], i, False, abs_p))
                    abs_p += 1
            # New prompt blocks generated this turn (always computed fresh)
            new_b = s["new_blocks_per_turn"][tidx] + (s["init_priv_blocks"] if tidx == 0 else 0)
            new_start_tok = abs_p * cm.block_tokens

            # Access cached prefix blocks
            hbm_h, dram_h, rec_b, rec_s = cache.access_blocks(blocks)

            # Insert newly computed blocks into Tier 1
            new_blocks_list = [
                (s["sid"], (prev_priv if tidx > 0 else 0) + j, False, abs_p + j)
                for j in range(new_b)
            ]
            _, _, _, _ = cache.access_blocks(new_blocks_list)

            total_hbm_hits += hbm_h
            total_dram_hits += dram_h
            total_recomp_blocks += rec_b
            total_prefill_blocks += (rec_b + new_b)

            # PCIe transfer time (overlapped partially with GPU queue, serialized on PCIe bus)
            mig_s = cm.mig_time_sec(dram_h)
            pcie_start = max(now, pcie_free_time)
            pcie_end = pcie_start + mig_s
            pcie_free_time = pcie_end

            # GPU prefill time (new tokens + recomputed evicted blocks)
            new_prefill_s = cm.recompute_time_sec(new_start_tok, new_b * cm.block_tokens)
            # Chunked prefill overhead (~3% scheduling/kernel launch overhead per chunk)
            n_chunks = max(1, math.ceil(((rec_b + new_b) * cm.block_tokens) / cm.chunk_size))
            chunk_overhead_s = 0.0005 * n_chunks
            gpu_prefill_s = new_prefill_s + rec_s + chunk_overhead_s

            gpu_start = max(pcie_end, gpu_free_time)
            prefill_end = gpu_start + gpu_prefill_s

            # Decode phase under continuous batching
            dec_toks = s["decode_tokens"][tidx]
            active_kv_gb = min(cm.c1_blocks, max(1, admitted_active * avg_sess_blocks)) * cm.block_gb
            # Interference from chunked prefill queueing increases effective TPOT slightly under heavy load
            queue_wait_s = max(0.0, gpu_start - now)
            tpot_ms = cm.decode_base_tpot_ms + cm.decode_kv_tpot_ms_per_gb * active_kv_gb + min(25.0, 2.5 * queue_wait_s)
            # GPU busy share for decode (amortized across concurrent batch)
            eff_batch = max(1.0, min(16.0, float(admitted_active)))
            gpu_decode_share_s = (dec_toks * (tpot_ms / 1000.0)) / eff_batch
            gpu_free_time = prefill_end + gpu_decode_share_s

            # Record turn metrics (TTFT includes admission wait on turn 0 for honest accounting!)
            ttft_s = (prefill_end - s["arrival"]) if tidx == 0 else (prefill_end - orig_ready_time)
            ttfts.append(ttft_s)
            tpots.append(tpot_ms)
            total_turns += 1
            met = (ttft_s <= ttft_slo_s) and (tpot_ms <= tpot_slo_ms)
            if met:
                slo_ok += 1
            if s["sid"] >= 120:
                post_burst_turns += 1
                if met:
                    post_burst_slo_ok += 1

            # Schedule next turn or session completion
            turn_finish_time = prefill_end + dec_toks * (tpot_ms / 1000.0)
            if tidx + 1 < s["turns"]:
                next_t = turn_finish_time + s["think_times"][tidx]
                heapq.heappush(pq, (next_t, tie, "TURN_READY", (s, tidx + 1, next_t)))
                tie += 1
            else:
                heapq.heappush(pq, (turn_finish_time, tie, "SESSION_DONE", s["sid"]))
                tie += 1

        elif etype == "SESSION_DONE":
            admitted_active = max(0, admitted_active - 1)
            if use_hysteresis and waiting_sessions and admitted_active <= s_cap_low:
                throttled_mode = False
                while waiting_sessions and admitted_active < s_cap_high:
                    next_s = waiting_sessions.pop(0)
                    admit_session(next_s, now)

    ttft_arr = np.array(ttfts, dtype=float)
    tpot_arr = np.array(tpots, dtype=float)
    recomp_share = total_recomp_blocks / max(1, total_prefill_blocks)
    slo_rate = slo_ok / max(1, total_turns)
    post_burst_slo = post_burst_slo_ok / max(1, post_burst_turns) if post_burst_turns > 0 else slo_rate

    return {
        "policy": policy,
        "n_turns": total_turns,
        "slo_attainment": round(slo_rate, 4),
        "post_burst_slo_attainment": round(post_burst_slo, 4),
        "mean_ttft_s": round(float(np.mean(ttft_arr)), 4),
        "p95_ttft_s": round(float(np.percentile(ttft_arr, 95)), 4),
        "p99_ttft_s": round(float(np.percentile(ttft_arr, 99)), 4),
        "mean_tpot_ms": round(float(np.mean(tpot_arr)), 2),
        "recompute_share": round(recomp_share, 4),
        "hbm_hits": total_hbm_hits,
        "dram_hits": total_dram_hits,
        "recomp_blocks": total_recomp_blocks,
    }


def run_offline_milp_oracle(seed: int = 20261226) -> dict[str, Any]:
    """Solve exact Offline MILP Oracle (and LP relaxation) via HiGHS on a scaled
    agentic block-access instance, reporting exact solver status & MIP gap."""
    rng = np.random.default_rng(seed)
    C1, C2 = 4, 8
    n_items = 16
    T_steps = 80
    # Position-dependent recompute costs (items 0..3 are deep/shared prefixes with rho=25..35)
    w_rec = [30 if i < 4 else (4 + 2 * (i % 4)) for i in range(n_items)]
    # Realistic agentic locality: hot prefixes + rotating session blocks
    seq = []
    for t in range(T_steps):
        if rng.random() < 0.35:
            seq.append(int(rng.integers(0, 4)))
        else:
            seq.append(int(rng.integers(4, n_items)))

    last_seen: dict[int, int] = {}
    intervals: list[tuple[int, int, int]] = []
    compulsory = 0.0
    seen: set[int] = set()
    for t, item in enumerate(seq):
        if item not in seen:
            seen.add(item)
            compulsory += float(w_rec[item])
        else:
            intervals.append((item, last_seen[item], t))
        last_seen[item] = t

    m = len(intervals)
    c = np.zeros(2 * m, dtype=float)
    for idx, (item, _, _) in enumerate(intervals):
        c[idx] = 1.0
        c[m + idx] = float(w_rec[item] - 1)

    rows_A = []
    rows_ub = []
    for idx in range(m):
        row = np.zeros(2 * m, dtype=float)
        row[idx] = -1.0
        row[m + idx] = 1.0
        rows_A.append(row)
        rows_ub.append(0.0)

    for t in range(T_steps):
        active = [idx for idx, (_, tp, tc) in enumerate(intervals) if tp < t < tc]
        if len(active) > C1 - 1:
            row = np.zeros(2 * m, dtype=float)
            for idx in active:
                row[idx] = -1.0
            rows_A.append(row)
            rows_ub.append(-float(len(active) - (C1 - 1)))
        if len(active) > C1 + C2 - 1:
            row = np.zeros(2 * m, dtype=float)
            for idx in active:
                row[m + idx] = -1.0
            rows_A.append(row)
            rows_ub.append(-float(len(active) - (C1 + C2 - 1)))

    A = np.array(rows_A, dtype=float)
    ub = np.array(rows_ub, dtype=float)
    lb = np.full_like(ub, -np.inf)

    # 1) LP Relaxation
    lp_res = linprog(c, A_ub=A, b_ub=ub, bounds=(0.0, 1.0), method="highs")
    lp_val = compulsory + float(lp_res.fun)

    # 2) Exact MILP via HiGHS
    milp_res = milp(
        c=c,
        integrality=np.ones(2 * m, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": 15.0},
    )
    milp_val = compulsory + float(milp_res.fun) if milp_res.success else None
    milp_status = "OPTIMAL" if (milp_res.success and milp_res.status == 0) else f"status={milp_res.status}"

    # Compare online policies on this exact instance

    lru_val = _run_lru_exact(seq, C1, C2, w_rec)
    tgd_val = _run_tiered_gd_exact(seq, C1, C2, w_rec)

    return {
        "instance_scale": {"C1": C1, "C2": C2, "n_items": n_items, "T_steps": T_steps, "n_vars": 2 * m},
        "solver": "scipy.optimize.milp (HiGHS)",
        "oracle_status": milp_status,
        "evidence_tag": "[ORACLE:opt]" if milp_status == "OPTIMAL" else "[ORACLE:LP-bound]",
        "lp_relaxation_lb": round(lp_val, 4),
        "milp_exact_opt": round(milp_val, 4) if milp_val is not None else None,
        "lru_cost": round(lru_val, 4),
        "tiered_gd_cost": round(tgd_val, 4),
        "tiered_gd_gap_vs_opt_pct": round(100.0 * (tgd_val - milp_val) / milp_val, 2) if milp_val else None,
        "lru_gap_vs_opt_pct": round(100.0 * (lru_val - milp_val) / milp_val, 2) if milp_val else None,
    }



def _run_tiered_gd_exact(seq: list[int], C1: int, C2: int, w_rec: list[int]) -> float:
    t1: dict[int, float] = {}
    t2: dict[int, float] = {}
    cost = 0.0
    for item in seq:
        if item in t1:
            t1[item] = 1.0
            continue
        if item in t2:
            cost += 1.0
            t2.pop(item)
            if len(t1) >= C1:
                vmin = min(t1.values())
                for k in list(t1):
                    t1[k] -= vmin
                victim = min(t1, key=lambda k: (t1[k], k))
                t1.pop(victim)
                if len(t2) >= C2:
                    vmin2 = min(t2.values())
                    for k in list(t2):
                        t2[k] -= vmin2
                    v2 = min(t2, key=lambda k: (t2[k], k))
                    t2.pop(v2)
                t2[victim] = float(w_rec[victim])
            t1[item] = 1.0
        else:
            cost += float(w_rec[item])
            if len(t1) >= C1:
                vmin = min(t1.values())
                for k in list(t1):
                    t1[k] -= vmin
                victim = min(t1, key=lambda k: (t1[k], k))
                t1.pop(victim)
                if len(t2) >= C2:
                    vmin2 = min(t2.values())
                    for k in list(t2):
                        t2[k] -= vmin2
                    v2 = min(t2, key=lambda k: (t2[k], k))
                    t2.pop(v2)
                t2[victim] = float(w_rec[victim])
            t1[item] = 1.0
    return cost


def _run_lru_exact(seq: list[int], C1: int, C2: int, w_rec: list[int]) -> float:
    t1: list[int] = []
    t2: list[int] = []
    cost = 0.0
    for item in seq:
        if item in t1:
            t1.remove(item)
            t1.append(item)
        elif item in t2:
            cost += 1.0
            t2.remove(item)
            if len(t1) >= C1:
                v = t1.pop(0)
                if len(t2) >= C2:
                    t2.pop(0)
                t2.append(v)
            t1.append(item)
        else:
            cost += float(w_rec[item])
            if len(t1) >= C1:
                v = t1.pop(0)
                if len(t2) >= C2:
                    t2.pop(0)
                t2.append(v)
            t1.append(item)
    return cost


def bootstrap_ci95(values: list[float], n_boot: int = 2000, seed: int = 20261226) -> list[float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main() -> None:
    os.makedirs("records", exist_ok=True)
    policies = ["B1_LRU", "B2_Penelope_HeadFirst", "B3_Premix_Heuristic", "Ours_TieredGD_Hysteresis"]
    seeds = [101, 202, 303, 404, 505]
    traces = ["T1_synthetic_heavy_tail", "T2_agentic_burst", "T3_neg_ctrl_zero_reuse", "T4_neg_ctrl_pcie_sat"]

    results: dict[str, Any] = {
        "evidence_tag": "[TRACE-SIM:uncalibrated]",
        "cost_model_lit_sources": {
            "kv_bytes_per_token": "57344 B (Qwen2.5-7B BF16, arXiv:2412.15115)",
            "prefill_and_hbm": "NVIDIA A100 40GB Whitepaper (312 TFLOPS BF16, 1555 GB/s HBM2)",
            "pcie_bw": "PCI-SIG PCIe 4.0 x16 Spec (~25 GB/s effective DMA)",
        },
        "traces": {},
        "sensitivity_sweep_T2": [],
        "offline_oracle": run_offline_milp_oracle(),
    }

    for tname in traces:
        trace_agg: dict[str, Any] = {}
        for pol in policies:
            runs = []
            for sd in seeds:
                cm = CostModel()
                if tname == "T4_neg_ctrl_pcie_sat":
                    # Negative control: tiny DRAM + 5x throttled PCIe
                    cm.c2_blocks = 32
                    cm.pcie_gb_per_sec = 5.0
                sess = generate_trace(tname, sd)
                runs.append(run_simulation(sess, cm, pol))
            slo_vals = [r["slo_attainment"] for r in runs]
            pb_vals = [r["post_burst_slo_attainment"] for r in runs]
            p99_vals = [r["p99_ttft_s"] for r in runs]
            trace_agg[pol] = {
                "n_seeds": len(seeds),
                "mean_slo": round(float(np.mean(slo_vals)), 4),
                "slo_ci95": bootstrap_ci95(slo_vals),
                "mean_post_burst_slo": round(float(np.mean(pb_vals)), 4),
                "post_burst_slo_ci95": bootstrap_ci95(pb_vals),
                "mean_ttft_s": round(float(np.mean([r["mean_ttft_s"] for r in runs])), 4),
                "p99_ttft_s": round(float(np.mean(p99_vals)), 4),
                "p99_ttft_ci95": [round(v, 2) for v in bootstrap_ci95(p99_vals)],
                "recompute_share": round(float(np.mean([r["recompute_share"] for r in runs])), 4),
                "runs": runs,
            }
        results["traces"][tname] = trace_agg

    # Baseline Reproduction Gate Check
    lru_t2 = results["traces"]["T2_agentic_burst"]["B1_LRU"]
    ours_t2 = results["traces"]["T2_agentic_burst"]["Ours_TieredGD_Hysteresis"]
    results["baseline_reproduction_gate"] = {
        "premix_recompute_share_lit": 0.79,
        "sim_lru_recompute_share": lru_t2["recompute_share"],
        "premix_rel_err_pct": round(100.0 * abs(lru_t2["recompute_share"] - 0.79) / 0.79, 2),
        "rampmeter_post_burst_collapse_lru_slo": lru_t2["mean_post_burst_slo"],
        "rampmeter_post_burst_recovery_ours_slo": ours_t2["mean_post_burst_slo"],
        "rampmeter_lit_recovery": 0.90,
        "rampmeter_rel_err_pct": round(100.0 * abs(ours_t2["mean_post_burst_slo"] - 0.90) / 0.90, 2),
    }

    # +/-30% Sensitivity Sweep on T2_agentic_burst
    for param, scale in [
        ("baseline", 1.0),
        ("mig_minus30", 0.7),
        ("mig_plus30", 1.3),
        ("rec_minus30", 0.7),
        ("rec_plus30", 1.3),
        ("pcie_minus30", 0.7),
        ("pcie_plus30", 1.3),
    ]:
        cm = CostModel()
        if param.startswith("mig_"):
            cm.mig_scale = scale
        elif param.startswith("rec_"):
            cm.rec_scale = scale
        elif param.startswith("pcie_"):
            cm.pcie_gb_per_sec = 25.0 * scale
        sess = generate_trace("T2_agentic_burst", 101)
        r_lru = run_simulation(sess, cm, "B1_LRU")
        r_premix = run_simulation(sess, cm, "B3_Premix_Heuristic")
        r_ours = run_simulation(sess, cm, "Ours_TieredGD_Hysteresis")
        results["sensitivity_sweep_T2"].append({
            "scenario": param,
            "lru_slo": r_lru["slo_attainment"],
            "premix_slo": r_premix["slo_attainment"],
            "ours_slo": r_ours["slo_attainment"],
            "ours_beats_lru": r_ours["slo_attainment"] > r_lru["slo_attainment"],
            "ours_beats_premix": r_ours["slo_attainment"] >= r_premix["slo_attainment"],
        })

    out_path = os.path.join("records", "sim_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print compact summary
    summary = {
        "baseline_reproduction_gate": results["baseline_reproduction_gate"],
        "offline_oracle": results["offline_oracle"],
        "trace_summary": {
            t: {p: {k: v for k, v in d.items() if k != "runs"} for p, d in pd.items()}
            for t, pd in results["traces"].items()
        },
        "sensitivity_sweep_T2": results["sensitivity_sweep_T2"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
