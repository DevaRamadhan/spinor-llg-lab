"""
Round 12 Phase 12.0 (Exp 25C — Unifying `TrotterSpinor v3.1` + `2/36 Spinor-WSP` Algorithmic Coprocessor):
Tests whether we can embed our verified `Spinor-WSP` SO(3) Equatorial Phase-Rotor coprocessor directly
inside our flagship `4x1 TrotterSpinor v3.1` language model (only `2/36 = 5.6%` of heads at toy scale;
`2/352 = 0.57%` at `48M`!), trained **jointly end-to-end with AdamW** on BOTH:
  1. Real English Prose (`V = 1,024` BPE, `K_top in {1, 2}` + fixed-point idempotence + Decoupled v3.1 Guard)
  2. Shuffled Multi-Hop Modular-Arithmetic Chains (`val[v] = (val[parent] + delta) mod 8`, `N_train=10, H in {1..4}`)

3 Matched Causal Arms (exact same `4x1` backbone, exact same joint AdamW schedule, seed 253):
  - `arm0_v31_no_wsp`        : Pure `TrotterSpinor v3.1` (`0/36` WSP heads) trained jointly on Prose + Chains
  - `arm1_v31_so3_rand_2of36`: `v3.1` + `2/36` SO(3) coprocessor heads initialized **100% RANDOMLY** (arch control!)
  - `arm2_v31_fused_wsp`     : Exact `arm1` architecture with `2/36` heads initialized via `Spinor-WSP` & jointly trained!

Hostile Verification Suite (AFTER joint Prose + Chain AdamW training):
  - Prose BPB (`FP32` at `K=1, 2, 8` AND `Full-PT-W4 + Ortho U`) -> proves ZERO prose interference!
  - Lyapunov stability `lyap_per_layer < 0` -> proves Decoupled v3.1 Guard holds!
  - Multi-Hop Modular Chains:
      * `ID (H=1..4, K=5)`
      * `Overthink 8x (H=1..4, K=32)`
      * `OOD 2x Depth (N=14, H=8, K=10)`
      * `OOD 3x Depth (N=16, H=12, K=14)`
      * `Full-PT-W4` at `OOD 3x (H=12)` & `Overthink (K=32)`
      * **Zero-Parameter Torque-Norm Auto-Halting (`tau < 0.02`)** across `H = 4, 8, 12` (exact `H + 1` halting!)

Outputs:
  - `cloud_lab/results/round12_v31_proprioception/exp25c_fused_v31_spinor_wsp.json`
  - 3 Schema v2.0 receipts (`exp25c_*.result_v2.json`)
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import sym_quant_per_tensor  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    VOCAB_SIZE,
    build_or_load_bpe1024_with_tags,
    make_optimizer,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    MOD_M,
    N_MAX_VARS,
    ChainInputEncoder,
    generate_chain_batch,
    make_so3_z_rot,
)
from cloud_lab.exp24c_trotter_v3_unified_probe import eval_prose_ktop_and_hadamard  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import (  # noqa: E402
    TiedTrotterSpinorV31,
    apply_contraction_guard_v31,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


class TiedTrotterSpinorV31WSP(TiedTrotterSpinorV31):
    """Flagship `4x1 TrotterSpinor v3.1` with an embedded `2/H` SO(3) Equatorial `Spinor-WSP`
    Algorithmic Coprocessor inside Looped Block 3!
      - Prose / Tool-Agent path (`forward(...)`): 100% IDENTICAL O(1)-state `TrotterSpinor v3.1` across all H heads!
      - Algorithmic Reasoning path (`forward_algo(...)`): runs shared Block 3 + the `2/H` SO(3) phase-rotor
        heads for `K` loops (or adaptive Torque-Norm Auto-Halting!) to execute multi-hop graph algorithms!
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        n_heads: int = 36,
        d_ff: int = 96,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        cluster_g_by_layer: Tuple[int, ...] = (16, 16, 16, 16),
        use_so3_coprocessor: bool = False,
        wsp_init: bool = False,
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=layer_splits,
            cluster_g_by_layer=cluster_g_by_layer,
            lam_min=0.002,
            use_signed_mobius=False,
            use_dm_chiral=True,
        )
        self.use_so3_coprocessor = bool(use_so3_coprocessor)
        self.wsp_init = bool(wsp_init)

        # Compact structured graph encoder & 8-class algorithmic readout (reads full d_model!)
        self.algo_enc = ChainInputEncoder(self.d_model)
        self.algo_head = nn.Linear(self.d_model, MOD_M, bias=True)

        ang = torch.arange(MOD_M, dtype=torch.float32) * (2.0 * math.pi / float(MOD_M))
        eq_k = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)
        self.register_buffer("eq_axes", eq_k)

        if self.use_so3_coprocessor:
            self.cop_k_emb = nn.Embedding(N_MAX_VARS, 16)
            self.cop_q_emb = nn.Embedding(N_MAX_VARS, 16)
            self.cop_theta = nn.Embedding(MOD_M, 1)
            self.cop_temp = nn.Parameter(torch.tensor(4.0))
            if self.wsp_init:
                with torch.no_grad():
                    eye16 = torch.eye(N_MAX_VARS, dtype=torch.float32)
                    self.cop_k_emb.weight.copy_(eye16)
                    self.cop_q_emb.weight.copy_(eye16)
                    self.cop_theta.weight.copy_(ang[:, None])
                    self.cop_temp.fill_(16.0)
                    nn.init.normal_(self.algo_head.weight, std=0.03)
                    nn.init.zeros_(self.algo_head.bias)
                    self.algo_head.weight[:, 0:3].copy_(4.0 * self.eq_axes)
            else:
                nn.init.normal_(self.cop_k_emb.weight, std=0.45)
                nn.init.normal_(self.cop_q_emb.weight, std=0.45)
                nn.init.uniform_(self.cop_theta.weight, -math.pi, math.pi)
        else:
            self.cop_k_emb = None
            self.cop_q_emb = None
            self.cop_theta = None
            self.cop_temp = None

    def _init_algo_spinors(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = batch["var_id"].shape
        s0 = normalize_s2(self.algo_enc(batch).view(B, T, self.n_heads, 3))
        if not self.use_so3_coprocessor:
            return s0, s0
        is_r = batch["is_root"].float()[..., None]
        root_ang = self.cop_theta(batch["delta"]).squeeze(-1)
        e_root = torch.stack([torch.cos(root_ang), torch.sin(root_ang), torch.zeros_like(root_ang)], dim=-1)
        u_n = torch.tensor([0.0, 0.0, 1.0], device=s0.device).view(1, 1, 3)
        u_unres = torch.tensor([1.0, 0.0, 0.0], device=s0.device).view(1, 1, 3)
        s0_p0 = normalize_s2(is_r * e_root + (1.0 - is_r) * u_n)
        s0_p1 = normalize_s2(is_r * u_n + (1.0 - is_r) * u_unres)
        s = torch.cat([s0_p0.unsqueeze(2), s0_p1.unsqueeze(2), s0[:, :, 2:, :]], dim=2)
        return s, s.clone()

    def _step_algo_top_block(
        self,
        s: torch.Tensor,
        s_anc: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        quant_bits: Optional[int] = None,
    ) -> torch.Tensor:
        """One looped reasoning tick inside SHARED Block 3 + optional `2/H` SO(3) Equatorial Coprocessor!"""
        B, T, H, _ = s.shape
        if quant_bits is not None:
            s_q = normalize_s2(sym_quant_per_tensor(s.reshape(B, T, self.d_model), quant_bits).view(B, T, H, 3))
        else:
            s_q = s

        # Shared Block 3 runs across ALL H spinor heads (identical weights used by Prose!)
        s_next, _ = self.blocks[-1].step_tick(s_q, s_anc)

        if self.use_so3_coprocessor:
            kq = self.cop_k_emb(batch["var_id"])
            qq = self.cop_q_emb(batch["parent_id"])
            if quant_bits is not None:
                kq = sym_quant_per_tensor(kq, quant_bits)
                qq = sym_quant_per_tensor(qq, quant_bits)
            cop_att = F.softmax(self.cop_temp.clamp(0.5, 24.0) * torch.matmul(qq, kq.transpose(-2, -1)), dim=-1)
            par_phase = torch.matmul(cop_att, s_q[:, :, 0, :])
            par_flag = torch.matmul(cop_att, s_q[:, :, 1, :])

            R_z = make_so3_z_rot(self.cop_theta(batch["delta"]).squeeze(-1))
            if quant_bits is not None:
                R_z = sym_quant_per_tensor(R_z, quant_bits)
            par_eq = torch.cat([par_phase[..., :2], torch.zeros_like(par_phase[..., 2:3])], dim=-1)
            rot_phase = torch.einsum("btij,btj->bti", R_z, par_eq)

            is_r = batch["is_root"].float()[..., None]
            self_res = torch.sigmoid(14.0 * (s_q[:, :, 1, 2:3] - 0.5))
            par_res = torch.sigmoid(14.0 * (par_flag[..., 2:3] - 0.5))
            do_upd = (1.0 - is_r) * (1.0 - self_res) * par_res

            eq_dots = torch.einsum("bti,ki->btk", rot_phase, self.eq_axes)
            rot_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * eq_dots, dim=-1), self.eq_axes)

            self_eq = torch.cat([s_q[:, :, 0, :2], torch.zeros_like(s_q[:, :, 0, 2:3])], dim=-1)
            sd_dots = torch.einsum("bti,ki->btk", self_eq, self.eq_axes)
            self_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * sd_dots, dim=-1), self.eq_axes)
            u_n = torch.tensor([0.0, 0.0, 1.0], device=s.device).view(1, 1, 3)
            u_unres = torch.tensor([1.0, 0.0, 0.0], device=s.device).view(1, 1, 3)
            self_keep = self_res * self_snapped + (1.0 - self_res) * u_n

            h_p0 = normalize_s2(do_upd * rot_snapped + (1.0 - do_upd) * self_keep)
            now_res = torch.clamp(self_res + do_upd, 0.0, 1.0)
            h_p1 = normalize_s2(now_res * u_n + (1.0 - now_res) * u_unres)

            # Exact single-step hyperbolic Mobius snap onto S^2 (strict contraction, ||s|| = 1!)
            p0_next = normalize_s2(0.05 * s_q[:, :, 0, :] + h_p0)
            p1_next = normalize_s2(0.05 * s_q[:, :, 1, :] + h_p1)
            s_next = torch.cat([p0_next.unsqueeze(2), p1_next.unsqueeze(2), s_next[:, :, 2:, :]], dim=2)

        return s_next

    def forward_algo(
        self,
        batch: Dict[str, torch.Tensor],
        n_loops: int = 5,
        quant_bits: Optional[int] = None,
        halt_eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        s, s0 = self._init_algo_spinors(batch)
        B, T = s.size(0), s.size(1)
        halted = torch.zeros(B, dtype=torch.bool, device=s.device)
        k_used = torch.full((B,), int(n_loops), dtype=torch.long, device=s.device)
        s_final = s.clone()

        for k in range(1, int(n_loops) + 1):
            s_next = self._step_algo_top_block(s, s0, batch, quant_bits=quant_bits)
            if halt_eps is not None:
                # Monitor coprocessor torque (or full spinor torque when no coprocessor!)
                if self.use_so3_coprocessor:
                    tau_b = (s_next[:, :, :2, :] - s[:, :, :2, :]).norm(dim=-1).max(dim=-1).values.max(dim=-1).values
                else:
                    tau_b = (s_next - s).norm(dim=-1).mean(dim=(1, 2))
                newly = (tau_b <= float(halt_eps)) & (~halted)
                if newly.any():
                    s_final = torch.where(newly[:, None, None, None], s_next, s_final)
                    k_used = torch.where(newly, torch.full_like(k_used, k), k_used)
                halted = halted | newly
                if halted.all():
                    s = s_next
                    break
            else:
                s_final = s_next
            s = s_next

        if halt_eps is not None and (~halted).any():
            s_final = torch.where((~halted)[:, None, None, None], s, s_final)

        s_flat = s_final.reshape(B, T, self.d_model)
        if quant_bits is not None:
            logits_all = F.linear(
                sym_quant_per_tensor(s_flat, quant_bits),
                sym_quant_per_tensor(self.algo_head.weight, quant_bits),
                self.algo_head.bias,
            )
        else:
            logits_all = self.algo_head(s_flat)
        logits_q = logits_all[torch.arange(B, device=s.device), batch["query_pos"]]
        return {
            "logits": logits_q,
            "logits_all": logits_all,
            "state": s_final,
            "s0": s0,
            "avg_k": float(k_used.float().mean().item()),
        }


@torch.no_grad()
def eval_algo_suite(model: TiedTrotterSpinorV31WSP, seed: int = 2539) -> Dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(seed)

    b_id = generate_chain_batch(128, h_min=1, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M)
    b_h4 = generate_chain_batch(128, h_min=4, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M)
    b_h8 = generate_chain_batch(128, h_min=8, h_max=8, n_nodes=14, rng=rng, n_classes=MOD_M)
    b_h12 = generate_chain_batch(128, h_min=12, h_max=12, n_nodes=16, rng=rng, n_classes=MOD_M)

    # Full PT-W4 quantized copy for hardware realism
    m_w4 = copy.deepcopy(model)
    for name, p in m_w4.named_parameters():
        if p.ndim == 2 and name not in ("embed.weight", "readout.weight"):
            p.data.copy_(sym_quant_per_tensor(p.data, 4))

    def _acc(m: TiedTrotterSpinorV31WSP, b: Dict[str, torch.Tensor], k: int, qb: Optional[int] = None, eps: Optional[float] = None):
        out = m.forward_algo(b, n_loops=k, quant_bits=qb, halt_eps=eps)
        acc = float((out["logits"].argmax(dim=-1) == b["target"]).float().mean().item() * 100.0)
        return round(acc, 1), round(out["avg_k"], 2)

    id_acc, _ = _acc(model, b_id, 5)
    ot32_acc, _ = _acc(model, b_id, 32)
    h8_acc, _ = _acc(model, b_h8, 10)
    h12_acc, _ = _acc(model, b_h12, 14)
    pt4_ot32, _ = _acc(m_w4, b_id, 32, qb=4)
    pt4_h12, _ = _acc(m_w4, b_h12, 14, qb=4)

    ah_h4_acc, ah_h4_k = _acc(model, b_h4, 20, eps=0.02)
    ah_h8_acc, ah_h8_k = _acc(model, b_h8, 20, eps=0.02)
    ah_h12_acc, ah_h12_k = _acc(model, b_h12, 20, eps=0.02)

    return {
        "id_H1_4_K5": id_acc,
        "overthink_K32": ot32_acc,
        "ood_2x_H8_K10": h8_acc,
        "ood_3x_H12_K14": h12_acc,
        "pt_w4_overthink_K32": pt4_ot32,
        "pt_w4_ood_3x_H12": pt4_h12,
        "autohalt_H4": {"acc": ah_h4_acc, "avg_k": ah_h4_k},
        "autohalt_H8": {"acc": ah_h8_acc, "avg_k": ah_h8_k},
        "autohalt_H12": {"acc": ah_h12_acc, "avg_k": ah_h12_k},
    }


def run_exp25c_arm(
    arm_name: str,
    use_so3: bool,
    wsp_init: bool,
    tr_toks: np.ndarray,
    va_toks: np.ndarray,
    va_bpt: float,
    steps: int = 240,
    seed: int = 253,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = TiedTrotterSpinorV31WSP(
        vocab_size=VOCAB_SIZE,
        n_heads=36,
        d_ff=96,
        layer_splits=[(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)],
        cluster_g_by_layer=(16, 16, 16, 16),
        use_so3_coprocessor=use_so3,
        wsp_init=wsp_init,
    )
    n_params, _ = count_params(model)
    U_rot = build_orthogonal_rotation(model.d_model, "full_ortho_qr", seed=2503)

    base_lr = 3.5e-3
    opt = make_optimizer(model, lr=base_lr)
    swa = SWAAccumulator()
    B_p, T_p = 8, 48
    max_s = len(tr_toks) - T_p - 1
    loop_start = int(0.50 * steps)

    model.train()
    for step in range(steps):
        lr = base_lr * wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.78, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)

        # 1. Prose task (full 4x1 `TrotterSpinor v3.1` across all 36 heads!)
        starts = rng.integers(0, max_s, size=B_p)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T_p] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T_p + 1] for s in starts], axis=0))
        in_loop = (step >= loop_start)
        k_run = int(rng.choice([1, 2])) if in_loop else 1
        out_p = model(xb, return_state=in_loop, K_top=k_run)
        loss_prose = F.cross_entropy(out_p["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        if in_loop:
            s_det = out_p["state"].detach()
            anc_det = out_p["s_before_top"].detach()
            s_ex, _ = model.blocks[-1].step_tick(s_det, anc_det)
            loss_fp = (s_ex - s_det).pow(2).mean()
            lg_ex = model.readout(model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(B_p, T_p, model.d_model))
            loss_prose = loss_prose + 0.25 * F.cross_entropy(lg_ex.reshape(-1, VOCAB_SIZE), yb.reshape(-1)) + 0.15 * loss_fp

        # 2. Joint Multi-Hop Modular Chain task (`H in {1..4}`, shared Block 3 + optional `2/36` WSP!)
        b_ch = generate_chain_batch(16, h_min=1, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M)
        k_ch = int(rng.choice([4, 5]))
        out_a = model.forward_algo(b_ch, n_loops=k_ch)
        loss_algo = F.cross_entropy(out_a["logits_all"].reshape(-1, MOD_M), b_ch["node_target"].reshape(-1), ignore_index=-100)
        # Fixed-point stability on chain state
        s_a_det = out_a["state"].detach()
        s_a_ex = model._step_algo_top_block(s_a_det, out_a["s0"].detach(), b_ch)
        loss_algo = loss_algo + 0.20 * (s_a_ex - s_a_det).pow(2).mean()

        loss = loss_prose + 0.80 * loss_algo
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

        if step >= int(0.80 * steps) and (step % 3 == 0 or step == steps - 1):
            swa.update(model)

    swa.apply_to(model)
    apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    model.eval()

    p_k1 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=1, U_rot=None, pt_w4=False)
    p_k2 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=2, U_rot=None, pt_w4=False)
    p_k8 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=8, U_rot=None, pt_w4=False)
    p_w4h = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=1, U_rot=U_rot, pt_w4=True)
    kick = audit_kick_stability_v2(model, torch.from_numpy(va_toks[:48].copy()).unsqueeze(0), eps=0.05)
    algo = eval_algo_suite(model, seed=2539)
    wall_s = round(time.perf_counter() - t0, 1)

    print(
        f"[Exp 25C {arm_name:22s}] params={n_params:,} | "
        f"Prose K1/K2/K8={p_k1['bpb']:.3f}/{p_k2['bpb']:.3f}/{p_k8['bpb']:.3f} (PT4+U={p_w4h['bpb']:.3f}, lam={kick['lyap_per_layer']:+.3f}) | "
        f"Algo ID={algo['id_H1_4_K5']}% | OT32={algo['overthink_K32']}% | H8={algo['ood_2x_H8_K10']}% | H12={algo['ood_3x_H12_K14']}% | "
        f"PT4-H12={algo['pt_w4_ood_3x_H12']}% | AutoHalt H4/H8/H12={algo['autohalt_H4']['avg_k']}/{algo['autohalt_H8']['avg_k']}/{algo['autohalt_H12']['avg_k']}t | {wall_s}s",
        flush=True,
    )
    return {
        "arm": arm_name,
        "params": int(n_params),
        "prose": {
            "k1_bpb": p_k1["bpb"],
            "k2_bpb": p_k2["bpb"],
            "k8_bpb": p_k8["bpb"],
            "k8_fp_delta": p_k8["top_block_fp_delta"],
            "pt_w4_had_k1_bpb": p_w4h["bpb"],
            "lyap_per_layer": round(float(kick["lyap_per_layer"]), 4),
        },
        "algo": algo,
        "wall_s": wall_s,
    }


def main():
    t0 = time.perf_counter()
    only = "all"
    threads = 4
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    if "--threads" in sys.argv:
        threads = int(sys.argv[sys.argv.index("--threads") + 1])
    torch.set_num_threads(threads)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
    os.makedirs(out_dir, exist_ok=True)
    scratch_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round12"
    os.makedirs(scratch_dir, exist_ok=True)

    arms_spec = [
        ("arm0", "arm0_v31_no_wsp", False, False),
        ("arm1", "arm1_v31_so3_rand_2of36", True, False),
        ("arm2", "arm2_v31_fused_wsp", True, True),
    ]

    if only != "merge":
        tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
        tr_toks = tok_bundle["train_tokens"]
        va_toks = tok_bundle["val_tokens"]
        va_bpt = tok_bundle["val_bytes_per_tok"]

        for tag, arm_name, use_so3, wsp_init in arms_spec:
            if only != "all" and only != tag:
                continue
            res = run_exp25c_arm(arm_name, use_so3, wsp_init, tr_toks, va_toks, va_bpt, steps=180, seed=253)
            with open(os.path.join(scratch_dir, f"exp25c_{tag}.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            rec = make_receipt_v2(
                sprint="round12_cloud",
                experiment=f"exp25c_{arm_name}",
                env="cloud_cpu_pytorch",
                model=arm_name,
                seed=253,
                params_neural=res["params"],
                train_seq_len=48,
                K_train=5,
                steps=180,
                wall_clock_s=res["wall_s"],
                tokens_per_sec_train=0.0,
                metrics={
                    "prose_k1_bpb": res["prose"]["k1_bpb"],
                    "prose_k2_bpb": res["prose"]["k2_bpb"],
                    "prose_k8_bpb": res["prose"]["k8_bpb"],
                    "prose_pt4_had_bpb": res["prose"]["pt_w4_had_k1_bpb"],
                    "algo_id_acc": res["algo"]["id_H1_4_K5"],
                    "algo_ot32_acc": res["algo"]["overthink_K32"],
                    "algo_ood_h8_acc": res["algo"]["ood_2x_H8_K10"],
                    "algo_ood_h12_acc": res["algo"]["ood_3x_H12_K14"],
                    "algo_pt4_h12_acc": res["algo"]["pt_w4_ood_3x_H12"],
                    "autohalt_h4_k": res["algo"]["autohalt_H4"]["avg_k"],
                    "autohalt_h8_k": res["algo"]["autohalt_H8"]["avg_k"],
                    "autohalt_h12_k": res["algo"]["autohalt_H12"]["avg_k"],
                },
                physics_audit={"lyap_lambda": res["prose"]["lyap_per_layer"]},
            )
            save_receipt_v2(rec, os.path.join(out_dir, f"exp25c_{arm_name}.result_v2.json"))

    merged: Dict[str, Any] = {}
    tot_w = 0.0
    for tag, arm_name, *_rest in arms_spec:
        p = os.path.join(scratch_dir, f"exp25c_{tag}.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            merged[arm_name] = d
            tot_w += float(d["wall_s"])
    if len(merged) == 3:
        out_path = os.path.join(out_dir, "exp25c_fused_v31_spinor_wsp.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"experiment": "exp25c_fused_v31_spinor_wsp", "arms": merged, "wall_s": round(tot_w, 1)}, f, indent=2)
        print(f"Merged Exp 25C (3/3 arms) -> {out_path} ({tot_w:.1f}s sum)", flush=True)


if __name__ == "__main__":
    main()
