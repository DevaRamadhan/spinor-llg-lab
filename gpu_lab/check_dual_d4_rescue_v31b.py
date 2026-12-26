"""
Round 12 Bonus 30-Second Read-Only Causal Check on `v3.1b`:
Directly tests our "Null-Space Quantization-Floor Law" prediction on `trotter_4x1_v31b_bpe_48m_agent_wsp_s42.pt`:
  - Uniform `PT-W4` (`6.7%` RegB 1x) vs Zero-LUT **Dual-Shell Conway-Sloane D_4** (`0.5x` inner shell = `0.25 * PT4_LSB`!)
    in BOTH `PT-DualD4 (W-only & W+A, 1-scalar!)` and `PC-DualD4 (W-only & W+PTk-A)`!
"""

from __future__ import annotations
from typing import Optional, Tuple
import argparse
import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
)
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    FastGPUDoubleHad32Transform,
    build_48m_v22_gpu,
    convert_v22_to_sm89_mode,
)
from gpu_lab.train_round12_48m_v31_local import eval_agent_batched_gpu  # noqa: E402


@torch.no_grad()
def make_dual_d4_model(
    base_model: nn.Module,
    w_mode: str = "per_tensor",
    a_mode: Optional[str] = None,
    quant_readout: bool = False,
) -> Tuple[nn.Module, list, float]:
    """Quantize every body nn.Linear (and optional DoubleHad32 readout) using exact Zero-LUT Dual-Shell D_4 (`4.00 b/w`)."""
    qm = copy.deepcopy(base_model).eval()
    hooks = []
    fine_fracs = []
    dev = next(qm.parameters()).device
    for name, mod in qm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if name == "readout":
            if not quant_readout:
                continue
            rot = FastGPUDoubleHad32Transform(mod.in_features, seed=2301).to(dev)
            w_rot = rot(mod.weight.detach().float())
            wq_rot, ff = quantize_dual_shell_d4_tensor(w_rot, mode=w_mode, qmax=7.0)
            fine_fracs.append(ff)
            # Rotate back (exact U^T U = I) or fold in via pre-hook if a_mode is set
            if a_mode is None:
                # Apply inverse orthogonal rotation U^T = U1^T U2^T? Simpler: pre-hook rotates x -> U x, weight stays wq_rot!
                mod.weight = nn.Parameter(wq_rot.to(mod.weight.dtype), requires_grad=False)
                hooks.append(mod.register_forward_pre_hook(lambda _m, inp, r=rot: (r(inp[0].float()).to(inp[0].dtype),) + inp[1:]))
            else:
                mod.weight = nn.Parameter(wq_rot.to(mod.weight.dtype), requires_grad=False)
                def _ro_hk(_m, inp, r=rot, am=a_mode):
                    xr = r(inp[0].float())
                    xq, _ = quantize_dual_shell_d4_tensor(xr, mode=am, qmax=7.0)
                    return (xq.to(inp[0].dtype),) + inp[1:]
                hooks.append(mod.register_forward_pre_hook(_ro_hk))
            continue

        wq, ff = quantize_dual_shell_d4_tensor(mod.weight.detach().float(), mode=w_mode, qmax=7.0)
        fine_fracs.append(ff)
        mod.weight = nn.Parameter(wq.to(mod.weight.dtype), requires_grad=False)
        if a_mode is not None:
            def _a_hk(_m, inp, am=a_mode):
                xq, _ = quantize_dual_shell_d4_tensor(inp[0].float(), mode=am, qmax=7.0)
                return (xq.to(inp[0].dtype),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_a_hk))
    return qm, hooks, round(100.0 * float(np.mean(fine_fracs)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31b_bpe_48m_agent_wsp_s42.pt"))
    ap.add_argument("--out-json", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "check_dual_d4_rescue_v31b.json"))
    ap.add_argument("--n-episodes", type=int, default=15)
    ap.add_argument("--eval-oov", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    tok_ad = CleanRoomTokenizerAdapter(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    train_pref, test_pref = tok_ad.build_disjoint_pools()
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    rng = np.random.default_rng(12901)  # EXACT same 15 RegB 1x episodes as `audit_v31b_pt4_microscope.py`!
    eps = [sample_round11_tool_episode(tok_ad, train_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng, 1, 1, forced_type=fams[i % 5]) for i in range(args.n_episodes)]
    eps_oov = (
        [sample_round11_tool_episode(tok_ad, test_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng, 1, 1, forced_type=fams[i % 5]) for i in range(args.n_episodes)]
        if args.eval_oov else None
    )

    m, _, _ = build_48m_v22_gpu(args.ckpt)
    m = m.to(dev).eval().set_exec_mode("wy_ieee", fuse_dm=True)

    res = {}
    res["bf16_ref"] = eval_agent_batched_gpu(m, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    if eps_oov is not None:
        res["bf16_ref_oov"] = eval_agent_batched_gpu(m, tok_ad, eps_oov, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]

    q_u4 = convert_v22_to_sm89_mode(m, "int4_pt", "same", use_double_had32_readout=True).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    res["uniform_full_pt4_dh32"] = eval_agent_batched_gpu(q_u4, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    if eps_oov is not None:
        res["uniform_full_pt4_dh32_oov"] = eval_agent_batched_gpu(q_u4, tok_ad, eps_oov, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    del q_u4

    q_pc = convert_v22_to_sm89_mode(m, "int4_pc_ptk", "bf16", use_double_had32_readout=False).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    res["t5e_pc4_bf16_ro"] = eval_agent_batched_gpu(q_pc, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    if eps_oov is not None:
        res["t5e_pc4_bf16_ro_oov"] = eval_agent_batched_gpu(q_pc, tok_ad, eps_oov, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    del q_pc

    for lbl, wm, am, qro in [
        ("dual_d4_pt_w_only_bf16_ro", "per_tensor", None, False),
        ("dual_d4_pt_w_only_plus_d4_dh32_ro", "per_tensor", None, True),
        ("dual_d4_pt_wa_plus_d4_dh32_ro", "per_tensor", "per_tensor", True),
        ("dual_d4_pc_w_only_bf16_ro", "per_out_channel", None, False),
        ("dual_d4_pc_w_plus_d4_dh32_ro", "per_out_channel", None, True),
    ]:
        qm, hks, ff = make_dual_d4_model(m, w_mode=wm, a_mode=am, quant_readout=qro)
        try:
            acc = eval_agent_batched_gpu(qm, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
            acc_oov = eval_agent_batched_gpu(qm, tok_ad, eps_oov, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"] if eps_oov is not None else None
        finally:
            for h in hks:
                h.remove()
            del qm
            torch.cuda.empty_cache()
        entry = {"regB_1x_acc_pct": acc, "inner_fine_shell_pct": ff}
        if acc_oov is not None:
            entry["regA_oov_1x_acc_pct"] = acc_oov
        res[lbl] = entry
        print(f"  [{lbl:36s}] RegB 1x = {acc:5.1f}%" + (f" | OOV 1x = {acc_oov:5.1f}%" if acc_oov is not None else "") + f" (fine_shell={ff}%)", flush=True)

    out = {
        "experiment": f"dual_shell_d4_rescue_check_{os.path.basename(args.ckpt)}",
        "ckpt": os.path.basename(args.ckpt),
        "n_episodes": args.n_episodes,
        "results": res,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
