"""
Round 12 `v3.1b` 4-Bit Anomaly Microscope (~5s):
Pinpoints why `v3.1b` achieved `100%` BF16 RegB/Path2b, `98.9%` BF16 OOV, `100%` BF16+PT4 WSP,
`lyap_bf16 = -0.0135`, `0/4` SelfDiag, AND `-0.102 bpb` BETTER `WikiR6 PT4` (`1.5815` vs `1.6832`),
while `RegB` in 1-scalar `Full-PT4` dropped to `10%`!
Compares per-layer weight `S_W`, special-token (`0..15`) readout row norms, and layer-skip ablation
(`skip_readout`, `skip_b0..b3`) across `v3.1b` vs `v3.1` vs Round 11 `agent_s42`!
"""

from __future__ import annotations
import glob
import json
import os
import sys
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
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    FastGPUDoubleHad32Transform,
    build_48m_v22_gpu,
    convert_v22_to_sm89_mode,
)
from gpu_lab.train_round12_48m_v31_local import eval_agent_batched_gpu  # noqa: E402
import numpy as np


def inspect_ckpt_geometry(path: str, dev: torch.device):
    m, _, _ = build_48m_v22_gpu(path)
    m = m.to(dev).eval()
    W_emb = m.embed.weight.detach().float()
    rot = FastGPUDoubleHad32Transform(W_emb.shape[1], seed=2301).to(dev)
    W_rot = rot(W_emb)

    # Compare special tokens (0..15) vs regular vocab tokens (16..8191)
    sp_norm = float(W_emb[:16].norm(dim=-1).mean().item())
    reg_norm = float(W_emb[16:].norm(dim=-1).mean().item())
    sp_absmax = float(W_rot[:16].abs().max().item())
    all_absmax = float(W_rot.abs().max().item())
    qstep_pt4 = all_absmax / 7.0

    # Find top 5 largest weight peak-to-RMS (S_W) across all 35 linears
    sw_list = []
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Linear) and name != "readout":
            w = mod.weight.detach().float()
            rms = float(w.pow(2).mean().sqrt().item()) + 1e-12
            sw = float(w.abs().max().item()) / rms
            sw_list.append((sw, float(w.abs().max().item()), name))
    sw_list.sort(reverse=True)
    return m, {
        "special_0_15_row_norm": round(sp_norm, 4),
        "regular_16_8191_row_norm": round(reg_norm, 4),
        "special_to_regular_ratio": round(sp_norm / max(reg_norm, 1e-8), 4),
        "rot_special_absmax": round(sp_absmax, 4),
        "rot_all_absmax": round(all_absmax, 4),
        "pt4_readout_lsb": round(qstep_pt4, 4),
        "tau_out": round(float(m.tau_out.item()), 4),
        "top5_body_S_W": [{"layer": nm, "S_W": round(sw, 2), "absmax": round(am, 4)} for sw, am, nm in sw_list[:5]],
    }


def main():
    dev = torch.device("cuda")
    tok_ad = CleanRoomTokenizerAdapter(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    train_pref, _ = tok_ad.build_disjoint_pools()
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    rng = np.random.default_rng(12901)
    eps = [sample_round11_tool_episode(tok_ad, train_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng, 1, 1, forced_type=fams[i % 5]) for i in range(15)]

    ckpts = {
        "r11_agent_s42": os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_agent_s42.pt"),
        "r12_v31": os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt"),
        "r12_v31b": os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31b_bpe_48m_agent_wsp_s42.pt"),
    }
    geom = {}
    m_v31b = None
    for k, p in ckpts.items():
        m, info = inspect_ckpt_geometry(p, dev)
        geom[k] = info
        if k == "r12_v31b":
            m_v31b = m
        else:
            del m

    # Causal layer-ablation on `v3.1b` in SM89 4-bit!
    abl = {}
    # (a) Full-PT4 + DH32 (both body + readout in PT4)
    q_full = convert_v22_to_sm89_mode(m_v31b, "int4_pt", "same", use_double_had32_readout=True).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    abl["full_pt4_dh32"] = eval_agent_batched_gpu(q_full, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    del q_full
    # (b) T5E-PT4 (body PT4, readout BF16 — isolates whether readout or body broke!)
    q_t5e_pt = convert_v22_to_sm89_mode(m_v31b, "int4_pt", "bf16", use_double_had32_readout=False).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    abl["t5e_pt4_bf16_readout"] = eval_agent_batched_gpu(q_t5e_pt, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    del q_t5e_pt
    # (c) T5E-PC4 (body PC/PTk-W4, readout BF16)
    q_t5e_pc = convert_v22_to_sm89_mode(m_v31b, "int4_pc_ptk", "bf16", use_double_had32_readout=False).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    abl["t5e_pc4_bf16_readout"] = eval_agent_batched_gpu(q_t5e_pc, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    del q_t5e_pc
    # (d) Body BF16, Readout PT4+DH32 ONLY!
    q_ro = convert_v22_to_sm89_mode(m_v31b, "int4_pt", "same", use_double_had32_readout=True).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    # Restore body blocks to BF16 while keeping readout in PT4+DH32
    m_tmp = m_v31b
    orig_ro = m_tmp.readout
    m_tmp.readout = q_ro.readout
    abl["bf16_body_pt4_dh32_readout_only"] = eval_agent_batched_gpu(m_tmp, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    m_tmp.readout = orig_ro
    del q_ro

    # (e) Per-channel W4 readout + PT4 body (`PC-W4+DH32` readout!)
    q_pc_all = convert_v22_to_sm89_mode(m_v31b, "int4_pc_ptk", "same", use_double_had32_readout=True).to(dev).set_exec_mode("wy_ieee", fuse_dm=True)
    abl["full_pc4_dh32"] = eval_agent_batched_gpu(q_pc_all, tok_ad, eps, _FALLBACK_PROSE_SENTS, 1, 1, dev, K_max=1)["acc_pct"]
    del q_pc_all

    # Compare ΔW magnitude vs INT4 quantization LSB relative to `base_s42.pt`!
    base_p = os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_base_s42.pt")
    m_base, _, _ = build_48m_v22_gpu(base_p)
    base_sd = {k: v.detach().float() for k, v in m_base.state_dict().items() if v.ndim == 2 and k != "readout.weight"}
    del m_base

    delta_vs_lsb = {}
    for k, p in ckpts.items():
        m_c, _, _ = build_48m_v22_gpu(p)
        ratios, rel_fro, sub_lsb_fracs = [], [], []
        for nm, w0 in base_sd.items():
            if nm == "embed.weight":
                continue
            w1 = m_c.state_dict()[nm].detach().float()
            dw = (w1 - w0).abs()
            lsb = float(w1.abs().max().item()) / 7.0
            ratios.append(float(dw.mean().item()) / max(lsb, 1e-8))
            rel_fro.append(float(dw.norm().item()) / max(float(w0.norm().item()), 1e-8))
            sub_lsb_fracs.append(float((dw < 0.5 * lsb).float().mean().item()))
        delta_vs_lsb[k] = {
            "mean_dw_over_pt4_lsb": round(float(np.mean(ratios)), 4),
            "mean_rel_fro_dw_over_w0": round(float(np.mean(rel_fro)), 4),
            "frac_dw_below_half_pt4_lsb_pct": round(100.0 * float(np.mean(sub_lsb_fracs)), 2),
        }
        del m_c

    out = {
        "geometry_comparison": geom,
        "delta_w_vs_pt4_lsb_from_base": delta_vs_lsb,
        "v31b_4bit_causal_ablation_regB_pct": abl,
    }
    out_p = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "forensic_microscope_v31b_pt4.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)

    ps = sorted(glob.glob(os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "*.result_v2.json")))
    print(f"\nValidating {len(ps)} Round 12 Schema v2.0 receipts:", flush=True)
    for p in ps:
        ok, errs = validate_receipt_v2(p)
        print(f"  [RECEIPT] {os.path.basename(p)}: ok={ok} errs={errs}", flush=True)
        assert ok and not errs, (p, errs)
    print(f"ALL {len(ps)}/{len(ps)} ROUND 12 RECEIPTS VALID!", flush=True)


if __name__ == "__main__":
    main()
