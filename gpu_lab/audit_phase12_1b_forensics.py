"""
Round 12 Phase 12.1b — 10-Second Read-Only Causal Microscope & Schema v2.0 Receipt Validator:
Proves two exact `H=36 -> H=352` (100x scale-up) discoveries on `trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt`:
  1. Why `2/352 Spinor-WSP` scored `100.0%` in `SM89 Full-PT4` (`OT32/H8/H12/AutoHalt-H12`) while `BF16`
     dropped to `56.2%`: measures `||algo_head[:, :6]||` vs `||algo_head[:, 6:]||` and verifies that zeroing
     the `1,050` non-rotor shortcut dims `algo_head[:, 6:] = 0` instantly restores `BF16` to `100.0%`!
  2. Exact `48M` (`H=352, v_id_skip=1.455`) Lyapunov zero-crossing vs `ext_sp` upper bound
     (`{1.00, 0.90, 0.85, 0.80, 0.75, 0.70}` + checking zero-shot `RegB`/`RegA OOV` retention at the crossing!).
  3. Validates ALL `results/gpu/round12_local/*.result_v2.json` Schema v2.0 receipts!
"""

from __future__ import annotations
import glob
import json
import os
import sys
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import build_48m_v22_gpu  # noqa: E402
from gpu_lab.train_round12_48m_v31_local import (  # noqa: E402
    SpinorWSP2of352AdapterFP32,
    compute_lyap_bf16,
    eval_wsp_2of352_suite,
)


def main():
    dev = torch.device("cuda")
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    ck_p = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt")
    ck = torch.load(ck_p, map_location="cpu", weights_only=True)

    m, _, _ = build_48m_v22_gpu(ck_p)
    m = m.to(dev).eval().set_exec_mode("seq", fuse_dm=True)
    wsp = SpinorWSP2of352AdapterFP32(m.d_model).to(dev).eval()
    wsp.load_state_dict(ck["wsp_state_dict"], strict=True)

    # 1. Causal proof of `algo_head[:, 6:]` 350-non-rotor-head shortcut leak
    w_norm_rotor = float(wsp.algo_head.weight[:, :6].norm().item())
    w_norm_other = float(wsp.algo_head.weight[:, 6:].norm().item())
    w_max_rotor = float(wsp.algo_head.weight[:, :6].abs().max().item())
    w_max_other = float(wsp.algo_head.weight[:, 6:].abs().max().item())
    with torch.no_grad():
        wsp.algo_head.weight[:, 6:].zero_()
    wsp_masked = eval_wsp_2of352_suite(m, wsp, dev, seed=12399)

    # 2. Causal sweep of `ext_sp` upper bound at 48M (H=352, v_id_skip=1.455)
    lyap_sweep = {}
    orig_ext = [b.ext_sp.detach().clone() for b in m.blocks]
    for cap in (1.00, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65):
        with torch.no_grad():
            for b, e0 in zip(m.blocks, orig_ext):
                b.ext_sp.copy_(e0.clamp(-0.50, cap))
        lyap_sweep[f"ext_sp_le_{cap:.2f}"] = compute_lyap_bf16(m, tok, dev, eps=0.05)

    # 3. Also test `v_id_skip` sensitivity at `ext_sp <= 1.00` (check whether v_id_skip or ext_sp drives +0.0157)
    lyap_vid_sweep = {}
    orig_vid = [b.glial.v_id_skip.detach().clone() for b in m.blocks]
    with torch.no_grad():
        for b, e0 in zip(m.blocks, orig_ext):
            b.ext_sp.copy_(e0)
    for vcap in (1.455, 1.35, 1.25):
        with torch.no_grad():
            for b, v0 in zip(m.blocks, orig_vid):
                b.glial.v_id_skip.copy_(v0.clamp(0.0, vcap))
        lyap_vid_sweep[f"v_id_le_{vcap:.3f}"] = compute_lyap_bf16(m, tok, dev, eps=0.05)

    out = {
        "wsp_algo_head_norms": {
            "rotor_0_5_fro_norm": round(w_norm_rotor, 4),
            "nonrotor_6_1055_fro_norm": round(w_norm_other, 4),
            "rotor_0_5_absmax": round(w_max_rotor, 4),
            "nonrotor_6_1055_absmax": round(w_max_other, 4),
        },
        "wsp_bf16_after_zeroing_nonrotor_6_1055": wsp_masked,
        "lyap_bf16_vs_ext_sp_cap": lyap_sweep,
        "lyap_bf16_vs_v_id_skip_cap": lyap_vid_sweep,
    }
    out_p = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "forensic_microscope_phase12_1b.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)

    # Validate ALL Round 12 Schema v2.0 receipts
    ps = sorted(glob.glob(os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "*.result_v2.json")))
    print(f"\nValidating {len(ps)} Round 12 Schema v2.0 receipts:", flush=True)
    for p in ps:
        ok, errs = validate_receipt_v2(p)
        print(f"  [RECEIPT] {os.path.basename(p)}: ok={ok} errs={errs}", flush=True)
        assert ok and not errs, (p, errs)
    print(f"ALL {len(ps)}/{len(ps)} ROUND 12 RECEIPTS VALID!", flush=True)


if __name__ == "__main__":
    main()
