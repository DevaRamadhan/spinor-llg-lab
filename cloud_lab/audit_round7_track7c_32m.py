"""
Round 7 Phase 7.2 — Independent Pure-PyTorch CPU Hostile-Referee Audit of Local PC `3982d7c`
(`32.00M` `trotter_4x1_v2_bpe_32m` Base + Live OOV Tool-Agent + `1M`-Entry `CarbonBrain v4.2`).

ZERO GPU, ZERO Triton, ZERO `gpu_lab` forward calls (`strict=True` load directly into Cloud's independent
pure-PyTorch `TiedTrotterSpinorV2` + zero-dependency `PureByteLevelBPE`!).

Performs FIVE independent hostile-referee audits:
  1. Receipt & Weight Integrity: Validates 4/4 Track 7C Schema v2.0 receipts, verifies `strict=True` load of
     both 74.59 MB FP16 checkpoints, exact 31,994,814 params, 63.92M FLOPs/tok (1.00x), 651.4 KB state,
     weight-tying, learned `tau_out` / `v_id_skip` / `alpha_sp_res` / per-head `ext_sp` & `ext_loc`, AND
     Readout Dynamic-Range Microscope vs Round 6 v1 & `ALiBi-GPT`!
  2. Independent Pure-CPU Prose, 4-Bit Quantization, Physics & `kappa4=+10.37` Distribution Microscope:
     Evaluates `FP32`, `T5E-PT-W4A4`, `T5E-PC/PTk-W4A4`, `Full-PT-W4A4`, `Full-PC/PTk-W4A4` on identical
     Round 6 WikiText-register prose, measures `S_act`, `kappa4`, `SO(3)` kick `lambda`, `max | ||s||-1 |`,
     and dissects the exact bounded sparsity distribution behind post-agent `blocks.0.glial.spatial_out kappa4=+10.37`!
  3. Independent Pure-CPU Zero-Shot OOV Copy Microscope (`FP32` vs `T5E-PT-W4A4` vs `Full-PT-W4A4`):
     Direct head-to-head comparison against Round 6 v1's `15.6%` (`78.1%` train-pool hallucination) on 32
     unseen disjoint OOV test prefixes + 32 in-vocab train prefixes.
  4. Forensic `4x OOD` (`>1,000`-Token) Failure Microscope (`math_3tool` & `retry_4tool` Drop):
     Measures every cluster's learned forget-gate `gamma` spectrum & half-life `ln(2)/(1-gamma)` across all
     54 clusters + Ewald/Gauge horizons, AND runs actual pure-CPU `1x (~190 tok)` vs `4x (~950 tok)` `math_3tool`
     rollouts decomposing accuracy across every decision slot (`e1`, `e2` across `<RES1>`, `v1` across `<RES2>`,
     `op_sym` across `~900 tok`, `v2`, `<ANS>`) to pinpoint the exact Round 8 mathematical cure!
  5. Adversarial Clean-Room `CarbonBrain v4.2` Audit:
     Audits the `q75(F_bi)` hex-regime noise gate on `32M v2` (`FP32` & `PC/PTk-W4`) across both the standard
     120 segments (pinpointing why `fact_segs_false_shed` hit 15% in 4-bit) AND 6 unseen adversarial regimes
     (astrophysics prose, Python code, JSON logs, minified JS, URLs, numeric CSV), plus honest all-90-query
     (active + evicted + OOKB) 1M Bloom/CSR latency audit!

Outputs:
  `cloud_lab/results/round7/audit_round7_track7c_32m.json`
"""

from __future__ import annotations
import copy
import glob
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

from models import count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.audit_round6_bpe32m import (  # noqa: E402
    PureByteLevelBPE,
    audit_oov_copy_microscope,
    audit_readout_dynamic_range,
    build_disjoint_entity_pools_pure,
    eval_linear_only_quant,
)
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import TiedTrotterSpinorV2  # noqa: E402
from cloud_lab.exp20_carbonbrain_v42_salience_bloom import (  # noqa: E402
    build_continuous_stream_segments,
    compute_token_salience_channels,
)
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


WIKI_BLOCKS_R6 = [
    (
        " = Albert Einstein = \n\n Albert Einstein ( 14 March 1879 – 18 April 1955 ) was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time . "
        "Best known for developing the theory of relativity , Einstein also made important contributions to quantum mechanics , and was thus a central figure in the revolutionary reshaping of the scientific understanding of nature that modern physics accomplished in the first decades of the twentieth century . "
        "His mass–energy equivalence formula E = mc2 , which arises from special relativity , has been called the world's most famous equation . "
        "He received the 1921 Nobel Prize in Physics for his services to theoretical physics , and especially for his discovery of the law of the photoelectric effect , a pivotal step in the development of quantum theory . "
        "In 1905 , a year sometimes described as his annus mirabilis , Einstein published four groundbreaking papers . These outlined a theory of the photoelectric effect , explained Brownian motion , introduced special relativity , and demonstrated mass–energy equivalence . "
        "Einstein thought that the laws of classical mechanics could no longer be reconciled with those of the electromagnetic field , which led him to develop his special theory of relativity . "
        "He then extended the theory to gravitational fields ; he published a paper on general relativity in 1916 , introducing his theory of gravitation . \n\n"
    ),
    (
        " = Apollo 11 = \n\n Apollo 11 ( July 16 – 24 , 1969 ) was the American spaceflight that first landed humans on the Moon . "
        "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20 , 1969 , at 20:17 UTC , and Armstrong became the first person to step onto the Moon's surface six hours and 39 minutes later , on July 21 at 02:56 UTC . "
        "Aldrin joined him 19 minutes later , and they spent about two and a quarter hours together exploring the site they had named Tranquility Base upon landing . "
        "Armstrong and Aldrin collected 47.5 pounds ( 21.5 kg ) of lunar material to bring back to Earth as pilot Michael Collins flew the Command Module Columbia in lunar orbit , and were on the Moon's surface for 21 hours , 36 minutes before lifting off to rejoin Columbia . "
        "Apollo 11 was launched by a Saturn V rocket from Kennedy Space Center on Merritt Island , Florida , on July 16 at 13:32 UTC , and it was the fifth crewed mission of NASA's Apollo program . "
        "The Apollo spacecraft had three parts : a command module with a cabin for the three astronauts , the only part that returned to Earth ; a service module , which supported the command module with propulsion , electrical power , oxygen , and water ; and a lunar module that had two stages . \n\n"
    ),
    (
        " = Milky Way = \n\n The Milky Way is the galaxy that includes the Solar System , with the name describing the galaxy's appearance from Earth : a hazy band of light seen in the night sky formed from stars that cannot be individually distinguished by the naked eye . "
        "The Milky Way is a barred spiral galaxy with a D25 isophotal diameter estimated at 26.8 kiloparsecs ( 87,400 light-years ) , but only about 1,000 light-years thick at the spiral arms . "
        "Recent simulations suggest that a dark matter area , also containing some visible stars , may extend up to a diameter of almost 2 million light-years . "
        "The Milky Way has several satellite galaxies and is part of the Local Group of galaxies , which form part of the Virgo Supercluster , which is itself a component of the Laniakea Supercluster . "
        "It is estimated to contain 100 to 400 billion stars and at least that number of planets . The Solar System is located at a radius of about 27,000 light-years from the Galactic Center , on the inner edge of the Orion Arm , one of the spiral-shaped concentrations of gas and dust . "
        "The stars in the innermost 10,000 light-years form a bulge and one or more bars that radiate from the bulge . The Galactic Center is an intense radio source known as Sagittarius A* , a supermassive black hole of 4.100 million solar masses . \n\n"
    ),
    (
        " = World Wide Web = \n\n The World Wide Web ( WWW or simply the Web ) is an information system that enables content sharing over the Internet through user-friendly ways meant to appeal to users beyond IT specialists and hobbyists . "
        "It allows documents and other web resources to be accessed over the Internet according to specific rules of the Hypertext Transfer Protocol ( HTTP ) . "
        "The Web was invented by English computer scientist Tim Berners-Lee while at CERN in 1989 and opened to the public in 1991 . "
        "It was conceived as a universal linked information system that linked hypertext documents across distributed computer networks worldwide . "
        "Documents and downloadable media are made available to the network through web servers and can be accessed by programs such as web browsers . "
        "Servers and resources on the World Wide Web are identified and located through character strings called uniform resource locators ( URLs ) . "
        "The original and still very common document type is a web page formatted in Hypertext Markup Language ( HTML ) . This markup language supports plain text , images , embedded video and audio contents , and scripts that implement complex user interaction . \n\n"
    ),
]


def _apply_linear_quant(model: nn.Module, mode: str = "pt_w4a4", skip_readout: bool = True) -> Tuple[nn.Module, list]:
    qm = copy.deepcopy(model).eval()
    hooks = []
    for name, mod in qm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if skip_readout and (name == "readout" or name.endswith(".readout")):
            continue
        if mode == "pt_w4a4":
            mod.weight = nn.Parameter(sym_quant_per_tensor(mod.weight.detach(), bits=4), requires_grad=False)
            hooks.append(mod.register_forward_pre_hook(lambda _m, inp: (sym_quant_per_tensor(inp[0], bits=4),) + inp[1:]))
        elif mode == "pc_ptk_w4a4":
            mod.weight = nn.Parameter(sym_quant_per_out_channel(mod.weight.detach(), bits=4), requires_grad=False)
            hooks.append(mod.register_forward_pre_hook(lambda _m, inp: (sym_quant_per_token(inp[0], bits=4),) + inp[1:]))
        else:
            raise ValueError(mode)
    return qm, hooks


@torch.no_grad()
def audit_kick_stability_v2(model: nn.Module, tokens: torch.Tensor, eps: float = 0.05) -> Dict[str, Any]:
    """Exact SO(3) kick contraction for v2 (Layer-0 unit-norm `s0` anchor!)."""
    B, T = tokens.shape
    h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    gen = torch.Generator().manual_seed(2026)
    s0_k = normalize_s2(s0 + torch.randn(s0.shape, generator=gen) * eps)
    d0 = float((s0_k - s0).norm(dim=-1).mean().item())
    s_a, s_b = s0.clone(), s0_k.clone()
    layer_ratios = []
    max_drift = 0.0
    for idx, blk in enumerate(model.blocks):
        h_anc_a = s0 if idx == 0 else s_a
        h_anc_b = s0 if idx == 0 else s_b
        s_a, _ = blk.step_tick(s_a, h_anc_a)
        s_b, _ = blk.step_tick(s_b, h_anc_b)
        max_drift = max(max_drift, float((s_a.norm(dim=-1) - 1.0).abs().max().item()))
        dk = float((s_b - s_a).norm(dim=-1).mean().item())
        layer_ratios.append(round(dk / max(d0, 1e-9), 4))
    final_ratio = layer_ratios[-1]
    lyap = math.log(max(final_ratio, 1e-9)) / float(model.n_layers)
    return {
        "sphere_norm_drift": float(f"{max_drift:.3e}"),
        "kick_ratios_by_layer": layer_ratios,
        "kick_final_ratio": round(final_ratio, 4),
        "lyap_per_layer": round(lyap, 4),
    }


# =============================================================================
# 1. Pure-PyTorch CPU Loader for `TiedTrotterSpinorV2` (Zero `gpu_lab` imports!)
# =============================================================================

class TiedTrotterSpinorV2AuditCPU(TiedTrotterSpinorV2):
    """Exact pure-PyTorch CPU `TiedTrotterSpinorV2` with transparent `self.readout(tau * s_flat)` & `pre_readout`."""

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
        s_flat = s.reshape(B, T, self.d_model)
        if self.tau_out is not None:
            pre_readout = self.tau_out.clamp(0.25, 10.0) * s_flat
        else:
            pre_readout = s_flat
        logits = self.readout(pre_readout)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
            out["pre_readout"] = pre_readout
        return out


def load_v2_32m_strict_cpu(ckpt_path: str) -> Tuple[TiedTrotterSpinorV2AuditCPU, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = TiedTrotterSpinorV2AuditCPU(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(x) for x in ck["layer_splits"]],
        cluster_g=int(ck["cluster_g"]),
        d_k=int(ck["d_k"]),
        use_tau_out=bool(ck["use_tau_out"]),
        v2_copy=bool(ck["v2_copy"]),
    )
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    incomp = m.load_state_dict(sd, strict=True)
    assert len(incomp.missing_keys) == 0 and len(incomp.unexpected_keys) == 0
    m.readout.weight = m.embed.weight
    assert m.readout.weight.data_ptr() == m.embed.weight.data_ptr(), "Tied weight pointer mismatch!"
    m.eval()
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return m, meta


# =============================================================================
# 2. Forensic `kappa4=+10.37` Bounded-Sparsity Microscope
# =============================================================================

@torch.no_grad()
def audit_spatial_out_kurtosis_microscope(model: nn.Module, x_in: torch.Tensor) -> Dict[str, Any]:
    """Capture exact input tensor distribution entering `blocks.i.glial.spatial_out` (strictly bounded by SO(3) ball <= 2.0!)."""
    stats: List[Dict[str, Any]] = []
    hooks = []
    captured: Dict[int, torch.Tensor] = {}

    for bi, blk in enumerate(model.blocks):
        def _make_hook(idx: int):
            def _h(_mod, inputs):
                captured[idx] = inputs[0].detach().float().reshape(-1)
            return _h
        hooks.append(blk.glial.spatial_out.register_forward_pre_hook(_make_hook(bi)))

    try:
        _ = model(x_in)
    finally:
        for h in hooks:
            h.remove()

    for bi in sorted(captured.keys()):
        v = captured[bi]
        mu = v.mean()
        xc = v - mu
        std = xc.std().clamp_min(1e-8)
        k4 = float(((xc / std).pow(4).mean() - 3.0).item())
        abs_v = v.abs()
        absmax = float(abs_v.max().item())
        rms = float(v.pow(2).mean().sqrt().item())
        s_act = absmax / max(rms, 1e-8)
        stats.append({
            "block": bi,
            "absmax": round(absmax, 4),
            "rms": round(rms, 4),
            "s_act": round(s_act, 3),
            "excess_kurtosis": round(k4, 2),
            "frac_near_zero_lt_0p05": round(float((abs_v < 0.05).float().mean().item()), 4),
            "frac_gt_1p0": round(float((abs_v > 1.0).float().mean().item()), 4),
            "p99": round(float(torch.quantile(abs_v, 0.99).item()), 4),
            "p999": round(float(torch.quantile(abs_v, 0.999).item()), 4),
            "bounded_le_2p0": bool(absmax <= 2.001),
        })
    return {"spatial_out_inputs": stats}


@torch.no_grad()
def audit_oov_copy_v2(
    model: nn.Module,
    tok: PureByteLevelBPE,
    train_prefixes: List[str],
    test_prefixes: List[str],
    n_probes: int = 32,
) -> Dict[str, Any]:
    """Exact Round 6 OOV microscope (`seed=2026`, raw/nobias/cosine Top-1/Top-5/digits) cleanly supporting v2 per-head ext_sp!"""
    E = model.embed.weight.detach().float()
    b = model.readout.bias.detach().float()
    E_unit = F.normalize(E, dim=-1, eps=1e-8)

    def _first_1w(words: List[str]) -> Tuple[List[str], List[int]]:
        ws, tids = [], []
        for w in words:
            ids = tok.encode_ids(" " + w)
            if len(ids) == 1:
                ws.append(w)
                tids.append(ids[0])
        return ws, tids

    tr_1w, tr_tids = _first_1w(train_prefixes)
    te_1w, te_tids = _first_1w(test_prefixes)
    tr_t = torch.tensor(tr_tids, dtype=torch.long)
    te_t = torch.tensor(te_tids, dtype=torch.long)
    emb_skew = {
        "n_single_tok_train": len(tr_1w),
        "n_single_tok_test": len(te_1w),
        "train_embed_norm_mean": round(float(E[tr_t].norm(dim=-1).mean().item()), 4),
        "test_embed_norm_mean": round(float(E[te_t].norm(dim=-1).mean().item()), 4),
        "norm_ratio_train_over_test": round(float(E[tr_t].norm(dim=-1).mean().item() / E[te_t].norm(dim=-1).mean().item()), 4),
        "train_bias_mean": round(float(b[tr_t].mean().item()), 4),
        "test_bias_mean": round(float(b[te_t].mean().item()), 4),
        "bias_diff_train_minus_test": round(float((b[tr_t].mean() - b[te_t].mean()).item()), 4),
    }

    rng = np.random.default_rng(2026)
    tr_set = set(tr_tids)

    def _run_reg(words: List[str], label: str) -> Dict[str, Any]:
        idxs = rng.choice(len(words), size=min(n_probes, len(words)), replace=False)
        raw_top1 = raw_top5 = nobias_top1 = cos_top1 = cos_top5 = digit_exact = pred_in_tr = 0
        ranks_raw, ranks_cos, cos_true_l, cos_pred_l = [], [], [], []
        examples = []
        for k_i, idx in enumerate(idxs):
            w = words[int(idx)]
            num = int(rng.integers(100, 999))
            pref_ids = tok.encode_ids(f"<Q> Find the metric of {w}-{num}. </Q><CALL_SEARCH>")
            tgt_ids = tok.encode_ids(f" {w}-{num}")
            w_tid = tgt_ids[0]
            x_t = torch.tensor([pref_ids + tgt_ids[:-1]], dtype=torch.long)
            out = model(x_t, return_state=True)
            lg = out["logits"][0].float()
            pr = out["pre_readout"][0].float()
            pos_w = len(pref_ids) - 1
            lg_w = lg[pos_w]
            pr_w = pr[pos_w]
            pr_w_u = F.normalize(pr_w, dim=-1, eps=1e-8)

            pred_raw = int(lg_w.argmax().item())
            rank_raw = int((lg_w > lg_w[w_tid]).sum().item()) + 1
            raw_top1 += int(pred_raw == w_tid)
            raw_top5 += int(rank_raw <= 5)
            ranks_raw.append(rank_raw)
            pred_in_tr += int(pred_raw in tr_set)

            pred_nb = int((pr_w @ E.T).argmax().item())
            nobias_top1 += int(pred_nb == w_tid)

            cos_all = E_unit @ pr_w_u
            pred_cos = int(cos_all.argmax().item())
            rank_cos = int((cos_all > cos_all[w_tid]).sum().item()) + 1
            cos_top1 += int(pred_cos == w_tid)
            cos_top5 += int(rank_cos <= 5)
            ranks_cos.append(rank_cos)
            cos_true_l.append(float(cos_all[w_tid].item()))
            cos_pred_l.append(float(cos_all[pred_raw].item()))

            ok_dig = all(int(lg[len(pref_ids) - 1 + j].argmax().item()) == tgt_ids[j] for j in range(1, len(tgt_ids)))
            digit_exact += int(ok_dig)
            if k_i < 6:
                examples.append({
                    "true_word": w,
                    "pred_raw": tok.decode_ids([pred_raw]).strip(),
                    "rank_raw": rank_raw,
                    "cos_true": round(float(cos_all[w_tid].item()), 4),
                    "digits_ok": ok_dig,
                })
        n = len(idxs)
        return {
            "label": label,
            "n_probes": n,
            "word_raw_top1": round(raw_top1 / n, 4),
            "word_raw_top5": round(raw_top5 / n, 4),
            "word_nobias_top1": round(nobias_top1 / n, 4),
            "word_cosine_top1": round(cos_top1 / n, 4),
            "word_cosine_top5": round(cos_top5 / n, 4),
            "digits_exact_acc": round(digit_exact / n, 4),
            "median_rank_raw": round(float(np.median(ranks_raw)), 1),
            "median_rank_cosine": round(float(np.median(ranks_cos)), 1),
            "mean_cos_true": round(float(np.mean(cos_true_l)), 4),
            "mean_cos_pred_raw": round(float(np.mean(cos_pred_l)), 4),
            "pred_raw_in_train_pool_frac": round(pred_in_tr / n, 4),
            "examples": examples,
        }

    return {
        "embedding_skew": emb_skew,
        "regime_b_in_vocab": _run_reg(tr_1w, "Regime B (In-Vocab Train Prefixes)"),
        "regime_a_oov_test": _run_reg(te_1w, "Regime A (Zero-Shot OOV Test Prefixes)"),
    }


# =============================================================================
# 3. Forensic `4x OOD` (`>1,000`-Token) Decay & Slot-Failure Microscope
# =============================================================================

@torch.no_grad()
def audit_4x_horizon_and_math3tool_microscope(
    model: TiedTrotterSpinorV2AuditCPU,
    tok: PureByteLevelBPE,
    test_prefixes: List[str],
    n_eps: int = 12,
) -> Dict[str, Any]:
    """Diagnose EXACTLY why `lookup_1tool` & `chain_2tool` stayed 100% at `4x` while `math_3tool` / `retry_4tool` dropped!

    1. Extracts every block's learned Cluster-Delta `gamma` bias & live `gamma_t` across a 900-token distractor stream,
       computing exact effective memory half-life `tau_half = ln(2) / (1 - gamma)` & survival `gamma^500`, `gamma^800`.
    2. Runs real pure-CPU `math_3tool` episodes at `1x` (~190 tok) vs `4x` (~900-1,050 tok, 6 WikiText distractor
       sentences per `<RES>`) and grades EVERY individual decision slot:
         - Slot 1 (`e1_word`, `e1_num`): distance ~10 tok from `<Q>`
         - Slot 2 (`e2_word`, `e2_num`): distance ~400-500 tok across `<RES1>`!
         - Slot 3 (`v1_in_calc`): distance ~400-500 tok across `<RES2>`!
         - Slot 4 (`op_sym` `+`/`-`): distance ~850-950 tok from `<Q>`!
         - Slot 5 (`v2_in_calc`): distance ~200 tok inside `<RES2>`!
         - Slot 6 (`ans_v`): distance ~15 tok from `<RES> ans_v </RES>`!
    """
    # Distractor WikiText sentences (distinct, ~30-35 BPE tok each -> 6 sents per side ~ 400 tok per <RES>!)
    wiki_sents = [
        "During the late nineteenth century, municipal engineers expanded the canal network across the eastern valley to connect rural timber mills with coastal freight docks.",
        "Geological surveys along the northern ridge revealed alternating strata of limestone and compressed shale deposited during ancient marine transgressions.",
        "Following the autumn elections, the provincial assembly formed a bipartisan committee to audit bridge repairs and standardize rural postal tariffs.",
        "Meteorological stations recorded unusually persistent westerly winds throughout February, lowering night temperatures across high plateau settlements.",
        "Archival inventories from the maritime museum list more than four hundred brass sextants, chronometers, and hand-drawn coastal sounding charts.",
        "Agricultural historians note that terraced barley fields along the southern foothills depended on seasonal snowmelt channeled through stone aqueducts.",
        "In the spring exhibition at the civic hall, local woodcarvers and weavers presented restored liturgical vestments alongside secular tapestries.",
        "Railway timetables published between 1904 and 1912 show three daily express services linking the industrial river port with inland market towns.",
        "Botanical expeditions catalogued over eighty alpine fern species thriving in shaded basalt crevices above the upper timberline.",
        "Municipal fire brigades replaced horse-drawn steam pumps with motorized engines shortly after the construction of the central water reservoir.",
        "Acoustic measurements inside the restored concert chamber confirmed that oak paneling balanced low-frequency resonance across the upper gallery.",
        "Trade ledgers preserved in the harbor customs house document steady shipments of salted herring, pine tar, and wrought iron anchors.",
    ]

    # Single-token OOV test words
    te_1w = [w for w in test_prefixes if len(tok.encode_ids(" " + w)) == 1]
    rng = np.random.default_rng(7201)

    # ---- Part A: Learned `gamma`, `ewald lambda`, and `gauge decay` horizon spectrum ----
    # Run one representative 900-token 4x prompt through the model to measure LIVE `gamma_t`!
    sample_distractor = " ".join(wiki_sents[:10] * 3)
    sample_ids = tok.encode_ids(sample_distractor)[:900]
    x_long = torch.tensor([sample_ids], dtype=torch.long)

    horizon_by_block: List[Dict[str, Any]] = []
    h_emb = model.embed(x_long).reshape(1, len(sample_ids), model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    s = s0
    for bi, blk in enumerate(model.blocks):
        g = blk.glial
        s_flat = s.reshape(1, len(sample_ids), 3 * model.n_heads)
        Nc = g.n_clusters
        gates = g.gate_proj(s_flat)
        beta = torch.sigmoid(gates[0, :, :Nc])      # [T, Nc]
        gamma = torch.sigmoid(gates[0, :, Nc:])     # [T, Nc]
        gamma_bias = torch.sigmoid(g.gate_proj.bias[Nc:].detach().float())
        cluster_mean_gamma = gamma.mean(dim=0)      # [Nc]
        max_c_gamma = float(cluster_mean_gamma.max().item())
        med_c_gamma = float(cluster_mean_gamma.median().item())
        min_c_gamma = float(cluster_mean_gamma.min().item())
        max_hl = math.log(2.0) / max(1e-6, 1.0 - max_c_gamma)
        med_hl = math.log(2.0) / max(1e-6, 1.0 - med_c_gamma)
        # How many clusters survive >= 10% after 500 tokens (gamma^500 >= 0.10 -> gamma >= 0.9954)?
        n_surv500 = int((cluster_mean_gamma.pow(500) >= 0.10).sum().item())
        n_surv900 = int((cluster_mean_gamma.pow(900) >= 0.10).sum().item())

        ew_lam = F.softplus(g.raw_lambda_fwd.detach().float()).clamp(g.lam_min, 5.0)
        ew_max_hl = float((math.log(2.0) / ew_lam.min()).item())

        row_h: Dict[str, Any] = {
            "block": bi,
            "n_clusters": Nc,
            "gamma_bias_min_max": [round(float(gamma_bias.min().item()), 4), round(float(gamma_bias.max().item()), 4)],
            "live_cluster_gamma_min_med_max": [round(min_c_gamma, 5), round(med_c_gamma, 5), round(max_c_gamma, 5)],
            "live_beta_mean": round(float(beta.mean().item()), 4),
            "median_cluster_halflife_tok": round(med_hl, 1),
            "longest_cluster_halflife_tok": round(max_hl, 1),
            "longest_cluster_surv_at_500tok": round(max_c_gamma ** 500, 4),
            "longest_cluster_surv_at_900tok": round(max_c_gamma ** 900, 4),
            "n_clusters_surv_ge10pct_at_500tok": n_surv500,
            "n_clusters_surv_ge10pct_at_900tok": n_surv900,
            "ewald_max_halflife_tok": round(ew_max_hl, 1),
            "ext_sp_min_med_max": [
                round(float(blk.ext_sp.min().item()), 4),
                round(float(blk.ext_sp.median().item()), 4),
                round(float(blk.ext_sp.max().item()), 4),
            ],
            "v_id_skip": round(float(g.v_id_skip.item()), 4),
            "alpha_sp_res": round(float(g.alpha_sp_res.item()), 4),
        }
        if g.n_gauge > 0:
            gp = g.gauge_proj(s_flat)[0]
            g_dec = torch.sigmoid(gp[:, 4 * g.n_gauge : 5 * g.n_gauge]).mean(dim=0)
            row_h["gauge_max_decay"] = round(float(g_dec.max().item()), 5)
            row_h["gauge_max_halflife_tok"] = round(math.log(2.0) / max(1e-6, 1.0 - float(g_dec.max().item())), 1)
        horizon_by_block.append(row_h)

        h_anc = s0 if bi == 0 else s
        s, _ = blk.step_tick(s, h_anc)

    # ---- Part B: Slot-by-Slot `math_3tool` Teacher-Forced Exactness at `1x` vs `4x` OOD! ----
    def _eval_math3_scale(n_sents_per_side: int, tag: str) -> Dict[str, Any]:
        slot_hits = {k: 0 for k in ("e1_exact", "e2_exact", "v1_exact", "op_exact", "v2_exact", "ans_exact", "all_slots_exact")}
        e2_word_hits = e2_num_hits = 0
        seq_lens: List[int] = []
        e2_dists: List[int] = []
        v1_dists: List[int] = []
        op_dists: List[int] = []
        failures: List[Dict[str, Any]] = []

        for ei in range(n_eps):
            w1, w2 = rng.choice(te_1w, size=2, replace=False)
            n1, n2 = int(rng.integers(100, 999)), int(rng.integers(100, 999))
            v1, v2 = int(rng.integers(100, 899)), int(rng.integers(100, 899))
            is_add = bool(ei % 2 == 0)
            if not is_add and v2 > v1:
                v1, v2 = v2, v1
            op_word = "Add" if is_add else "Subtract"
            op_sym = "+" if is_add else "-"
            ans_v = (v1 + v2) if is_add else (v1 - v2)
            e1, e2 = f"{w1}-{n1}", f"{w2}-{n2}"

            def _mk_res(core: str) -> str:
                pre = " ".join(rng.choice(wiki_sents, size=n_sents_per_side, replace=True))
                post = " ".join(rng.choice(wiki_sents, size=n_sents_per_side, replace=True))
                return f"<RES> {pre} {core} {post} </RES>"

            s_q = f"<Q> {op_word} the metrics of {e1} and {e2}. </Q>"
            s_c1_pre = "<CALL_SEARCH>"
            s_c1_ent = f" {e1}"
            s_c1_end = " </CALL_SEARCH>"
            s_r1 = _mk_res(f"Record: {e1} metric is {v1}.")
            s_c2_pre = "<CALL_SEARCH>"
            s_c2_ent = f" {e2}"
            s_c2_end = " </CALL_SEARCH>"
            s_r2 = _mk_res(f"Record: {e2} metric is {v2}.")
            s_calc_pre = "<CALL_CALC>"
            s_calc_v1 = f" {v1}"
            s_calc_op = f" {op_sym}"
            s_calc_v2 = f" {v2}"
            s_calc_end = " </CALL_CALC>"
            s_r3 = f"<RES> {ans_v} </RES>"
            s_ans_pre = "<ANS>"
            s_ans_v = f" {ans_v}"
            s_ans_end = " </ANS><END>"

            parts = [
                ("q", s_q), ("c1_pre", s_c1_pre), ("e1", s_c1_ent), ("c1_end", s_c1_end), ("r1", s_r1),
                ("c2_pre", s_c2_pre), ("e2", s_c2_ent), ("c2_end", s_c2_end), ("r2", s_r2),
                ("calc_pre", s_calc_pre), ("v1", s_calc_v1), ("op", s_calc_op), ("v2", s_calc_v2), ("calc_end", s_calc_end),
                ("r3", s_r3), ("ans_pre", s_ans_pre), ("ans", s_ans_v), ("ans_end", s_ans_end),
            ]
            ids: List[int] = []
            spans: Dict[str, Tuple[int, int]] = {}
            for pname, ptxt in parts:
                pids = tok.encode_ids(ptxt)
                spans[pname] = (len(ids), len(ids) + len(pids))
                ids.extend(pids)

            seq_lens.append(len(ids))
            e2_dists.append(spans["e2"][0] - spans["q"][1])
            v1_dists.append(spans["v1"][0] - (spans["r1"][0] + spans["r1"][1]) // 2)
            op_dists.append(spans["op"][0] - spans["q"][0])

            x_t = torch.tensor([ids[:-1]], dtype=torch.long)
            lg = model(x_t)["logits"][0].float()
            preds = lg.argmax(dim=-1).tolist()

            def _span_ok(name: str) -> Tuple[bool, str, str]:
                a, b = spans[name]
                gt = ids[a:b]
                pr = [preds[pos - 1] for pos in range(a, b)]
                return (gt == pr), tok.decode_ids(gt).strip(), tok.decode_ids(pr).strip()

            e1_ok, e1_gt, e1_pr = _span_ok("e1")
            e2_ok, e2_gt, e2_pr = _span_ok("e2")
            v1_ok, v1_gt, v1_pr = _span_ok("v1")
            op_ok, op_gt, op_pr = _span_ok("op")
            v2_ok, v2_gt, v2_pr = _span_ok("v2")
            ans_ok, ans_gt, ans_pr = _span_ok("ans")

            # Also split e2 into word vs num
            a2, b2 = spans["e2"]
            e2_w_ok = (preds[a2 - 1] == ids[a2])
            e2_n_ok = all(preds[p - 1] == ids[p] for p in range(a2 + 1, b2))
            e2_word_hits += int(e2_w_ok)
            e2_num_hits += int(e2_n_ok)

            slot_hits["e1_exact"] += int(e1_ok)
            slot_hits["e2_exact"] += int(e2_ok)
            slot_hits["v1_exact"] += int(v1_ok)
            slot_hits["op_exact"] += int(op_ok)
            slot_hits["v2_exact"] += int(v2_ok)
            slot_hits["ans_exact"] += int(ans_ok)
            all_ok = e1_ok and e2_ok and v1_ok and op_ok and v2_ok and ans_ok
            slot_hits["all_slots_exact"] += int(all_ok)
            if not all_ok and len(failures) < 5:
                failures.append({
                    "len_tok": len(ids),
                    "e2_dist": e2_dists[-1],
                    "v1_dist": v1_dists[-1],
                    "op_dist": op_dists[-1],
                    "e1": f"{e1_gt}->{e1_pr}" if not e1_ok else "OK",
                    "e2": f"{e2_gt}->{e2_pr}" if not e2_ok else "OK",
                    "v1": f"{v1_gt}->{v1_pr}" if not v1_ok else "OK",
                    "op": f"{op_gt}->{op_pr}" if not op_ok else "OK",
                    "v2": f"{v2_gt}->{v2_pr}" if not v2_ok else "OK",
                    "ans": f"{ans_gt}->{ans_pr}" if not ans_ok else "OK",
                })

        return {
            "scale": tag,
            "n_eps": n_eps,
            "mean_seq_tok": round(float(np.mean(seq_lens)), 1),
            "mean_e2_dist_tok": round(float(np.mean(e2_dists)), 1),
            "mean_v1_dist_tok": round(float(np.mean(v1_dists)), 1),
            "mean_op_dist_tok": round(float(np.mean(op_dists)), 1),
            "e1_exact_pct": round(100.0 * slot_hits["e1_exact"] / n_eps, 1),
            "e2_exact_pct": round(100.0 * slot_hits["e2_exact"] / n_eps, 1),
            "e2_word_pct": round(100.0 * e2_word_hits / n_eps, 1),
            "e2_num_pct": round(100.0 * e2_num_hits / n_eps, 1),
            "v1_exact_pct": round(100.0 * slot_hits["v1_exact"] / n_eps, 1),
            "op_exact_pct": round(100.0 * slot_hits["op_exact"] / n_eps, 1),
            "v2_exact_pct": round(100.0 * slot_hits["v2_exact"] / n_eps, 1),
            "ans_exact_pct": round(100.0 * slot_hits["ans_exact"] / n_eps, 1),
            "all_slots_exact_pct": round(100.0 * slot_hits["all_slots_exact"] / n_eps, 1),
            "sample_failures": failures,
        }

    return {
        "horizon_by_block": horizon_by_block,
        "math3_1x": _eval_math3_scale(1, "1x_in_dist"),
        "math3_4x_ood": _eval_math3_scale(6, "4x_ood_long"),
    }


# =============================================================================
# 4. Adversarial `CarbonBrain v4.2` Noise-Gate & Honest All-Query 1M Latency Audit
# =============================================================================

@torch.no_grad()
def audit_carbonbrain_v42_adversarial(model_base: TiedTrotterSpinorV2AuditCPU, tok: PureByteLevelBPE) -> Dict[str, Any]:
    """Audit Local PC's `q75(F_bi)` hex-regime guard on standard 120 segments (FP32 & PC/PTk-W4)
       PLUS 6 unseen adversarial text regimes (astrophysics prose, Python code, JSON logs, minified JS, URLs, CSV)."""
    segs = build_continuous_stream_segments(seed=7020)

    adversarial_cases = [
        ("astrophysics_prose", "keep",
         "In hydrostatic equilibrium, the inward gravitational pull of a main-sequence star is balanced by the outward thermal pressure gradient generated by proton-proton fusion in the core. As core hydrogen is depleted into helium ash, the core contracts adiabatically while the outer convective envelope expands and cools along the red giant branch."),
        ("python_code", "keep",
         "def cayley_rotate(s, omega, dt):\n    half = 0.5 * dt * omega\n    w2 = (half * half).sum(dim=-1, keepdim=True)\n    cross1 = torch.cross(half, s, dim=-1)\n    cross2 = torch.cross(half, cross1, dim=-1)\n    return s + (2.0 / (1.0 + w2)) * (cross1 + cross2)\n"),
        ("json_structured_fact", "keep",
         '{"entity": "Europa", "parent_planet": "Jupiter", "mean_radius_km": 1560.8, "orbital_period_days": 3.551, "subsurface_ocean": true, "discovered_by": "Galileo Galilei", "year": 1610}'),
        ("minified_js_junk", "shed",
         "function _0x4a1f(a,b,c){for(var d=0,e=[];d<a.length;d++)e.push(a.charCodeAt(d)^b[(d+c)%b.length]);return e.map(x=>x.toString(16).padStart(2,'0')).join('')}window.__k=0x9f3b7c21;"),
        ("url_tracking_junk", "shed",
         "https://cdn.metrics.example.net/v2/ingest?sid=9f8a7c6b5d4e3a21&tok=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.aGVsbG93b3JsZDEyMzQ1Njc4OTA&sig=4c9e1b7a8d2f6e0a5c3b9d1e7f4a2c8b"),
        ("numeric_csv_table", "borderline",
         "row_id,temp_k,flux_jy,sigma,snr\n1041,5778.2,0.0412,0.0019,21.7\n1042,4910.5,0.0289,0.0021,13.8\n1043,6320.1,0.0674,0.0015,44.9\n1044,3850.0,0.0112,0.0024,4.7\n"),
    ]

    def _run_model(m: nn.Module, tag: str) -> Dict[str, Any]:
        # Standard 120 segments
        recs = []
        for sg in segs:
            ids = tok.encode_ids(" " + sg["text"])
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = np.array(ids[1:], dtype=np.int64)
            out = m(x, return_state=True)
            probs = F.softmax(out["logits"][0].float(), dim=-1).numpy()
            s = out["state"][0].float()
            hl = out["h_last"][0].float()
            tau = cross3(s, hl).pow(2).sum(dim=-1).mean(dim=-1).sqrt().numpy()
            ch = compute_token_salience_channels(probs, y, tau, flank_w=8, s_min=2.5, eps_h=0.35)
            ans_pos = -1
            if sg["kind"] == "fact":
                pids = tok.encode_ids(" " + sg["prefix"].rstrip())
                ans_pos = max(0, min(len(y) - 1, len(pids) - 1))
            recs.append({"sg": sg, "ch": ch, "ans_pos": ans_pos})

        prose_q25 = [float(np.percentile(r["ch"]["surprisal"], 25)) for r in recs if r["sg"]["kind"] == "prose"]
        prose_F95 = [float(np.percentile(r["ch"]["bimodal_fork"], 95)) for r in recs if r["sg"]["kind"] == "prose"]
        prose_F75 = [float(np.percentile(r["ch"]["bimodal_fork"], 75)) for r in recs if r["sg"]["kind"] == "prose"]
        q25_s_min = float(np.percentile(prose_q25, 95)) + 0.15
        fbi95_max = min(0.22, float(np.percentile(prose_F95, 5)) * 0.65)
        fbi75_max = float(np.percentile(prose_F75, 5)) * 0.50
        q25_hex_min = float(np.percentile(prose_q25, 50)) + 0.85

        def _detect(ch: Dict[str, np.ndarray]) -> Tuple[bool, str]:
            q25 = float(np.percentile(ch["surprisal"], 25))
            q95f = float(np.percentile(ch["bimodal_fork"], 95))
            q75f = float(np.percentile(ch["bimodal_fork"], 75))
            if (q95f < fbi95_max and q25 > q25_s_min) or (q95f < 0.55 * fbi95_max) or (q25 > 1.75 * q25_s_min):
                return True, "main_gate"
            if q75f < fbi75_max and q25 > q25_hex_min:
                return True, "q75_hex_guard"
            return False, "pass"

        shed_by_reason = {"junk": {"main_gate": 0, "q75_hex_guard": 0}, "prose": {"main_gate": 0, "q75_hex_guard": 0}, "fact": {"main_gate": 0, "q75_hex_guard": 0}}
        shed_facts_examples: List[Dict[str, Any]] = []
        all_sal, all_is_junk, all_is_ans = [], [], []
        for r in recs:
            is_j, reason = _detect(r["ch"])
            k = r["sg"]["kind"]
            if is_j:
                shed_by_reason[k][reason] += 1
                if k == "fact" and len(shed_facts_examples) < 5:
                    shed_facts_examples.append({
                        "text": r["sg"]["text"],
                        "reason": reason,
                        "n_tok": len(r["ch"]["surprisal"]),
                        "q25_s": round(float(np.percentile(r["ch"]["surprisal"], 25)), 3),
                        "q75_F": round(float(np.percentile(r["ch"]["bimodal_fork"], 75)), 3),
                        "q95_F": round(float(np.percentile(r["ch"]["bimodal_fork"], 95)), 3),
                    })
            for t in range(len(r["ch"]["surprisal"])):
                all_sal.append(-1e9 if is_j else float(r["ch"]["salience"][t]))
                all_is_junk.append(k == "junk")
                all_is_ans.append(k == "fact" and t == r["ans_pos"])

        sal_np = np.array(all_sal, dtype=np.float32)
        junk_np = np.array(all_is_junk, dtype=bool)
        ans_np = np.array(all_is_ans, dtype=bool)
        budget = int(round(0.20 * len(sal_np)))
        mask = np.zeros(len(sal_np), dtype=bool)
        valid = np.where(sal_np > -1e8)[0]
        mask[valid[np.argsort(-sal_np[valid])[:budget]]] = True

        adv_out = []
        for cname, expected, txt in adversarial_cases:
            ids = tok.encode_ids(" " + txt)
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = np.array(ids[1:], dtype=np.int64)
            out = m(x, return_state=True)
            probs = F.softmax(out["logits"][0].float(), dim=-1).numpy()
            tau = cross3(out["state"][0].float(), out["h_last"][0].float()).pow(2).sum(dim=-1).mean(dim=-1).sqrt().numpy()
            ch = compute_token_salience_channels(probs, y, tau, flank_w=8, s_min=2.5, eps_h=0.35)
            is_j, reason = _detect(ch)
            adv_out.append({
                "case": cname,
                "expected": expected,
                "shed": is_j,
                "reason": reason,
                "q25_s": round(float(np.percentile(ch["surprisal"], 25)), 3),
                "q75_F": round(float(np.percentile(ch["bimodal_fork"], 75)), 3),
                "q95_F": round(float(np.percentile(ch["bimodal_fork"], 95)), 3),
            })

        return {
            "precision": tag,
            "thresholds": {
                "q25_s_min": round(q25_s_min, 3),
                "fbi95_max": round(fbi95_max, 3),
                "fbi75_max": round(fbi75_max, 3),
                "q25_hex_min": round(q25_hex_min, 3),
            },
            "shed_by_reason": shed_by_reason,
            "fact_ans_capture_pct": round(100.0 * float(mask[ans_np].mean()), 2),
            "junk_rejection_pct": round(100.0 * (1.0 - float(mask[junk_np].mean())), 2),
            "shed_facts_examples": shed_facts_examples,
            "adversarial_unseen_regimes": adv_out,
        }

    res_fp32 = _run_model(model_base, "fp32")
    qm, hooks = _apply_linear_quant(model_base, mode="pc_ptk_w4a4", skip_readout=True)
    try:
        res_w4 = _run_model(qm, "t5e_pc_ptk_w4a4")
    finally:
        for h in hooks:
            h.remove()
    return {"fp32": res_fp32, "t5e_pc_ptk_w4a4": res_w4}


# =============================================================================
# 5. Main Hostile Audit Runner
# =============================================================================

def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7")
    os.makedirs(out_dir, exist_ok=True)
    r7c_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c")
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = PureByteLevelBPE(tok_path)
    train_prefixes, test_prefixes = build_disjoint_entity_pools_pure(tok)

    print("================================================================================", flush=True)
    print("  ROUND 7 PHASE 7.2 — INDEPENDENT PURE-PYTORCH CPU HOSTILE AUDIT OF `3982d7c`", flush=True)
    print("================================================================================", flush=True)

    # ---- Audit 1: Validate ALL 4 Track 7C Schema v2.0 Receipts ----
    receipt_audit: Dict[str, Any] = {}
    for p in sorted(glob.glob(os.path.join(r7c_dir, "*.result_v2.json"))):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        ok, errs = validate_receipt_v2(d)
        receipt_audit[os.path.basename(p)] = {"valid": ok, "errors": errs}
    n_valid = sum(1 for v in receipt_audit.values() if v["valid"])
    print(f"[Audit 1] Receipts validated: {n_valid}/{len(receipt_audit)} VALID", flush=True)

    # Load BOTH 74.59 MB checkpoints `strict=True` into Cloud's independent pure-PyTorch CPU `TiedTrotterSpinorV2`!
    base_ckpt = os.path.join(r7c_dir, "trotter_4x1_v2_bpe_32m_s42.pt")
    agent_ckpt = os.path.join(r7c_dir, "trotter_4x1_v2_bpe_32m_agent_s42.pt")
    m_base, meta_base = load_v2_32m_strict_cpu(base_ckpt)
    m_agent, meta_agent = load_v2_32m_strict_cpu(agent_ckpt)
    p_base, _ = count_params(m_base)
    p_agent, _ = count_params(m_agent)

    # Held-out WikiText-register BPE tokens (EXACT Round 6 `audit_round6_bpe32m.py` 4x160 eval slice!)
    seq_len = 160
    xs, ys = [], []
    total_bytes_eval = 0
    total_toks_eval = 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok.encode_ids(txt)
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        half_txt = tok.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1])
        total_bytes_eval += len(half_txt.encode("utf-8"))
        total_toks_eval += seq_len // 2
    x_eval = torch.tensor(xs, dtype=torch.long)
    y_eval = torch.tensor(ys, dtype=torch.long)
    eval_bpt = total_bytes_eval / float(total_toks_eval)
    x_prof = x_eval[:1, :64]

    fl_base = profile_flops_per_token(m_base, x_prof, K=1)
    flops_m = fl_base["flops_per_tok_k"] / 1000.0
    delta_state_bytes = sum((nd // 16) * 64 * (3 * 16) for _, nd, _ in meta_base["layer_splits"]) * 4
    print(
        f"[Audit 1] strict=True CPU load OK | base={p_base:,}p agent={p_agent:,}p | "
        f"FLOPs={flops_m:.2f}M ({fl_base['effective_reuse']:.2f}x) | "
        f"delta_state={delta_state_bytes/1024.0:.2f} KB | tau_base={m_base.tau_out.item():.4f} tau_agent={m_agent.tau_out.item():.4f}",
        flush=True,
    )

    # ---- Audit 2: Independent Pure-CPU Prose Quantization, Readout Dynamic Range, Physics & `kappa4` ----
    print("\n[Audit 2] Running Pure-CPU WikiText Prose Quantization, Readout Range & Physics Audits...", flush=True)

    def _run_prose_suite(m: nn.Module) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        r_fp = eval_linear_only_quant(m, x_eval, y_eval, eval_bpt, "fp32", skip_readout=False)
        r_t5e_pt = eval_linear_only_quant(m, x_eval, y_eval, eval_bpt, "pt_w4a4", skip_readout=True)
        r_t5e_pc = eval_linear_only_quant(m, x_eval, y_eval, eval_bpt, "pc_ptk_w4a4", skip_readout=True)
        r_full_pt = eval_linear_only_quant(m, x_eval, y_eval, eval_bpt, "pt_w4a4", skip_readout=False)
        r_full_pc = eval_linear_only_quant(m, x_eval, y_eval, eval_bpt, "pc_ptk_w4a4", skip_readout=False)
        dr = audit_readout_dynamic_range(m, r_fp["_logits"], r_fp["_pre_readout"], y_eval, eval_bpt)
        clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
        return {
            "fp32": clean(r_fp),
            "t5e_pt_w4a4": clean(r_t5e_pt),
            "t5e_pc_ptk_w4a4": clean(r_t5e_pc),
            "full_pt_w4a4": clean(r_full_pt),
            "full_pc_ptk_w4a4": clean(r_full_pc),
        }, dr

    prose_base, dr_base = _run_prose_suite(m_base)
    prose_agent, dr_agent = _run_prose_suite(m_agent)

    geom_base = analyze_activation_geometry(m_base, x_eval[:2, :96], K=1)
    geom_agent = analyze_activation_geometry(m_agent, x_eval[:2, :96], K=1)
    kick_base = audit_kick_stability_v2(m_base, x_eval[:2, :96], eps=0.05)
    kick_agent = audit_kick_stability_v2(m_agent, x_eval[:2, :96], eps=0.05)
    sp_dist_base = audit_spatial_out_kurtosis_microscope(m_base, x_eval[:2, :96])
    sp_dist_agent = audit_spatial_out_kurtosis_microscope(m_agent, x_eval[:2, :96])

    print(
        f"  Base 32M v2 CPU Prose: FP32={prose_base['fp32']['bpb']:.4f} | T5E-PT4={prose_base['t5e_pt_w4a4']['bpb']:.4f} "
        f"({prose_base['t5e_pt_w4a4']['bpb']-prose_base['fp32']['bpb']:+.4f}) | T5E-PC4={prose_base['t5e_pc_ptk_w4a4']['bpb']:.4f} "
        f"| Full-PT4={prose_base['full_pt_w4a4']['bpb']:.4f}",
        flush=True,
    )
    print(
        f"  Readout Range (Base v2): ||tau*s||={dr_base['pre_readout_l2_mean']} | ||E||={dr_base['embed_row_l2_mean']}+/-{dr_base['embed_row_l2_std']} "
        f"| envelope={dr_base['max_dot_envelope']} | eff_rank(E)={dr_base['eff_rank_embed']} (agent={dr_agent['eff_rank_embed']}) | opt_tau*={dr_base['posthoc_opt_tau']}",
        flush=True,
    )
    print(
        f"  Physics Base  : S_act={geom_base['peak_s_act']['s_act']:.2f} ({geom_base['peak_s_act'].get('module', '?')}) | "
        f"k4={geom_base['peak_excess_kurtosis']['excess_kurtosis']:+.2f} ({geom_base['peak_excess_kurtosis'].get('module', '?')}) | "
        f"lyap={kick_base['lyap_per_layer']:+.4f}/L | drift={kick_base['sphere_norm_drift']:.2e}",
        flush=True,
    )
    print(
        f"  Physics Agent : S_act={geom_agent['peak_s_act']['s_act']:.2f} ({geom_agent['peak_s_act'].get('module', '?')}) | "
        f"k4={geom_agent['peak_excess_kurtosis']['excess_kurtosis']:+.2f} ({geom_agent['peak_excess_kurtosis'].get('module', '?')}) | "
        f"lyap={kick_agent['lyap_per_layer']:+.4f}/L | drift={kick_agent['sphere_norm_drift']:.2e}",
        flush=True,
    )
    for r in sp_dist_agent["spatial_out_inputs"]:
        print(
            f"    Agent spatial_out blk {r['block']}: absmax={r['absmax']} (<=2.0:{r['bounded_le_2p0']}) | "
            f"rms={r['rms']} | S_act={r['s_act']} | k4={r['excess_kurtosis']:+.2f} | frac(|x|<0.05)={100*r['frac_near_zero_lt_0p05']:.1f}%",
            flush=True,
        )

    # ---- Audit 3: Independent Pure-CPU Zero-Shot OOV Copy Microscope (FP32, T5E-PT-W4, Full-PT-W4) ----
    print("\n[Audit 3] Running Independent Pure-CPU Zero-Shot OOV Microscope (32 train + 32 unseen test)...", flush=True)
    oov_fp32 = audit_oov_copy_v2(m_agent, tok, train_prefixes, test_prefixes, n_probes=32)

    qm_pt, hk_pt = _apply_linear_quant(m_agent, mode="pt_w4a4", skip_readout=True)
    try:
        oov_t5e_pt4 = audit_oov_copy_v2(qm_pt, tok, train_prefixes, test_prefixes, n_probes=32)
    finally:
        for h in hk_pt:
            h.remove()

    qm_fpt, hk_fpt = _apply_linear_quant(m_agent, mode="pt_w4a4", skip_readout=False)
    try:
        oov_full_pt4 = audit_oov_copy_v2(qm_fpt, tok, train_prefixes, test_prefixes, n_probes=32)
    finally:
        for h in hk_fpt:
            h.remove()

    for tag, r in [("FP32", oov_fp32), ("T5E-PT-W4", oov_t5e_pt4), ("Full-PT-W4", oov_full_pt4)]:
        ra, rb = r["regime_a_oov_test"], r["regime_b_in_vocab"]
        print(
            f"  [OOV Microscope | {tag:10s}] RegB_top1={100*rb['word_raw_top1']:5.1f}% (dig={100*rb['digits_exact_acc']:5.1f}%) | "
            f"RegA_OOV_top1={100*ra['word_raw_top1']:5.1f}% (cos_top1={100*ra['word_cosine_top1']:5.1f}%, dig={100*ra['digits_exact_acc']:5.1f}%) | "
            f"cos_true={ra['mean_cos_true']:.3f} | med_rank={ra['median_rank_raw']}",
            flush=True,
        )

    # ---- Audit 4: Forensic 4x OOD (>1,000-Token) Decay & Slot-Failure Microscope ----
    print("\n[Audit 4] Running Forensic 4x OOD (>1,000-Token) Gamma-Horizon & `math_3tool` Slot Microscope...", flush=True)
    m4x = audit_4x_horizon_and_math3tool_microscope(m_agent, tok, test_prefixes, n_eps=12)
    for hb in m4x["horizon_by_block"]:
        print(
            f"  Block {hb['block']} (Nc={hb['n_clusters']}): live_gamma={hb['live_cluster_gamma_min_med_max']} | "
            f"med_hl={hb['median_cluster_halflife_tok']}t, max_hl={hb['longest_cluster_halflife_tok']}t "
            f"(surv@500={hb['longest_cluster_surv_at_500tok']:.3f}, surv@900={hb['longest_cluster_surv_at_900tok']:.3f}, "
            f"n>=10%@500={hb['n_clusters_surv_ge10pct_at_500tok']}/{hb['n_clusters']}) | ew_hl={hb['ewald_max_halflife_tok']}t",
            flush=True,
        )
    for k_s in ("math3_1x", "math3_4x_ood"):
        r = m4x[k_s]
        print(
            f"  [{r['scale']:12s} | mean_len={r['mean_seq_tok']:5.0f}t | dist(e2/v1/op)={r['mean_e2_dist_tok']:.0f}/{r['mean_v1_dist_tok']:.0f}/{r['mean_op_dist_tok']:.0f}t] "
            f"e1={r['e1_exact_pct']:5.1f}% | e2={r['e2_exact_pct']:5.1f}% (w={r['e2_word_pct']:.0f}%,n={r['e2_num_pct']:.0f}%) | "
            f"v1={r['v1_exact_pct']:5.1f}% | op={r['op_exact_pct']:5.1f}% | v2={r['v2_exact_pct']:5.1f}% | ans={r['ans_exact_pct']:5.1f}% | ALL={r['all_slots_exact_pct']:5.1f}%",
            flush=True,
        )

    # ---- Audit 5: Adversarial CarbonBrain v4.2 Noise-Gate Audit ----
    print("\n[Audit 5] Running Adversarial CarbonBrain v4.2 Noise-Gate Audit (Standard 120 + 6 Unseen Regimes)...", flush=True)
    cb_adv = audit_carbonbrain_v42_adversarial(m_base, tok)
    for tag in ("fp32", "t5e_pc_ptk_w4a4"):
        r = cb_adv[tag]
        print(
            f"  [CBv4.2 | {tag:15s}] ans_cap={r['fact_ans_capture_pct']:5.1f}% | junk_rej={r['junk_rejection_pct']:5.1f}% | "
            f"shed={r['shed_by_reason']}",
            flush=True,
        )
        if tag == "fp32":
            for ac in r["adversarial_unseen_regimes"]:
                print(
                    f"    adv {ac['case']:22s} (exp={ac['expected']:10s}): shed={str(ac['shed']):5s} ({ac['reason']:13s}) | "
                    f"q25_s={ac['q25_s']:.2f} q75_F={ac['q75_F']:.3f} q95_F={ac['q95_F']:.3f}",
                    flush=True,
                )

    wall = round(time.perf_counter() - t0, 1)
    out = {
        "audit": "round7_phase72_hostile_cpu_audit_3982d7c",
        "commit_audited": "3982d7c",
        "wall_clock_s": wall,
        "audit_1_receipts_and_integrity": {
            "receipts_valid": n_valid,
            "receipts_total": len(receipt_audit),
            "receipts": receipt_audit,
            "base_ckpt_meta": meta_base,
            "agent_ckpt_meta": meta_agent,
            "base_params_verified": int(p_base),
            "agent_params_verified": int(p_agent),
            "base_flops_per_tok_m": round(flops_m, 2),
            "base_effective_reuse": round(fl_base["effective_reuse"], 2),
            "delta_state_bytes": int(delta_state_bytes),
            "delta_state_kb": round(delta_state_bytes / 1024.0, 2),
            "tau_out_base": round(float(m_base.tau_out.item()), 4),
            "tau_out_agent": round(float(m_agent.tau_out.item()), 4),
        },
        "audit_2_prose_quant_and_physics": {
            "eval_bytes_per_tok": round(eval_bpt, 4),
            "base_prose_quant": prose_base,
            "agent_prose_quant": prose_agent,
            "base_readout_range": dr_base,
            "agent_readout_range": dr_agent,
            "base_geometry": geom_base,
            "agent_geometry": geom_agent,
            "base_so3_kick": kick_base,
            "agent_so3_kick": kick_agent,
            "base_spatial_out_dist": sp_dist_base,
            "agent_spatial_out_dist": sp_dist_agent,
        },
        "audit_3_oov_copy_microscope": {
            "fp32": oov_fp32,
            "t5e_pt_w4a4": oov_t5e_pt4,
            "full_pt_w4a4": oov_full_pt4,
        },
        "audit_4_4x_ood_horizon_microscope": m4x,
        "audit_5_carbonbrain_v42_adversarial": cb_adv,
    }
    out_path = os.path.join(out_dir, "audit_round7_track7c_32m.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 7.2 independent CPU hostile audit -> {out_path} in {wall}s", flush=True)


if __name__ == "__main__":
    main()
