"""
Round 5 Phase 5.1 — Independent Hostile-Referee Audit of Local PC Track 4B (`c386c7a`, 28.00M Models).

Performs five independent CPU audits on `results/gpu/round4/track4b/*.pt` (`strict=True` load!):
  1. Schema v2.0 validation of all 6 pushed Track 4B receipts.
  2. Exact 28.00M parameter parity & `state_dict` load verification (without `torch.jit.script`).
  3. Pure-Neural 28.00M Quantization + `SKIP ff_out` + SmoothQuant(0.5) + Activation Geometry (`S_act`, `S_resid`, `κ₄`).
  4. `K = 1, 2, 4, 6, 8, 12, 16, 32` Contraction Tube (both `FP32` and zero-cal `PT-W4A4`!) + `lyap_lambda` on `carbonbrain_v3_fast`.
  5. Forensic Gate-Fairness Audit of Local PC's Hostile-Referee Flag on `ConvexHashFusionWrapper.gate_proj`:
       - Measures exact `out["state"]` norm / RMS / `S_act` entering `gate_proj` across all 3 models.
       - Measures gradient dominance ratio (`||grad_state|| / |grad_hent|`) with raw `h` vs `RMSNorm(h)`.
       - Evaluates a 100%-fair, state-agnostic 3-param Entropy-Gated Convex Mixture (`w_t = sigmoid(a + b*H_hash + c*H_neural)`)
         across all 3 28M models under `FP32`, `PC/PTk-W4A4`, and `PT-W4A4`!

Outputs:
  `cloud_lab/results/round5/audit_track4b_28m.json`
"""

from __future__ import annotations
import copy
import glob
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    calibrate_linear_act_absmax,
    eval_quant_mode,
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.baselines_spec import ALiBiNoPETransformerModel, FlatGatedDeltaNetModel  # noqa: E402
from cloud_lab.convex_hash_validation import LOOColdNgramHashTier  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import SpinorLLGFastHybridModel  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


class SpinorLLG28MAudit(SpinorLLGFastHybridModel):
    """Exact Cloud CPU replica of Local PC `carbonbrain_v3_fast` with `lam_min = 0.05` & `return_state=True`."""

    def __init__(self, lam_min: float = 0.05):
        super().__init__(
            vocab_size=256,
            num_classes=256,
            n_heads=384,
            d_ff=3280,
            schedule_name="fast_50_25_25",
            K=4,
            dt=0.5,
            h_max=4.0,
            d_k_delta=16,
        )
        self.lam_min = float(lam_min)
        # Monkey-patch Ewald forward clamp to exact Track 4B RG lam_min=0.05!
        orig_fwd = self.glial.forward

        def _rg_glial_forward(s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            B, T, H, _ = s.shape
            s_m = s * mask[:, :, None, None] if mask is not None else s
            s_flat = s_m.reshape(B, T, 3 * H)
            x_c = F.pad(s_flat.transpose(1, 2), (self.glial.k_short - 1, 0))
            short_flat = self.glial.short_conv(x_c).transpose(1, 2)
            short = short_flat.reshape(B, T, H, 3)
            dip_flat = s_flat + short_flat

            # 1. RG Ewald (clamped at lam_min=0.05)
            gate = torch.sigmoid(self.glial.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.glial.ewald_j_proj(s_flat).reshape(B, T, self.glial.n_ewald, 3) * gate
            lam = F.softplus(self.glial.raw_lambda_fwd).clamp(self.lam_min, 5.0)
            a_ewald = self.glial.alpha_ewald * self.glial._causal_ewald_conv(j_e, lam)

            # 2. Delta slice
            Hd = self.glial.n_delta
            q = F.normalize(self.glial.q_proj(s_flat).reshape(B, T, Hd, self.glial.d_k), dim=-1, eps=1e-6)
            k = F.normalize(self.glial.k_proj(dip_flat).reshape(B, T, Hd, self.glial.d_k), dim=-1, eps=1e-6)
            v = normalize_s2(self.glial.v_proj(dip_flat).reshape(B, T, Hd, 3))
            gates = self.glial.gate_proj(dip_flat)
            beta = torch.sigmoid(gates[..., :Hd])
            gamma = torch.sigmoid(gates[..., Hd:])
            a_delta = self.glial.alpha_delta * self.glial._delta_scan(q, k, v, beta, gamma)

            # 3. SU(2) Gauge slice
            Hg = self.glial.n_gauge
            p = self.glial.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(self.glial.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            a_gauge = self.glial.alpha_gauge * self.glial._su2_gauge_scan(j_g, omega, decay, self.glial.a_init)

            out = self.glial.alpha_short * short + torch.cat([a_ewald, a_delta, a_gauge], dim=2)
            return out * mask[:, :, None, None] if mask is not None else out

        self.glial.forward = _rg_glial_forward  # type: ignore[method-assign]
        _ = orig_fwd

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        k_steps = self.K if K is None else K
        h_ext = self.tok_emb(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_ext)
        h_last = h_ext
        for _ in range(k_steps):
            s, h_last = self.step_tick(s, h_ext)
        logits = self.readout(s.reshape(B, T, self.d_model))
        out = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_ext"] = h_ext
            out["h_last"] = h_last
        return out


def load_28m_checkpoint(name: str, ckpt_dir: str) -> nn.Module:
    path = os.path.join(ckpt_dir, f"{name}_s42.pt")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}

    if name == "carbonbrain_v3_fast":
        model: nn.Module = SpinorLLG28MAudit(lam_min=0.05)
    elif name == "flat_deltanet_28m":
        dff = int(sd_fp32["layers.0.ff_out.weight"].shape[1])
        model = FlatGatedDeltaNetModel(256, 256, d_model=640, n_heads=10, d_ff=dff, K=8, looped=False, causal=True, pool_mode="seq")
    elif name == "alibi_gpt_28m":
        dff = int(sd_fp32["layers.0.ff_out.weight"].shape[1])
        model = ALiBiNoPETransformerModel(256, 256, d_model=640, n_heads=10, d_ff=dff, K=8, looped=False, causal=True, pool_mode="seq")
    else:
        raise ValueError(name)

    model.load_state_dict(sd_fp32, strict=True)
    model.eval()
    return model


@torch.no_grad()
def eval_skip_ff_out_pc_ptk(model: nn.Module, eval_fn: Callable[[nn.Module], float]) -> float:
    """Hostile-referee SKIP ff_out test: keep ONLY ff_out / out_field in FP32, quantize all other linears to PC/PTk-W4A4!"""
    qm = copy.deepcopy(model).eval()
    hooks = []
    skipped = []
    for name, mod in qm.named_modules():
        if isinstance(mod, nn.Linear):
            if name.endswith("ff_out") or name == "out_field":
                skipped.append(name)
                continue
            mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
            if mod.bias is not None:
                mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

            def _pre(_m, inputs):
                if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                    return (sym_quant_per_token(inputs[0], bits=4),) + tuple(inputs[1:])
                return inputs

            hooks.append(mod.register_forward_pre_hook(_pre))
    try:
        return round(float(eval_fn(qm)), 4)
    finally:
        for h in hooks:
            h.remove()


def fit_and_eval_fair_entropy_gate(
    lp_neural_cal: torch.Tensor,
    lp_hash_cal: torch.Tensor,
    y_cal: torch.Tensor,
    lp_neural_val: torch.Tensor,
    lp_hash_val: torch.Tensor,
    y_val: torch.Tensor,
) -> Dict[str, float]:
    """Fit a 100%-fair, state-agnostic 3-parameter entropy gate w = sigmoid(a + b*H_hash + c*H_neural)."""
    def _ent(lp: torch.Tensor) -> torch.Tensor:
        p = lp.exp()
        return -(p * lp).sum(dim=-1, keepdim=True) / math.log(256.0)

    hh_c, hn_c = _ent(lp_hash_cal), _ent(lp_neural_cal)
    hh_v, hn_v = _ent(lp_hash_val), _ent(lp_neural_val)

    # 1. Exact grid search for optimal scalar w* on cal, evaluated on val
    best_w, best_cal = 0.0, 1e9
    for w_val in np.linspace(0.02, 0.90, 45):
        mix_c = torch.logaddexp(math.log(1.0 - w_val) + lp_neural_cal, math.log(w_val) + lp_hash_cal)
        nll = F.nll_loss(mix_c.reshape(-1, 256), y_cal.reshape(-1)).item()
        if nll < best_cal:
            best_cal = nll
            best_w = float(w_val)
    mix_v_sc = torch.logaddexp(math.log(1.0 - best_w) + lp_neural_val, math.log(best_w) + lp_hash_val)
    bpb_scalar = float(F.nll_loss(mix_v_sc.reshape(-1, 256), y_val.reshape(-1)).item() / math.log(2.0))

    # 2. Optimize 3-param state-agnostic entropy gate via Adam on cal split (zero state-norm bias!)
    theta = torch.tensor([0.0, -3.0, 2.0], requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.15)
    for _ in range(120):
        w = torch.sigmoid(theta[0] + theta[1] * hh_c + theta[2] * hn_c).clamp(1e-4, 1.0 - 1e-4)
        mix = torch.logaddexp(torch.log(1.0 - w) + lp_neural_cal, torch.log(w) + lp_hash_cal)
        loss = F.nll_loss(mix.reshape(-1, 256), y_cal.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        wv = torch.sigmoid(theta[0] + theta[1] * hh_v + theta[2] * hn_v).clamp(1e-4, 1.0 - 1e-4)
        mix_v = torch.logaddexp(torch.log(1.0 - wv) + lp_neural_val, torch.log(wv) + lp_hash_val)
        bpb_ent = float(F.nll_loss(mix_v.reshape(-1, 256), y_val.reshape(-1)).item() / math.log(2.0))
        bpb_neural = float(F.nll_loss(lp_neural_val.reshape(-1, 256), y_val.reshape(-1)).item() / math.log(2.0))
        bpb_hash = float(F.nll_loss(lp_hash_val.reshape(-1, 256), y_val.reshape(-1)).item() / math.log(2.0))

    return {
        "neural_only_bpb": round(bpb_neural, 4),
        "hash_only_bpb": round(bpb_hash, 4),
        "fair_scalar_w_star": round(best_w, 3),
        "fair_scalar_bpb": round(bpb_scalar, 4),
        "fair_entropy_gate_bpb": round(bpb_ent, 4),
        "fair_entropy_mean_w": round(float(wv.mean().item()), 4),
        "gain_from_hash": round(bpb_ent - bpb_neural, 4),
    }


def measure_gate_proj_grad_bias(st: torch.Tensor, lp_neural: torch.Tensor, lp_hash: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    """Quantify exactly how unnormalized flat residual states swamp h_ent gradients in ConvexHashFusionWrapper.gate_proj."""
    if st.ndim == 4:
        st = st.reshape(st.size(0), st.size(1), -1)
    st_det = st.detach().float()
    p_h = lp_hash.exp()
    h_ent = -(p_h * lp_hash).sum(dim=-1, keepdim=True) / math.log(256.0)

    def _probe(state_in: torch.Tensor) -> Tuple[float, float]:
        gp = nn.Linear(state_in.shape[-1] + 1, 1, bias=True)
        nn.init.zeros_(gp.weight)
        nn.init.constant_(gp.bias, -0.5)
        w = torch.sigmoid(gp(torch.cat([state_in, h_ent], dim=-1))).clamp(1e-4, 1.0 - 1e-4)
        mix = torch.logaddexp(torch.log(1.0 - w) + lp_neural.detach(), torch.log(w) + lp_hash.detach())
        loss = F.nll_loss(mix.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        g_st = float(gp.weight.grad[0, :-1].norm().item())
        g_he = float(gp.weight.grad[0, -1].abs().item())
        return g_st, g_he

    g_st_raw, g_he_raw = _probe(st_det)
    st_rms = st_det / st_det.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    g_st_nrm, g_he_nrm = _probe(st_rms)

    raw_rms = float(st_det.pow(2).mean().sqrt().item())
    raw_l2 = float(st_det.norm(dim=-1).mean().item())
    raw_sact = float(st_det.abs().amax().item() / max(raw_rms, 1e-8))
    return {
        "state_rms": round(raw_rms, 4),
        "state_mean_l2": round(raw_l2, 2),
        "state_s_act": round(raw_sact, 2),
        "grad_ratio_raw_state_over_hent": round(g_st_raw / max(g_he_raw, 1e-9), 2),
        "grad_ratio_rmsnorm_state_over_hent": round(g_st_nrm / max(g_he_nrm, 1e-9), 2),
    }


def main():
    t0 = time.perf_counter()
    ckpt_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round4", "track4b")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validate all 6 pushed Schema v2.0 Track 4B receipts!
    receipt_paths = sorted(glob.glob(os.path.join(ckpt_dir, "*.result_v2.json")))
    receipt_checks = {}
    for rp in receipt_paths:
        with open(rp, "r", encoding="utf-8") as f:
            rec = json.load(f)
        ok, errs = validate_receipt_v2(rec)
        receipt_checks[os.path.basename(rp)] = "VALID" if ok else f"ERRORS: {errs}"
    print(f"=== Track 4B Receipt Validation: {sum(v == 'VALID' for v in receipt_checks.values())}/{len(receipt_checks)} VALID ===", flush=True)

    # 2. Build clean in-distribution WikiText-register encyclopedic prose slices (matching WikiText-103 training domain!)
    wiki_val_articles = [
        (
            " = Albert Einstein = \n\n Albert Einstein ( 14 March 1879 – 18 April 1955 ) was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time . "
            "Best known for developing the theory of relativity , Einstein also made important contributions to quantum mechanics , and was thus a central figure in the revolutionary reshaping of the scientific understanding of nature that modern physics accomplished in the first decades of the twentieth century . "
            "His mass–energy equivalence formula E = mc2 , which arises from special relativity , has been called the world's most famous equation . "
            "He received the 1921 Nobel Prize in Physics for his services to theoretical physics , and especially for his discovery of the law of the photoelectric effect , a pivotal step in the development of quantum theory . \n\n"
        ),
        (
            " = Apollo 11 = \n\n Apollo 11 ( July 16 – 24 , 1969 ) was the American spaceflight that first landed humans on the Moon . "
            "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20 , 1969 , at 20:17 UTC , and Armstrong became the first person to step onto the Moon's surface six hours and 39 minutes later , on July 21 at 02:56 UTC . "
            "Aldrin joined him 19 minutes later , and they spent about two and a quarter hours together exploring the site they had named Tranquility Base upon landing . "
            "Armstrong and Aldrin collected 47.5 pounds ( 21.5 kg ) of lunar material to bring back to Earth as pilot Michael Collins flew the Command Module Columbia in lunar orbit , and were on the Moon's surface for 21 hours , 36 minutes before lifting off to rejoin Columbia . \n\n"
        ),
        (
            " = Milky Way = \n\n The Milky Way is the galaxy that includes the Solar System , with the name describing the galaxy's appearance from Earth : a hazy band of light seen in the night sky formed from stars that cannot be individually distinguished by the naked eye . "
            "The Milky Way is a barred spiral galaxy with a D25 isophotal diameter estimated at 26.8 kiloparsecs ( 87,400 light-years ) , but only about 1,000 light-years thick at the spiral arms . "
            "Recent simulations suggest that a dark matter area , also containing some visible stars , may extend up to a diameter of almost 2 million light-years . "
            "The Milky Way has several satellite galaxies and is part of the Local Group of galaxies , which form part of the Virgo Supercluster , which is itself a component of the Laniakea Supercluster . \n\n"
        ),
        (
            " = Japan = \n\n Japan is an island country in East Asia . Located in the Pacific Ocean off the northeast coast of the Asian mainland , it is bordered on the west by the Sea of Japan and extends from the Sea of Okhotsk in the north to the East China Sea in the south . "
            "The Japanese archipelago consists of four major islands alongside thousands of smaller islands , covering 377,975 square kilometers . "
            "Tokyo is the country's capital and largest city , followed by Yokohama , Osaka , Nagoya , Sapporo , Fukuoka , Kobe , and Kyoto . "
            "Japan has a population of over 123 million as of 2024 , making it the eleventh-most populous country in the world , as well as one of the most densely populated nations on Earth . \n\n"
        ),
    ]
    wiki_cal_articles = [
        (
            " = Isaac Newton = \n\n Sir Isaac Newton ( 25 December 1642 – 20 March 1727 ) was an English polymath active as a mathematician , physicist , astronomer , alchemist , theologian , and author who was described in his time as a natural philosopher . "
            "He was a key figure in the Scientific Revolution and the Enlightenment that followed . "
            "His pioneering book Philosophiae Naturalis Principia Mathematica ( Mathematical Principles of Natural Philosophy ) , first published in 1687 , consolidated many previous results and established classical mechanics . "
            "Newton also made seminal contributions to optics , and shares credit with German mathematician Gottfried Wilhelm Leibniz for formulating infinitesimal calculus . \n\n"
        ),
        (
            " = Solar System = \n\n The Solar System is the gravitationally bound system of the Sun and the objects that orbit it . "
            "It formed about 4.6 billion years ago when a dense region of a molecular cloud collapsed , forming the Sun and a protoplanetary disc . "
            "The Sun is a typical star that maintains a balanced equilibrium by the fusion of hydrogen into helium at its core , releasing this energy from its outer photosphere . "
            "The largest objects that orbit the Sun are the eight planets . In order from the Sun , they are four terrestrial planets ( Mercury , Venus , Earth and Mars ) ; two gas giants ( Jupiter and Saturn ) ; and two ice giants ( Uranus and Neptune ) . \n\n"
        ),
        (
            " = DNA = \n\n Deoxyribonucleic acid ( DNA ) is a polymer composed of two polynucleotide chains that coil around each other to form a double helix . "
            "The polymer carries genetic instructions for the development , functioning , growth and reproduction of all known organisms and many viruses . "
            "DNA and ribonucleic acid ( RNA ) are nucleic acids . Alongside proteins , lipids and complex carbohydrates , nucleic acids are one of the four major types of macromolecules that are essential for all known forms of life . "
            "The two DNA strands are known as polynucleotides as they are composed of simpler monomeric units called nucleotides . \n\n"
        ),
        (
            " = World Wide Web = \n\n The World Wide Web ( WWW or simply the Web ) is an information system that enables content sharing over the Internet through user-friendly ways meant to appeal to users beyond IT specialists and hobbyists . "
            "It allows documents and other web resources to be accessed over the Internet according to specific rules of the Hypertext Transfer Protocol ( HTTP ) . "
            "The Web was invented by English computer scientist Tim Berners-Lee while at CERN in 1989 and opened to the public in 1991 . "
            "It was conceived as a universal linked information system that linked hypertext documents across distributed computer networks worldwide . \n\n"
        ),
    ]

    # Build LOO cold n-gram hash from repo technical/encyclopedic prose + calibration articles (strictly disjoint from val!)
    hash_blobs = [a.encode("utf-8") for a in wiki_cal_articles]
    for md_p in sorted(glob.glob(os.path.join(_REPO_ROOT, "reports", "*.md"))):
        with open(md_p, "rb") as f:
            hash_blobs.append(f.read())
    hash_corpus = np.frombuffer(b"\n".join(hash_blobs), dtype=np.uint8).astype(np.int64)
    hash_tier = LOOColdNgramHashTier(hash_corpus, max_entries=60000)

    def _pack_articles(articles: List[str], L: int = 256) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        xs, ys = [], []
        for a in articles:
            arr = np.frombuffer(a.encode("utf-8"), dtype=np.uint8).astype(np.int64)
            xs.append(arr[:L])
            ys.append(arr[1 : L + 1])
        x_np = np.stack(xs, axis=0)
        y_np = np.stack(ys, axis=0)
        return torch.from_numpy(x_np), torch.from_numpy(y_np), x_np

    x_cal, y_cal, x_cal_np = _pack_articles(wiki_cal_articles, L=256)
    x_val, y_val, x_val_np = _pack_articles(wiki_val_articles, L=256)
    lp_hash_cal = hash_tier.query_batch(x_cal_np, leave_one_out=False)[:, 64:].float()
    lp_hash_val = hash_tier.query_batch(x_val_np, leave_one_out=False)[:, 64:].float()
    y_cal_h = y_cal[:, 64:]
    y_val_h = y_val[:, 64:]

    def _eval_bpb(mod: nn.Module, x: torch.Tensor = x_val, y: torch.Tensor = y_val, K: int = 4) -> float:
        mod.eval()
        with torch.no_grad():
            try:
                logits = mod(x, K=K)["logits"]
            except TypeError:
                logits = mod(x)["logits"]
            loss = F.cross_entropy(logits[:, 64:].reshape(-1, 256), y[:, 64:].reshape(-1))
            return float(loss.item() / math.log(2.0))

    models_audit: Dict[str, Any] = {}
    for mname in ["carbonbrain_v3_fast", "flat_deltanet_28m", "alibi_gpt_28m"]:
        tm = time.perf_counter()
        print(f"\n--- Auditing 28.00M {mname} (strict=True) ---", flush=True)
        model = load_28m_checkpoint(mname, ckpt_dir)
        n_p, _ = count_params(model)

        # Forward with state for geometry + gate fairness audit
        with torch.no_grad():
            out_cal = model(x_cal, K=4, return_state=True) if mname == "carbonbrain_v3_fast" else model(x_cal, return_state=True)
            out_val = model(x_val, K=4, return_state=True) if mname == "carbonbrain_v3_fast" else model(x_val, return_state=True)
        lp_cal_fp = F.log_softmax(out_cal["logits"][:, 64:].float(), dim=-1)
        lp_val_fp = F.log_softmax(out_val["logits"][:, 64:].float(), dim=-1)
        bpb_fp32 = round(float(F.nll_loss(lp_val_fp.reshape(-1, 256), y_val_h.reshape(-1)).item() / math.log(2.0)), 4)

        # Activation geometry
        geom = analyze_activation_geometry(model, x_val[:2], K=4 if mname == "carbonbrain_v3_fast" else None)

        # Quantization suite: PT-W4A4, PC/PTk-W4A4, SKIP ff_out PC/PTk-W4A4, SmoothQuant(0.5) PC/PTk-W4A4
        pt_w4 = eval_quant_mode(model, lambda m: _eval_bpb(m), mode="per_tensor_w4a4")["bpb"]
        pc_w4 = eval_quant_mode(model, lambda m: _eval_bpb(m), mode="per_ch_w4_per_tok_a4")["bpb"]
        skip_ff = eval_skip_ff_out_pc_ptk(model, lambda m: _eval_bpb(m))
        act_max = calibrate_linear_act_absmax(model, x_cal[:2])
        sq05_pc = eval_quant_mode(model, lambda m: _eval_bpb(m), mode="smoothquant_per_ch_w4_per_tok_a4", calib_act_max=act_max, sq_alpha=0.5)["bpb"]

        # Gate fairness audit (state-norm bias + fair 3-param entropy gate in FP32 AND PC/PTk-W4A4!)
        gate_bias = measure_gate_proj_grad_bias(out_val["state"][:, 64:], lp_val_fp, lp_hash_val, y_val_h)
        fair_fp32 = fit_and_eval_fair_entropy_gate(lp_cal_fp, lp_hash_cal, y_cal_h, lp_val_fp, lp_hash_val, y_val_h)

        # Also run fair entropy gate under PC/PTk-W4A4!
        qm_pc = copy.deepcopy(model).eval()
        hooks = []
        for mod in qm_pc.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
                if mod.bias is not None:
                    mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

                def _pre(_m, inputs):
                    if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                        return (sym_quant_per_token(inputs[0], bits=4),) + tuple(inputs[1:])
                    return inputs

                hooks.append(mod.register_forward_pre_hook(_pre))
        try:
            with torch.no_grad():
                lp_cal_q = F.log_softmax((qm_pc(x_cal, K=4) if mname == "carbonbrain_v3_fast" else qm_pc(x_cal))["logits"][:, 64:].float(), dim=-1)
                lp_val_q = F.log_softmax((qm_pc(x_val, K=4) if mname == "carbonbrain_v3_fast" else qm_pc(x_val))["logits"][:, 64:].float(), dim=-1)
        finally:
            for h in hooks:
                h.remove()
        fair_pc_w4 = fit_and_eval_fair_entropy_gate(lp_cal_q, lp_hash_cal, y_cal_h, lp_val_q, lp_hash_val, y_val_h)

        row = {
            "params": n_p,
            "strict_load": True,
            "zero_shot_bpb_fp32": bpb_fp32,
            "pt_w4a4_bpb": pt_w4,
            "delta_pt_w4a4": round(pt_w4 - bpb_fp32, 4),
            "pc_ptk_w4a4_bpb": pc_w4,
            "delta_pc_ptk_w4a4": round(pc_w4 - bpb_fp32, 4),
            "skip_ff_out_pc_ptk_bpb": skip_ff,
            "delta_skip_ff_out": round(skip_ff - bpb_fp32, 4),
            "sq05_pc_ptk_bpb": sq05_pc,
            "delta_sq05_pc_ptk": round(sq05_pc - bpb_fp32, 4),
            "peak_s_act": geom["peak_s_act"],
            "peak_s_resid": geom["peak_s_resid_lower_bound"],
            "peak_kappa4": geom["peak_excess_kurtosis"],
            "gate_proj_forensics": gate_bias,
            "fair_entropy_fusion_fp32": fair_fp32,
            "fair_entropy_fusion_pc_w4": fair_pc_w4,
            "audit_s": round(time.perf_counter() - tm, 1),
        }

        # K=1..32 Contraction Tube on carbonbrain_v3_fast!
        if mname == "carbonbrain_v3_fast":
            tube_fp32, tube_ptw4 = {}, {}
            qm_pt = copy.deepcopy(model).eval()
            hooks_pt = []
            for mod in qm_pt.modules():
                if isinstance(mod, nn.Linear):
                    mod.weight.data.copy_(sym_quant_per_tensor(mod.weight.data, bits=4))
                    if mod.bias is not None:
                        mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

                    def _pre_pt(_m, inputs):
                        if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                            return (sym_quant_per_tensor(inputs[0], bits=4),) + tuple(inputs[1:])
                        return inputs

                    hooks_pt.append(mod.register_forward_pre_hook(_pre_pt))
            try:
                x_t, y_t = x_val[:2], y_val[:2]
                for k_val in [1, 2, 4, 6, 8, 12, 16, 32]:
                    tube_fp32[f"K{k_val}"] = round(_eval_bpb(model, x_t, y_t, K=k_val), 4)
                    tube_ptw4[f"K{k_val}"] = round(_eval_bpb(qm_pt, x_t, y_t, K=k_val), 4)
            finally:
                for h in hooks_pt:
                    h.remove()
            row["k_contraction_tube_fp32"] = tube_fp32
            row["k_contraction_tube_pt_w4a4"] = tube_ptw4
            print(f"  [K=1..32 Tube FP32]   {tube_fp32}", flush=True)
            print(f"  [K=1..32 Tube PT-W4]  {tube_ptw4}", flush=True)

        models_audit[mname] = row
        print(
            f"  [{mname:20s} | {n_p}p | {row['audit_s']}s] FP32={bpb_fp32:.4f} | PT-W4={pt_w4:.4f}({pt_w4-bpb_fp32:+.4f}) | "
            f"PC/PTk={pc_w4:.4f}({pc_w4-bpb_fp32:+.4f}) | SKIP_FF={skip_ff:.4f}({skip_ff-bpb_fp32:+.4f}) | SQ05={sq05_pc:.4f}",
            flush=True,
        )
        print(
            f"    Geometry: S_act={row['peak_s_act']['s_act']}({row['peak_s_act']['module']}) | "
            f"S_res={row['peak_s_resid']['s_resid_sq_lower_bound']} | k4={row['peak_kappa4']['excess_kurtosis']}",
            flush=True,
        )
        print(
            f"    Gate Forensics: state_L2={gate_bias['state_mean_l2']} | state_S={gate_bias['state_s_act']} | "
            f"grad_raw={gate_bias['grad_ratio_raw_state_over_hent']}x -> grad_RMSNorm={gate_bias['grad_ratio_rmsnorm_state_over_hent']}x | "
            f"FairFusion(FP32/PC-W4)={fair_fp32['fair_entropy_gate_bpb']}/{fair_pc_w4['fair_entropy_gate_bpb']} (gain={fair_fp32['gain_from_hash']:+.4f})",
            flush=True,
        )

    out = {
        "audit": "round5_phase51_track4b_28m_hostile_audit",
        "audited_commit": "c386c7a",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "receipt_validation": receipt_checks,
        "models": models_audit,
    }
    out_path = os.path.join(out_dir, "audit_track4b_28m.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE in {out['elapsed_s']}s] Saved Track 4B 28M hostile audit -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
