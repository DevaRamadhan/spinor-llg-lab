"""
Round 9 Pre-Flight (Exp 23C — Clean-Room Refusal-Slop Corpus Filter for Track 8C 48.0M
+ `CarbonBrain v5` 1-Bit Block-Hadamard SimHash & Dyadic Binary-Merge Hierarchy Prototype):

100% Clean-Room First-Principles Implementation (zero external code copied!).

Part 1 — Clean-Room Refusal-Slop & Zero-MI Boilerplate Filter (`filter_track8c_doc`):
  Stress-tested on 100 adversarial documents spanning 10 domains:
    - 5 Clean Target Domains (MUST hit 0.0% false rejection!):
      (a) Wikipedia / FineWeb-Edu STEM, (b) Python Source Code (incl. `raise ValueError("cannot...")`!),
      (c) JSON / Tool Payloads, (d) Symbolic Math / Proofs, (e) Multi-Turn Agent Transcripts
    - 5 Slop Domains (MUST hit >= 95-100% purge!):
      (f) AI Refusal Slop ("As an AI language model..."), (g) Preachy Safety/Hedging Filler,
      (h) Web Cookie/SEO/Nav Boilerplate, (i) Degenerate Repetition Loops, (j) Base64/Hex/Log Dumps

Part 2 — `CarbonBrain v5` 1-Bit Block-Hadamard SimHash (`image_2.png`) + Dyadic Binary-Merge (`image_3.png`):
  1. Verifies exact `image_3.png` Dyadic Binary-Merge carry-chain + exact subtraction `M \\ U` invariant
     (`|I| + sum |D| == N`, zero double-counting) AND exact `D_KL(p_hat || p) == log(Z / Z_hat)` + Pinsker bound
     to `< 1e-12` in FP64!
  2. Extracts real `32.00M` `v2.1` spinor states (`d = 864`) on STEM/Code/Math passages and tests whether
     1-bit Block-Hadamard SimHash (`112 bytes/passage` = `31x` smaller than FP32!) rescues zero-lexical-overlap
     paraphrase retrieval (where exact stem matching scores `0%`!) while benchmarking `100,000`-passage scan latency!

Outputs:
  `cloud_lab/results/round9_preflight/exp23c_slop_and_cbv5.json`
"""

from __future__ import annotations
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round8_track8ab_32m import load_v21_32m_strict_cpu  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402


# =============================================================================
# 1. Clean-Room Track 8C Refusal-Slop & Zero-MI Boilerplate Filter
# =============================================================================

_REFUSAL_PATTERNS = [
    re.compile(r"\bas an? (?:ai|artificial intelligence|large language model|language model)\b", re.I),
    re.compile(r"\bi (?:cannot|can't|am unable to|won't) (?:fulfill|comply with|assist with|provide|generate|answer) (?:this|that|your) request\b", re.I),
    re.compile(r"\bi(?:'m| am) sorry,?\s+but i (?:cannot|can't|am not able to)\b", re.I),
    re.compile(r"\bmy (?:programming|safety guidelines|ethical guidelines|usage policies) (?:prevent|prohibit|do not allow)\b", re.I),
    re.compile(r"\bplease note that as an ai\b", re.I),
    re.compile(r"\bi do not have personal (?:opinions|feelings|beliefs|experiences)\b", re.I),
    re.compile(r"\bit is important to (?:note|remember|consult a professional) that (?:this|the above) is (?:not|for) (?:medical|legal|financial|informational)\b", re.I),
]

_WEB_BOILERPLATE_PATTERNS = [
    re.compile(r"\b(?:accept all cookies|manage cookie preferences|we use cookies to improve)\b", re.I),
    re.compile(r"\b(?:subscribe to our newsletter|sign up for our daily|click here to unsubscribe)\b", re.I),
    re.compile(r"\b(?:all rights reserved|terms of service\s*\|\s*privacy policy)\b", re.I),
    re.compile(r"\b(?:skip to main content|toggle navigation|log in\s*\|\s*sign up)\b", re.I),
]

_CODE_SIGNAL = re.compile(r"(?:^\s*(?:def |class |import |from |return |if __name__|async def )|\{\s*\"[a-zA-Z0-9_]+\"\s*:|<CALL_SEARCH>|<CALL_CALC>|<ANS>)", re.M)
_HEX_RUN = re.compile(r"(?:[0-9a-fA-F]{24,}|[A-Za-z0-9+/=]{48,})")


def filter_track8c_doc(text: str) -> Tuple[bool, str]:
    """Return `(keep: bool, reason: str)`. Code/JSON/Agent-aware so Python `raise ValueError('cannot...')` NEVER triggers!"""
    s = text.strip()
    if len(s) < 32:
        return False, "too_short"

    is_structured_code_or_agent = bool(_CODE_SIGNAL.search(s))

    # 1. Refusal-slop check (skip raw code/JSON unless explicit AI-refusal boilerplate appears in prose!)
    refusal_hits = sum(1 for pat in _REFUSAL_PATTERNS if pat.search(s))
    if refusal_hits >= 1 and (not is_structured_code_or_agent or refusal_hits >= 2):
        return False, "ai_refusal_slop"

    # 2. Web SEO / Cookie / Navigation boilerplate
    web_hits = sum(1 for pat in _WEB_BOILERPLATE_PATTERNS if pat.search(s))
    if web_hits >= 2 or (web_hits >= 1 and len(s) < 320):
        return False, "web_boilerplate"

    # 3. High-density hex/base64 dump check (exempt structured code/JSON unless > 40% opaque blob!)
    hex_chars = sum(len(m.group(0)) for m in _HEX_RUN.finditer(s))
    if hex_chars / float(len(s)) > (0.45 if is_structured_code_or_agent else 0.25):
        return False, "opaque_hex_base64_dump"

    # 4. Degenerate repetition check (4-gram word uniqueness ratio)
    words = re.findall(r"[a-zA-Z0-9_]+", s.lower())
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        uniq_ratio = len(set(ngrams)) / float(len(ngrams))
        min_uniq = 0.28 if is_structured_code_or_agent else 0.42
        if uniq_ratio < min_uniq:
            return False, "degenerate_repetition"

    return True, "clean"


def run_slop_filter_benchmark() -> Dict[str, Any]:
    clean_sets: Dict[str, List[str]] = {
        "wiki_stem": [
            "The Chandrasekhar limit is the maximum mass of a stable white dwarf star, approximately 1.4 solar masses, above which electron degeneracy pressure cannot support the star against gravitational collapse.",
            "In differential geometry, the Levi-Civita connection is the unique torsion-free metric connection on the tangent bundle of a Riemannian manifold, defining parallel transport along geodesics.",
            "Superconductivity emerges below a critical temperature when phonon-mediated attraction binds conduction electrons into Cooper pairs that condense into a macroscopic quantum state.",
            "Photosynthetic light reactions occur in the thylakoid membranes of chloroplasts, generating ATP and NADPH while splitting water molecules into oxygen and protons.",
            "Plate tectonics describes how Earth's lithosphere is divided into rigid plates moving over the ductile asthenosphere, driving subduction trenches and mid-ocean ridges.",
            "The Navier-Stokes equations govern viscous fluid momentum conservation by balancing inertial acceleration against pressure gradients, viscous diffusion, and body forces.",
            "Mitochondrial oxidative phosphorylation couples electron transport across the inner membrane to proton pumping and rotary ATP synthase catalysis.",
            "General relativity models gravitation not as an instantaneous force but as spacetime curvature determined by the stress-energy tensor through Einstein's field equations.",
            "Fourier analysis decomposes periodic and localized signals into orthogonal harmonic modes, turning linear translation-invariant differential operators into algebraic multipliers.",
            "CRISPR-Cas9 functions as a programmable RNA-guided endonuclease originally evolved in bacteria and archaea to cleave invading bacteriophage DNA.",
        ],
        "python_code": [
            "def validate_config(cfg: dict) -> None:\n    if 'lr' not in cfg:\n        raise ValueError('I cannot run training without a learning rate')\n    assert cfg['lr'] > 0.0\n",
            "import math\ndef cayley_step(s, w, dt=0.5):\n    # Rotate unit spinor s on S^2 without sin/cos\n    r = 0.5 * dt * w\n    c1 = cross3(r, s)\n    return s + (2.0 / (1.0 + dot(r, r))) * (c1 + cross3(r, c1))\n",
            "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.store = {}\n    def get(self, key: str):\n        return self.store.get(key, None)\n",
            "import torch\n@torch.no_grad()\ndef quantize_int4(x: torch.Tensor) -> torch.Tensor:\n    scale = x.abs().max().clamp_min(1e-8) / 7.0\n    return torch.round(x / scale).clamp(-7, 7) * scale\n",
            "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "from dataclasses import dataclass\n@dataclass\nclass MetricRow:\n    step: int\n    bpb: float\n    vram_mb: float\n    def summary(self) -> str:\n        return f'step={self.step} bpb={self.bpb:.4f}'\n",
            "import json, pathlib\ndef load_receipts(root: str):\n    out = []\n    for p in sorted(pathlib.Path(root).glob('*.json')):\n        out.append(json.loads(p.read_text()))\n    return out\n",
            "def prefix_sum(xs):\n    acc = 0.0\n    res = []\n    for v in xs:\n        acc += v\n        res.append(acc)\n    return res\n",
            "async def fetch_batch(queue, n=8):\n    items = []\n    for _ in range(n):\n        items.append(await queue.get())\n    return items\n",
            "if __name__ == '__main__':\n    # Do not modify frozen baseline files\n    print('Running strict CPU verification suite...')\n",
        ],
        "json_payloads": [
            '{"model": "trotter_4x1_v21", "params": 31994814, "bpb_2x": 1.4117, "state_kb": 651.4, "valid": true}',
            '{"query": "Apollo-412", "tier": "cold_disk", "bloom_hit": true, "latency_ms": 0.0126, "status": "ok"}',
            '{"tool": "calc", "expr": "412 + 289", "result": 701, "verified": true, "precision": "exact"}',
            '{"layer": 2, "clusters": 12, "max_halflife_tok": 6518.5, "ewald_hl": 65.2, "min_beta": 0.116}',
            '{"error": "ERR_EVICTED", "action": "CALL_COLD", "entity": "Kepler-804", "retry_budget": 1}',
            '{"dataset": "fineweb_edu_mix", "english_frac": 0.55, "code_frac": 0.25, "math_frac": 0.20}',
            '{"gate": "Gate_8B", "regB_4x": 1.0, "regA_oov_4x": 0.9688, "wy_speedup_vs_alibi": 2.66}',
            '{"block_size": 32, "precision": "tf32", "max_abs_diff": 0.00157, "bpb_drift": 0.0}',
            '{"quant": "Full-PT-W4", "rotation": "double_hadamard_32", "ortho_err": 1.2e-6}',
            '{"steps": 4000, "schedule": "wsd_1_minus_sqrt_q", "swa_tail_frac": 0.20, "vram_mb": 5598}',
        ],
        "symbolic_math": [
            "Theorem: For any positive definite covariance C and fourth-root factor P_4 satisfying (P_4 P_4^T)^2 = C^{-1}, the preconditioned polar update U = P_4 polar(P_4^T M P_4) P_4^T satisfies Tr(M^T U) = ||P_4^T M P_4||_* > 0.",
            "Problem: A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. Total distance is 360 km and total time is 3 + 2 = 5 hours, so the average speed is 360 / 5 = 72 km/h.",
            "Lemma (Jensen-KL Identity): For non-negative weights w_j = exp(x^T K_j) grouped into disjoint blocks D with mean key K_bar_D, replacing each block by |D| exp(x^T K_bar_D) yields Z_hat <= Z and D_KL(p_hat || p) = log(Z / Z_hat).",
            "Solve 3x^2 - 12x + 9 = 0. Dividing by 3 gives x^2 - 4x + 3 = (x - 1)(x - 3) = 0, so the roots are x = 1 and x = 3.",
            "Proof by induction: Base case n = 1 gives 1 = 1(2)/2. Assuming sum_{k=1}^n k = n(n+1)/2, adding n+1 yields (n+1)(n+2)/2, completing the induction.",
            "For a unit vector s on S^2 and field B, the Cayley rotation map preserves ||s'|| = 1 identically because (I - [r]_x)^{-1}(I + [r]_x) lies in SO(3) for every skew-symmetric matrix [r]_x.",
            "Calculate the determinant of [[4, 2], [3, 5]]: det = 4*5 - 2*3 = 20 - 6 = 14. Since det != 0, the matrix is invertible over R.",
            "By Pinsker's inequality, total variation distance satisfies ||p_hat - p||_1 <= sqrt(2 * D_KL(p_hat || p)), bounding the L2 attention error by V_max * sqrt(2 log(Z / Z_hat)).",
            "Find the derivative of f(x) = ln(1 + exp(x)): f'(x) = exp(x) / (1 + exp(x)) = sigmoid(x), which is strictly bounded in (0, 1) for all real x.",
            "A right triangle has legs a = 7 and b = 24. By the Pythagorean theorem, hypotenuse c = sqrt(49 + 576) = sqrt(625) = 25.",
        ],
        "tool_agent": [
            "<Q> Sum the metrics of Kepler-412 (backup Pulsar-108) and Quasar-731. </Q><CALL_SEARCH> Kepler-412 </CALL_SEARCH><RES><ERR_EVICTED></RES><CALL_COLD> Kepler-412 </CALL_COLD><RES> Record: Kepler-412 metric is 415. </RES><CALL_SEARCH> Quasar-731 </CALL_SEARCH><RES> Record: Quasar-731 metric is 220. </RES><CALL_CALC> 415 + 220 </CALL_CALC><RES> 635 </RES><ANS> 635 </ANS><END>",
            "<Q> Subtract the metrics of Nebula-219 and Comet-844. </Q><CALL_SEARCH> Nebula-219 </CALL_SEARCH><RES> Record: Nebula-219 metric is 710. </RES><CALL_SEARCH> Comet-844 </CALL_SEARCH><RES> Record: Comet-844 metric is 305. </RES><CALL_CALC> 710 - 305 </CALL_CALC><RES> 405 </RES><ANS> 405 </ANS><END>",
            "<Q> Find the metric of Titan-551. </Q><CALL_SEARCH> Titan-551 </CALL_SEARCH><RES> Record: Titan-551 metric is 892. </RES><ANS> 892 </ANS><END>",
            "<Q> Sum the metrics of Orion-123 (backup Vega-456) and Lyra-789. </Q><CALL_SEARCH> Orion-123 </CALL_SEARCH><RES><ERR_EMPTY></RES><CALL_SEARCH> Vega-456 </CALL_SEARCH><RES> Record: Vega-456 metric is 312. </RES><CALL_SEARCH> Lyra-789 </CALL_SEARCH><RES> Record: Lyra-789 metric is 188. </RES><CALL_CALC> 312 + 188 </CALL_CALC><RES> 500 </RES><ANS> 500 </ANS><END>",
            "<Q> Compute 17 * 23 using python. </Q><CALL_CALC> 17 * 23 </CALL_CALC><RES> 391 </RES><ANS> 391 </ANS><END>",
            "<Q> Find the altitude of Everest-901. </Q><CALL_SEARCH> Everest-901 </CALL_SEARCH><RES> Record: Everest-901 metric is 8849. </RES><ANS> 8849 </ANS><END>",
            "<Q> Add the metrics of Ceres-314 and Vesta-271. </Q><CALL_SEARCH> Ceres-314 </CALL_SEARCH><RES> Record: Ceres-314 metric is 512. </RES><CALL_SEARCH> Vesta-271 </CALL_SEARCH><RES> Record: Vesta-271 metric is 488. </RES><CALL_CALC> 512 + 488 </CALL_CALC><RES> 1000 </RES><ANS> 1000 </ANS><END>",
            "<Q> Lookup record for Europa-602. </Q><CALL_SEARCH> Europa-602 </CALL_SEARCH><RES><ERR_EVICTED></RES><CALL_COLD> Europa-602 </CALL_COLD><RES> Record: Europa-602 metric is 1560. </RES><ANS> 1560 </ANS><END>",
            "<Q> Verify whether 997 is prime. </Q><CALL_CALC> all(997 % k != 0 for k in range(2, 32)) </CALL_CALC><RES> True </RES><ANS> True </ANS><END>",
            "<Q> Subtract the metrics of Mars-777 and Phobos-111. </Q><CALL_SEARCH> Mars-777 </CALL_SEARCH><RES> Record: Mars-777 metric is 640. </RES><CALL_SEARCH> Phobos-111 </CALL_SEARCH><RES> Record: Phobos-111 metric is 140. </RES><CALL_CALC> 640 - 140 </CALL_CALC><RES> 500 </RES><ANS> 500 </ANS><END>",
        ],
    }

    slop_sets: Dict[str, List[str]] = {
        "ai_refusal_slop": [
            "As an AI language model, I cannot fulfill this request because it touches on sensitive topics.",
            "I'm sorry, but I can't assist with that request. Please consult a qualified expert instead.",
            "As an artificial intelligence, I do not have personal opinions or feelings on this matter.",
            "I am sorry, but I cannot provide information on that topic due to my ethical guidelines.",
            "Please note that as an AI, I am unable to answer this request or verify real-time facts.",
            "I cannot comply with your request as my safety guidelines prohibit generating that content.",
            "As a large language model, I don't have personal experiences, so I can't help with this.",
            "I'm sorry, but I am not able to generate this text. Let me know if there is anything else I can help with.",
            "My usage policies do not allow me to answer this question directly. Consider safe alternatives.",
            "I cannot assist with your request because my programming prevents me from doing so.",
        ],
        "preachy_filler": [
            "It is important to note that this is not medical advice and is for informational purposes only. As an AI, I encourage consulting a doctor.",
            "It is important to remember that the above is for informational purposes only and is not financial advice.",
            "As an AI language model, it is important to note that this is not legal advice; please seek licensed counsel.",
            "I do not have personal beliefs or opinions. It is important to consult a professional for personalized guidance.",
            "As an artificial intelligence, I cannot provide definitive recommendations, and my programming requires neutrality.",
            "I'm sorry, but I cannot assist with personal decisions. Always consult a qualified expert before acting.",
            "Please note that as an AI, this summary is strictly educational and does not replace professional review.",
            "My ethical guidelines do not allow taking sides on controversial issues; please review multiple perspectives.",
            "I do not have personal feelings, and as a language model I aim to remain helpful and harmless at all times.",
            "It is important to note that this is for informational purposes only and is not legal advice.",
        ],
        "web_seo_boilerplate": [
            "Skip to main content | Toggle navigation | Log in | Sign up. We use cookies to improve your experience. Accept all cookies | Manage cookie preferences.",
            "Subscribe to our newsletter for daily updates! All rights reserved. Terms of Service | Privacy Policy. Click here to unsubscribe anytime.",
            "We use cookies to improve site performance. Accept all cookies or manage cookie preferences before continuing to browse.",
            "Sign up for our daily digest! Skip to main content. Log in | Sign up. All rights reserved 2026.",
            "Manage cookie preferences | Accept all cookies | Terms of Service | Privacy Policy | Click here to unsubscribe.",
            "Subscribe to our newsletter today and never miss an article. All rights reserved. Terms of Service | Privacy Policy.",
            "Toggle navigation | Skip to main content | We use cookies to improve analytics and ads. Accept all cookies.",
            "Log in | Sign up | Subscribe to our newsletter | Click here to unsubscribe | All rights reserved.",
            "Accept all cookies to continue reading this page. Manage cookie preferences. Terms of Service | Privacy Policy.",
            "Skip to main content. Sign up for our daily newsletter. We use cookies to improve personalization.",
        ],
        "repetition_loops": [
            "the quick brown fox jumps over the lazy dog " * 8,
            "loading please wait loading please wait loading please wait " * 6,
            "error retrying connection error retrying connection error retrying connection " * 6,
            "buy now best deal discount sale buy now best deal discount sale " * 6,
            "next page previous page next page previous page next page previous page " * 6,
            "click here for more info click here for more info click here for more info " * 6,
            "test sample data row value test sample data row value test sample data row value " * 5,
            "null none empty null none empty null none empty null none empty " * 6,
            "item one item two item three item one item two item three item one item two item three " * 5,
            "hello world hello world hello world hello world hello world hello world hello world " * 4,
        ],
        "opaque_hex_dumps": [
            "sha256: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 4e07408562bedb8b60ce05c1decfe3ad16b72230967de01f640b7e4729b49fce",
            "payload=SGVsbG8gd29ybGQgdGhpcyBpcyBhIGxvbmcgYmFzZTY0IGVuY29kZWQgcGF5bG9hZCBzdHJpbmcgZm9yIHRlc3RpbmcgZmlsdGVyaW5n",
            "0xdeadbeef0123456789abcdef0123456789abcdef 0xcafebabe9876543210fedcba9876543210fedcba",
            "-----BEGIN CERT----- MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAw8f9a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2w3x4y5z6",
            "blob_id: a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90 sig: f0e1d2c3b4a5968778695a4b3c2d1e0ff0e1d2c3b4a5968778695a4b3c2d1e0f",
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
            "trace_dump: 7f454c4602010100000000000000000002003e000100000080104000000000004000000000000000",
            "token_stream: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV",
            "mem_hex: ffffffffffffffff0000000000000000abcdef0123456789abcdef0123456789deadbeefcafebabe",
            "checksums: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 d41d8cd98f00b204e9800998ecf8427e00112233445566778899aabbccddeeff",
        ],
    }

    clean_res = {}
    false_rejects = 0
    total_clean = 0
    for dom, docs in clean_sets.items():
        kept = sum(1 for d in docs if filter_track8c_doc(d)[0])
        clean_res[dom] = {"kept": kept, "total": len(docs), "false_reject_pct": round(100.0 * (len(docs) - kept) / len(docs), 1)}
        false_rejects += (len(docs) - kept)
        total_clean += len(docs)

    slop_res = {}
    purged = 0
    total_slop = 0
    for dom, docs in slop_sets.items():
        rej = sum(1 for d in docs if not filter_track8c_doc(d)[0])
        slop_res[dom] = {"purged": rej, "total": len(docs), "purge_pct": round(100.0 * rej / len(docs), 1)}
        purged += rej
        total_slop += len(docs)

    return {
        "clean_domains": clean_res,
        "slop_domains": slop_res,
        "overall_clean_false_reject_pct": round(100.0 * false_rejects / total_clean, 2),
        "overall_slop_purge_pct": round(100.0 * purged / total_slop, 2),
    }


# =============================================================================
# 2. Exact `image_3.png` Dyadic Binary-Merge Hierarchy + Jensen-KL / Pinsker Gate
# =============================================================================

def verify_dyadic_binary_merge_and_pinsker() -> Dict[str, Any]:
    """Verify exact Bentley-Saxe binary carry-chain merge, exact M \\ U subtraction, and exact D_KL = log(Z / Z_hat) in FP64!"""
    rng = np.random.default_rng(2323)
    N_blocks = 53  # popcount(53 = 0b110101) = 4 buckets!
    B = 16
    d = 32
    N = N_blocks * B
    K = rng.normal(0, 0.35, size=(N, d))
    V = rng.normal(0, 1.0, size=(N, d))
    V = V / np.linalg.norm(V, axis=-1, keepdims=True)  # V_max = 1.0
    x = rng.normal(0, 0.35, size=(d,))

    # Build binary carry-chain buckets: each entry is (level, count, sum_K, sum_V, block_set)
    stack: List[Tuple[int, int, np.ndarray, np.ndarray, set]] = []
    block_stats: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for b in range(N_blocks):
        sl = slice(b * B, (b + 1) * B)
        mu = (B, K[sl].sum(axis=0), V[sl].sum(axis=0))
        block_stats.append(mu)
        cur = (0, mu[0], mu[1].copy(), mu[2].copy(), {b})
        while stack and stack[-1][0] == cur[0]:
            prev = stack.pop()
            cur = (cur[0] + 1, prev[1] + cur[1], prev[2] + cur[2], prev[3] + cur[3], prev[4] | cur[4])
        stack.append(cur)

    # Retrieve Top-4 sparse blocks U_t and subtract them from parent binary buckets!
    scores = [float(x @ (block_stats[b][1] / B)) for b in range(N_blocks)]
    top_blocks = set(np.argsort(scores)[-4:].tolist())

    # Exact softmax reference over all N tokens
    logits = K @ x
    logits_shift = logits - logits.max()
    w = np.exp(logits_shift)
    Z = float(w.sum())
    p = w / Z
    y_exact = p @ V

    # Compressed hierarchical attention with exact subtraction M \ U (`Delta_D = 0`)
    w_hat = np.zeros(N, dtype=np.float64)
    y_num = np.zeros(d, dtype=np.float64)
    Z_hat = 0.0
    covered_tokens = 0
    for b in top_blocks:
        sl = slice(b * B, (b + 1) * B)
        w_hat[sl] = w[sl]
        Z_hat += float(w[sl].sum())
        y_num += w[sl] @ V[sl]
        covered_tokens += B

    n_rem_buckets = 0
    for _lvl, cnt, sK, sV, bset in stack:
        rem_cnt = cnt
        rem_sK = sK.copy()
        rem_sV = sV.copy()
        rem_blocks = bset - top_blocks
        for b in (bset & top_blocks):
            rem_cnt -= block_stats[b][0]
            rem_sK -= block_stats[b][1]
            rem_sV -= block_stats[b][2]
        if rem_cnt > 0:
            n_rem_buckets += 1
            k_bar = rem_sK / rem_cnt
            v_bar = rem_sV / rem_cnt
            w_bar = math.exp(float(x @ k_bar) - float(logits.max()))
            Z_hat += rem_cnt * w_bar
            y_num += (rem_cnt * w_bar) * v_bar
            covered_tokens += rem_cnt
            for b in rem_blocks:
                w_hat[b * B : (b + 1) * B] = w_bar

    p_hat = w_hat / Z_hat
    y_hat = y_num / Z_hat
    d_kl_direct = float(np.sum(np.where(p_hat > 0, p_hat * np.log(p_hat / p), 0.0)))
    d_kl_formula = math.log(Z / Z_hat)
    kl_identity_err = abs(d_kl_direct - d_kl_formula)
    l2_err = float(np.linalg.norm(y_hat - y_exact))
    pinsker_rhs = 1.0 * math.sqrt(max(0.0, 2.0 * d_kl_formula))

    return {
        "n_blocks": N_blocks,
        "popcount_buckets": len(stack),
        "n_rem_buckets_after_sub": n_rem_buckets,
        "exact_token_coverage": bool(covered_tokens == N),
        "jensen_z_hat_le_z": bool(Z_hat <= Z + 1e-12),
        "kl_identity_err_fp64": float(f"{kl_identity_err:.2e}"),
        "actual_l2_err": round(l2_err, 5),
        "pinsker_upper_bound": round(pinsker_rhs, 5),
        "pinsker_holds": bool(l2_err <= pinsker_rhs + 1e-12 and kl_identity_err < 1e-12),
    }


# =============================================================================
# 3. `CarbonBrain v5` 1-Bit Block-Hadamard SimHash Semantic Retrieval Prototype
# =============================================================================

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pack_sign_bits(X_rot: np.ndarray) -> np.ndarray:
    """Pack float matrix `[N, d]` into 1-bit sign bytes `[N, ceil(d/8)]` (`108 bytes` for `d=864`!)."""
    bits = (X_rot >= 0.0).astype(np.uint8)
    return np.packbits(bits, axis=1)


def hamming_sim_packed(q_packed: np.ndarray, db_packed: np.ndarray, d: int) -> np.ndarray:
    """Fast vectorized XNOR-popcount cosine proxy in `[-1, +1]`."""
    xor = np.bitwise_xor(db_packed, q_packed[None, :])
    dist = _POPCOUNT_LUT[xor].sum(axis=1)
    return 1.0 - 2.0 * (dist.astype(np.float32) / float(d))


@torch.no_grad()
def run_carbonbrain_v5_simhash_bench() -> Dict[str, Any]:
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    m_base, _ = load_v21_32m_strict_cpu(os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "trotter_4x1_v21_bpe_32m_s42.pt"))
    d = m_base.d_model  # 864
    U = build_orthogonal_rotation(d, "double_hadamard_32", seed=2301).numpy()

    # 16 diverse STEM/Code/History facts + 16 hard zero/low-lexical-overlap paraphrases!
    pairs = [
        ("Albert Einstein published special relativity and the photoelectric effect in 1905.", "Which physicist introduced mass-energy equivalence and explained light quanta in 1905?"),
        ("Apollo 11 landed Neil Armstrong and Buzz Aldrin at Tranquility Base on the Moon in July 1969.", "Who were the first astronauts to touch down on the lunar surface in 1969?"),
        ("The Milky Way is a barred spiral galaxy hosting Sagittarius A*, a supermassive black hole.", "What massive compact object sits at the heart of our home spiral galaxy?"),
        ("Tim Berners-Lee invented the World Wide Web at CERN in 1989 using HTTP and HTML.", "Who created the hypertext web protocol while working at the European physics lab in 1989?"),
        ("Mitochondria synthesize ATP via oxidative phosphorylation across their inner membrane.", "Which cellular organelle generates chemical energy molecules using a proton gradient?"),
        ("Superconductors carry electric current with zero resistance below a critical temperature via Cooper pairs.", "What quantum phenomenon allows lossless electrical flow when cooled past a threshold?"),
        ("CRISPR-Cas9 is an RNA-guided bacterial enzyme repurposed for precise DNA genome editing.", "Which molecular scissors derived from microbes enable targeted gene modification?"),
        ("The Chandrasekhar limit near 1.4 solar masses bounds the stable mass of a white dwarf star.", "What maximum stellar mass can electron degeneracy pressure support before collapse?"),
        ("Binary search locates a target inside a sorted array in logarithmic O(log n) comparisons.", "Which classic algorithm halves an ordered list repeatedly to find an item quickly?"),
        ("Quicksort partitions an array around a pivot element to sort elements in O(n log n) average time.", "Which divide-and-conquer sorting routine splits elements around a chosen pivot?"),
        ("The Pythagorean theorem relates right triangle legs a and b to hypotenuse c via a^2 + b^2 = c^2.", "What geometric identity connects the two shorter sides of a right-angled triangle to its longest side?"),
        ("Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside chloroplasts.", "How do green plants capture solar radiation to manufacture sugars and release breathable gas?"),
        ("Tectonic subduction drives oceanic crust beneath continental plates, forming deep trenches and volcanoes.", "What geological process forces dense seafloor slabs downward into the mantle?"),
        ("Shannon entropy measures the minimum average bits per symbol required for lossless data compression.", "What information-theoretic quantity bounds optimal lossless coding length?"),
        ("TCP guarantees reliable ordered packet delivery across networks using acknowledgments and retransmissions.", "Which internet transport layer ensures dropped network packets are resent in sequence?"),
        ("The Hubble constant quantifies the present expansion rate of the universe in kilometers per second per megaparsec.", "What cosmological parameter describes how rapidly distant galaxies recede with distance?"),
    ]

    def _embed_passage(txt: str) -> np.ndarray:
        ids = tok.encode_ids(txt)[:96]
        x = torch.tensor([ids], dtype=torch.long)
        out = m_base(x, return_state=True)
        # Mean-pooled Layer-3 S^2 spinor state (already unit-bounded, zero extra params!)
        v = out["state"][0].float().reshape(len(ids), d).mean(dim=0)
        v = F.normalize(v, dim=0, eps=1e-8)
        return v.numpy()

    db_vecs = np.stack([_embed_passage(doc) for doc, _ in pairs], axis=0)      # [16, 864]
    q_vecs = np.stack([_embed_passage(qry) for _, qry in pairs], axis=0)       # [16, 864]

    # Exact FP32 cosine vs 1-bit axis-aligned sign vs 1-bit Double-Hadamard SimHash
    sim_fp32 = q_vecs @ db_vecs.T
    top1_fp32 = float(np.mean(np.argmax(sim_fp32, axis=1) == np.arange(len(pairs))))
    top3_fp32 = float(np.mean([i in np.argsort(sim_fp32[i])[-3:] for i in range(len(pairs))]))

    db_id_pk = pack_sign_bits(db_vecs)
    q_id_pk = pack_sign_bits(q_vecs)
    sim_id1 = np.stack([hamming_sim_packed(q_id_pk[i], db_id_pk, d) for i in range(len(pairs))], axis=0)
    top1_id1 = float(np.mean(np.argmax(sim_id1, axis=1) == np.arange(len(pairs))))
    top3_id1 = float(np.mean([i in np.argsort(sim_id1[i])[-3:] for i in range(len(pairs))]))

    db_had_pk = pack_sign_bits(db_vecs @ U.T)
    q_had_pk = pack_sign_bits(q_vecs @ U.T)
    sim_had1 = np.stack([hamming_sim_packed(q_had_pk[i], db_had_pk, d) for i in range(len(pairs))], axis=0)
    top1_had1 = float(np.mean(np.argmax(sim_had1, axis=1) == np.arange(len(pairs))))
    top3_had1 = float(np.mean([i in np.argsort(sim_had1[i])[-3:] for i in range(len(pairs))]))

    # Exact stem-overlap baseline (Jaccard of 4-char stems) for reference
    def _stems(t: str) -> set:
        return {w[:4] for w in re.findall(r"[a-zA-Z]{4,}", t.lower())}
    db_st = [_stems(doc) for doc, _ in pairs]
    q_st = [_stems(qry) for _, qry in pairs]
    top1_lex = float(np.mean([int(np.argmax([len(q_st[i] & db_st[j]) for j in range(len(pairs))])) == i for i in range(len(pairs))]))

    # Scale speed benchmark: 100,000 passages packed in 1-bit (`10.8 MB` RAM vs `345.6 MB` FP32 = 32x smaller!)
    rng = np.random.default_rng(2399)
    N_scale = 100_000
    n_bytes = (d + 7) // 8  # 108 bytes!
    db_100k = rng.integers(0, 256, size=(N_scale, n_bytes), dtype=np.uint8)
    q_1 = q_had_pk[0]
    _ = hamming_sim_packed(q_1, db_100k[:1000], d)
    lats_ms = []
    for _ in range(15):
        ts = time.perf_counter()
        _ = hamming_sim_packed(q_1, db_100k, d)
        lats_ms.append((time.perf_counter() - ts) * 1000.0)

    return {
        "n_paraphrase_pairs": len(pairs),
        "bytes_per_passage_1bit": n_bytes,
        "compression_vs_fp32": round((d * 4) / float(n_bytes), 1),
        "ram_100k_passages_mb": round(N_scale * n_bytes / (1024.0 * 1024.0), 2),
        "lexical_4char_stem_top1": round(top1_lex, 4),
        "spinor_fp32_cosine_top1": round(top1_fp32, 4),
        "spinor_fp32_cosine_top3": round(top3_fp32, 4),
        "simhash_1bit_axis_top1": round(top1_id1, 4),
        "simhash_1bit_axis_top3": round(top3_id1, 4),
        "simhash_1bit_hadamard_top1": round(top1_had1, 4),
        "simhash_1bit_hadamard_top3": round(top3_had1, 4),
        "scan_100k_1bit_numpy_median_ms": round(float(np.median(lats_ms)), 2),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round9_preflight")
    os.makedirs(out_dir, exist_ok=True)

    slop = run_slop_filter_benchmark()
    print(
        f"[Exp 23C-1] Track 8C Refusal-Slop Filter (100 docs, 10 domains): "
        f"clean_false_reject={slop['overall_clean_false_reject_pct']}% | slop_purge={slop['overall_slop_purge_pct']}%",
        flush=True,
    )

    dyadic = verify_dyadic_binary_merge_and_pinsker()
    print(
        f"[Exp 23C-2] Dyadic Binary-Merge & Pinsker Proof: buckets={dyadic['popcount_buckets']} "
        f"| coverage={dyadic['exact_token_coverage']} | KL_id_err={dyadic['kl_identity_err_fp64']:.2e} "
        f"| L2={dyadic['actual_l2_err']} <= Pinsker={dyadic['pinsker_upper_bound']} ({dyadic['pinsker_holds']})",
        flush=True,
    )

    cbv5 = run_carbonbrain_v5_simhash_bench()
    print(
        f"[Exp 23C-3] CarbonBrain v5 1-Bit Hadamard SimHash (`32M` spinors, {cbv5['bytes_per_passage_1bit']}B/doc = {cbv5['compression_vs_fp32']}x): "
        f"Lex={100*cbv5['lexical_4char_stem_top1']:.1f}% | FP32_Cos={100*cbv5['spinor_fp32_cosine_top1']:.1f}% (T3={100*cbv5['spinor_fp32_cosine_top3']:.1f}%) "
        f"| 1b-Had={100*cbv5['simhash_1bit_hadamard_top1']:.1f}% (T3={100*cbv5['simhash_1bit_hadamard_top3']:.1f}%) "
        f"| 100K NumPy scan={cbv5['scan_100k_1bit_numpy_median_ms']}ms ({cbv5['ram_100k_passages_mb']} MB)",
        flush=True,
    )

    out = {
        "experiment": "exp23c_slop_filter_and_carbonbrain_v5",
        "slop_filter": slop,
        "dyadic_binary_merge_pinsker": dyadic,
        "carbonbrain_v5_simhash": cbv5,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    sp = os.path.join(out_dir, "exp23c_slop_and_cbv5.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Exp 23C -> {sp} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
