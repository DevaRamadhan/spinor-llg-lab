"""Pre-registered settings for the C-Loop test (kit v1.2, after the Stage 0 / 0b report).

Every number here comes from the "C-Loop test plan: hardened C plus a looped core" doc.
Freeze this file before Stage 1 starts: the gate scorer reads these values, and changing
one after seeing results turns a pre-registered test into a tuned one.
"""

# ---------------------------------------------------------------------------
# Loop protocol (paper: Theorem 1, Limits 3-4; Section 7.3, rules i-iv)
# ---------------------------------------------------------------------------
R_PRE_MAX = 5            # r_pre ~ U{0..5} passes with no gradient (rule iv)
R_BPTT = 2               # then 2 passes with gradient (rule iv); training sees R = 2..7
R_EVAL = 4               # pre-registered evaluation depth for the 24M loop arms
R_SWEEP = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16)   # 2..7 inside training; 8, 12, 16 extrapolate
MATH_SWEEP = (1, 2, 4, 8)                    # OOD-math BPB is logged at these depths
TINY_R_EVAL = (2, 4, 8, 12)                  # depths scored for the tiny loop twins
TINY_R_GATE = 8                               # depth the G4 gate reads
CORE_BLOCKS = 4          # the core is C24's middle four blocks
BRIDGE_BLOCK = 32        # channels per block of the cycle bridge Q (rule ii)
RMS_EPS = 1e-6

# Step-0 scale (v1.2, Stage 0b finding 3). The paper's core takes post-RMSNorm steps of size
# gamma on the unit sphere, which presumes branch outputs at the unit state's scale. C's
# blocks are initialised for a pre-norm residual of RMS ~0.02-0.3, so their raw outputs are
# ~0.01: with gamma = 0.2 every step was ~0.004 and the core learned 40x slower than the same
# blocks in C24 (Stage 0b A9: tiny loop twin at chance). v1.2 RMS-normalises each branch
# output before the step (BRANCH_NORM), so every step is exactly gamma whatever the weights'
# scale, and keeps C24's own initialisation (no redraw). A fixed gain 1/rho matched step 0
# but does not self-limit as the optimizer grows the output projections; every fixed-gain
# variant diverged in the Round 25 demo.
BRANCH_NORM = True       # z <- RMS(z + gamma * RMS(branch)) in the core
BRANCH_RMS_EPS = 1e-12   # fp32; RMS_EPS = 1e-6 would shrink a branch of RMS 0.003 (C24's mixer) by 4%
# gamma (v1.2 step-0 rule, models.choose_gamma): with normalised branches gamma alone sets how
# strongly the core map stretches a perturbation of its state per pass. Pick, from the ladder
# below (the paper's 0.2 halved), the value whose step-0 per-pass growth factor is closest to
# 1 on a log scale: the edge of chaos, measured once at step 0 on the arm's real blocks and
# calibration batch, then frozen. Reference blocks, C-like init: growth 0.91 / 1.02 / 1.24 at
# gamma 0.05 / 0.1 / 0.2, at both the tiny-twin and the L12 shape -> 0.1. At gamma 0.2 the
# map is chaotic at step 0, and with random depth the tiny loop twin sat on a 43-48% S3
# plateau for hundreds of steps (Round 25 demo); at 0.1 it first reached 97% at step 600-850
# on two fresh seeds, the plain twin's pace, and held 99.8-100% from R = 2 to R = 12.
GAMMA_LADDER = (0.2, 0.1, 0.05)
ANCHOR = 0.05            # gamma_m * lambda at the start: the paper's 0.2 * 0.25
INIT_GAMMA = 0.1         # the rule's pick at the reference shapes; Stage 0c re-runs it on C
INIT_LAMBDA = ANCHOR / INIT_GAMMA   # lambda follows gamma so the anchor stays at ANCHOR
# Exit scale (v1.2): when an arm has a coda, the loop output (unit RMS) is multiplied by a
# learnable scale that starts at rho = RMS of the unlooped counterpart's residual where the
# core ends (C24 for L-param), measured once at step 0 on the seed's first training batch,
# so the coda sees C24's residual scale (Stage 0b: without it the coda's relative steps were
# 4x smaller than in C24).
# Output projections by name, for the optional core_out_std redraw (off by default in v1.2)
REF_CORE_OUT_SUFFIXES = ("mixer.o.weight", "ffn.w2.weight")           # reference blocks
C_CORE_OUT_SUFFIXES = ("o_proj.weight", "w_down.weight", "spatial_out.weight")  # C's blocks
Z_LOSS = 1e-4            # z-loss coefficient, every arm (C24, loop arms, tiny twins)

# Optimizer routing for C's NameRoutedMuPHybridMuonAdamW (audit findings 5A, 5B)
C_ROUTER_BLOCK_PREFIXES = ("blocks.", "prelude.", "coda.", "core.blocks.")
LOOP_PARAM_NAMES = ("core.g_a_raw", "core.g_m_raw", "core.lam_raw", "core.bridge.A",
                    "exit_log_scale")
# exit_log_scale exists only when the arm has a coda (the tiny loop twin has none).
# Loop parameters: Adam, lr = base_lr * ds with ds = sqrt(4 / L_C24) for every arm at a
# shape, weight decay 0. Shared core weights keep the raw sum of both passes' gradients.

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
SELECT_SEEDS = (41, 42)          # choose shape and learning rates only
GATE_SEEDS = (43, 44, 45)        # C24 and L-param seeds the gates read
L_COMPUTE_SEEDS = (43, 44)       # L-compute runs (audit finding 7D)
C24_LONG_SEEDS = (43, 44)        # Stage 3 compute control
TINY_SEEDS = tuple(range(50, 74))   # G4 seeds (24; Round 27), none used in any pilot. With 8, G4 passed S3 on a
                                    # loop with zero true advantage 13-30% of the time (c_loop_r27_checks R27-4)
S3_PILOT_SEEDS = (42, 43, 44, 45, 46, 47, 48, 49)   # Stage 0 Check 4 confirmation (A2)
DATA_ORDER_OFFSET = 15300        # data-order seed = run seed + 15300 (as in 1.5c-R)
DEPTH_SEED_OFFSET = 777_001      # depth-draw seed = run seed + this; never the data RNG

# ---------------------------------------------------------------------------
# Gates (BPB in bits per byte; accuracy thresholds in percentage points)
# ---------------------------------------------------------------------------
G2_PASS_R8 = 0.01        # mean BPB(R=8) - BPB(R=4) must be <= this
G2_PASS_R12 = 0.03       # and mean BPB(R=12) - BPB(R=4) <= this
G2_KILL_R8 = 0.05        # kill if mean BPB(R=8) - BPB(R=4) > this
LOOP_IGNORED_BPB = 0.003 # BPB(R=2) - BPB(R=4) below this: loop ignored, G2 cannot pass (7A)
G3_PASS_MEAN = 0.01      # paired mean ID BPB gap, L-param(R=4) - C24
G3_PASS_MAX_SEED = 0.02  # and no single seed above this
G3_KILL_MEAN = 0.03
G3_MATH_PASS = 0.05      # and paired mean OOD-math gap at R=4 <= this (blocks a true 0 gap 4.9%)
MATH_FLAG = 0.03         # OOD-math gap above this is reported as a flag
G4_MIN_POINTS = 5.0      # tiny loop twin ahead by at least this many points
G4_ALPHA = 0.05          # family-wise, Holm-Bonferroni over the informative comparisons
G4_KHOP_K = (6, 8)
G4_S3_LEN = 2048
G4_S3_MODE_GUARD = 0.75  # S3 can pass G4 only if at least one unlooped G4 seed reaches this at G4_S3_LEN. Check 4
                         # found the unlooped twin in a length-general mode on 1 seed in 8 (s42: 99.34%; the rest
                         # <= 40.79%); a sample that misses that mode cannot judge the mean (R27-4b). Blocks passes only.
TINY_FLOOR = 0.50        # a probe counts only if the twins reach this on the training range
TINY_IN_RANGE = {"khop": (1, 2, 3, 4), "s3": (32,)}    # training range; keys required (7B)
TINY_S3_STEPS = 2400     # frozen S3 budget for both twins (Stage 0b, A2: L128 97.0% unlooped)
TINY_PLAIN_OUT_STD = 0.02  # the unlooped tiny twin's output projections: Stage 0b A2's init (kit v1.1),
                           # which the 2,400-step budget and Check 4 were calibrated on. C's depth-shrunk
                           # 0.02/sqrt(8) cost it 16 points at L128 and 25 at L2048 (Stage 0c 5A). The
                           # loop twin keeps C's own init, the one it was validated with (Stage 0c 5B):
                           # under branch normalisation its forward cannot see the scale, which only
                           # sets those projections' effective learning rate.
G5_BPB_TOL = 0.01        # L-param(R=4) - C24-long ID BPB must be <= this
G5_BPB_GAIN = 0.01       # ...and either lower by at least this
G5_KHOP_POINTS = 5.0     # ...or zero-shot k-hop ahead by this on both seeds
G5_KHOP_K = (3, 4, 6)    # k values averaged for the G5 zero-shot score
KHOP_FLOOR_K1 = 0.50     # zero-shot probe counts only if C24 reaches this at k=1
LCOMPUTE_TOL = 0.01      # L-compute within this of C24 supports claim 1 (no gate)
C24_LONG_STEP_TOL = 0.01 # C24-long steps must match round(C24 steps * measured ratio) within 1%

# ---------------------------------------------------------------------------
# Diagnostics and abort rule
# ---------------------------------------------------------------------------
SPIKE_FACTOR = 2.0       # loss above 2x the running mean...
SPIKE_STEPS = 200        # ...for this many consecutive steps aborts the run (G1 failure)
COLLAPSE_COS = 0.9       # mean token-to-token cosine above this: token collapse
NEAR_ZERO_RATIO = 0.05   # min ||z + g*branch|| / ||z|| below this: post-norm flip risk
SWITCHED_OFF = 0.01      # learned gamma or lambda below this: switched off
PTQ_DRIFT_FACTOR = 2.0   # loop PTQ drift above 2x C24's...
PTQ_DRIFT_ABS = 0.02     # ...or above +0.02 BPB is flagged
THROUGHPUT_TOL = 0.15    # measured cost more than 15% off the arm table: update it
CLIP_FRACTION_FACTOR = 2.0   # loop arm clipping on > 2x C24's share of steps is flagged

# ---------------------------------------------------------------------------
# k-hop task
# ---------------------------------------------------------------------------
KHOP_CHAINS = 8          # chance for a model that picks a root value: 1/8 = 12.5%
KHOP_VARS = 128          # variable tokens
KHOP_VALUES = 100        # value tokens 0..99
KHOP_TRAIN_K = (1, 2, 3, 4)
KHOP_TEST_K = (1, 2, 3, 4, 5, 6, 7, 8)
KHOP_TEST_N = 1000
KHOP_TEST_SEED = 9_000_000   # test sets are seeded from this and k: identical for every arm and seed
KHOP_ZS_K = (1, 2, 3, 4, 6)  # zero-shot probe on the 24M models (k = 8 exceeds 512 BPE tokens)
KHOP_ZS_VALUES = (10, 99)    # two-digit literals: one BPE token each in C's tokenizer
ZS_MAX_TOKENS = 512          # zero-shot prompts plus candidate must fit the window

# ---------------------------------------------------------------------------
# Protocol fields every results file must carry (audit item 10)
# ---------------------------------------------------------------------------
PROTOCOL_KEYS = ("eval_R", "tail_mode", "val_set", "c24_steps")
PROTOCOL_KEYS_STAGE3 = ("c24_long_steps", "measured_train_ratio")
RUN_KEYS = ("tail_mode", "val_set", "steps")  # required on every 24M run (v1.1.1 audit fix)

# Measured on C's real blocks (Stage 0 Check 5): C24 non-embedding parameters at each shape.
# The 8.27 d^2 per-block estimate in arm_table is 4% low at L12; check_param_budget uses these.
C24_MEASURED_NON_EMBEDDING = {"L12": 23_805_243, "L16": 23_899_360, "L24": 23_790_100}

# ---------------------------------------------------------------------------
# Baseline guards fixed after Stage 0 / 0b (apply to C24 and every arm)
# ---------------------------------------------------------------------------
WINDOW_CAP = 2.0         # elementwise 2 tanh(x / 2) on the window's pre-projection features
                         # (C's spatial_bound was 2.0; the 3-vector form needed d % 3 == 0)
EXPANSIVE_EIG = -1.0     # a DP2 step is expansive only if gamma (1 - beta) < -1 strictly;
                         # exactly -1 (gamma = 1, beta = 2 in fp32) is a norm-preserving reflection
