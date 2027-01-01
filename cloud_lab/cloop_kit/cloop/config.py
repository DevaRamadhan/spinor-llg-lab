"""Pre-registered settings for the C-Loop test (kit v1.1, after the Round 24 audit).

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

# Step-0 scaling (audit finding 1A; Round 24 check A). Small steps as Limit 3 requires:
# per sublayer about 0.003 (mixer), 0.018 (FFN) and 0.05 (anchor) of the unit-RMS state;
# the anchor exceeds the content fields 2.35x (Prop. 5); 5.1 passes per e-fold.
INIT_GAMMA = 0.20        # softplus(raw) at the start, for gamma_a and gamma_m
INIT_LAMBDA = 0.25       # softplus(raw) at the start, for lambda
CORE_OUT_STD = 0.02      # core output projections re-initialised at this std (no depth shrink);
                         # prelude and coda keep C24's own init, identical weights at step 0
REF_CORE_OUT_SUFFIXES = ("mixer.o.weight", "ffn.w2.weight")           # reference blocks
C_CORE_OUT_SUFFIXES = ("o_proj.weight", "w_down.weight", "spatial_out.weight")  # C's blocks
Z_LOSS = 1e-4            # z-loss coefficient, every arm (C24, loop arms, tiny twins)

# Optimizer routing for C's NameRoutedMuPHybridMuonAdamW (audit findings 5A, 5B)
C_ROUTER_BLOCK_PREFIXES = ("blocks.", "prelude.", "coda.", "core.blocks.")
LOOP_PARAM_NAMES = ("core.g_a_raw", "core.g_m_raw", "core.lam_raw", "core.bridge.A")
# Loop parameters: Adam, lr = base_lr * ds with ds = sqrt(4 / L_C24) for every arm at a
# shape, weight decay 0. Shared core weights keep the raw sum of both passes' gradients.

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
SELECT_SEEDS = (41, 42)          # choose shape and learning rates only
GATE_SEEDS = (43, 44, 45)        # C24 and L-param seeds the gates read
L_COMPUTE_SEEDS = (43, 44)       # L-compute runs (audit finding 7D)
C24_LONG_SEEDS = (43, 44)        # Stage 3 compute control
TINY_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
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
TINY_FLOOR = 0.50        # a probe counts only if the twins reach this on the training range
TINY_IN_RANGE = {"khop": (1, 2, 3, 4), "s3": (128,)}   # keys required in the results (7B)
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

# Measured on C's real blocks (audit item 9): C24-L12 non-embedding parameters. The 8.27 d^2
# per-block estimate in arm_table gives 22.87M here (4% low); check_param_budget uses this.
C24_MEASURED_NON_EMBEDDING = {"L12": 23.81e6}
