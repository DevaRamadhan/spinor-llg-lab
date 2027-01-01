"""C-Loop kit: the paper's looped core wrapped around C's blocks, plus the test harness.

Modules
    config       pre-registered settings (freeze before Stage 1)
    loop         rms, CycleBridge, LoopCore, LoopedLM, PlainLM, FRESH, loop-parameter routing
    blocks       reference DP2 and window mixers, SwiGLU, pre-norm block (test stand-ins)
    models       builders for C24, L-param, L-compute and tiny twins; parameter-budget check
    losses       cross-entropy plus z-loss, shared by every arm
    depth        DepthSampler: r_pre drawn once per optimizer step, checkpointable, NCCL-safe
    khop         k-hop task (tiny synthetic version and zero-shot code version)
    diagnostics  R sweep, per-pass traces, spike monitor, clip counter, flags
    stats        paired and Welch t-tests, Holm-Bonferroni, no SciPy dependency
    gates        protocol checks, G1-G5 scorer and decision
    arm_table    parameter, compute and budget planning table
"""

__version__ = "1.1.0"
