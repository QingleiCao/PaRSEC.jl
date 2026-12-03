# GEMM on eight GPUs (section 8): what the traces and experiments show. Executed by findings.py.
# first runs included: they are the ones that were sometimes fast
_raw = pd.read_csv(os.path.join(RES, "results.csv"))
_ge = _raw[(_raw.section.isin(["gemmexp", "gemmexp2"])) & (_raw.system == "PaRSEC.jl") & (_raw.gpus == 8)]
_ge_first = _ge[_ge.rep == 1].gflops / 1e3
_ge_lo, _ge_hi = (_ge_first.min(), _ge_first.max()) if len(_ge_first) else (float("nan"), float("nan"))
GEMM_LIMIT = (
    f"GEMM on eight GPUs is still behind: {tf(K[('gemm', 'pinned', 8)])} TFlop/s against DPLASMA's "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 8)])}. The traces show the same kernel time per GPU (0.47 s, DPLASMA "
    "0.47–0.50 s) and about the same data pulled from the host (5.5–7.5 GB per GPU, DPLASMA 7.5 GB). The difference "
    "is overlap. Each PaRSEC.jl GPU spends 0.9 s with only copies running, DPLASMA's 0.27–0.50 s. DPLASMA's GPU "
    "GEMM is a different algorithm: it blocks C per GPU and streams the tiles of A and B with a look-ahead, so the "
    "next transfers run while the current updates compute. Five changes to the plain triple loop gave 48.6–50.0 "
    "TFlop/s in the repeated runs: inserting all updates of one tile of C together, priorities that favor earlier "
    "updates, 10 CUDA streams per GPU, no batching delay, and fresh arrays for every run. First runs varied between "
    f"{_ge_lo:.1f} and {_ge_hi:.1f} TFlop/s, but the faster ones did not repeat.")
GEMM_NEXT = (
    "<b>GEMM on eight GPUs.</b> Write the benchmark's GEMM the way DPLASMA's GPU GEMM orders it: per-GPU blocks of "
    "C, and a look-ahead of one update through priorities. Or let PaRSEC forward tiles of A and B from GPU to GPU "
    "instead of fetching each from the host.")
