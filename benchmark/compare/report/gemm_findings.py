# GEMM on several GPUs (section 5.3): what the traces and experiments showed. Executed by findings.py.
_raw = pd.read_csv(os.path.join(RES, "results.csv")); _raw["variant"] = _raw["variant"].fillna("")
def _gm(section, variant, gpus):
    d = _raw[(_raw.section == section) & (_raw.system == "PaRSEC.jl") & (_raw.variant == variant) & (_raw.gpus == gpus) &
             (_raw.kernel == "gemm") & (_raw.rep > 1)]
    return d.gflops.median() / 1e3 if len(d) else float("nan")
_ge = _raw[(_raw.section.isin(["gemmexp", "gemmexp2"])) & (_raw.system == "PaRSEC.jl") & (_raw.gpus == 8) & (_raw.rep > 1)]
_ge_lo, _ge_hi = (_ge.gflops.min() / 1e3, _ge.gflops.max() / 1e3) if len(_ge) else (float("nan"), float("nan"))
_plain8 = _gm("final2gemm", "place+prepin+wb+lean", 8)
GEMM_TEXT = (
    f"GEMM needed one more change. With the plain loop (all of C updated with k = 1, then k = 2, and so on) it "
    f"reached {_plain8:.1f} TFlop/s on eight GPUs, against DPLASMA's {tf(K[('gemm', 'DPLASMA (PTG)', 8)])}. The "
    "traces showed the same kernel time per GPU (0.47 s) and about the same data pulled from the host as DPLASMA "
    "(5.5–7.5 GB per GPU, DPLASMA 7.5 GB), but 0.9 s per GPU with only copies running (DPLASMA 0.27–0.50 s). With "
    "DPLASMA's 2D-cyclic map each tile of A is read by two GPUs and each tile of B by four, and with that loop all "
    "of them ask for it at the same time, so each fetches it from the host over PCIe links that pairs of GPUs "
    "share. DPLASMA's GPU GEMM is a separate algorithm that paces these transfers with barrier tasks. Five "
    f"runtime-level changes kept PaRSEC.jl at {_ge_lo:.1f}–{_ge_hi:.1f} TFlop/s: inserting all updates of one tile "
    "of C together, priorities that favor earlier updates, 10 CUDA streams per GPU, no batching delay, and fresh "
    "arrays for every run. What worked was to start each GPU's updates at a different k (GPU g starts at k = "
    "g·nt/8 and wraps around). The first GPU that needs a tile fetches it from the host, and the others find it "
    "on a peer and copy it over NVLink. In the trace each GPU then pulls 2.8–3.7 GB from the host and 1.6–7.6 GB "
    "from its peers, and the run takes 0.92 s, with GEMM at "
    f"{tf(K[('gemm', 'pinned', 8)])} TFlop/s against DPLASMA's {tf(K[('gemm', 'DPLASMA (PTG)', 8)])}. The order "
    "of the updates of a tile only changes the result by rounding.")
GEMM_LIMIT = None
GEMM_NEXT = None
