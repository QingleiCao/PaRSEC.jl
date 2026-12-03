# Findings: the text of sections 1 and 4-9. Executed inside results_text.py after tables.py;
# K holds the key numbers (GFlop/s, median of the runs after the first).
_ns = {stem: (nsys(stem) or {}) for stem in ("pjl_gpu1", latest("gpu1_nopin"), latest("gpu1_prepin"), "dpl_gpu1", "dag_gpu1")}
PB, PNP, PPI, DP, DG = (_ns[s] for s in ("pjl_gpu1", latest("gpu1_nopin"), latest("gpu1_prepin"), "dpl_gpu1", "dag_gpu1"))

def x(a, b):  # ratio as "1.7×"
    if not (a == a and b == b and b): return "–"
    return f"{a / b:.0f}×" if a / b >= 10 else f"{a / b:.1f}×"

dpl_fact = DP.get("gpu_end_s", 0) - DP.get("factorization_start_s", 0)       # what DPLASMA's TIME(s) covers
stream_creates = next((c for n_, c, t_ in DG.get("host_api_top", []) if n_.startswith("cuStreamCreate")), 0)
reg = {(r_["system"].split(",")[0], r_["gpus"]): r_ for r_ in REG}
def reg_ms(gpus): return reg.get(("PaRSEC.jl", gpus), {}).get("ms_per_tile", float("nan"))
def reg_s(system, gpus, what="register_s"): return reg.get((system, gpus), {}).get(what, float("nan"))
HAVE_NUMA = bool(NUMA_TABLE)
mg8 = lambda s_: K[("mg", s_, 8)]
dag_lean = g("fixgpu", "Dagger.jl", "lean", n=40960)
def _bins(stem):
    p_ = os.path.join(NS, stem + ".bins.json")
    return json.load(open(p_)) if os.path.exists(p_) else {}
BINS_PJL, BINS_DPL = _bins(latest("gpu8_prepin")), _bins("dpl_gpu8")
def _pcts(b):
    v_ = b.get("busy_pct", [])
    return ", ".join(str(x) for x in v_[:-1]) + (" and " + str(v_[-1]) if v_ else "")

# ─── 1 Summary ───────────────────────────────────────────────────────────────
SUMMARY_POINTS = [
    f"<b>One GPU: the gap to DPLASMA is closed.</b> With the matrix page-locked before the run, as DPLASMA's "
    f"reported time assumes, PaRSEC.jl factorizes at {tf(K[('gpu', 'pinned', 40960)])} TFlop/s on one A100 "
    f"(n = 40,960), against DPLASMA's {tf(K[('gpu', 'DPLASMA (PTG)', 40960)])}. End to end, with host memory left "
    f"pageable (the new default), it reaches {tf(K[('gpu', 'pageable', 40960)])} TFlop/s, against "
    f"{tf(K[('gpu', 'DPLASMA (PTG) all', 40960)])} for DPLASMA's whole run. Before the fixes it reached "
    f"{tf(K[('gpu', 'PaRSEC.jl', 40960)])}.",
    f"<b>Several GPUs: PaRSEC.jl now scales like DPLASMA.</b> Before the fixes its Cholesky was fastest on one GPU "
    f"({tf(K[('mg', 'PaRSEC.jl', 1)])} TFlop/s) and reached {tf(mg8('PaRSEC.jl'))} on eight. Now, with the matrix "
    f"pinned beforehand, it goes from {tf(K[('mg', 'pinned', 1)])} to {tf(mg8('pinned'))} TFlop/s on 1 to 8 GPUs, "
    f"{pct(mg8('pinned'), mg8('DPLASMA (PTG)'))} of DPLASMA's factorization rate on eight "
    f"({pct(K[('mg92', 'pinned')], K[('mg92', 'DPLASMA (PTG)')])} with n = 92,160). GEMM goes from "
    f"{tf(K[('gemm', 'pinned', 1)])} to {tf(K[('gemm', 'pinned', 8)])} TFlop/s, against DPLASMA's "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 1)])} to {tf(K[('gemm', 'DPLASMA (PTG)', 8)])}. End to end on eight GPUs, "
    f"PaRSEC.jl's Cholesky reaches {tf(mg8('pageable'))} TFlop/s, {x(mg8('pageable'), mg8('DPLASMA (PTG) all'))} "
    f"DPLASMA's whole run, which spends most of its time page-locking the matrix.",
    f"<b>What caused the gaps.</b> Profiling found these causes, in order of size. First, page-locking host "
    f"memory one tile at a time, inside the task graph. Registration stalls every GPU of the process, and its "
    f"cost grows with the number of GPUs: {reg_ms(1):.1f} ms per 32 MB tile with one GPU, {reg_ms(8):.1f} ms with "
    f"eight. Second, no tile placement: on eight GPUs PaRSEC ran nearly all the work on one of them. Third, the "
    f"benchmark's way of calling cuBLAS: scalars shared in GPU memory made CUDA.jl synchronize streams from the "
    f"host. Fourth, on several GPUs, two host-side costs: CUDA.jl's library handles, one set per worker thread and "
    f"GPU, were created in the middle of the work, and the copies back to the host all started at once when the "
    f"taskpool waited. For GEMM, the GPUs also all fetched the same tiles from the host at the same time. "
    f"Section 6 lists each fix and what it gained.",
    f"<b>Small tasks: the gap was memory placement, not the cost per task.</b> With tiles of 128 and 256 "
    f"PaRSEC.jl was 2.5× and 1.7× slower than DPLASMA's DTD version. When PaRSEC's workers write the tiles "
    f"first, so that their memory sits next to the cores that use them, it reaches "
    f"{pct(K[('fg', 'PaRSEC.jl numa now', 256)], K[('fg', 'DPLASMA (DTD)', 256)])} of DTD with 45,760 tasks and "
    f"{pct(K[('fg', 'PaRSEC.jl numa now', 128)], K[('fg', 'DPLASMA (DTD)', 128)])} with 357,760. There, inserting "
    f"the tasks from Julia, about {spd('new', 'us') if SPD else 4.5:.1f} µs each and three quarters of it inside "
    f"PaRSEC's own insert function, sets the limit.",
    f"<b>CPU: on par up to 32 cores; the rest is memory placement.</b> PaRSEC.jl reaches "
    f"{pct(K[('cpu', 'PaRSEC.jl now', 8)], K[('cpu', 'DPLASMA (PTG)', 8)])} of DPLASMA on 8 cores, "
    f"{pct(K[('cpu', 'PaRSEC.jl now', 32)], K[('cpu', 'DPLASMA (PTG)', 32)])} on 32, and "
    f"{pct(K[('cpu', 'PaRSEC.jl now', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} and "
    f"{pct(K[('cpu', 'PaRSEC.jl now', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} on 64 and 128. Writing the tiles "
    f"from PaRSEC's workers gives {pct(K[('cpu', 'PaRSEC.jl numa', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} on 64 "
    f"cores, and with one Julia thread as well "
    f"{pct(K[('cpu', 'PaRSEC.jl numa now', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} on 128. The README now says how.",
    "<b>Correct everywhere.</b> Every PaRSEC.jl configuration passed a residual check (≤ 2.3·10<super>−14</super>), "
    "before and after the fixes, on 1 to 8 GPUs, and the test suite passes on the final branch.",
]

CPU_TEXT = (
    f"All four systems run the same MKL kernels: on one core they reach 33.2–33.7 GFlop/s (Table 5). With tiles of "
    f"512, PaRSEC.jl keeps pace with DPLASMA up to 32 cores: {pct(K[('cpu', 'PaRSEC.jl now', 8)], K[('cpu', 'DPLASMA (PTG)', 8)])} "
    f"on 8 and {pct(K[('cpu', 'PaRSEC.jl now', 32)], K[('cpu', 'DPLASMA (PTG)', 32)])} on 32. Beyond that it falls "
    f"behind: {pct(K[('cpu', 'PaRSEC.jl now', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} on 64 cores and "
    f"{pct(K[('cpu', 'PaRSEC.jl now', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} on 128. DPLASMA itself gains little "
    f"from 64 to 128 cores ({fmt(K[('cpu', 'DPLASMA (PTG)', 64)])} → {fmt(K[('cpu', 'DPLASMA (PTG)', 128)])}), so "
    f"this matrix is too small to fill 128 cores. Section 5.1 traces PaRSEC.jl's loss on many cores to where the "
    f"tiles' memory lives. The fixes of section 6 change little at this tile size (grey: before). Dagger.jl scales "
    f"to 32 cores ({fmt(K[('cpu', 'Dagger.jl', 32)])} GFlop/s) and then slows down: "
    f"{fmt(K[('cpu', 'Dagger.jl', 64)])} on 64 cores, {fmt(K[('cpu', 'Dagger.jl', 128)])} on 128. In the campaign "
    f"it failed on 32 cores with an internal scheduler error "
    f"(<font face='Courier'>KeyError: Thunk not found</font>); the rerun succeeded.")

FG_TEXT = (
    f"Smaller tiles mean more, shorter tasks, so the cost of each task becomes visible. DPLASMA's DTD version "
    f"inserts tasks through the same PaRSEC interface as PaRSEC.jl, but from C, so it is the reference for what "
    f"the Julia layer adds. Before the fixes PaRSEC.jl was "
    f"{x(K[('fg', 'DPLASMA (DTD)', 256)], K[('fg', 'PaRSEC.jl', 256)])} slower than DTD with 45,760 tasks (tiles of "
    f"256) and {x(K[('fg', 'DPLASMA (DTD)', 128)], K[('fg', 'PaRSEC.jl', 128)])} slower with 357,760 (tiles of "
    f"128). The obvious suspect was the cost per task. Timing the inserting thread with empty task bodies gives "
    f"{INS.get(('final3insert', 'empty', 128), float('nan')):.2f} s for the 357,760 tasks, about 4.5 µs each, and a "
    f"sampling profile puts three quarters of that inside PaRSEC's own insert function, which DTD calls too. Two "
    f"changes to how PaRSEC.jl throttles insertion (never sleeping a whole millisecond, and letting up to 64,000 "
    f"tasks pend instead of about 3,500) made no measurable difference. With tiles of 256 and the larger window, "
    f"all tasks were inserted within 0.15 s and the run still took 2.1 s: the workers themselves were slow. The "
    f"cause was where the tiles' memory lived, as on many cores (section 5.1). The benchmark writes the tiles from "
    f"Julia threads, so their pages sit on few of the node's eight NUMA domains. DPLASMA generates its matrix in "
    f"parallel tasks. When PaRSEC's workers write the tiles first (and Julia runs one thread), PaRSEC.jl reaches "
    f"{fmt(K[('fg', 'PaRSEC.jl numa now', 256)])} GFlop/s with tiles of 256, against DTD's "
    f"{fmt(K[('fg', 'DPLASMA (DTD)', 256)])}, and {fmt(K[('fg', 'PaRSEC.jl numa now', 128)])} with tiles of 128, "
    f"against {fmt(K[('fg', 'DPLASMA (DTD)', 128)])} (Figure 4, Table 6). With tiles of 128 the remaining "
    f"{100 - round(100 * K[('fg', 'PaRSEC.jl numa now', 128)] / K[('fg', 'DPLASMA (DTD)', 128)])}% is insertion: the "
    f"run takes {16384**3 / 3 / K[('fg', 'PaRSEC.jl numa now', 128)] / 1e9:.2f} s, and inserting the tasks alone "
    f"takes {INS.get(('final3insert', 'empty', 128), float('nan')):.2f} s. Dagger.jl is two orders of magnitude "
    f"slower here: {fmt(K[('fg', 'Dagger.jl', 256)], '', 1)} GFlop/s with tiles of 256, and "
    f"{fmt(K[('fg', 'Dagger.jl', 128)], '', 1)} with 128 (one run of 812 s). DPLASMA's PTG version drops to "
    f"{fmt(K[('fg', 'DPLASMA (PTG)', 128)])} GFlop/s at tiles of 128; its taskpool setup at that size was not "
    f"investigated.")

GPU1_TEXT = (
    f"DPLASMA prints two times, and on GPUs the difference matters. Its <i>factorization</i> time (TIME(s)) starts "
    f"after the taskpool is created. Creating it reserves GPU memory and page-locks the whole matrix with "
    f"<font face='Courier'>cudaHostRegister</font>. Its <i>whole lifetime</i> includes that setup. PaRSEC.jl is "
    f"shown both ways. <b>Pageable</b> is the new default: the matrix is never page-locked, and the time covers "
    f"the whole taskpool, as DPLASMA's lifetime does. <b>Pinned</b> page-locks the matrix with "
    f"<font face='Courier'>PaRSEC.pin</font> before the timer starts, as DPLASMA's factorization time assumes. "
    f"Against the lifetime, pageable PaRSEC.jl reaches "
    f"{pct(K[('gpu', 'pageable', 20480)], K[('gpu', 'DPLASMA (PTG) all', 20480)])}, "
    f"{pct(K[('gpu', 'pageable', 40960)], K[('gpu', 'DPLASMA (PTG) all', 40960)])} and "
    f"{pct(K[('gpu', 'pageable', 61440)], K[('gpu', 'DPLASMA (PTG) all', 61440)])} of DPLASMA for n = 20,480, "
    f"40,960 and 61,440. Against the factorization time, pinned PaRSEC.jl reaches "
    f"{pct(K[('gpu', 'pinned', 20480)], K[('gpu', 'DPLASMA (PTG)', 20480)])}, "
    f"{pct(K[('gpu', 'pinned', 40960)], K[('gpu', 'DPLASMA (PTG)', 40960)])} and "
    f"{pct(K[('gpu', 'pinned', 61440)], K[('gpu', 'DPLASMA (PTG)', 61440)])}. Before the fixes, PaRSEC.jl reached "
    f"{tf(K[('gpu', 'PaRSEC.jl', 20480)])}–{tf(K[('gpu', 'PaRSEC.jl', 61440)])} TFlop/s. Dagger.jl reaches "
    f"{tf(K[('gpu', 'Dagger.jl', 20480)])}–{tf(K[('gpu', 'Dagger.jl', 61440)])} with the campaign's kernels, and "
    f"{tf(dag_lean)} at n = 40,960 with the lean kernels.")
GPU1_CAPTION = (
    "<b>Figure 5.</b> Cholesky on one A100-SXM4-80GB, tiles of 2,048, TFlop/s (median of runs 2 and 3; bars "
    "span all runs). Hatched: DPLASMA's whole taskpool lifetime, the span the pageable PaRSEC.jl time also "
    "covers. Pinned PaRSEC.jl compares with DPLASMA's factorization time.")

MG_TEXT = (
    f"Before the fixes PaRSEC.jl did not scale over GPUs (grey in Figure 6). Its Cholesky ran fastest on one GPU "
    f"({tf(K[('mg', 'PaRSEC.jl', 1)])} TFlop/s) and reached {tf(mg8('PaRSEC.jl'))} on eight. After them, with the "
    f"matrix pinned beforehand, it reaches {tf(K[('mg', 'pinned', 1)])}, {tf(K[('mg', 'pinned', 2)])}, "
    f"{tf(K[('mg', 'pinned', 4)])} and {tf(mg8('pinned'))} TFlop/s on 1, 2, 4 and 8 GPUs. That is "
    f"{pct(K[('mg', 'pinned', 2)], K[('mg', 'DPLASMA (PTG)', 2)])}, "
    f"{pct(K[('mg', 'pinned', 4)], K[('mg', 'DPLASMA (PTG)', 4)])} and "
    f"{pct(mg8('pinned'), mg8('DPLASMA (PTG)'))} of DPLASMA's factorization rate on 2, 4 and 8 GPUs. With n = 92,160 "
    f"on eight GPUs it reaches {tf(K[('mg92', 'pinned')])}, against {tf(K[('mg92', 'DPLASMA (PTG)')])}. End to end "
    f"with pageable memory, PaRSEC.jl reaches {tf(K[('mg', 'pageable', 2)])}, {tf(K[('mg', 'pageable', 4)])} and "
    f"{tf(mg8('pageable'))} TFlop/s on 2, 4 and 8 GPUs. DPLASMA's whole lifetime does not scale "
    f"({tf(K[('mg', 'DPLASMA (PTG) all', 1)])} → {tf(mg8('DPLASMA (PTG) all'))}), because page-locking the "
    f"30 GB matrix for eight GPUs takes {reg_s('DPLASMA', 8):.1f} s (section 5.3). For GEMM, "
    f"pinned PaRSEC.jl reaches {tf(K[('gemm', 'pinned', 1)])}, {tf(K[('gemm', 'pinned', 2)])}, "
    f"{tf(K[('gemm', 'pinned', 4)])} and {tf(K[('gemm', 'pinned', 8)])} TFlop/s, against DPLASMA's "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 1)])}, {tf(K[('gemm', 'DPLASMA (PTG)', 2)])}, "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 4)])} and {tf(K[('gemm', 'DPLASMA (PTG)', 8)])}, with each GPU starting its "
    f"updates at a different step (section 5.3).")
MG_CAPTION = (
    "<b>Figure 6.</b> Several A100s (log scale; median of runs 2 and 3, bars span all runs). (a) Cholesky, "
    "n = 61,440 (465 tiles of 2,048); (b) GEMM C += A·B, n = 32,768. PaRSEC.jl before the fixes (grey) and "
    "after them, end to end with pageable memory and with the matrix pinned beforehand; DPLASMA with its "
    "factorization time and its whole lifetime; Dagger.jl with the campaign's kernels.")

# ─── 5 Profiling ─────────────────────────────────────────────────────────────
PROF_INTRO = (
    "Three tools were used. PaRSEC.jl's own task profiler "
    "(<font face='Courier'>PaRSEC.profile</font>) gives the time spent in each kind of task body. Nsight "
    "Systems traces GPU kernels, copies and the host's CUDA calls; the last run of a configuration is traced, "
    "after the warm-up runs. Ablation runs switch one choice at a time. Sections 5.2 and 5.3 compare traces "
    "from before and after the fixes.")

CPU_PROF_TEXT = (
    "On 64 cores (Figure 8), PaRSEC.jl's workers spend 84.5% of their time in task bodies, i.e. in BLAS. The "
    "other 15.5% is the runtime, waiting for dependencies and the end of the graph, where fewer tasks are ready "
    "than cores. Inside the bodies, a gemm on a 512 tile takes 15.1 ms. On one core with nothing else running, "
    "the same call takes about 8 ms (33.7 GFlop/s). With 64 cores busy, each core gets less memory bandwidth "
    "and cache, which slows every system: DPLASMA averages 19.2 GFlop/s per core at 64 cores. "
    + ("Where the tiles' memory lives explains most of the rest (Table 11). The node has 8 NUMA domains. A page is "
       "placed on the domain of the thread that first writes it, and the benchmark's tiles are first written by "
       "Julia threads. If PaRSEC's workers write the tiles first instead (the copy of the matrix runs as PaRSEC "
       f"tasks), PaRSEC.jl reaches {fmt(K[('cpu', 'PaRSEC.jl numa', 64)])} GFlop/s on 64 cores, "
       f"{pct(K[('cpu', 'PaRSEC.jl numa', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} of DPLASMA. On 128 cores this only "
       "helps together with running Julia with one thread instead of 16, so that Julia's threads do not compete "
       f"with 128 PaRSEC workers for 128 cores. Together the two give {fmt(K[('cpu', 'PaRSEC.jl numa+jt1', 128)])} "
       f"GFlop/s, {pct(K[('cpu', 'PaRSEC.jl numa+jt1', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} of DPLASMA. "
       "Each change alone makes 128 cores slower; why was not analyzed. Both are choices of the application, "
       "not changes to the package."
       if HAVE_NUMA else ""))
CPU_PROF_CAPTION = (
    "<b>Figure 8.</b> PaRSEC.jl on 64 CPU threads, n = 16,384, tiles of 512 (first run). (a) Time in task "
    "bodies per kind of task, summed over threads. (b) Share of all thread time spent in bodies.")
NUMA_CAPTION = ("PaRSEC.jl on 64 and 128 threads, GFlop/s (median of runs 2 and 3): which threads first write "
                "the tiles (Julia's or PaRSEC's workers), and how many Julia threads run next to PaRSEC's workers.")

GPU_PROF_TEXT = (
    f"Figure 9 shows one traced Cholesky on one A100 (n = 40,960, 210 tiles of 32 MB, 1,540 tasks) per system "
    f"and version, and Figure 10 and Table 12 break the time down. Before the fixes, PaRSEC.jl spent the first 0.8 s "
    f"page-locking tiles one by one, with the GPU idle, and the last 0.24 s unlocking them. During the "
    f"factorization its GPU-driving thread waited for the GPU {PB.get('sync_n', 0)} times "
    f"({PB.get('sync_s', 0):.2f} s; section 6). After the fixes there are no page-locking calls, no host waits and "
    f"no scalar copies. With pageable memory the run takes {PNP.get('window_s', float('nan')):.2f} s, against "
    f"{PB.get('window_s', float('nan')):.2f} s before. With the matrix pinned beforehand it takes "
    f"{PPI.get('window_s', float('nan')):.2f} s, and the GPU computes "
    f"{100 * PPI.get('kernel_busy_s', 0) / max(PPI.get('window_s', 1), 1e-9):.0f}% of the time. DPLASMA's "
    f"factorization takes {dpl_fact:.2f} s, after {DP.get('pin_s', 0):.2f} s of page-locking and unlocking that "
    f"its reported time leaves out. Every version moves each tile once in each direction "
    f"({DP.get('H2D_GB', 0):.1f} GB). Dagger.jl copies {DG.get('H2D_GB', 0):.1f} GB to the GPU, every tile twice. "
    f"It writes results back in a burst at the end, and its GPU computes "
    f"{100 * DG.get('kernel_busy_s', 0) / max(DG.get('window_s', 1), 1e-9):.0f}% of the time. On the host it "
    f"creates a CUDA stream per task ({stream_creates:,} calls).")
GPU_TL_CAPTION = (
    "<b>Figure 9.</b> One Cholesky on one A100 (n = 40,960, tiles of 2,048), traced with Nsight Systems, from "
    "the start of the timed run. Lanes: GPU kernels; host-to-GPU and GPU-to-host tile copies (8-byte scalar "
    "copies omitted); the host's page-locking calls; host calls that wait for the GPU.")
GPU_ACT_CAPTION = (
    "<b>Figure 10.</b> The same runs split by what the GPU does: computing (any kernel running), only copying, idle "
    "while the host page-locks or unlocks memory, idle otherwise.")

MG_PROF_TEXT = (
    f"Page-locking memory for the GPUs gets slower with every GPU in the process (Table 13): the driver maps each "
    f"registered page for every device. Registering a 32 MB tile took {reg_ms(1):.1f} ms with one GPU, "
    f"{reg_ms(2):.1f} ms with two and {reg_ms(8):.1f} ms with eight. While it runs, the other threads' CUDA calls "
    f"wait, so no GPU gets new work. Before the fixes PaRSEC.jl registered each tile when it inserted the first "
    f"GPU task using it. On eight GPUs that took {reg_s('PaRSEC.jl', 8):.1f} s per factorization, plus "
    f"{reg_s('PaRSEC.jl', 8, 'unregister_s'):.1f} s to unlock. DPLASMA registers the matrix with a few large calls, "
    f"which are faster per byte, but still needs {reg_s('DPLASMA', 8):.1f} s for eight GPUs, against a "
    f"factorization of under one second (Figure 11). Copies from pageable memory avoid all of this: each GPU's "
    f"driving thread makes its own copies through the driver's staging buffers. That is why pageable memory is "
    f"now the default, and it is faster end to end on every GPU count (section 4.4). Figure 11 also shows the "
    f"second problem before the fixes: nearly all the work ran on one GPU (GPU 7). PaRSEC sends a GPU task to the "
    f"device that holds the newest copy of the data it writes, and otherwise to the least loaded one; with tasks "
    f"arriving slowly during registration, one GPU collected the tiles. With DPLASMA's 2D-cyclic map given "
    f"through <font face='Courier'>PaRSEC.prefer_gpu!</font>, every GPU gets the same share, and each GPU moves "
    f"the same data as under DPLASMA: 465 tiles in, 1,654 transfers between GPUs (55.5 GB), 465 tiles back. Two "
    f"host-side costs were left. CUDA.jl kept its library handles per worker thread: on eight GPUs every new "
    f"(worker, GPU) pair created cuBLAS and cuSOLVER handles during the run (454 cudaMalloc calls per "
    f"factorization, against DPLASMA's 56), until the handles were bound to PaRSEC's streams. And the copies back "
    f"to the host came in a burst. <font face='Courier'>wait</font> queued one copy-back task per tile, so every "
    f"tile finished by then went back at once: 191 copies started within 0.4 s, each at 4.9 GB/s (DPLASMA: "
    f"11.6 GB/s, spread over the run), and the GPUs' use fell to a few percent in that window. Writing each tile "
    f"back after its last write, as DPLASMA does, removes the burst. With all fixes, the GPUs' use over time "
    f"follows DPLASMA's window by window ({_pcts(BINS_PJL)}% in successive 100 ms windows, against DPLASMA's "
    f"{_pcts(BINS_DPL)}%), and the factorization takes {BINS_PJL.get('factorization_s', float('nan')):.2f} s on eight "
    f"GPUs, against DPLASMA's {BINS_DPL.get('factorization_s', float('nan')):.2f} s.")
GPU8_CAPTION = (
    "<b>Figure 11.</b> Cholesky on eight A100s (n = 61,440): kernels per GPU and the host's page-locking calls, "
    "from the start of the timed run. Each panel has its own time axis.")

# ─── 6 What was fixed ────────────────────────────────────────────────────────
# Insertion speedups and the tile helpers (run_speedups.sh), when measured
def _pc(a, b):
    if not (a == a and b == b and a): return "–"
    c_ = round(100 * (b - a) / a)
    return f"{c_:+d}%" if c_ else "0%"
HAVE_SPD = bool(SPD)
_us0, _us1 = spd('base', 'us'), spd('new', 'us')
_gain = (_us0 - _us1) / _us0 if _us0 == _us0 and _us1 == _us1 else float("nan")
SPEED_TEXT = (
    "After the first version of this report, the Julia side of insertion was trimmed, guided by a profile of "
    "the inserting thread: with empty task bodies, about two thirds of its time is in PaRSEC's insert function "
    "(which DTD calls too) and one third in Julia. The largest Julia item, about a tenth of the total, was "
    "registering the task in the table that maps it to its Julia function and arguments: a spin lock taken by "
    "the inserting thread for every task and again by the worker that runs it, around a dictionary. The table is "
    "now a ring of slots indexed by task id, which the inserting thread fills with one compare-and-swap and the "
    "worker empties with one atomic store; a slot whose previous task is still pending after 16,384 more "
    "insertions sends the new entry to a locked dictionary instead. The task class is also looked up with a key "
    "of concrete type instead of a tuple of type <font face='Courier'>Any</font>, the default task name is made "
    "once per function instead of once per task, and the lists of readers a task waits for are allocated at "
    "their final size. After these changes PaRSEC's insert function takes about three quarters of the inserting "
    "thread's time. "
    + (f"With empty task bodies on {SPD_THREADS} threads (357,760 tasks, the graph of Cholesky with tiles of 128"
       f"{', on one 16-core node of the partition of section 4.5' if SPD_HOST != 'guyot' else ''}), the "
       f"inserting thread spent {_us0:.2f} µs per task before and {_us1:.2f} µs after "
       f"({'a gain of ' + format(100 * _gain, '.0f') + '%' if _gain >= 0.03 else 'no measurable change'}), "
       f"and allocated {spd('base', 'bytes'):.0f} and {spd('new', 'bytes'):.0f} bytes per task"
       + (f"; on a 16-core node of section 4.5's partition (32 threads) the time per task went from "
          f"{SPDH['base']:.2f} to {SPDH['new']:.2f} µs" if len(SPDH) == 2 else "") +
       f". With tiles first "
       f"written by PaRSEC's workers, Cholesky with tiles of 128 ran at {fmt(spd('base', 'fg', 128))} GFlop/s "
       f"before and {fmt(spd('new', 'fg', 128))} after, and with tiles of 256 at {fmt(spd('base', 'fg', 256))} "
       f"and {fmt(spd('new', 'fg', 256))} (Table 7; both versions in the same job, alternating). " if HAVE_SPD else "")
    + "The package now also has <font face='Courier'>PaRSEC.copy_tiles</font> and "
    "<font face='Courier'>PaRSEC.zeros_tiles</font>, which make tiles whose memory PaRSEC's workers write "
    "first, one task per tile, as the benchmark did by hand.")
SPEED_TABLE = [["", "before", "after", "change"],
    ["inserting thread, empty bodies, µs per task", f"{spd('base', 'us'):.2f}", f"{spd('new', 'us'):.2f}",
     _pc(spd('base', 'us'), spd('new', 'us'))],
    ["allocated, bytes per task", f"{spd('base', 'bytes'):.0f}", f"{spd('new', 'bytes'):.0f}",
     _pc(spd('base', 'bytes'), spd('new', 'bytes'))],
    ["empty graph, insert and run (s), tiles of 128", f"{spd('base', 'insert', 'empty', 128):.2f}",
     f"{spd('new', 'insert', 'empty', 128):.2f}",
     _pc(spd('base', 'insert', 'empty', 128), spd('new', 'insert', 'empty', 128))],
    ["empty graph, insert and run (s), tiles of 256", f"{spd('base', 'insert', 'empty', 256):.2f}",
     f"{spd('new', 'insert', 'empty', 256):.2f}",
     _pc(spd('base', 'insert', 'empty', 256), spd('new', 'insert', 'empty', 256))],
    ["Cholesky, NUMA-aware tiles of 128 (GFlop/s)", fmt(spd('base', 'fg', 128)), fmt(spd('new', 'fg', 128)),
     _pc(spd('base', 'fg', 128), spd('new', 'fg', 128))],
    ["Cholesky, NUMA-aware tiles of 256 (GFlop/s)", fmt(spd('base', 'fg', 256)), fmt(spd('new', 'fg', 256)),
     _pc(spd('base', 'fg', 256), spd('new', 'fg', 256))],
]

# ─── several nodes (run_dist.sh: dist_pingpong, dist_check, dist_scaling) ────
def _dlog(name):
    p_ = os.path.join(RES, f"dist_{name}.log")
    return [l.rstrip("\n") for l in open(p_, errors="replace")] if os.path.exists(p_) else []
_dsc = df[df.section == "dist_scaling"] if "ranks" in df else df.iloc[:0]
HAVE_DIST = len(_dsc) > 0
DNODES = sorted(int(r) for r in _dsc.ranks.unique()) if HAVE_DIST else []
def dg(system, r):
    return med(_dsc[(_dsc.system == system) & (_dsc.ranks == r)])
_pp = [_kv(l) for l in _dlog("pingpong") if l.startswith("PINGPONG ")]
def _ppv(nbytes, key):
    v_ = [float(d[key]) for d in _pp if int(d["bytes"]) == nbytes]
    return float(np.median(v_)) if v_ else float("nan")
_cpu = {l.split(":", 1)[0][6:].strip(): l.split(":", 1)[1].strip() for l in _dlog("pingpong") if l.startswith("LSCPU ")}
_ib = [l[3:].strip() for l in _dlog("pingpong") if l.startswith("IB ") and "Rate" in l]
_chk = [_kv(l) for l in _dlog("check") if l.startswith("BENCH ")]
_dchk = [l for l in _dlog("check") if "CORRECT" in l]
DIST_ROWS = [["nodes", "PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "PaRSEC.jl / PTG", "PaRSEC.jl / DTD"]]
for r_ in DNODES:
    a_, p_, d_ = dg("PaRSEC.jl", r_), dg("DPLASMA (PTG)", r_), dg("DPLASMA (DTD)", r_)
    DIST_ROWS.append([str(r_), fmt(a_), fmt(p_), fmt(d_), pct(a_, p_), pct(a_, d_)])
if HAVE_DIST:
    _n = int(_dsc.n.iloc[0]); _nb = int(_dsc.nb.iloc[0]); _t = int(_dsc.threads.iloc[0]); _R = max(DNODES)
    _cores = (int(_cpu.get("Core(s) per socket", "0")) * int(_cpu.get("Socket(s)", "0"))) if _cpu else 0
    _eff = lambda s_: 100 * dg(s_, _R) / (_R * dg(s_, 1)) if dg(s_, 1) == dg(s_, 1) else float("nan")
    _ipo = os.path.join(RES, "ipoib", "dist_scaling.log")
    _ipr = {}
    if os.path.exists(_ipo):     # the same runs with libfabric's TCP provider on the IPoIB interface
        for l in open(_ipo):
            if l.startswith("BENCH "):
                kv = _kv(l)
                if int(kv["rep"]) > 1: _ipr.setdefault(("PaRSEC.jl", int(kv["ranks"])), []).append(float(kv["gflops"]))
            elif l.startswith("DPLASMA ") and "TIME(s)" in l:
                m_ = re.search(r"bin=(\S+) ranks=(\d+).*?:\s+([\d.]+) gflops", l)
                if m_: _ipr.setdefault(("DPLASMA (DTD)" if m_.group(1).endswith("_dtd") else "DPLASMA (PTG)",
                                        int(m_.group(2))), []).append(float(m_.group(3)))
    _ipd = max([abs(np.median(v_) / dg(k_[0], k_[1]) - 1) for k_, v_ in _ipr.items() if dg(k_[0], k_[1]) == dg(k_[0], k_[1])] or [float("nan")])
    _smt = int(_cpu.get("Thread(s) per core", "1")) if _cpu else 1
    _nt = _n // _nb
    _lat = sorted(float(d["one_way_us"]) for d in _pp if int(d["bytes"]) == 8)
    DIST_TEXT = (
        f"With several MPI ranks, tiles live in a <font face='Courier'>PaRSEC.TileCollection</font> whose owner "
        f"function maps each tile to a rank, and every rank inserts the whole task graph: PaRSEC runs each task on "
        f"the rank that owns the tile it writes and sends it the tiles it reads. The benchmark "
        f"(<font face='Courier'>dist_cholesky.jl</font>) uses DPLASMA's block-cyclic map over a P × 1 grid of "
        f"ranks and DPLASMA's priorities, and generates the matrix in tasks on the owners of the tiles. It ran on "
        f"up to {_R} nodes of another partition, each with one {_cpu.get('Model name', 'AMD EPYC')} ({_cores} cores, "
        f"{_smt * _cores} hardware threads) and 64 GB, one rank per node with {_t} worker threads, n = {_n:,} and "
        f"tiles of {_nb}; DPLASMA's PTG and DTD versions ran with the same settings. All three use the same MPI "
        f"library, MPICH from MPICH_jll 5.0.3 (as in Table 3), which PaRSEC_jll links to. Its built-in libfabric has only TCP "
        f"transports, so messages go over TCP rather than over the nodes' InfiniBand: MPI.jl measured "
        f"{_lat[0]:.0f}–{_lat[-1]:.0f} µs one way for 8 bytes and {_ppv(32 << 20, 'GB_per_s'):.1f} GB/s for 32 MB "
        f"between two nodes"
        + (f". Running the same experiment with the TCP transport on the IPoIB interface changed no result by more "
           f"than {100 * _ipd:.0f}%" if _ipr else "") +
        f". PaRSEC.jl reached {fmt(dg('PaRSEC.jl', 1))} GFlop/s on one node and {fmt(dg('PaRSEC.jl', _R))} on {_R} "
        f"({_eff('PaRSEC.jl'):.0f}% parallel efficiency), against {fmt(dg('DPLASMA (PTG)', _R))} for DPLASMA's PTG "
        f"version ({_eff('DPLASMA (PTG)'):.0f}%) and {fmt(dg('DPLASMA (DTD)', _R))} for its DTD version "
        f"({_eff('DPLASMA (DTD)'):.0f}%) (Figure 7, Table 10). With tiles of {_nb} a task runs for milliseconds, so "
        f"what the Julia layer adds per task does not show, as on one node with large tiles; every rank inserting "
        f"all {_nt + _nt * (_nt - 1) + (_nt - 2) * (_nt - 1) * _nt // 6:,} tasks, including those it does not run, did not slow it "
        f"down at this scale. "
        f"DPLASMA's DTD tester reports one run per configuration; the other numbers are medians of runs 2 and 3.")
    DIST_SUMMARY = (
        f"Distributed over {_R} CPU nodes with MPI, PaRSEC.jl ran the factorization at "
        f"{pct(dg('PaRSEC.jl', _R), dg('DPLASMA (PTG)', _R))} of the speed of DPLASMA's PTG version and "
        f"{pct(dg('PaRSEC.jl', _R), dg('DPLASMA (DTD)', _R))} of its DTD version (section 4.5). ")
    _res = [float(d["check"]) for d in _chk if d.get("check", "NaN") not in ("NaN", "nan")]
    def _sci(v_): m_, e_ = f"{v_:.1e}".split("e"); return f"{m_}·10<super>{int(e_)}</super>".replace("-", "−")
    DIST_CHECK = (
        f"Correctness: PaRSEC.jl's factor, gathered on rank 0, gave ||A − L L<super>T</super>|| / ||A|| = "
        + (_sci(_res[0]) if min(_res) == max(_res) else f"{_sci(min(_res))} to {_sci(max(_res))}") +
        f" on 1 and {_R} ranks (n = 6,144, tiles of 256)" if _res else
        "Correctness: the residual check did not run") + (
        f"; DPLASMA's own checks reported {', '.join(sorted(set('INCORRECT' if 'INCORRECT' in l else 'CORRECT' for l in _dchk)))}."
        if _dchk else ".")

_ci = next(i_ for i_, b_ in enumerate(SUMMARY_POINTS) if b_.startswith("<b>Correct"))
if HAVE_DIST:
    SUMMARY_POINTS.insert(_ci, (
        f"<b>Several nodes: on par with DPLASMA.</b> Distributed over {_R} CPU nodes with MPI (one rank per node, "
        f"tiles in a <font face='Courier'>TileCollection</font>), PaRSEC.jl's Cholesky ran at "
        f"{fmt(dg('PaRSEC.jl', _R))} GFlop/s, against {fmt(dg('DPLASMA (PTG)', _R))} for DPLASMA's PTG version and "
        f"{fmt(dg('DPLASMA (DTD)', _R))} for its DTD version, with {_eff('PaRSEC.jl'):.0f}% parallel efficiency "
        f"(section 4.5)."))
    _ci += 1
if HAVE_SPD:
    SUMMARY_POINTS.insert(_ci, (
        f"<b>Cheaper insertion, and helpers for tile placement.</b> A lock-free table of task entries and fewer "
        f"allocations cut the inserting thread's time per task from {spd('base', 'us'):.2f} to "
        f"{spd('new', 'us'):.2f} µs on 64 threads; most of what remains is PaRSEC's insert function. "
        f"<font face='Courier'>PaRSEC.copy_tiles</font> and <font face='Courier'>zeros_tiles</font> make tiles "
        f"that PaRSEC's workers write first (section 4.2)."))

FIX_TEXT = (
    "Figure 12 adds the changes one at a time, on one GPU and on eight. Table 14 lists them, says whether each is "
    "in the package or in the application (the benchmark), and gives the evidence for it. The package changes "
    "are on branch <font face='Courier'>gpu-gap-fixes</font>.")
FIX_CAPTION = (
    "<b>Figure 12.</b> Cholesky TFlop/s after each change, end to end; each step adds one change to the one "
    "above it, and the last bar pins the matrix before the run instead. Dashed: DPLASMA's factorization time; "
    "dotted: its whole lifetime. The steps were measured in successive jobs on the same node, each against the "
    "code of the previous step; the last two rows come from the job that introduced write-back. The final job "
    f"(Table 1, section 4) measured {tf(mg8('pinned'))} TFlop/s pinned and {tf(mg8('pageable'))} pageable on eight "
    "GPUs: between jobs, PaRSEC.jl's times varied by up to 10% (most for pageable runs on eight GPUs), DPLASMA's "
    "by less than 3%.")
FIX_TABLE = [["change", "where", "why (evidence)"],
    ["host memory stays pageable by default; <font face='Courier'>PaRSEC.init(pin = true)</font> restores "
     "page-locking on first use", "package",
     "registration stalls all GPUs and costs 4 ms per tile on one GPU, 16 ms on eight (Table 13); pageable is "
     "faster end to end on 1 to 8 GPUs"],
    ["<font face='Courier'>PaRSEC.pin(ctx, x)</font> / <font face='Courier'>unpin</font>: page-lock arrays once "
     "for the context", "package", "asynchronous copies without registering inside the task graph, which is "
     "how DPLASMA's factorization time is measured"],
    ["CUDA.jl's task-local state (context, stream, cuBLAS and cuSOLVER handles) kept per PaRSEC stream", "package",
     "with state per worker thread, every (worker, GPU) pair created its own handles during the run, and "
     "handles moved between streams"],
    ["two events per stream pair, reused by every task", "package",
     "an event created and destroyed per task cost 0.4 s of host time per factorization on one GPU"],
    ["<font face='Courier'>PaRSEC.prefer_gpu!(tp, x, gpu)</font>: preferred GPU of the tasks that write x",
     "package (API); benchmark (DPLASMA's 2D-cyclic map)", "without it nearly all work ran on one of eight GPUs"],
    ["<font face='Courier'>INOUT(x; writeback = true)</font>: copy the result back to the host right after "
     "the task, used on the last write of each tile", "package (API); benchmark",
     "copies back all queued at wait ran as a burst mid-run at 4.9 GB/s each and starved the GPUs; DPLASMA "
     "writes each tile back after its last write. Costs about 3% with one GPU and pageable memory"],
    ["insert throttle: resume after a few hundred tasks have run, never sleep a whole millisecond", "package",
     "no measurable effect (section 4.2); kept because the inserting thread no longer sleeps in 1 ms steps "
     "while the workers drain the backlog"],
    ["<font face='Courier'>PaRSEC.copy_tiles</font>, <font face='Courier'>PaRSEC.zeros_tiles</font>: tiles "
     "first written by PaRSEC's workers; README: one Julia thread when PaRSEC uses all cores",
     "package (API); documentation",
     "tiles written by Julia sit on few NUMA domains: 2.2× slower with tiles of 256 on 64 cores (Table 6)"],
    ["insertion: lock-free table of task entries, task class key of concrete type, default name once per "
     "function, reader lists allocated once", "package",
     (f"inserting thread {spd('base', 'us'):.2f} → {spd('new', 'us'):.2f} µs per task, "
      f"{spd('base', 'bytes'):.0f} → {spd('new', 'bytes'):.0f} bytes (Table 7)") if HAVE_SPD else
     "one lock taken twice per task by all threads; allocations per task"],
    ["GEMM: each GPU starts its updates of C at a different step", "benchmark",
     "all GPUs fetched the same tiles of A and B from the host at once; now they come over NVLink from the GPU "
     "that fetched them first (section 5.3)"],
    ["DPLASMA's Cholesky priorities through <font face='Courier'>@spawn priority = …</font>", "benchmark",
     "the critical path waited behind trailing updates"],
    ["cuBLAS in host pointer mode, cuSOLVER potrf without reading its status back", "benchmark",
     "CUDA.jl's wrappers upload α and β on every call (2,870 copies per factorization) and potrf! blocks the "
     "thread driving the GPU; keeping the scalars in GPU memory instead made CUDA.jl synchronize streams"],
]

# GEMM on eight GPUs: filled in from the GEMM traces when they exist (gemm_findings.py)
GEMM_LIMIT = ("GEMM on eight GPUs is still behind DPLASMA, whose GPU GEMM is a different algorithm "
              "(it streams tiles of A and B through each GPU with a fixed look-ahead); PaRSEC.jl's benchmark "
              "inserts the plain triple loop.")
GEMM_NEXT = ("<b>GEMM on eight GPUs.</b> Compare the data movement with DPLASMA's GPU GEMM and try its "
             "ordering of the updates.")
if os.path.exists(os.path.join(HERE, "gemm_findings.py")):
    exec(open(os.path.join(HERE, "gemm_findings.py")).read())

# ─── 7–9 ─────────────────────────────────────────────────────────────────────
CORRECT_TEXT = (
    "Every Julia configuration checked its first run by solving A x = b with the computed factor or product, "
    "before and after the fixes, on CPUs and on 1 to 8 GPUs. The relative residuals are between "
    "5.6·10<super>−18</super> (GEMM) and 2.3·10<super>−14</super>. DPLASMA's own checks passed for Cholesky on "
    "CPU, one GPU and eight GPUs. The test suite (<font face='Courier'>test/</font>: CPU, MPI with 1–4 ranks, GPU "
    "on all eight devices) passes on the final branch; the GPU part gained tests for "
    "<font face='Courier'>PaRSEC.pin</font>, <font face='Courier'>unpin</font> and the page-locking option. "
    "With several GPUs, PaRSEC master can give a task a stale copy of a tile that another GPU wrote "
    "(ICLDisco/parsec#878, fix drafted in QingleiCao/parsec#36). All multi-GPU runs here use PaRSEC master with "
    "that fix; PaRSEC.jl still uses one GPU by default.")

LIMITS = [
    ("One node (2 × 64-core AMD EPYC 7742, 8 NUMA domains, 8 A100-SXM4-80GB) for everything but section 4.5, "
     "whose distributed runs cover three CPU nodes, one problem size and one rank per node, with MPI over TCP; "
     "distributed GPU "
     "runs were not possible here (the multi-node partition has AMD GPUs, which PaRSEC.jl does not support)."
     if HAVE_DIST else
     "One node (2 × 64-core AMD EPYC 7742, 8 NUMA domains, 8 A100-SXM4-80GB). Distributed runs (MPI) were "
     "tested for correctness, not performance."),
    "Two runs per configuration count (the first is dropped); the bars in the figures span all runs.",

    "Placing tiles on NUMA domains is left to the application (README); the benchmark's default runs write the "
    "tiles from Julia, as most applications would. With 357k tasks, inserting from one Julia thread limits "
    "PaRSEC.jl to about 90% of DTD.",
    "DPLASMA calls MKL, cuBLAS and cuSOLVER through its own C task bodies; the Julia systems share one set of "
    f"Julia kernels over the same libraries. Dagger.jl's GPU numbers use the campaign's kernels; with the lean "
    f"kernels it reached {tf(dag_lean)} TFlop/s on one GPU (n = 40,960), against {tf(K[('gpu', 'Dagger.jl', 40960)])}.",
    "Dagger.jl was run with its default round-robin scheduler. Its cost-model schedulers failed with a "
    "<font face='Courier'>MethodError</font> in this version (0.18).",
]

NEXT_STEPS = [

    "<b>Page-locking inside a taskpool.</b> <font face='Courier'>PaRSEC.pin</font> covers arrays the program "
    "keeps. Arrays of a single taskpool could be registered with one call per contiguous allocation, which is "
    "2–3 times faster per byte than per tile.",
    "<b>Per-task cost.</b> What remains of the Julia side of insertion is the argument tuple, the invocation "
    "entry and a dictionary lookup per tracked array; most of the time per task is in PaRSEC's insert function "
    "itself, which DTD pays too. Inserting from several threads, which PaRSEC DTD does not allow in one "
    "taskpool, would be the next step for graphs of millions of small tasks.",
    "<b>Fast networks.</b> MPI went over TCP in section 4.5 because the libfabric inside MPICH_jll has no "
    "InfiniBand transport. Using the system's MPI (through MPIPreferences) needs a PaRSEC_jll built against "
    "MPItrampoline or that MPI; the distributed runs should then be repeated at larger scale.",
    "<b>Distributed GPUs.</b> Tiles of a <font face='Courier'>TileCollection</font> cannot be used by GPU "
    "tasks yet; this, and runs on a multi-node system with NVIDIA GPUs, is the main missing piece for "
    "distributed GPU work.",
    "<b>Upstream.</b> The multi-GPU fix (QingleiCao/parsec#36, for ICLDisco/parsec#878) has to reach PaRSEC before "
    "PaRSEC.jl can use several GPUs by default, and the PaRSEC_jll recipe (Yggdrasil#13642, a draft that pins "
    "4.0.2411) should then move to a PaRSEC with it.",
]
