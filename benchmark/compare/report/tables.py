# Data-driven tables. Executed inside results_text.py before findings.py / narrative.py.
SYS = ["PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl"]

def failed(section, system, **kw):
    """True when a configuration that was run produced no result (crash or timeout)."""
    return not len(sel(section, system, **kw))

def _c(v): return fmt(v, "", 1 if v < 100 else 0) if v == v else "–"
def _k(*key): return K.get(key, float("nan"))
CPU_TABLE = [["threads", "PaRSEC.jl before", "PaRSEC.jl now", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl", "now / PTG"]]
for t in (1, 8, 32, 64, 128):
    _now = _k("cpu", "PaRSEC.jl now", t)
    CPU_TABLE.append([str(t), _c(_k("cpu", "PaRSEC.jl", t)), _c(_now), _c(_k("cpu", "DPLASMA (PTG)", t)),
                      _c(_k("cpu", "DPLASMA (DTD)", t)), _c(_k("cpu", "Dagger.jl", t)),
                      pct(_now if _now == _now else _k("cpu", "PaRSEC.jl", t), _k("cpu", "DPLASMA (PTG)", t))])

FG_TABLE = [["tile size", "tasks", "PaRSEC.jl before", "PaRSEC.jl now", "now, NUMA-aware tiles", "DPLASMA (DTD)",
             "DPLASMA (PTG)", "Dagger.jl"]]
for nb in (1024, 512, 256, 128):
    nt_ = 16384 // nb
    FG_TABLE.append([str(nb), f"{nt_ + nt_ * (nt_ - 1) + (nt_ - 2) * (nt_ - 1) * nt_ // 6:,}"] +
                    [_c(_k(*k)) for k in (("fg", "PaRSEC.jl", nb), ("fg", "PaRSEC.jl now", nb), ("fg", "PaRSEC.jl numa now", nb),
                                          ("fg", "DPLASMA (DTD)", nb), ("fg", "DPLASMA (PTG)", nb), ("fg", "Dagger.jl", nb))])

def _row(label, vals, f=tf): return [label] + [f(v) for v in vals]
GPU1_TABLE = [["n", "before", "pageable", "pinned", "DPLASMA fact.", "DPLASMA lifetime", "Dagger.jl"]]
for n in (20480, 40960, 61440):
    GPU1_TABLE.append([f"{n:,}"] + [tf(K[k]) for k in (("gpu", "PaRSEC.jl", n), ("gpu", "pageable", n), ("gpu", "pinned", n),
                                                       ("gpu", "DPLASMA (PTG)", n), ("gpu", "DPLASMA (PTG) all", n),
                                                       ("gpu", "Dagger.jl", n))])

MG_TABLE = [["", "GPUs", "before", "pageable", "pinned", "DPLASMA fact.", "DPLASMA lifetime", "Dagger.jl"]]
for kind, name, n in (("mg", "Cholesky", 61440), ("gemm", "GEMM", 32768)):
    for gp in (1, 2, 4, 8):
        MG_TABLE.append([name if gp == 1 else "", str(gp)] +
                        [tf(K[(kind, s_, gp)]) for s_ in ("PaRSEC.jl", "pageable", "pinned", "DPLASMA (PTG)", "DPLASMA (PTG) all", "Dagger.jl")])
MG_TABLE.append(["Cholesky, n = 92,160", "8"] + [tf(K[("mg92", s_)]) for s_ in ("before", "pageable", "pinned", "DPLASMA (PTG)", "DPLASMA (PTG) all", "Dagger.jl")])

REG_TABLE = []
if REG:
    REG_TABLE = [["what is page-locked", "GPUs", "data (GB)", "calls", "register (s)", "per 32 MB tile (ms)", "GB/s", "unregister (s)"]]
    for r_ in REG:
        REG_TABLE.append([r_["system"], str(r_["gpus"]), f"{r_['GB']:.1f}", str(r_["calls"]), f"{r_['register_s']:.2f}",
                          f"{r_['ms_per_tile']:.1f}" if r_["ms_per_tile"] == r_["ms_per_tile"] else "–",
                          f"{r_['GB_per_s']:.1f}", f"{r_['unregister_s']:.2f}"])

# ablation (profile section, same job): one GPU-side choice switched off at a time
def gv(section, variant, **kw):
    return med(sel(section, "PaRSEC.jl", variant, **kw))
_base = gv("profile", "", n=40960)
ABL_TABLE = [["PaRSEC.jl configuration", "TFlop/s", "vs campaign"]] + [
    [name, tf(gv("profile", v, n=40960)), pct(gv("profile", v, n=40960), _base)] for name, v in (
        ("campaign: page-locking on first use, scalars on the GPU", ""),
        ("no page-locking", "nopin"),
        ("CUDA.jl's host scalars", "hostscalars"),
        ("no page-locking, host scalars", "nopin+hostscalars"))] if _base == _base else []

NUMA_TABLE = []
numa = df[(df.section == "numa") & (df.system == "PaRSEC.jl")]
if len(numa):
    NUMA_TABLE = [["PaRSEC.jl variant", "64 threads", "128 threads"]]
    labels = {"": "tiles written by 16 Julia threads", "numa": "tiles written by PaRSEC workers",
              "jt1": "1 Julia thread, tiles by Julia", "numa+jt1": "1 Julia thread, tiles by PaRSEC workers"}
    for v, name in labels.items():
        NUMA_TABLE.append([name, fmt(med(numa[(numa.variant == v) & (numa.threads == 64)])),
                           fmt(med(numa[(numa.variant == v) & (numa.threads == 128)]))])
    NUMA_TABLE.append(["DPLASMA (PTG), for reference", fmt(K[("cpu", "DPLASMA (PTG)", 64)]), fmt(K[("cpu", "DPLASMA (PTG)", 128)])])

NSYS_TABLE = []
summ = {lab: nsys(stem) for lab, stem in (("PaRSEC.jl before", "pjl_gpu1"), ("PaRSEC.jl after, pageable", latest("gpu1_nopin")),
                                           ("PaRSEC.jl after, pinned", latest("gpu1_prepin")),
                                           ("DPLASMA (PTG)", "dpl_gpu1"), ("Dagger.jl", "dag_gpu1"))}
summ = {k: v for k, v in summ.items() if v}
if summ:
    NSYS_TABLE = [[""] + list(summ)]
    def row(name, f): NSYS_TABLE.append([name] + [f(v) for v in summ.values()])
    row("timed run (s)", lambda v: f"{v['window_s']:.2f}")
    row("GPU computing (s)", lambda v: f"{v['kernel_busy_s']:.2f}")
    row("GPU only copying (s)", lambda v: f"{v['copy_only_s']:.2f}")
    row("GPU idle, host page-locking (s)", lambda v: f"{v['idle_while_pinning_s']:.2f}")
    row("GPU idle otherwise (s)", lambda v: f"{v['idle_s'] - v['idle_while_pinning_s']:.2f}")
    row("tiles to GPU / back (GB)", lambda v: f"{v['H2D_GB']:.1f} / {v['D2H_GB']:.1f}")
    row("copies under 4 KB (scalars, status)", lambda v: f"{v['small_copies']:,}")
    row("host waits for GPU (count, s)", lambda v: f"{v['sync_n']:,}, {v['sync_s']:.2f}")

# appendix: every configuration
app = df[df.section != "precompile"].groupby(["section", "system", "kernel", "variant", "device", "threads", "gpus", "n", "nb"])["gflops"].agg(["median", "count"]).reset_index()
APP_ROWS = [["section", "system", "kernel", "variant", "threads", "GPUs", "n", "nb", "GFlop/s", "runs"]]
for _, x in app.iterrows():
    APP_ROWS.append([x.section, x.system, x.kernel, x.variant or "", str(x.threads), str(x.gpus), f"{x.n:,}", str(x.nb),
                     fmt(x["median"], "", 1), str(x["count"])])
APPENDIX_TABLE = table(APP_ROWS, widths=[0.68 * inch, 1.1 * inch, 0.55 * inch, 0.75 * inch, 0.6 * inch, 0.5 * inch,
                                         0.6 * inch, 0.42 * inch, 0.65 * inch, 0.45 * inch], keep=False)
