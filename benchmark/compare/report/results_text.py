# Executed by build_report.py with df, sel, med, fmt, tf, nsys, story and the pdfkit names in scope.
from setup_text import setup_section, reproduce_section

def g(section, system, variant="", **kw):
    return med(sel(section, system, variant, **kw))

def core_gflops(section, **kw):        # DPLASMA PTG factorisation-only GFlop/s
    d = sel(section, "DPLASMA (PTG)", **kw)
    if not len(d): return float("nan")
    flops = d.n.iloc[0] ** 3 / 3 if d.kernel.iloc[0] == "potrf" else 2.0 * d.n.iloc[0] ** 3
    return (flops / d.seconds_core.astype(float) / 1e9).median()

def pct(a, b): return fmt(100 * a / b, "%") if a == a and b == b and b else "–"

# ─── key numbers ─────────────────────────────────────────────────────────────
K = {}
for t in (1, 8, 32, 64, 128):
    for s in ("PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl"):
        K[("cpu", s, t)] = g("cpu", s, threads=t)
for nb in (1024, 256, 128):
    for s in ("PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl"):
        K[("fg", s, nb)] = g("finegrain", s, nb=nb)
for s in ("PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl"):
    K[("fg", s, 512)] = K[("cpu", s, 64)]
for n in (20480, 40960, 61440):
    K[("gpu", "PaRSEC.jl", n)] = g("gpu", "PaRSEC.jl", n=n)
    K[("gpu", "PaRSEC.jl pre", n)] = g("prepin", "PaRSEC.jl", "prepin", n=n, gpus=1)
    K[("gpu", "Dagger.jl", n)] = g("gpu", "Dagger.jl", n=n)
    K[("gpu", "DPLASMA (PTG)", n)] = core_gflops("gpu", n=n)
    K[("gpu", "DPLASMA (PTG) all", n)] = g("gpu", "DPLASMA (PTG)", n=n)
for gp in (1, 2, 4, 8):
    K[("mg", "PaRSEC.jl", gp)] = g("multigpu", "PaRSEC.jl", n=61440, gpus=gp)
    K[("mg", "PaRSEC.jl pre", gp)] = g("prepin", "PaRSEC.jl", "prepin", n=61440, gpus=gp)
    K[("mg", "Dagger.jl", gp)] = g("multigpu", "Dagger.jl", n=61440, gpus=gp)
    K[("mg", "DPLASMA (PTG)", gp)] = core_gflops("multigpu", n=61440, gpus=gp)
    K[("mg", "DPLASMA (PTG) all", gp)] = g("multigpu", "DPLASMA (PTG)", n=61440, gpus=gp)
    K[("gemm", "PaRSEC.jl", gp)] = g("gemm", "PaRSEC.jl", gpus=gp)
    K[("gemm", "PaRSEC.jl pre", gp)] = g("prepin", "PaRSEC.jl", "prepin", kernel="gemm", gpus=gp)
    K[("gemm", "Dagger.jl", gp)] = g("gemm", "Dagger.jl", gpus=gp)
    K[("gemm", "DPLASMA (PTG)", gp)] = core_gflops("gemm", gpus=gp)
    K[("gemm", "DPLASMA (PTG) all", gp)] = g("gemm", "DPLASMA (PTG)", gpus=gp)

# PaRSEC.jl on GPUs after the fixes (series.py): pageable host memory (default) and pinned
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from series import pick, LABEL, latest
def sm(series, kind, **kw):
    return med(pick(df, series, kind, **kw))
for s_ in ("pageable", "pinned"):
    for n in (20480, 40960, 61440):
        K[("gpu", s_, n)] = sm(s_, "gpu1", n=n, gpus=1, kernel="potrf")
    for gp in (1, 2, 4, 8):
        K[("mg", s_, gp)] = sm(s_, "mg", n=61440, gpus=gp, kernel="potrf")
        K[("gemm", s_, gp)] = sm(s_, "gemm", n=32768, gpus=gp, kernel="gemm")
    K[("mg92", s_)] = sm(s_, "mg", n=92160, gpus=8, kernel="potrf")
K[("mg92", "before")] = g("multigpu", "PaRSEC.jl", n=92160, gpus=8)
K[("mg92", "DPLASMA (PTG)")] = core_gflops("multigpu", n=92160, gpus=8)
K[("mg92", "DPLASMA (PTG) all")] = g("multigpu", "DPLASMA (PTG)", n=92160, gpus=8)
K[("mg92", "Dagger.jl")] = g("multigpu", "Dagger.jl", n=92160, gpus=8)
K[("cpu", "PaRSEC.jl numa", 64)] = g("numa", "PaRSEC.jl", "numa", threads=64)
for t in (8, 32, 64, 128):
    K[("cpu", "PaRSEC.jl now", t)] = g("final3cpu", "PaRSEC.jl", threads=t)
for nb in (1024, 256, 128):
    K[("fg", "PaRSEC.jl now", nb)] = g("final3finegrain", "PaRSEC.jl", nb=nb)
K[("fg", "PaRSEC.jl now", 512)] = K[("cpu", "PaRSEC.jl now", 64)]
for t in (64, 128):
    K[("cpu", "PaRSEC.jl numa now", t)] = g("final3numa", "PaRSEC.jl", "numa+jt1", threads=t)
for nb in (1024, 256, 128):
    K[("fg", "PaRSEC.jl numa now", nb)] = g("final3fgnuma", "PaRSEC.jl", "numa+jt1", nb=nb)
    K[("fg", "PaRSEC.jl julia jt1", nb)] = g("final3fgnuma", "PaRSEC.jl", "jt1", nb=nb)
K[("fg", "PaRSEC.jl numa now", 512)] = K[("cpu", "PaRSEC.jl numa now", 64)]
INS = {}
for kind in ("mkl", "empty"):
    for nb in (128, 256):
        for sec in ("insert", "final3insert"):
            p_ = os.path.join(RES, sec + ".log")
            if os.path.exists(p_):
                v_ = [float(m_.group(1)) for line in open(p_) if line.startswith(f"INSERT kind={kind} n=16384 nb={nb} ")
                      for m_ in [re.search(r"total_s=([\d.]+)", line)] if m_][1:]   # runs 2 and 3
                INS[(sec, kind, nb)] = float(np.median(v_)) if v_ else float("nan")
K[("cpu", "PaRSEC.jl numa+jt1", 128)] = g("numa", "PaRSEC.jl", "numa+jt1", threads=128)
REG = json.load(open(os.path.join(NS, "registration.json"))) if os.path.exists(os.path.join(NS, "registration.json")) else []

HERE = os.path.dirname(os.path.abspath(__file__))
def best(*xs):
    xs = [x for x in xs if x == x]
    return max(xs) if xs else float("nan")
exec(open(os.path.join(HERE, "tables.py")).read())
exec(open(os.path.join(HERE, "findings.py")).read())
exec(open(os.path.join(HERE, "narrative.py")).read())
