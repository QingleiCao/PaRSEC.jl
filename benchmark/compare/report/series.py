"""Which measurements make up each PaRSEC.jl series of the report, shared by figures.py and
results_text.py. A series lists candidate (section, variant) pairs in order of preference;
for each configuration the first candidate that was measured is used.

  before    the campaign: CUDA.jl wrappers with the BLAS scalars kept in GPU memory, tiles
            page-locked by the package on first GPU use, no placement, no priorities
  pageable  after the fixes, end to end with host memory left pageable (the new default):
            lean kernels, DPLASMA's tile placement on several GPUs, DPLASMA's priorities,
            CUDA.jl's library state kept per PaRSEC stream (sections final*), tiles written
            back after their last write (final2*)
  pinned    the same with the matrix page-locked by PaRSEC.pin before the timer, as
            DPLASMA's factorization time assumes"""
import pandas as pd

SERIES = {
    "before": {"gpu1": [("gpu", "")], "mg": [("multigpu", "")], "gemm": [("gemm", "")]},
    "pageable": {
        "gpu1": [("final2chol", "prio+wb+nopin+lean"), ("final2chol", "place+prio+wb+nopin+lean"),
                 ("finalchol", "prio+nopin+lean"), ("finalchol", "place+prio+nopin+lean"),
                 ("fixprio", "prio+nopin+lean"), ("fixprio", "place+prio+nopin+lean"),
                 ("fixe2e", "nopin+lean"), ("fixe2e", "place+nopin+lean")],
        "mg": [("final2chol", "place+prio+wb+nopin+lean"), ("finalchol", "place+prio+nopin+lean"),
               ("fixprio", "place+prio+nopin+lean"),
               ("fixe2e", "place+nopin+lean")],
        "gemm": [("final2gemm", "place+wb+nopin+lean"), ("finalgemm", "place+nopin+lean"),
                 ("fixprio", "place+nopin+lean"), ("fixe2e", "place+nopin+lean")],
    },
    "pinned": {
        "gpu1": [("final2chol", "prepin+prio+wb+lean"), ("final2chol", "place+prepin+prio+wb+lean"),
                 ("finalchol", "prepin+prio+lean"), ("finalchol", "place+prepin+prio+lean"),
                 ("fixprio", "prepin+prio+lean"), ("fixprio", "place+prepin+prio+lean"),
                 ("fixgpu", "prepin+lean"), ("fixmgpu", "place+prepin+lean")],
        "mg": [("final2chol", "place+prepin+prio+wb+lean"), ("finalchol", "place+prepin+prio+lean"),
               ("fixprio", "place+prepin+prio+lean"),
               ("fixmgpu", "place+prepin+lean")],
        "gemm": [("final2gemm", "place+prepin+wb+lean"), ("finalgemm", "place+prepin+lean"),
                 ("fixgemm", "place+prepin+lean")],
    },
}
LABEL = {"before": "PaRSEC.jl before the fixes", "pageable": "PaRSEC.jl, pageable memory (default)",
         "pinned": "PaRSEC.jl, pinned with PaRSEC.pin"}


def pick(df, series, kind, **kw):
    """Rows of the first candidate of `series`/`kind` measured for the configuration `kw`."""
    for section, variant in SERIES[series][kind]:
        d = df[(df.section == section) & (df.system == "PaRSEC.jl") & (df.variant == variant)]
        for k, v in kw.items():
            d = d[d[k] == v]
        if len(d):
            return d
    return df.iloc[0:0]


def assemble(df, series, kind, configs):
    """Concatenate pick() over `configs` (a list of dicts), labelled with the series name."""
    parts = [pick(df, series, kind, **c) for c in configs]
    out = pd.concat(parts) if parts else df.iloc[0:0]
    return out.assign(system=LABEL[series])


def latest(name, nsys_dir=None):
    """Stem of the newest trace of the final version: final2_<name> if it exists, else final_<name>."""
    import os, sys
    d = nsys_dir or (sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) and sys.argv[1].endswith("nsys")
                     else os.path.expanduser("~/parsec-jl-build/results/nsys"))
    return f"final2_{name}" if os.path.exists(os.path.join(d, f"final2_{name}.sqlite")) else f"final_{name}"
