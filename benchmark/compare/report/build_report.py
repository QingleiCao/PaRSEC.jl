"""Build PaRSEC.jl's design, profiling and performance report (PDF).

    python build_report.py [results_dir] [output.pdf]

Reads results/results.csv (parse_results.py), the nsys summaries (nsys_extract.py) and the
figures made by diagrams.py, figures.py and profile_figs.py in this directory."""
import os, sys, json, re, datetime
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdfkit import *
from design_text import design_section

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/parsec-jl-build/results")
OUT = sys.argv[2] if len(sys.argv) > 2 else "PaRSEC.jl-report.pdf"
df = pd.read_csv(os.path.join(RES, "results.csv")); df["variant"] = df["variant"].fillna("")
df["variant"] = df["variant"].replace({"host_scalars": "hostscalars, under nsys"})
# Drop the first run of a configuration when later runs exist, as the figures do: it pays
# one-time costs (CUDA.jl state per worker thread, memory pools) discussed in section 5.
_keys = ["section", "system", "variant", "kernel", "threads", "gpus", "n", "nb"]
df = df[(df.rep > 1) | (df.groupby(_keys)["rep"].transform("max") == 1)]
NS = os.path.join(RES, "nsys")

def med(d):
    return d["gflops"].median() if len(d) else float("nan")

def sel(section, system, variant="", **kw):
    d = df[(df.section == section) & (df.system == system) & (df.variant == variant)]
    for k, v in kw.items(): d = d[d[k] == v]
    return d

def fmt(x, unit="", nd=0):
    if x != x: return "–"
    return f"{x:,.{nd}f}{unit}"

def tf(x): return fmt(x / 1e3, "", 1)

def nsys(stem):
    p = os.path.join(NS, stem + ".summary.json")
    return json.load(open(p)) if os.path.exists(p) else None

story = []
# ─── title page ──────────────────────────────────────────────────────────────
story += [Spacer(1, 0.5 * inch), P("PaRSEC.jl", title),
          P("Design, profiling and performance of a Julia interface to the PaRSEC task runtime, "
            "compared with DPLASMA and Dagger.jl", subtitle), Spacer(1, 0.25 * inch),
          P(f"{datetime.date.today():%B %d, %Y}", subtitle), Spacer(1, 0.3 * inch)]
toc = TableOfContents(); toc.levelStyles = [toc1, toc2]
story += [P("<b>Contents</b>", body), toc, PageBreak()]

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_text.py")).read())

doc = Doc(OUT, "PaRSEC.jl: design, profiling and performance")
doc.multiBuild(story)
print("wrote", OUT)
