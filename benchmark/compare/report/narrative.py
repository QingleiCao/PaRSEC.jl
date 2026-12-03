# Report layout. Executed inside results_text.py (K holds the key numbers, GFlop/s medians).
# ─── 1 Summary ───────────────────────────────────────────────────────────────
story.append(P("1  Summary", h1))
story.append(P(
    "PaRSEC.jl is a Julia interface to the PaRSEC task-based runtime: Julia functions become PaRSEC tasks, "
    "PaRSEC orders them by their declared data accesses and runs them on CPU cores, GPUs and MPI ranks. This "
    "report describes its design (section 2) and compares it with DPLASMA, PaRSEC's C linear-algebra library, "
    "and with Dagger.jl, a Julia-native task runtime, on tiled Cholesky and GEMM (section 4). Profiling (section 5) "
    "explained why PaRSEC.jl trailed DPLASMA on GPUs, and the fixes it led to (section 6) closed the gap on one "
    "GPU and made PaRSEC.jl scale over eight. " + (DIST_SUMMARY if HAVE_DIST else "") +
    ("All other runs" if HAVE_DIST else "All runs") + " are on one node with 128 CPU cores and 8 A100 GPUs, with "
    "the same BLAS and CUDA libraries for every system."))
rows = [["", "PaRSEC.jl before", "PaRSEC.jl now", "DPLASMA (PTG)", "Dagger.jl"],
    ["CPU, 64 cores (GFlop/s)", fmt(K[("cpu", "PaRSEC.jl", 64)]), fmt(K[("cpu", "PaRSEC.jl now", 64)]) + " (" +
     fmt(K[("cpu", "PaRSEC.jl numa", 64)]) + "*)", fmt(K[("cpu", "DPLASMA (PTG)", 64)]), fmt(K[("cpu", "Dagger.jl", 64)])],
    ["CPU, 64 cores, 357k small tasks", fmt(K[("fg", "PaRSEC.jl", 128)]), fmt(K[("fg", "PaRSEC.jl now", 128)]) + " (" +
     fmt(K[("fg", "PaRSEC.jl numa now", 128)]) + "*)",
     fmt(K[("fg", "DPLASMA (PTG)", 128)]) + " (DTD: " + fmt(K[("fg", "DPLASMA (DTD)", 128)]) + ")",
     fmt(K[("fg", "Dagger.jl", 128)], "", 1)],
    ["1 GPU, end to end (TFlop/s)", tf(K[("gpu", "PaRSEC.jl", 40960)]), tf(K[("gpu", "pageable", 40960)]),
     tf(K[("gpu", "DPLASMA (PTG) all", 40960)]), tf(K[("gpu", "Dagger.jl", 40960)])],
    ["1 GPU, matrix pinned beforehand", "–", tf(K[("gpu", "pinned", 40960)]), tf(K[("gpu", "DPLASMA (PTG)", 40960)]), "–"],
    ["8 GPUs, end to end", tf(K[("mg", "PaRSEC.jl", 8)]), tf(K[("mg", "pageable", 8)]),
     tf(K[("mg", "DPLASMA (PTG) all", 8)]), tf(K[("mg", "Dagger.jl", 8)])],
    ["8 GPUs, matrix pinned beforehand", "–", tf(K[("mg", "pinned", 8)]), tf(K[("mg", "DPLASMA (PTG)", 8)]), "–"],
    ["8 GPUs, GEMM, pinned beforehand", "–", tf(K[("gemm", "pinned", 8)]), tf(K[("gemm", "DPLASMA (PTG)", 8)]),
     tf(K[("gemm", "Dagger.jl", 8)])],
]
if HAVE_DIST:
    rows.append([f"{max(DNODES)} CPU nodes, MPI (GFlop/s)", "–", fmt(dg("PaRSEC.jl", max(DNODES))),
                 fmt(dg("DPLASMA (PTG)", max(DNODES))) + " (DTD: " + fmt(dg("DPLASMA (DTD)", max(DNODES))) + ")", "–"])
story.append(table(rows, widths=[2.0 * inch, 1.05 * inch, 1.05 * inch, 1.35 * inch, 1.05 * inch],
    caption="<b>Table 1.</b> Headline numbers, median of runs 2 and 3. Cholesky with n = 16,384 on CPUs (tiles of "
            "512, or 128 for the small-task row), n = 40,960 on one GPU and n = 61,440 on eight (tiles of 2,048); "
            "GEMM with n = 32,768. End-to-end rows compare with DPLASMA's whole taskpool lifetime, pinned rows with "
            "its factorization time. * with the tiles first written by PaRSEC's workers (sections 4.2 and 5.1)." +
            (" The MPI row: n = 30,720, tiles of 512, one rank per 16-core node (section 4.5)." if HAVE_DIST else "")))
story.append(P("<b>Findings</b>", h2))
story.extend(bullets(SUMMARY_POINTS))
story.append(PageBreak())

story.extend(design_section())
story.append(PageBreak())
story.extend(setup_section(dist=HAVE_DIST))

# ─── 4 Performance ───────────────────────────────────────────────────────────
story.append(P("4  Performance", h1))
story.append(P("4.1  CPU strong scaling", h2))
story.append(P(CPU_TEXT))
story.append(figure("fig_cpu_scaling.png",
    "<b>Figure 3.</b> Tiled Cholesky on CPU cores, n = 16,384, tiles of 512 (5,984 tasks), MKL. (a) GFlop/s, "
    "median of runs 2 and 3, bars from fastest to slowest; grey: PaRSEC.jl before the fixes. (b) The same "
    "relative to DPLASMA (PTG)."))
story.append(table(CPU_TABLE, widths=[0.7 * inch] + [0.97 * inch] * 6,
    caption="<b>Table 5.</b> CPU Cholesky, GFlop/s (median of runs 2 and 3). n = 16,384, nb = 512. PaRSEC.jl "
            "before and after the fixes of section 6, with the tiles first written by Julia; Table 11 gives the "
            "effect of writing them from PaRSEC's workers."))
story.append(P("4.2  Small tasks: cost per task and memory placement", h2))
story.append(P(FG_TEXT))
story.append(figure("fig_finegrain.png",
    "<b>Figure 4.</b> Same matrix with smaller tiles, 64 threads. (a) GFlop/s against tile size; the top axis gives "
    "the number of tasks; grey: PaRSEC.jl in the campaign; light blue: tiles first written by PaRSEC's workers, "
    "one Julia thread. (b) Time relative to DPLASMA's DTD version, which uses the same runtime interface as "
    "PaRSEC.jl from C."))
story.append(table(FG_TABLE, widths=[0.6 * inch, 0.7 * inch] + [0.86 * inch] * 6,
    caption="<b>Table 6.</b> Small tiles, 64 threads, n = 16,384, GFlop/s (median of runs 2 and 3). \"NUMA-aware\": "
            "tiles first written by PaRSEC's workers, with one Julia thread."))
if HAVE_SPD:
    story.append(P(SPEED_TEXT))
    story.append(table(SPEED_TABLE, widths=[3.0 * inch, 0.9 * inch, 0.9 * inch, 0.8 * inch],
        caption=f"<b>Table 7.</b> Insertion before and after the changes of this section, {SPD_THREADS} "
                f"threads{' on guyot' if SPD_HOST == 'guyot' else ' on one 16-core histamine node'}, n = 16,384 "
                "(medians; runs 2 onwards of each process, four processes per version, "
                "alternating in one job). The first two rows time the inserting thread with empty task bodies."))
story.append(P("4.3  One GPU", h2))
story.append(P(GPU1_TEXT))
story.append(figure("fig_gpu1.png", GPU1_CAPTION))
story.append(table(GPU1_TABLE, widths=[0.8 * inch] + [0.95 * inch] * 6,
    caption="<b>Table 8.</b> Cholesky on one A100, TFlop/s (median of runs 2 and 3), tiles of 2,048. PaRSEC.jl "
            "before the fixes, and after them with pageable memory (end to end) or the matrix pinned beforehand; "
            "DPLASMA's factorization time and whole lifetime."))
story.append(P("4.4  Several GPUs", h2))
story.append(P(MG_TEXT))
story.append(figure("fig_multigpu.png", MG_CAPTION))
story.append(table(MG_TABLE, widths=[1.05 * inch, 0.55 * inch] + [0.81 * inch] * 6,
    caption="<b>Table 9.</b> Several A100s, TFlop/s (median of runs 2 and 3), tiles of 2,048. Cholesky with "
            "n = 61,440 (and 92,160 on eight GPUs), GEMM with n = 32,768. Columns as in Table 8."))

# ─── 5 Profiling ─────────────────────────────────────────────────────────────
story.append(PageBreak())
if HAVE_DIST:
    story.append(P("4.5  Several nodes", h2))
    story.append(P(DIST_TEXT))
    story.append(figure("fig_dist.png",
        "<b>Figure 7.</b> Distributed Cholesky, one MPI rank per node. (a) GFlop/s, median of runs 2 and 3, bars "
        "from min to max; (b) parallel efficiency, GFlop/s on k nodes over k times the same system on one node."))
    story.append(table(DIST_ROWS, widths=[0.6 * inch, 0.95 * inch, 1.05 * inch, 1.05 * inch, 1.15 * inch, 1.15 * inch],
        caption="<b>Table 10.</b> Distributed Cholesky, GFlop/s (median of runs 2 and 3), with PaRSEC.jl as a "
                "percentage of each DPLASMA version."))
    story.append(P(DIST_CHECK))
story.append(P("5  Profiling", h1))
story.append(P(PROF_INTRO))
story.append(P("5.1  CPU: where the time goes", h2))
story.append(P(CPU_PROF_TEXT))
if os.path.exists("fig_cpu_profile.png"):
    story.append(figure("fig_cpu_profile.png", CPU_PROF_CAPTION))
if NUMA_TABLE:
    story.append(table(NUMA_TABLE, widths=[2.8 * inch, 1.3 * inch, 1.3 * inch],
                       caption="<b>Table 11.</b> " + NUMA_CAPTION))
story.append(P("5.2  One GPU: timelines before and after the fixes", h2))
story.append(P(GPU_PROF_TEXT))
if os.path.exists("fig_gpu_timeline.png"):
    story.append(figure("fig_gpu_timeline.png", GPU_TL_CAPTION))
if os.path.exists("fig_gpu_activity.png"):
    story.append(figure("fig_gpu_activity.png", GPU_ACT_CAPTION))
if NSYS_TABLE:
    story.append(table(NSYS_TABLE, widths=[1.65 * inch] + [0.97 * inch] * (len(NSYS_TABLE[0]) - 1),
                       caption="<b>Table 12.</b> One traced Cholesky on one A100 (n = 40,960), from Nsight Systems, "
                               "over the whole timed run."))
story.append(P("5.3  Several GPUs: page-locking, placement, waiting", h2))
story.append(P(MG_PROF_TEXT))
story.append(P(GEMM_TEXT))
if REG_TABLE:
    story.append(table(REG_TABLE, widths=[1.65 * inch, 0.55 * inch, 0.65 * inch, 0.5 * inch, 0.75 * inch, 0.9 * inch,
                                          0.55 * inch, 0.85 * inch],
                       caption="<b>Table 13.</b> Page-locking host memory, from the traces: PaRSEC.jl before the fixes "
                               "(one call per 32 MB tile of the lower triangle) and DPLASMA (the whole matrix)."))
if os.path.exists("fig_gpu8_timeline.png"):
    story.append(figure("fig_gpu8_timeline.png", GPU8_CAPTION))

# ─── 6 What was fixed ────────────────────────────────────────────────────────
story.append(P("6  What was fixed", h1))
story.append(P(FIX_TEXT))
if os.path.exists("fig_fix_steps.png"):
    story.append(figure("fig_fix_steps.png", FIX_CAPTION))
story.append(table(FIX_TABLE, widths=[2.45 * inch, 1.15 * inch, 2.9 * inch],
                   caption="<b>Table 14.</b> The changes, where they are, and the evidence for each."))

# ─── 7–10 ────────────────────────────────────────────────────────────────────
story.append(P("7  Correctness", h1))
story.append(P(CORRECT_TEXT))
story.append(P("8  Limits and remaining gaps", h1))
story.extend(bullets(LIMITS))
story.append(P("9  Next steps", h1))
story.extend(bullets(NEXT_STEPS))
story.extend(reproduce_section())
story.append(PageBreak())
story.append(P("Appendix: all measurements", h1))
story.append(P("Median GFlop/s of runs 2 and 3 (or of the single run) and the number of runs counted, per "
               "configuration; the raw per-run data are in results/results.csv. Variants: lean = kernels "
               "without scalar copies or waits, prepin = matrix pinned before the timer, nopin = pageable memory, "
               "place = DPLASMA's tile-to-GPU map, prio = DPLASMA's priorities, hostscalars = CUDA.jl's "
               "wrappers; an empty variant on GPUs is the campaign's setting.", small))
story.append(APPENDIX_TABLE)
