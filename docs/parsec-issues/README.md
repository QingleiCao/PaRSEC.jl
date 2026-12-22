# PaRSEC issues found while testing PaRSEC.jl

Tested against PaRSEC v4.0.2411 (`cdb2e7f`) and `master` (`5c9d02e`, 2026-12-01), MPICH 4,
x86_64 Linux. Re-checked on `master` at `3bc02c28f` (2026-12-03): `min5` gives 0 wrong in
20,000 trials with 2 threads and in 3 × 30,000 with 8, `reinit2 dtd` still crashes,
`parsec_hwloc.h` is installed, and `./min4gpu 400` on 2 A100s still gives 473, 482 and 489
wrong observations in three runs (2026-12-04). Re-checked on `master` at `0d7484c5f`
(2026-12-10), with the jll recipe's own build and MPICH 5: `min5` again gives 0 wrong in
20,000 trials with 2 threads and in 3 × 30,000 with 8, `reinit2 dtd` still crashes, and
`./min4gpu 400` on 2 A100s gives 0 wrong observations in three runs, against 541, 529 and
520 with the recipe's build of `3bc02c28f` in the same job. Re-checked on `master` at
`e444c7805` (2026-12-22, the commit `PaRSEC_jll` 4.1.0 is now built from), in the same way:
the same results for `min5`, `reinit2 dtd` and `./min4gpu 400`.

Build a reproducer against any PaRSEC install:

```
gcc -O2 -g min5.c    -o min5    $(pkg-config --cflags --libs parsec) -lmpi -lm
gcc -O2 -g reinit2.c -o reinit2 $(pkg-config --cflags --libs parsec) -lmpi
gcc -O2 -g min4gpu.c -o min4gpu $(pkg-config --cflags --libs parsec | sed 's/-lCUDA::cudart_static_deps//') -lmpi -lcudart
```

The `sed` is for PaRSEC's own pkg-config file: a CUDA build lists the CMake target
`CUDA::cudart_static_deps` among its libraries (4.0.2411 and master, with CMake 3.30 here),
and the linker cannot find a library of that name.

| File | What it shows | v4.0.2411 | master | Upstream |
|---|---|---|---|---|
| `min5.c` (`./min5 2 c 20000`) | DTD: a writer runs before an earlier-inserted reader of the same tile | 5 wrong in 20,000 trials | 0 wrong in 800,000 | fixed on master |
| `min5.c` (`./min5 8 c 30000`, repeated) | segfault in `__parsec_taskpool_wait`, `tp->tdm.module` is NULL | about 1 per 20,000 to 60,000 taskpools | none in 800,000 | fixed by ICLDisco/parsec#830 |
| `reinit.c`, `reinit2.c` (`./reinit2 dtd`, also under `mpiexec -n 2`) | `parsec_init` after `parsec_fini` crashes | every run | every run | fix proposed in QingleiCao/parsec#1 (first as ICLDisco/parsec#867); that branch passes `reinit2` with 1, 2 and 4 ranks |
| `min4gpu.c` (`./min4gpu 400`, 2 GPUs) | DTD: a task reading on one GPU what the other GPU wrote gets a stale copy | 168 wrong in 400 trials | 2405 wrong observations in 2000 trials | reported as ICLDisco/parsec#878; fixed by ICLDisco/parsec#895, merged into master on 2026-12-10 (`9ae52c665`), so in `PaRSEC_jll` 4.1.0. An earlier version of the fix gave 0 wrong in 2000 trials (2026-12-07); with its final head (`21a8b698c`), PaRSEC.jl's GPU tests pass on 2 and 8 A100s (55 of 55, 2026-12-10), and with the jll recipe's build of `0d7484c5f` on 1, 2 and 7 A100s (5 runs; with its build of `3bc02c28f`, 4 of 55 fail on 7), and of `e444c7805` on 1, 2 and 8, and on 8 with 4% and 2% of their memory (2026-12-22) |
| (suite) | a DTD taskpool overflows at its 25th task class | memory corruption | checked | fixed on master |
| (bindings generator) | installed `parsec/vpmap.h` includes `parsec/parsec_hwloc.h`, which is not installed | not affected | cannot be included at `5c9d02e` | fixed by ICLDisco/parsec#876, on master since `3bc02c28f` |
