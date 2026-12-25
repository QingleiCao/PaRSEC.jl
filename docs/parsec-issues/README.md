# PaRSEC issues found while testing PaRSEC.jl

Tested against the two versions PaRSEC.jl supports, v4.0.2411 (`cdb2e7f`) and 5.0 (`master`
at `1dac47eea`), on x86_64 Linux. The 5.0 results are from 2026-12-24 and 25, with the jll
recipe's own build and MPICH 5; the GPU ones on A100s.

Build a reproducer against any PaRSEC install:

```
gcc -O2 -g min5.c    -o min5    $(pkg-config --cflags --libs parsec) -lmpi -lm
gcc -O2 -g reinit2.c -o reinit2 $(pkg-config --cflags --libs parsec) -lmpi
gcc -O2 -g min4gpu.c -o min4gpu $(pkg-config --cflags --libs parsec | sed 's/-lCUDA::cudart_static_deps//') -lmpi -lcudart
```

The `sed` is for PaRSEC's own pkg-config file: a CUDA build lists the CMake target
`CUDA::cudart_static_deps` among its libraries (both versions, with CMake 3.30 here),
and the linker cannot find a library of that name.

| File | What it shows | 4.0.2411 | 5.0 (`1dac47eea`) | Upstream |
|---|---|---|---|---|
| `min5.c` (`./min5 2 c 20000`) | DTD: a writer runs before an earlier-inserted reader of the same tile | 5 wrong in 20,000 trials | 0 wrong in 20,000 | fixed in 5.0 |
| `min5.c` (`./min5 8 c 30000`, repeated) | segfault in `__parsec_taskpool_wait`, `tp->tdm.module` is NULL | about 1 per 20,000 to 60,000 taskpools | none in 3 × 30,000 | fixed by ICLDisco/parsec#830 |
| `reinit.c`, `reinit2.c` (`./reinit2 dtd`, also under `mpiexec -n 2`) | `parsec_init` after `parsec_fini` crashes | every run | every run | fix proposed in QingleiCao/parsec#1 (first as ICLDisco/parsec#867); that branch passes `reinit2` with 1, 2 and 4 ranks |
| `min4gpu.c` (`./min4gpu 400`, 2 GPUs) | DTD: a task reading on one GPU what the other GPU wrote gets a stale copy | 168 wrong in 400 trials | 0 wrong in 3 × 400 trials; PaRSEC.jl's GPU tests pass (55 of 55) on 1, 2 and 8 GPUs, and on 8 with 4% and 2% of their memory | reported as ICLDisco/parsec#878, fixed by ICLDisco/parsec#895 |
| (suite) | a DTD taskpool overflows at its 25th task class | memory corruption | checked | fixed in 5.0 |
