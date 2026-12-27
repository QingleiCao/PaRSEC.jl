# PaRSEC.jl

Julia interface to [PaRSEC](https://github.com/ICLDisco/parsec), the task-based runtime
for distributed heterogeneous computing.

You write ordinary Julia functions, insert them as tasks, and declare how each task uses
its array arguments. PaRSEC derives the dependencies, runs independent tasks in parallel
on its worker threads, and can run task bodies on CUDA GPUs, moving the data to and from
the device for you.

```julia
using PaRSEC, LinearAlgebra

PaRSEC.init(nthreads = 8) do ctx
    A = rand(1000, 1000); B = rand(1000, 1000); C = zeros(1000, 1000)

    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp mul!(OUT(C), IN(A), IN(B))            # C = A*B
        PaRSEC.@spawn tp rmul!(INOUT(C), 0.5)                  # runs after the product
        PaRSEC.@spawn tp rmul!(INOUT(A), 2.0)                  # waits for the product to read A
    end                                                        # all tasks are done here
end
```

## Status

Version 0.1, built on PaRSEC's Dynamic Task Discovery (DTD) interface.

| | |
|---|---|
| PaRSEC versions | 4.0.2411 (release) and 5.0 (`master` at `1dac47eea`, the commit `PaRSEC_jll` 5.0.0 is built from); one set of generated bindings per version, selected from the library that is loaded |
| CPU tasks, shared memory | tested with 1–64 PaRSEC threads, Julia 1.10 and 1.12 |
| CUDA GPU tasks (CUDA.jl ≥ 6.5) | tested on NVIDIA A100; one GPU by default, see [GPUs](#gpus) |
| MPI | arrays local to each rank, and tiles distributed over ranks ([`TileCollection`](#mpi)); tested with MPICH 4 and Open MPI 5, 1–4 ranks |
| Installation | **needs `PaRSEC_jll`, which is not registered yet** ([Yggdrasil#13642](https://github.com/JuliaPackaging/Yggdrasil/pull/13642)); see [Installation](#installation) |

## Installation

Once `PaRSEC_jll` is registered:

```
pkg> add PaRSEC
```

`PaRSEC_jll` provides PaRSEC for Linux, macOS and FreeBSD, built against MPICH, Open MPI or
the standard MPI ABI, and on x86_64 Linux also with CUDA 11.8 to 13.2. It picks the build
that matches the MPI library [MPIPreferences](https://juliaparallel.org/MPI.jl/stable/configuration/)
selects: `MPICH_jll` by default, or the system's MPI after `MPIPreferences.use_system_binary()`.
MPItrampoline is not supported, because PaRSEC needs MPI's constants at compile time. For GPU
tasks, add CUDA.jl and load it with `using CUDA`.

`examples/` (tiled Cholesky on CPU cores, GEMM on a GPU) and `benchmark/` have their own
environments: `julia --project=examples examples/cholesky.jl`. Julia 1.10 does not read the
`[sources]` entry that points them at this checkout; there, first run
`julia --project=examples -e 'using Pkg; Pkg.develop(path = ".")'` from the repository root.

## Tasks and data

```julia
PaRSEC.@spawn tp [name] [device = :cpu] [priority = 0] f(args...)
```

Wrap the arguments PaRSEC must track:

| Wrapper | Meaning |
|---|---|
| `IN(x)` | the task reads `x`; readers of the same data may run at the same time |
| `OUT(x)` | the task overwrites `x` without reading it |
| `INOUT(x)` | the task reads and modifies `x` |
| none, or `VAL(x)` | passed to the task as is, not tracked |

Tracked data is an `Array` (or a `Ref`) with an `isbits` element type. Tasks run in an order
that gives the same result as running them one by one in insertion order. The return value
of `f` is discarded: results go into `OUT`/`INOUT` arguments.

Things to know:

- Dependencies are per array object (by memory address). Two views into one array are not
  seen as overlapping, and a `SubArray` cannot be tracked; split a matrix into tile arrays.
- One array may appear once among the tracked arguments of a task, and a task has at most
  16 tracked arguments.
- Task bodies run on PaRSEC's threads. They may print, sleep, lock, spawn Julia tasks, and
  allocate; they may not insert PaRSEC tasks.
- All PaRSEC calls (`init`, `taskpool`, `@spawn`, `wait`, `finalize`) must come from the
  Julia thread that called `init`.
- If a task throws, the tasks that have not started are skipped and `wait`/`close`/
  `taskpool` throw a `PaRSEC.TaskFailedError` carrying the original exception.
- A program calls `init` and `finalize` once, as is normal for PaRSEC. A second `init` in
  the same process is an error (the C library would crash; see the table of PaRSEC issues
  below).

`PaRSEC.taskpool(ctx) do tp ... end` waits and releases the pool. For finer control use
`tp = PaRSEC.Taskpool(ctx)`, `wait(tp)` (results are in the arrays, more tasks may follow)
and `close(tp)`.

### Many cores

On a node with several NUMA domains, where an array's memory lives matters once PaRSEC
uses more than one socket's worth of cores. Linux places a page on the NUMA domain of the
thread that first writes it, so tiles filled by Julia threads sit next to those threads,
not next to the PaRSEC workers that use them.

- **Write tiles first from PaRSEC tasks.** A large `Array{T}(undef, ...)` is not written
  until it is used, so create the tiles that way and initialize them in tasks: each tile
  then sits next to a PaRSEC worker. `PaRSEC.copy_tiles(ctx, A)` and
  `PaRSEC.zeros_tiles(ctx, T, (nb, nb), nt, nt)` do this (one task per tile), or spawn
  your own `fill!(OUT(t), x)` or `copyto!(OUT(t), IN(s))` tasks. Only tiles above about
  128 KB get pages of their own.
- **Or start Julia with `numactl --interleave=all julia ...`**, which needs no change to the
  code: Linux then spreads memory as it is written. With transparent huge pages switched on
  the spread is even for tiles of up to 2 MB (512 × 512 `Float64`) and less even for larger
  ones.
- **Or move tiles that already exist.** `PaRSEC.spread!(ctx, A)` moves the memory of tiles
  that ordinary Julia code filled, such as `[rand(nb, nb) for _ in 1:nt, _ in 1:nt]`, so that
  it is spread over the workers' NUMA domains. The arrays keep their addresses and contents.
  Moving is slower than copying with `copy_tiles`, so use it when there is no memory for a
  second copy, or when other code keeps references to the arrays, and call it once, before
  the work. It is for work on CPUs: Cholesky on one GPU of a two-socket node ran up to 19%
  slower after it than with all tiles on the faster socket.
- **Julia's thread count matters little.** With tiles written by PaRSEC's workers,
  Julia started with one thread or with 16 ran at about the same speed. Code that fills
  tiles from Julia should use several Julia threads: with one, every tile it writes lands
  on that thread's NUMA domain.

Tiled Cholesky (n = 16,384, tiles of 512, MKL) on 2 × EPYC 7742 (8 NUMA domains), GFlop/s
(`benchmark/compare/parsecjl_numa.jl`, `BENCH_NUMA=1` for PaRSEC's workers, PaRSEC master
`1dac47eea`, medians of six runs):

| tiles written by | 64 cores | 128 cores |
|---|---|---|
| 16 Julia threads | 966 | 844 |
| 1 Julia thread | 852 | 624 |
| PaRSEC's workers, 16 Julia threads | 1,224 | 1,214 |
| PaRSEC's workers, 1 Julia thread | 1,245 | 1,223 |
| DPLASMA, for reference | 1,223 | 1,141 |

The difference grows with smaller tiles, where each task does less work per byte it reads.
On 64 cores with one Julia thread, tiles of 256 went from 676 to 1,481 GFlop/s when PaRSEC's
workers wrote them, and tiles of 128 from 395 to 762 (DPLASMA's DTD version: 1,514 and 853).

The ways to spread tiles that one Julia thread has written, on the same machine and matrix
size. Each cell has the rate of the factorization in GFlop/s and, in brackets, the seconds to
create the tiles as a copy of another matrix, move them and factorize (medians of 4 to 20 runs
from four jobs, without the first run of each process):

| cores, tile size | as written | `numactl` | `spread!` | `copy_tiles` |
|---|---|---|---|---|
| 64, 512 | 878 (2.41) | 1,234 (2.01) | 1,183 (2.38) | 1,151 (1.42) |
| 128, 512 | 625 (3.14) | 1,201 (2.04) | 1,209 (2.41) | 1,152 (1.41) |
| 64, 128 | 402 (4.38) | 921 (2.52) | 856 (3.32) | 855 (1.87) |
| 128, 1,024 | 535 (3.04) | 723 (2.43) | 741 (2.46) | 737 (2.05) |

`copy_tiles` takes the least time in total, because its tasks fill the tiles in parallel and
nothing has to be moved. `spread!` itself takes 0.16 to 0.87 s here, and its first call in a
session also compiles for 0.3 to 0.4 s. `numactl` gives the steadiest rate: with tiles of 512,
4 of 16 processes with `spread!` and 3 of 8 with `copy_tiles` ran below 1,000 GFlop/s, and
none of 16 with `numactl`. The tiles of the slow ones were spread over all domains too; the
cause is not known.

## GPUs

Load CUDA.jl and pass `device = :cuda`. The body receives `CuArray`s that wrap PaRSEC's
device copies, with the shape and element type of the host arrays:

```julia
using PaRSEC, CUDA, LinearAlgebra

gemm!(C, A, B) = (mul!(C, A, B, 1.0, 1.0); nothing)      # CUBLAS on the device

PaRSEC.taskpool(ctx) do tp
    for i in 1:nt, j in 1:nt, k in 1:nt
        PaRSEC.@spawn tp device = :cuda gemm!(INOUT(C[i, j]), IN(A[i, k]), IN(B[k, j]))
    end
end        # host arrays C[i, j] hold the result here
```

- PaRSEC uploads inputs, keeps results on the device between GPU tasks, and the package
  copies them back when a CPU task needs them and before `wait` returns. CPU and GPU tasks
  can be mixed freely on the same arrays.
- PaRSEC reserves most of the free device memory for its own pool. CUDA.jl needs room too
  for temporaries: set, for example, `mca = ("device_cuda_memory_use" => 50,)` (percent).
- The first GPU task of each kind compiles its kernels inside the task.
- **Host memory.** PaRSEC copies tiles from pageable memory by default; each GPU's driving
  thread makes its own copies. `PaRSEC.pin(ctx, arrays)` page-locks arrays for the life of
  the context, which makes the copies asynchronous: do it once, before the work, for arrays
  that are used in many taskpools. Registering memory holds up every GPU while it runs and
  costs more with each GPU (on A100s, 3.3 ms per 32 MB tile with one GPU, 14.5 ms with
  eight), so registering inside the task graph (`PaRSEC.init(pin = true)`, which page-locks
  each array on first GPU use for the life of its taskpool) is slower end to end than
  leaving memory pageable.
- **Placement.** Without advice PaRSEC runs a GPU task where the data it writes already is,
  or on the least loaded GPU. `PaRSEC.prefer_gpu!(tp, x, gpu)` pins the tasks that write `x`
  to one GPU; a 2D-cyclic map of the tiles of a matrix over the GPUs, as DPLASMA uses, keeps
  the load even and each tile in one place.
- **Priorities.** `PaRSEC.@spawn tp priority = p f(...)` orders ready tasks. Raising the
  tasks on the critical path (the next panel of a factorization) keeps several GPUs busy;
  `benchmark/compare/parsecjl.jl` uses DPLASMA's Cholesky priorities.
- **Kernels.** CUDA.jl's cuBLAS wrappers upload the scalar arguments (α, β) on every call,
  and `CUSOLVER.potrf!` reads its status word back, which blocks the thread that drives the
  GPU. `benchmark/compare/gpu_kernels.jl` shows calls without either.
- **One GPU is used by default.** `PaRSEC.init(gpus = :all)` enables all of them. With
  PaRSEC 5.0 that is correct for any graph. With PaRSEC 4.0.2411 it is correct only
  when every array is always used on the same device (independent chains of tasks are
  distributed evenly): with arbitrary graphs a task can get stale data, see
  [PaRSEC issues](#parsec-issues-this-package-knows-about).

## MPI

`PaRSEC.init` initializes MPI if needed. There are two kinds of tracked data under `mpiexec`:

**Plain arrays are local to the rank that creates them.** Every rank runs its own tasks on
its own arrays; use MPI.jl between taskpools to exchange results.

**Tiles of a `TileCollection` have one owner rank and PaRSEC moves them.**

```julia
c = PaRSEC.TileCollection{Float64}(ctx, (nb, nb), ntiles)   # tile i belongs to rank (i-1) % nranks
                                                            # or pass owner = i -> rank
PaRSEC.taskpool(ctx) do tp
    for i in 1:ntiles
        PaRSEC.@spawn tp fill!(OUT(c[i]), i)                    # runs on the owner of tile i
    end
    for i in 2:ntiles
        PaRSEC.@spawn tp axpy!(INOUT(c[i]), IN(c[i - 1]), 1.0)  # tile i-1 is sent if needed
    end
end
for i in 1:ntiles
    PaRSEC.islocal(c[i]) && @show i, sum(PaRSEC.localdata(c[i]))
end
close(c)
```

- A task runs on the rank that owns the first tile it writes (the first it reads if it
  writes none). The body receives ordinary `Array`s.
- **Every rank must insert the same tasks in the same order.** That is how the ranks agree
  on the task graph; untracked arguments are whatever each rank passed.
- `wait`/`close` return every tile to its owner. `PaRSEC.localdata(c[i])` is the owner's
  array, for use outside of tasks.
- With several ranks a task tracks either tiles or plain arrays, not both. GPU tasks on
  tiles are not supported yet.
- With Open MPI built on UCX, export `UCX_ERROR_SIGNALS=SIGILL,SIGBUS,SIGFPE` before
  starting Julia if the process dies with `Caught signal 11` inside `libucs`: UCX
  otherwise treats the signal Julia uses for garbage collection as a crash.

## Profiling

```julia
PaRSEC.profile!(true)
PaRSEC.taskpool(ctx) do tp ... end
prof = PaRSEC.profile_summary()     # prof.tasks: (name, count, seconds) per task name
                                    # prof.threads: (thread, count, seconds) per worker
```

`sum(seconds) / (nthreads × wall time)` is the share of the run the workers spent inside
task bodies. `mca = ("device_show_statistics" => 1,)` makes PaRSEC print, at `finalize`,
how much data each device received and sent.

## Options

```julia
ctx = PaRSEC.init(nthreads = 16,              # default: all cores of the process
                  gpus = 1,                   # 0, an integer, or :all
                  mca = ("device_cuda_memory_use" => 50,))   # any PaRSEC MCA parameter
PaRSEC.nranks(ctx); PaRSEC.myrank(ctx); PaRSEC.ngpus(ctx); PaRSEC.version()
```

PaRSEC binds its threads, including the calling thread, to cores.

## Low-level API

`PaRSEC.LibPaRSEC` contains Clang.jl-generated bindings for PaRSEC's C API, one file per
PaRSEC major.minor in `src/bindings/` (`gen/README.md` explains how to generate one for a
new version, and `gen/check_layout.jl` compares the struct layouts with the C compiler's).
MPI handle types come from MPI.jl, so the same file serves MPICH- and Open MPI-style ABIs.

## PaRSEC issues this package knows about

Found while testing; reproducers are in [`docs/parsec-issues/`](docs/parsec-issues/README.md).

| Issue | 4.0.2411 | 5.0 (`master`) | In this package |
|---|---|---|---|
| DTD lets a writer run before an earlier-inserted reader | yes (`min5.c`) | fixed | writers wait for earlier readers |
| Crash in `parsec_taskpool_wait` when the last task finishes as the wait starts | yes (`min5.c`) | fixed (ICLDisco/parsec#830) | that function is not used |
| `parsec_init` after `parsec_fini` crashes (not a normal use) | yes (`reinit.c`) | yes | a second `init` is an error |
| With 2 GPUs a reader gets a stale copy of data the other GPU wrote | yes (`min4gpu.c`) | fixed (reported as [ICLDisco/parsec#878](https://github.com/ICLDisco/parsec/issues/878), fixed by [ICLDisco/parsec#895](https://github.com/ICLDisco/parsec/pull/895) on 2026-12-10) | one GPU by default |
| A DTD taskpool overflows at its 25th task class | yes | checked | classes are shared past 16 names, error at the limit |

## Tests

```
julia --project -e 'using Pkg; Pkg.test()'
```

The suite has three parts: CPU (`test/cpu.jl`), MPI (`mpi_rank.jl`, `mpi_dist.jl`, each run
under `mpiexec` with 1–4 ranks) and GPU (`test/cuda.jl`). `PARSEC_TEST_THREADS` sets the
PaRSEC thread count. `PARSEC_TEST_MPI=false` and
`PARSEC_TEST_CUDA=false` skip the multi-rank and GPU parts. CUDA.jl is a test dependency;
the GPU part skips itself, printing `GPU TESTS SKIPPED`, when no GPU is usable, and
`PARSEC_TEST_CUDA=true` turns that into a failure. `PARSEC_TEST_GPUS=all` runs the GPU tests
on all devices.

## Benchmarks

`benchmark/` holds scripts for tiled Cholesky with the profiler (`cholesky_cpu.jl`), the
cost of an empty task against the same task inserted from C (`overhead.jl`,
`dtd_overhead.c`), GEMM chains on 1–8 GPUs (`gemm_gpu.jl`) and a tile chain across ranks
(`dist_chain.jl`). `benchmark/compare/` holds the PaRSEC.jl and Dagger.jl sides of a
comparison with DPLASMA on tiled Cholesky and GEMM on CPUs and 1–8 GPUs (`parsecjl.jl`,
`parsecjl_numa.jl`, `dagger.jl`, sharing the tiles, kernels and check in `common.jl` and
`gpu_kernels.jl`), and Cholesky over MPI ranks with a `TileCollection` (`dist_cholesky.jl`);
on three 16-core nodes it ran at the speed of DPLASMA's own Cholesky. Each file's header
gives its arguments and its environment: `benchmark/` for everything but `dagger.jl`, which
has its own in `benchmark/compare/dagger/`, because DaggerGPU.jl 0.2 needs Dagger.jl 0.18 and
CUDA.jl 5 (the versions measured), while PaRSEC.jl's GPU support needs CUDA.jl 6.5. The
numbers in this README used MKL (`BENCH_MKL_RT` set to its
`libmkl_rt.so`, `MKL_NUM_THREADS=1`), PaRSEC's `lfq` scheduler (`BENCH_SCHED=lfq`) and
16 Julia threads unless a table varies them; on GPUs, `BENCH_WRITEBACK=1`, with
`BENCH_PRIO=1` for Cholesky and `BENCH_GEMM_ORDER=stagger` for GEMM, `BENCH_PREPIN=1` for
pinned runs and `BENCH_NO_PIN=1` for pageable ones, and `BENCH_PLACE=1` on several GPUs.

Single runs with PaRSEC 4.0.2411 on 2 × EPYC 7742 and 8 × A100-80GB, for orientation:

| | |
|---|---|
| Tiled Cholesky, n = 16,384, 32 × 32 tiles | 34.5 s on 1 thread, 2.66 s on 16, 1.75 s on 32 |
| Share of worker time inside task bodies | 99.9% (1 thread), 96% (16), 94% (32) |
| Empty task with one `INOUT` argument | 1.8 µs from Julia, 0.33 µs from C DTD |
| GEMM chains, 4096² tiles | 14.9 TFlop/s on 1 GPU (bare CUBLAS: 16–17.5), 56.7 on 8 |
| Tile chain across 2 ranks, shared memory | 0.09 ms per hop for 8 KiB tiles, about 2 GB/s for 64 MiB |
