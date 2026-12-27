# Arrays whose memory is first written by PaRSEC's worker threads.

"""
    PaRSEC.copy_tiles(ctx, tiles) -> new_tiles
    PaRSEC.zeros_tiles(ctx, T, tilesize, dims...) -> tiles

Make arrays whose memory is first written by PaRSEC's worker threads, one task per array.

Linux places a page of memory on the NUMA domain of the thread that first writes it. Arrays
allocated and filled by one Julia thread therefore all sit on one domain, and once PaRSEC
uses many cores its workers compete for that domain's memory bandwidth. Arrays made with
these functions are spread over the domains PaRSEC's workers run on. Tiled Cholesky with
tiles of 256 on 64 cores of 2 × EPYC 7742 ran 2.2× faster on tiles copied this way.

`copy_tiles` returns an array of the same shape as `tiles` holding copies of its arrays.
`zeros_tiles` returns an array of size `dims` of zero-filled arrays of size `tilesize`:

```julia
A = [rand(nb, nb) for _ in 1:nt, _ in 1:nt]     # filled by this thread
L = PaRSEC.copy_tiles(ctx, A)                   # same values, memory spread over the workers
C = PaRSEC.zeros_tiles(ctx, Float64, (nb, nb), nt, nt)
```

Only arrays that get pages of their own benefit, which with glibc's allocator means arrays
of more than about 128 KB (a 128 × 128 `Float64` tile). Call them from the thread that
called [`PaRSEC.init`](@ref), outside any open taskpool.
"""
function copy_tiles(ctx::Context, tiles::AbstractArray{<:Array})
    out = map(similar, tiles)
    taskpool(ctx) do tp
        for i in eachindex(tiles, out)
            spawn(tp, copyto!, OUT(out[i]), IN(tiles[i]); name = "copy_tiles")
        end
    end
    return out
end

function zeros_tiles(ctx::Context, ::Type{T}, tilesize::Dims, dims::Integer...) where {T}
    isbitstype(T) || throw(ArgumentError("tiles need an isbits element type, got $T"))
    out = [Array{T}(undef, tilesize) for _ in CartesianIndices(map(Int, dims))]
    taskpool(ctx) do tp
        for t in out
            spawn(tp, fill!, OUT(t), zero(T); name = "zeros_tiles")
        end
    end
    return out
end

@doc (@doc copy_tiles) zeros_tiles

"""
    PaRSEC.spread!(ctx, tiles) -> tiles

Move the memory of existing arrays so that it is spread over the NUMA domains PaRSEC's
workers run on, one task per array. The arrays keep their addresses and contents.

Use it for tiles that ordinary Julia code made, which all sit on the domain of the thread
that wrote them (see [`PaRSEC.copy_tiles`](@ref)). Unlike `copy_tiles` it needs no second
copy of the data, but it takes longer:

```julia
A = [rand(nb, nb) for _ in 1:nt, _ in 1:nt]     # filled by this thread
PaRSEC.spread!(ctx, A)                          # same arrays, memory spread over the workers
```

Moving memory takes time, so do it once, before the work. Neighbouring tiles go to
different domains, along rows as well as columns. Undefined entries, such as the upper
triangle of a symmetric matrix stored by its lower tiles, are skipped. Only whole pages
inside an array move, and only pages that have been written: an `Array{T}(undef, ...)` is
placed when it is first written. Page-locked memory cannot move, so call `spread!` before
[`PaRSEC.pin`](@ref). It is meant for tasks on CPUs; for work on GPUs alone it can cost speed.

This changes speed, never results. It works on Linux (x86-64 and AArch64) and does nothing
on other systems; if Linux refuses to move memory, it warns once and leaves the arrays where
they are. Call it from the thread that called [`PaRSEC.init`](@ref), outside any open taskpool.
"""
function spread!(ctx::Context, tiles::AbstractArray{<:Array})
    _SYS_MOVE_PAGES == 0 && return tiles
    refused = Threads.Atomic{Int}(0)            # errno of a failed move_pages
    taskpool(ctx) do tp
        # one task per worker, each held until all have started, so that every worker reports
        arrived = Threads.Atomic{Int}(0)
        seen = [Ref(-1) for _ in 1:ctx.nthreads]
        for r in seen
            spawn(tp, _report_domain!, OUT(r), arrived, ctx.nthreads; name = "numa_domain")
        end
        wait(tp)
        domains = sort!(unique(r[] for r in seen))
        for i in CartesianIndices(tiles)
            isassigned(tiles, Tuple(i)...) || continue
            domain = domains[mod1(sum(Tuple(i)), length(domains))]
            spawn(tp, _move_to_domain!, INOUT(tiles[i]), domain, refused; name = "spread")
        end
    end
    refused[] == 0 || @warn "PaRSEC.spread!: Linux refused to move memory between NUMA domains: $(Libc.strerror(refused[]))" maxlog = 1
    return tiles
end

# Linux system call numbers; 0 where `spread!` is not supported
const _SYS_MOVE_PAGES, _SYS_GETCPU =
    !Sys.islinux()         ? (0, 0) :
    Sys.ARCH === :x86_64   ? (279, 309) :
    Sys.ARCH === :aarch64  ? (239, 168) : (0, 0)
const _MPOL_MF_MOVE = 2

# NUMA domain of the core this thread runs on
function _numa_domain()
    node = Ref{Cuint}(0)
    @ccall syscall(_SYS_GETCPU::Clong; C_NULL::Ptr{Cuint}, node::Ptr{Cuint}, C_NULL::Ptr{Cvoid})::Clong
    return Int(node[])
end

function _report_domain!(seen, arrived, nworkers)
    Threads.atomic_add!(arrived, 1)
    deadline = time_ns() + 100_000_000          # do not wait for a worker that is held up
    while arrived[] < nworkers && time_ns() < deadline
        GC.safepoint()
    end
    seen[] = _numa_domain()
    return nothing
end

# Addresses of the whole pages inside `a`
function _whole_pages(a::Array)
    page = UInt(@ccall getpagesize()::Cint)
    first = (UInt(pointer(a)) + page - 1) & ~(page - 1)
    stop = (UInt(pointer(a)) + sizeof(a)) & ~(page - 1)
    return [Ptr{Cvoid}(p) for p in first:page:stop-1]
end

# move_pages(2); with `domains == C_NULL` it only reports the domain of each page
function _move_pages!(status::Vector{Cint}, pages::Vector{Ptr{Cvoid}}, domains)
    return @ccall syscall(_SYS_MOVE_PAGES::Clong; 0::Clong, length(pages)::Culong,
                          pages::Ptr{Ptr{Cvoid}}, domains::Ptr{Cint}, status::Ptr{Cint},
                          _MPOL_MF_MOVE::Clong)::Clong
end

function _move_to_domain!(a::Array, domain::Int, refused)
    pages = _whole_pages(a)
    isempty(pages) && return nothing
    n = length(pages)
    _move_pages!(Vector{Cint}(undef, n), pages, fill(Cint(domain), n)) < 0 && (refused[] = Libc.errno())
    return nothing
end
