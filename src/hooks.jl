# C entry points PaRSEC calls to run a task, and the Julia side of running it.

# ─── What a task body runs with ──────────────────────────────────────────────

struct Tracked{T}
    val::T
end

"Where a task body runs. `HostDevice()` for CPU tasks; GPU back ends define their own."
abstract type Device end
struct HostDevice <: Device end

"""
    PaRSEC.view_on(device, object, ptr)

Return what a task body running on `device` receives for the tracked `object`, given the
address `ptr` of PaRSEC's copy of the data on that device. GPU back ends add methods.
"""
view_on(::HostDevice, object, ptr::Ptr{Cvoid}) = _host_view(object, ptr)

# The function and arguments of one task. Tracked arguments are stored as `Tracked`
# and replaced by a view of PaRSEC's data copy when the task runs; everything else
# is passed through unchanged.
struct Thunk{F, A <: Tuple}
    f::F
    args::A
end

@inline _materialize(::Device, ::Tuple{}, ::Tuple) = ()
@inline _materialize(dev::Device, args::Tuple{Tracked, Vararg{Any}}, ptrs::Tuple) =
    (view_on(dev, first(args).val, first(ptrs)),
     _materialize(dev, Base.tail(args), Base.tail(ptrs))...)
@inline _materialize(dev::Device, args::Tuple{Any, Vararg{Any}}, ptrs::Tuple) =
    (first(args), _materialize(dev, Base.tail(args), ptrs)...)

function (t::Thunk)(dev::Device, ptrs::Tuple)
    t.f(_materialize(dev, t.args, ptrs)...)
    return nothing
end

const Counter = Threads.Atomic{Int}
const _no_counters = Counter[]

struct Invocation
    tp::Taskpool
    name::String
    thunk::Any                   # `nothing` for the GPU→host synchronisation task
    waits::Vector{Counter}       # reader counts that must reach zero before this task runs
    releases::Vector{Counter}    # reader counts this task holds and gives back when done
end

# ─── Invocation table ────────────────────────────────────────────────────────
#
# A PaRSEC task carries one 8-byte value: the id of an entry in this table. The
# entry holds the Julia function and its arguments, which keeps them alive until
# the task has run. Worker threads are foreign threads adopted by Julia, so the
# table is guarded by a spin lock: a `ReentrantLock` could switch Julia tasks on
# a thread that has no scheduler loop of its own.

const _invocations = Dict{UInt64, Invocation}()
const _invocations_lock = Threads.SpinLock()
const _next_invocation = Threads.Atomic{UInt64}(1)

function _register_invocation(inv::Invocation)::UInt64
    id = Threads.atomic_add!(_next_invocation, UInt64(1))
    lock(_invocations_lock)
    try
        _invocations[id] = inv
    finally
        unlock(_invocations_lock)
    end
    return id
end

# Remove and return the invocation `id` if it may run now. Returns `:blocked` (leaving
# the entry in place) while readers inserted before this writer are still pending, and
# `nothing` if there is no such entry.
function _claim_invocation(id::UInt64)::Union{Nothing, Symbol, Invocation}
    lock(_invocations_lock)
    try
        inv = get(_invocations, id, nothing)
        inv === nothing && return nothing
        for counter in inv.waits
            counter[] > 0 && return :blocked
        end
        delete!(_invocations, id)
        return inv
    finally
        unlock(_invocations_lock)
    end
end

function _drop_invocation(id::UInt64)
    lock(_invocations_lock)
    try
        delete!(_invocations, id)
    finally
        unlock(_invocations_lock)
    end
    return nothing
end

@inline function _release_readers(inv::Invocation)
    for counter in inv.releases
        Threads.atomic_sub!(counter, 1)
    end
    return nothing
end

# Runs on a PaRSEC worker thread. Never throws: an exception crossing the C frames of
# the runtime would corrupt it, so failures are stored in the taskpool instead.
function _execute(id::UInt64, dev::Device, ptrs::Tuple)::Cint
    inv = _claim_invocation(id)
    inv === nothing && return HOOK_DONE
    inv === :blocked && return HOOK_AGAIN      # PaRSEC reschedules the task
    inv = inv::Invocation
    tp = inv.tp
    if !tp.failed[]                            # after a failure the rest of the DAG is skipped
        t0 = _profiling[] ? time_ns() : UInt64(0)
        try
            inv.thunk(dev, ptrs)
        catch err
            _record_failure!(tp, inv.name, err, catch_backtrace())
        end
        t0 == 0 || _profile_record(inv.name, time_ns() - t0)
    end
    _release_readers(inv)
    return HOOK_DONE
end

# ─── GPU back end registration ───────────────────────────────────────────────

# Set by a package extension (PaRSECCUDAExt): `run(inv_thunk, ptrs, gpu_device, gpu_stream)`
# must call `thunk(device, ptrs)` with the device state (context, stream) made current.
const _gpu_backend = Ref{Any}(nothing)

function _execute_gpu(id::UInt64, ptrs::Tuple, gpu_device::Ptr{Cvoid}, gpu_stream::Ptr{Cvoid})::Cint
    inv = _claim_invocation(id)
    inv === nothing && return HOOK_DONE
    inv === :blocked && return HOOK_AGAIN
    inv = inv::Invocation
    tp = inv.tp
    if !tp.failed[] && inv.thunk !== nothing
        t0 = _profiling[] ? time_ns() : UInt64(0)
        try
            backend = _gpu_backend[]
            backend === nothing && error("no GPU back end is loaded (load CUDA.jl)")
            backend(inv.thunk, ptrs, gpu_device, gpu_stream)
        catch err
            _record_failure!(tp, inv.name, err, catch_backtrace())
        end
        t0 == 0 || _profile_record(inv.name, time_ns() - t0)
    end
    _release_readers(inv)
    return HOOK_DONE
end

"The `parsec_task_t*` of a GPU task (`parsec_gpu_task_t.ec`)."
_gpu_task_ec(gpu_task::Ptr{Cvoid}) =
    unsafe_load(Ptr{Ptr{Cvoid}}(gpu_task + _offsetof(L.parsec_gpu_task_t, :ec)))

"`cudaStream_t` of a PaRSEC CUDA execution stream (`parsec_cuda_exec_stream_t`)."
cuda_stream_handle(gpu_stream::Ptr{Cvoid}) =
    unsafe_load(Ptr{Ptr{Cvoid}}(gpu_stream + _offsetof(L.parsec_cuda_exec_stream_t, :cuda_stream)))

"CUDA ordinal of a PaRSEC CUDA device module (`parsec_device_cuda_module_t`)."
cuda_device_index(gpu_device::Ptr{Cvoid}) =
    Int(unsafe_load(Ptr{UInt8}(gpu_device + _offsetof(L.parsec_device_cuda_module_t, :cuda_index))))

# ─── Generated C entry points, one per number of tracked arguments ───────────
#
# `parsec_dtd_unpack_args` and the insert function are variadic, and the number of
# arguments they take depends on the task class. A C function pointer has a fixed
# signature, so there is one hook and one insert method per arity.

const _cpu_hooks = Ref{NTuple{MAX_FLOWS + 1, Ptr{Cvoid}}}(ntuple(_ -> C_NULL, MAX_FLOWS + 1))
const _gpu_hooks = Ref{NTuple{MAX_FLOWS + 1, Ptr{Cvoid}}}(ntuple(_ -> C_NULL, MAX_FLOWS + 1))

# `@ccall $fptr(fixed...; varargs...)::Cvoid`
function _variadic_ccall(fptr::Symbol, fixed::Vector, varargs::Vector)
    call = Expr(:call, Expr(:$, fptr), Expr(:parameters, varargs...), fixed...)
    return Expr(:macrocall, Symbol("@ccall"), LineNumberNode(@__LINE__, @__FILE__),
                Expr(:(::), call, :Cvoid))
end

for N in 0:MAX_FLOWS
    slots = [Symbol(:p, i) for i in 1:N]
    unpack = _variadic_ccall(:unpack, Any[:(task::Ptr{Cvoid})],
                             Any[:(id::Ptr{UInt64}); [:($s::Ptr{Ptr{Cvoid}}) for s in slots]])
    cpu = Symbol(:_cpu_hook_, N)
    gpu = Symbol(:_gpu_hook_, N)

    @eval function $cpu(es::Ptr{Cvoid}, task::Ptr{Cvoid})::Cint
        id = Ref{UInt64}(0)
        $([:($s = Ref{Ptr{Cvoid}}(C_NULL)) for s in slots]...)
        unpack = _unpack_args_ptr[]
        GC.@preserve id $(slots...) $unpack
        return _execute(id[], HostDevice(), ($([:($s[]) for s in slots]...),))
    end

    @eval function $gpu(gpu_device::Ptr{Cvoid}, gpu_task::Ptr{Cvoid}, gpu_stream::Ptr{Cvoid})::Cint
        task = _gpu_task_ec(gpu_task)
        id = Ref{UInt64}(0)
        $([:($s = Ref{Ptr{Cvoid}}(C_NULL)) for s in slots]...)
        unpack = _unpack_args_ptr[]
        GC.@preserve id $(slots...) $unpack      # only the id is used; slots get host pointers
        ptrs = ($([:(ccall((:parsec_dtd_get_dev_ptr, L.libparsec), Ptr{Cvoid},
                           (Ptr{Cvoid}, Cint), task, $(i - 1))) for i in 1:N]...),)
        return _execute_gpu(id[], ptrs, gpu_device, gpu_stream)
    end

    # insert: (flags, pointer) pairs; the first pair is the invocation id
    argpairs = Any[:(Cint(0)::Cint), :(idptr::Ptr{UInt64})]
    for i in 1:N
        push!(argpairs, :(flags[$i]::Cint), :(tiles[$i]::Ptr{Cvoid}))
    end
    push!(argpairs, :(ARG_END::Cint))
    insert = _variadic_ccall(:insert, Any[:(tp::Ptr{Cvoid}), :(tc::Ptr{Cvoid}),
                                          :(priority::Cint), :(device::Cint)], argpairs)
    @eval function _insert_task(tp::Ptr{Cvoid}, tc::Ptr{Cvoid}, priority::Cint, device::Cint,
                                id::UInt64, flags::NTuple{$N, Cint}, tiles::NTuple{$N, Ptr{Cvoid}})
        idref = Ref{UInt64}(id)
        insert = _insert_task_ptr[]
        GC.@preserve idref begin
            idptr = Base.unsafe_convert(Ptr{UInt64}, idref)
            # Inserting can block (PaRSEC throttles insertion when its window is full
            # and then runs tasks on this thread), so it is a GC-safe region.
            state = _gc_safe_enter()
            $insert
            _gc_safe_leave(state)
        end
        return nothing
    end
end

@eval function _init_hooks!()
    _cpu_hooks[] = ($([:(@cfunction($(Symbol(:_cpu_hook_, N)), Cint, (Ptr{Cvoid}, Ptr{Cvoid})))
                       for N in 0:MAX_FLOWS]...),)
    _gpu_hooks[] = ($([:(@cfunction($(Symbol(:_gpu_hook_, N)), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})))
                       for N in 0:MAX_FLOWS]...),)
    return nothing
end
