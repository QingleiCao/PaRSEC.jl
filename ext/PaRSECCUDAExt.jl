# CUDA back end: lets PaRSEC run task bodies inserted with `device = :cuda`.
#
# PaRSEC owns the GPU side of the data. Before it calls a GPU task body it has copied
# the inputs to device memory on one of its own CUDA streams, and after the body returns
# it waits for that stream before releasing the task's successors. The body receives
# `CuArray`s that wrap PaRSEC's device memory and runs on the Julia task's own CUDA.jl
# stream; two events order that stream after PaRSEC's transfers and PaRSEC's stream
# after the body's kernels, so nothing has to block.
module PaRSECCUDAExt

using PaRSEC
using CUDA

# the driver-level stream handle type, taken from CuStream so that this file does not
# depend on which CUDA.jl submodule defines it
const StreamHandle = fieldtype(CuStream, :handle)

struct CUDADevice <: PaRSEC.Device
    ctx::CuContext
end

function PaRSEC.view_on(dev::CUDADevice, a::Array{T, N}, ptr::Ptr{Cvoid}) where {T, N}
    return unsafe_wrap(CuArray{T, N, CUDA.DeviceMemory}, CuPtr{T}(UInt(ptr)), size(a);
                       own = false, ctx = dev.ctx)
end

function run_gpu_task(thunk, ptrs::Tuple, gpu_device::Ptr{Cvoid}, gpu_stream::Ptr{Cvoid})
    dev = CuDevice(PaRSEC.cuda_device_index(gpu_device))
    ctx = CUDA.context(dev)
    # PaRSEC also runs tasks on the thread that waits for the taskpool, so the previous
    # CUDA.jl state of the current Julia task is restored afterwards.
    CUDA.context!(ctx) do
        parsec_stream = unsafe_wrap(CuStream, convert(StreamHandle, PaRSEC.cuda_stream_handle(gpu_stream)))
        event = CuEvent(CUDA.EVENT_DISABLE_TIMING)
        CUDA.record(event, parsec_stream)          # PaRSEC's host→device copies ...
        CUDA.wait(event, CUDA.stream())            # ... finish before the body's kernels
        thunk(CUDADevice(ctx), ptrs)
        CUDA.record(event, CUDA.stream())          # the body's kernels ...
        CUDA.wait(event, parsec_stream)            # ... finish before PaRSEC's completion event
    end
    return nothing
end

function __init__()
    PaRSEC._gpu_backend[] = run_gpu_task
    return nothing
end

end # module
