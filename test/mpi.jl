# Multi-rank tests. Each runs in its own processes under mpiexec.
using MPI

function run_ranks(script, n)
    cmd = `$(mpiexec()) -n $n $(Base.julia_cmd()) --project=$(Base.active_project()) $(joinpath(@__DIR__, script))`
    return success(pipeline(cmd; stdout = devnull, stderr = stderr))
end

# arrays local to each rank: every rank runs its own task graph
@testset "MPI, rank-local arrays, $n ranks" for n in (2, 4)
    @test run_ranks("mpi_rank.jl", n)
end

# TileCollection: tiles owned by different ranks, moved by PaRSEC
@testset "MPI, distributed tiles, $n ranks" for n in (1, 2, 3, 4)
    @test run_ranks("mpi_dist.jl", n)
end
