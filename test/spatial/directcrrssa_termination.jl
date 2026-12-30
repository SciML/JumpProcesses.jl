using JumpProcesses, Random, SciMLBase, Test

mutable struct SpatialRejectionTestRNG <: AbstractRNG
    waits_left::Int
end

Random.rand(::SpatialRejectionTestRNG) = 0.1
function Random.randexp(rng::SpatialRejectionTestRNG)
    rng.waits_left > 0 || error("DirectCRRSSA did not stop proposing jumps")
    rng.waits_left -= 1
    return 1.0
end

@testset "DirectCRRSSA stops when every rate is zero" begin
    majump = MassActionJump([1.0], [[1 => 2]], [[1 => -2]])
    @testset "A=$initial, end=$tend" for initial in (1, 3, 0), tend in (100.0, Inf)
        prob = DiscreteProblem([initial 0], (0.0, tend))
        jprob = JumpProblem(
            prob, DirectCRRSSA(), majump;
            spatial_system = CartesianGridRej((2,)), hopping_constants = [0.0]
        )
        sol = solve(jprob, SSAStepper(); rng = SpatialRejectionTestRNG(128))
        @test sol.u[end] == [initial % 2 0]
        @test sol.t[end] == tend
    end
end

@testset "DirectCRRSSA stops proposing jumps past the end time" begin
    majump = MassActionJump(
        [1.0, 1.0e-30], [[1 => 2], Pair{Int, Int}[]], [[1 => -2], [1 => 1]]
    )
    prob = DiscreteProblem([1 0], (0.0, 1.0))
    jprob = JumpProblem(
        prob, DirectCRRSSA(), majump;
        spatial_system = CartesianGridRej((2,)), hopping_constants = [0.0]
    )
    sol = solve(jprob, SSAStepper(); rng = SpatialRejectionTestRNG(128))
    @test sol.u[end] == prob.u0
    @test sol.t[end] == 1.0
end
