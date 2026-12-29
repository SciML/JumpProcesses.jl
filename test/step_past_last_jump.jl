using JumpProcesses, SciMLBase, StableRNGs, Test

# With no jump left, `step!` used to execute one that doesn't exist, which threw or, in NRM,
# CCNRM and Coevolve, looped forever. It now takes the final step that `solve!` takes.

const TSPAN = (0.0, 100.0)

# A -> B at rate A, from two A. The affect throws if it runs with no A left, which also ends
# the loop in `step!` that never ended, so that no test hangs.
function death_problem(aggregator; kwargs...)
    function affect!(integrator)
        integrator.u[1] > 0 || error("a jump was executed with none left")
        integrator.u[1] -= 1
        integrator.u[2] += 1
        nothing
    end
    jump = ConstantRateJump((u, p, t) -> float(u[1]), affect!)
    dependencies = JumpDependencies(; dep_graph = [[1]], vartojumps_map = [[1], Int[]],
        jumptovars_map = [[1, 2]])
    return JumpProblem(DiscreteProblem([2, 0], TSPAN), aggregator, jump; dependencies,
        kwargs...)
end

# An integrator with callbacks that record the time of every step and, at t = 50, with no A
# left, add one, so that a jump can occur again
function start(jprob; kwargs...)
    calls = Float64[]
    record = DiscreteCallback((u, t, integrator) -> true,
        integrator -> (push!(calls, integrator.t); nothing);
        save_positions = (false, false))
    function revive!(integrator)
        integrator.u[1] += 1
        reset_aggregated_jumps!(integrator)
        nothing
    end
    revive = DiscreteCallback((u, t, integrator) -> t == 50.0, revive!)
    integrator = init(jprob, SSAStepper(; save_uprev = true); rng = StableRNG(1),
        callback = CallbackSet(record, revive), kwargs...)
    return integrator, calls
end

function path(integrator, calls)
    (; integrator.t, integrator.tprev, u = copy(integrator.u),
        saved_t = copy(integrator.sol.t), saved_u = copy(integrator.sol.u), calls = copy(calls))
end

@testset "SSAStepper step! with no jump left" begin
    @testset "$(nameof(typeof(aggregator)))" for aggregator in JumpProcesses.JUMP_AGGREGATORS
        for save_positions in ((false, true), (false, false)), save_end in (true, false),
            saveat in (nothing, 7.0, [0.5, 100.0]),
            tstops in (Float64[], [50.0, 60.0], [Inf])
            jprob = death_problem(aggregator; save_positions)
            kwargs = (; save_end, saveat, tstops)
            integrator, calls = start(jprob; kwargs...)
            solve!(integrator)
            expected = path(integrator, calls)
            @test expected.t == TSPAN[2]
            @test expected.u == (50.0 in tstops ? [0, 3] : [0, 2])

            # more steps than are left, so that the last ones do nothing
            integrator, calls = start(jprob; kwargs...)
            foreach(_ -> step!(integrator), 1:20)
            @test path(integrator, calls) == expected
            solve!(integrator)
            @test path(integrator, calls) == expected
            @test integrator.sol.retcode == ReturnCode.Success

            # could loop forever if single steps didn't end at the end time
            expected.t == integrator.t == TSPAN[2] || continue
            for dt in (100.0, 200.0, Inf)
                integrator, calls = start(jprob; kwargs...)
                step!(integrator, dt)
                @test path(integrator, calls) == expected
            end
            integrator, calls = start(jprob; kwargs...)
            step!(integrator, Inf, true)
            @test path(integrator, calls) == expected
        end
    end
end

@testset "SSAStepper stops even if terminate! sets Success" begin
    function stop!(integrator)
        integrator.u[1] += 1
        terminate!(integrator, ReturnCode.Success)
        nothing
    end
    jump = ConstantRateJump((u, p, t) -> 1.0, stop!)
    prob = JumpProblem(DiscreteProblem([0], TSPAN), Direct(), jump)
    integrator = init(prob, SSAStepper(); rng = StableRNG(1))
    first_jump = integrator.tstop
    step!(integrator)
    @test isfinite(integrator.tstop) && integrator.tstop > first_jump
    step!(integrator)
    @test integrator.t == first_jump
    @test integrator.u == [1]
    @test integrator.sol.retcode == ReturnCode.Success
end
