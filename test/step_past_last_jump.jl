import DiffEqBase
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

@testset "Endpoint callbacks cannot restart stepping" begin
    function revive!(i)
        i.u[1] += 1
        reset_aggregated_jumps!(i)
        nothing
    end
    for agg in (Direct(), DirectCR())
        jump = MassActionJump([1.0], [[1 => 1]], [[1 => -1, 2 => 1]])
        prob = JumpProblem(DiscreteProblem([0, 0], (0.0, 1.0)), agg, jump;
            save_positions = (false, false))
        cb = DiscreteCallback((u, t, i) -> t == 1.0, revive!;
            save_positions = (false, false))
        i = init(prob, SSAStepper(); callback = cb, rng = StableRNG(19),
            save_start = false, save_end = false)
        step!(i)
        @test i.t == 1.0 && i.u == [1, 0]
        @test isfinite(i.tstop) && i.tstop > i.t
        step!(i)
        step!(i, 1.0, true)
        solve!(i)
        @test i.t == 1.0 && i.u == [1, 0]
        @test isempty(i.sol.t)
        @test isempty(i.tstops)
    end
end

@testset "Only interior stops precede the final advance" begin
    jump = ConstantRateJump((u, p, t) -> p, i -> error("unexpected jump"))
    for rate in (0.0, 1.0e-12), dt in (1.0, 2.0, Inf)

        prob = JumpProblem(DiscreteProblem([0], (0.0, 1.0), rate), Direct(), jump;
            save_positions = (false, false))
        stops = [0.25, 0.25, 0.75]
        seen = Float64[]
        cb = DiscreteCallback((u, t, i) -> true, i -> push!(seen, i.t);
            save_positions = (false, false))
        i = init(prob, SSAStepper(); callback = cb, tstops = stops, alias = true,
            save_start = false, save_end = true, rng = StableRNG(1))
        @test i.tstop > 1.0
        step!(i, dt, true)
        @test seen == [0.25, 0.25, 0.75, 1.0]
        @test i.sol.t == [1.0]
        @test stops == [0.25, 0.25, 0.75]
        @test i.t == 1.0
    end
end

@testset "No stop insertion after termination" begin
    prob = death_problem(Direct())
    for code in (ReturnCode.Success, ReturnCode.Terminated)
        stops = [0.75]
        i = init(prob, SSAStepper(); tstops = stops, alias = true, rng = StableRNG(1))
        terminate!(i, code)
        step!(i, 0.25, true)
        step!(i, 0.25, true)
        @test i.t == 0.0
        @test i.tstops === stops
        @test isempty(DiffEqBase.get_tstops(i))
        @test stops == [0.75]
        @test i.sol.retcode == code
    end
end

@testset "Negative zero propensity and invalid stops" begin
    jump = ConstantRateJump((u, p, t) -> u[1] * (u[1] - 1.0),
        i -> error("unexpected jump"))
    for agg in (NRM(), FRM(), FRMFW())
        prob = JumpProblem(DiscreteProblem([0.0], (0.5, 1.0)), agg, jump;
            dependencies = JumpDependencies(; dep_graph = [[1]]))
        i = init(prob, SSAStepper(); tstops = [0.75], rng = StableRNG(1))
        @test i.tstop == -Inf
        step!(i)
        @test i.t == 0.75
        step!(i)
        @test i.t == 1.0
    end
    prob = JumpProblem(DiscreteProblem([0.0], (0.5, 1.0)), Direct(), jump)
    for stop in (0.25, -Inf), advance! in (step!, solve!)

        i = init(prob, SSAStepper(); tstops = [stop], rng = StableRNG(1))
        @test_throws ArgumentError advance!(i)
        @test i.t == 0.5
    end
end

@testset "Explicit callback stops extend the integration" begin
    function extend!(i)
        if i.t == 1.0
            i.u[1] += 1
            reset_aggregated_jumps!(i)
            add_tstop!(i, 2.0)
        elseif i.t == 2.0
            add_tstop!(i, 3.0)
            i.u[1] += 1
            reset_aggregated_jumps!(i)
        end
        nothing
    end
    for agg in (Direct(), DirectCR())
        jump = MassActionJump([100.0], [[1 => 1]], [[1 => -1, 2 => 1]])
        prob = JumpProblem(DiscreteProblem([0, 0], (0.0, 1.0)), agg, jump;
            save_positions = (false, false))
        cb = DiscreteCallback((u, t, i) -> t == 1.0 || t == 2.0, extend!;
            save_positions = (false, false))
        for mode in (:solve, :single, :interval)
            i = init(prob, SSAStepper(); callback = cb, rng = StableRNG(19))
            if mode === :solve
                solve!(i)
            elseif mode === :single
                foreach(_ -> step!(i), 1:6)
            else
                step!(i, 4.0, true)
            end
            @test i.t == 3.0
            @test i.u == [0, 2]
            @test i.sol.t == [0.0, 3.0]
            @test i.sol.prob.tspan == (0.0, 1.0)
            @test isempty(DiffEqBase.get_tstops(i))
        end
    end
end

@testset "Extending before the endpoint retains scheduled callbacks" begin
    jump = ConstantRateJump((u, p, t) -> 0.0, i -> error("unexpected jump"))
    prob = JumpProblem(DiscreteProblem([0], (0.0, 1.0)), Direct(), jump)
    seen = Float64[]
    function extend!(i)
        push!(seen, i.t)
        if i.t == 0.5
            add_tstop!(i, 2.0)
            add_tstop!(i, 3.0)
        end
        nothing
    end
    cb = DiscreteCallback((u, t, i) -> true, extend!; save_positions = (false, false))
    i = init(prob, SSAStepper(); callback = cb, tstops = [0.5], rng = StableRNG(1))
    solve!(i)
    @test seen == [0.5, 1.0, 2.0, 3.0]
end

@testset "A requested stop can become interior after an extension" begin
    jump = ConstantRateJump((u, p, t) -> 0.0, i -> error("unexpected jump"))
    prob = JumpProblem(DiscreteProblem([0], (0.0, 1.0)), Direct(), jump)
    cb = DiscreteCallback((u, t, i) -> t == 1.0, i -> add_tstop!(i, 3.0);
        save_positions = (false, false))
    i = init(prob, SSAStepper(); callback = cb, rng = StableRNG(1))
    step!(i, 2.0, true)
    @test i.t == 2.0
    @test DiffEqBase.get_tstops(i) == [3.0]
    solve!(i)
    @test i.t == 3.0
end
