using JumpProcesses, Test
using StableRNGs: StableRNG
import SciMLBase
import SymbolicIndexingInterface as SII

struct SaveRecorder
    slots::Vector{Tuple{Int, Float64, Float64, Bool}}
    enabled::Bool
end

SII.symbolic_container(::SaveRecorder) = SII.SymbolCache([:x], [:p], :t)
function SciMLBase.create_parameter_timeseries_collection(sys::SaveRecorder, ps, tspan)
    return sys.enabled ? SII.ParameterTimeseriesCollection((), copy(ps)) : nothing
end

function JumpProcesses.save_discrete_state!(sys::SaveRecorder, integ, i, finalizing)
    @test i == lastindex(integ.sol.u) == lastindex(integ.sol.t)
    push!(sys.slots, (i, integ.sol.t[i], integ.p[1], finalizing))
    return nothing
end

function recorder_problem(sys)
    f = DiscreteFunction((du, u, p, t) -> nothing; sys)
    prob = DiscreteProblem(f, [1], (0.0, 0.5), [2.0])
    jump = ConstantRateJump((u, p, t) -> 0.0, identity)
    return JumpProblem(prob, Direct(), jump; save_positions = (false, false))
end

@testset "SSAStepper discrete state saves" begin
    @testset "Saved values" for enabled in (false, true), save_end in (false, true),
        save_start in (false, true)
        sys = SaveRecorder(Tuple{Int, Float64, Float64, Bool}[], enabled)
        function finish(c, u, t, integ)
            alias = integ.p
            for value in (4.0, 6.0)
                alias[1] = value
                @test savevalues!(integ, true) == (true, true)
                if enabled
                    @test !isempty(sys.slots) && last(sys.slots)[3] == value
                end
            end
            alias[1] = 8.0
            return nothing
        end
        cb = DiscreteCallback((u, t, i) -> false, identity; finalize = finish)
        integ = init(recorder_problem(sys), SSAStepper(); callback = cb,
            saveat = [0.125, 0.25], save_start, save_end, rng = StableRNG(123))
        @test savevalues!(integ) == (false, false)
        solve!(integ)
        @test successful_retcode(integ.sol)
        times = [0.125, 0.25, 0.5, 0.5]
        save_end && push!(times, 0.5)
        save_start && pushfirst!(times, 0.0)
        @test integ.sol.t == times
        values = save_end ? [2.0, 2.0, 2.0, 4.0, 6.0] : [2.0, 2.0, 4.0, 6.0]
        expected = [(i + save_start, times[i + save_start], v, i > 2)
                    for (i, v) in enumerate(values)]
        @test sys.slots == (enabled ? expected : [])
    end

    @testset "Leaving finalization on error" begin
        sys = SaveRecorder(Tuple{Int, Float64, Float64, Bool}[], true)
        function fail(c, u, t, integ)
            savevalues!(integ, true)
            error("failed finalizer")
        end
        cb = DiscreteCallback((u, t, i) -> false, identity; finalize = fail)
        integ = init(recorder_problem(sys), SSAStepper(); callback = cb,
            save_start = false, save_end = false, rng = StableRNG(123))
        @test_throws ErrorException solve!(integ)
        savevalues!(integ, true)
        @test sys.slots == [(1, 0.5, 2.0, true), (2, 0.5, 2.0, false)]
    end
end
