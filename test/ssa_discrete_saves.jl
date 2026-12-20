using JumpProcesses, Test
using JumpProcesses: SavePhase
using StableRNGs: StableRNG
import SciMLBase
import SymbolicIndexingInterface as SII

const RecordedSave = Tuple{Int, Float64, Float64, SavePhase.T}

struct SaveRecorder
    slots::Vector{RecordedSave}
    enabled::Bool
end
SaveRecorder(enabled::Bool) = SaveRecorder(RecordedSave[], enabled)

SII.symbolic_container(::SaveRecorder) = SII.SymbolCache([:x], [:p], :t)
function SciMLBase.create_parameter_timeseries_collection(sys::SaveRecorder, ps, tspan)
    return sys.enabled ? SII.ParameterTimeseriesCollection((), copy(ps)) : nothing
end

function JumpProcesses.save_discrete_state!(sys::SaveRecorder, integ, i, phase::SavePhase.T)
    @test i == lastindex(integ.sol.u) == lastindex(integ.sol.t)
    push!(sys.slots, (i, integ.sol.t[i], integ.p[1], phase))
    return nothing
end

function recorder_problem(sys; save_steps = false,
        jump = ConstantRateJump((u, p, t) -> 0.0, identity))
    f = DiscreteFunction((du, u, p, t) -> nothing; sys)
    prob = DiscreteProblem(f, [1], (0.0, 0.5), [2.0])
    return JumpProblem(prob, Direct(), jump; save_positions = (false, save_steps))
end

struct StartRecorder
    enabled::Bool
    starts::Vector{Float64}
    live::Base.RefValue{AbstractVector{Float64}}
end
SII.symbolic_container(::StartRecorder) = SII.SymbolCache([:x], [:p], :t)
# A provider may dispatch on the original view even when copying it produces a vector.
function SciMLBase.create_parameter_timeseries_collection(sys::StartRecorder, ps::SubArray, tspan)
    return sys.enabled ? SII.ParameterTimeseriesCollection((), copy(ps)) : nothing
end
function JumpProcesses.save_discrete_start!(sys::StartRecorder, integ)
    @test integ.sol.t == [0.0]
    @test integ.sol.u == [[1]]
    sys.live[] = integ.p
    push!(sys.starts, integ.p[1])
    return nothing
end

@testset "SSAStepper discrete state saves" begin
    @testset "Initial save before callbacks" for enabled in (false, true),
        save_start in (false, true), alias_p in (nothing, true, false)
        sys = StartRecorder(enabled, Float64[], Ref{AbstractVector{Float64}}())
        f = DiscreteFunction((du, u, p, t) -> nothing; sys)
        p = view([2.0, 3.0], 1:1)
        prob = DiscreteProblem(f, [1], (0.0, 0.5), p)
        jump = ConstantRateJump((u, p, t) -> 0.0, identity)
        jprob = JumpProblem(prob, Direct(), jump; save_positions = (false, false))
        expected = enabled && save_start ? [2.0] : Float64[]
        function initialize(c, u, t, integ)
            @test sys.starts == expected
            integ.p[1] = 4.0
            return nothing
        end
        cb = DiscreteCallback((u, t, i) -> false, identity; initialize)
        alias = SciMLBase.DiscreteAliasSpecifier(; alias_p)
        integ = init(jprob, SSAStepper(); alias, callback = cb, save_start,
            rng = StableRNG(123))
        @test integ.p[1] == 4.0
        @test p[1] == (alias_p === false ? 2.0 : 4.0)
        @test isassigned(sys.live) == (enabled && save_start)
        if isassigned(sys.live)
            @test sys.live[] === integ.p
        end
        solve!(integ)
        @test sys.starts == expected
    end

    @testset "Saved values" for enabled in (false, true), save_end in (false, true),
        save_start in (false, true)
        sys = SaveRecorder(enabled)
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
        expected = [(i + save_start, times[i + save_start], v,
                        i > 2 ? SavePhase.Finalize : SavePhase.Save)
                    for (i, v) in enumerate(values)]
        @test sys.slots == (enabled ? expected : [])
    end

    @testset "Only a continuing solve can skip endpoint tracking" begin
        sys = SaveRecorder(true)
        cb = DiscreteCallback((u, t, i) -> t == 0.375, i -> SciMLBase.terminate!(i);
            save_positions = (true, false))
        integ = init(recorder_problem(sys; save_steps = true), SSAStepper();
            callback = cb, tstops = [0.125, 0.25, 0.375], save_start = false, rng = StableRNG(123))
        step!(integ)
        solve!(integ)
        @test integ.sol.retcode == SciMLBase.ReturnCode.Terminated
        @test integ.sol.t == [0.125, 0.25, 0.375]
        @test sys.slots == [
            (1, 0.125, 2.0, SavePhase.Save),
            (2, 0.25, 2.0, SavePhase.Advance),
            (3, 0.375, 2.0, SavePhase.Save)
        ]
    end

    @testset "Termination on the second visit" for stops in (:repeated, :distinct, :jump)
        sys = SaveRecorder(true)
        visits = Ref(0)
        function stop!(integ)
            integ.p[1] = 4.0
            SciMLBase.terminate!(integ)
        end
        cb = DiscreteCallback((u, t, i) -> (visits[] += 1) == 2, stop!;
            save_positions = (true, false))
        if stops === :jump
            jump = ConstantRateJump((u, p, t) -> 1000.0, i -> (i.u[1] += 1))
            integ = init(recorder_problem(sys; save_steps = true, jump), SSAStepper();
                callback = cb, save_start = false, rng = StableRNG(123))
            first_time = second_time = integ.tstop
            @test 0.0 < first_time < 0.5
            SciMLBase.add_tstop!(integ, first_time)
        else
            first_time = 0.125
            second_time = stops === :repeated ? first_time : 0.25
            integ = init(recorder_problem(sys; save_steps = true), SSAStepper();
                callback = cb, tstops = [first_time, second_time], save_start = false,
                rng = StableRNG(123))
        end
        solve!(integ)
        @test integ.sol.retcode == SciMLBase.ReturnCode.Terminated
        @test visits[] == 2
        @test integ.sol.t == [first_time, second_time]
        @test integ.sol.u == (stops === :jump ? [[2], [2]] : [[1], [1]])
        @test integ.p[1] == 4.0
        first_phase = stops === :distinct ? SavePhase.Advance : SavePhase.Save
        @test sys.slots ==
              [(1, first_time, 2.0, first_phase), (2, second_time, 2.0, SavePhase.Save)]
    end

    @testset "A jump terminates before its automatic save" begin
        sys = SaveRecorder(true)
        function increment!(integ)
            integ.u[1] += 1
            integ.u[1] == 3 && SciMLBase.terminate!(integ)
            return nothing
        end
        jump = ConstantRateJump((u, p, t) -> 1000.0, increment!)
        sol = solve(recorder_problem(sys; save_steps = true, jump), SSAStepper();
            save_start = false, rng = StableRNG(123))
        @test sol.retcode == SciMLBase.ReturnCode.Terminated
        @test sol.u == [[2], [3]]
        @test last.(sys.slots) == [SavePhase.Advance, SavePhase.Save]
    end

    @testset "Leaving finalization on error" begin
        sys = SaveRecorder(true)
        function fail(c, u, t, integ)
            savevalues!(integ, true)
            error("failed finalizer")
        end
        cb = DiscreteCallback((u, t, i) -> false, identity; finalize = fail)
        integ = init(recorder_problem(sys), SSAStepper(); callback = cb,
            save_start = false, save_end = false, rng = StableRNG(123))
        @test_throws ErrorException solve!(integ)
        savevalues!(integ, true)
        @test sys.slots ==
              [(1, 0.5, 2.0, SavePhase.Finalize), (2, 0.5, 2.0, SavePhase.Save)]
    end
end
