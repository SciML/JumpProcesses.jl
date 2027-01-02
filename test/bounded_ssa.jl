# Ordinary (non-AD) tests for `BoundedSSA` — the uniformization/thinning SSA — exercised
# through the public `solve(jprob, BoundedSSA(; rate_bound); ...)` interface. Covers
# correctness against the stock `SSAStepper`, numeric-type genericity (`Float32` is not
# silently promoted to `Float64`), absorbing / zero-propensity safety, and RNG
# reproducibility via the `solve` RNG. The StochasticAD differentiation tests live
# in the isolated `stochasticad/` environment (`test/stochasticad_tests.jl`).
using JumpProcesses, Statistics, Random, Test
using StableRNGs
using SciMLBase: DiscreteProblem, supports_solve_rng

# Minimal SciMLStructures parameter object (a stand-in for an MTK/Catalyst `MTKParameters`)
# whose tunables live in `.tunables`, used to exercise the `_bssa_tunables` / seeding path on
# a *structured* parameter in the ordinary (non-AD) solve. Reached through
# `JumpProcesses.SciMLStructures` so this test needs no extra dependency.
const _SS = JumpProcesses.SciMLStructures
struct BSSATunable{T}
    tunables::T
end

_SS.isscimlstructure(::BSSATunable) = true
_SS.hasportion(::_SS.Tunable, ::BSSATunable) = true
_SS.canonicalize(::_SS.Tunable, p::BSSATunable) = (p.tunables, BSSATunable, true)

@testset "BoundedSSA (ordinary SSA interface)" begin

    # --- linear reaction A --> B: known mean, matches SSAStepper -----------------
    # rate = k·A ; A(0) = A0 bounds the total propensity by k·A0. Each initial molecule
    # survives to T independently w.p. e^{-kT}, so A(T) ~ Binomial(A0, e^{-kT}) and the
    # standard error of an N-sample mean is known exactly. Compare BoundedSSA's Monte-Carlo
    # mean to the analytic mean and to the stock SSAStepper, at 5σ to keep CI non-flaky.
    @testset "linear reaction A->B vs SSAStepper" begin
        T, A0, k, N = 0.1, 100, 1.0, 4000
        Λ = k * A0                                     # exact global propensity bound
        psurv = exp(-k * T)
        expected = A0 * psurv
        se = sqrt(A0 * psurv * (1 - psurv) / N)        # exact SE of the mean (Binomial)
        rxn = ConstantRateJump((u, p, t) -> p[1] * u[1],
            integ -> (integ.u[1] -= 1; integ.u[2] += 1; nothing))
        jprob = JumpProblem(DiscreteProblem([A0, 0], (0.0, T), [k]), Direct(), rxn)
        rng_bounded = StableRNG(1234)
        rng_stepper = StableRNG(4321)
        mb = mean(solve(jprob, BoundedSSA(; rate_bound = Λ); rng = rng_bounded).u[end][1]
        for _ in 1:N)
        ms = mean(solve(jprob, SSAStepper(); rng = rng_stepper).u[end][1] for _ in 1:N)
        @test abs(mb - expected) < 5 * se              # matches the analytic mean
        @test abs(mb - ms) < 5 * sqrt(2) * se          # matches the stock SSA
    end

    # --- Float32 state is preserved (no silent Float64 promotion) ----------------
    # Every value is Float32; assert no saved state is promoted to Float64.
    @testset "Float32 ConstantRateJump keeps Float32 state" begin
        T, Λ = 1.0f0, 60.0f0
        rate(u, p, t::Float32) = p[1] * u[1]
        death = ConstantRateJump(rate, integ -> (
            integ.u[1] -= 1; nothing))
        jprob = JumpProblem(DiscreteProblem(Float32[100], (0.0f0, T), Float32[0.5]),
            Direct(), death)
        sol = solve(jprob, BoundedSSA(; rate_bound = Λ);
            rng = StableRNG(1), saveat = Float32[0.0, 0.5, 1.0])
        @test all(u -> eltype(u) === Float32, sol.u)   # no state promoted to Float64
        @test all(u -> all(isfinite, u), sol.u)
    end

    # --- Float32 MassActionJump path keeps Float32 state -------------------------
    # The mass-action deltas use the run's float type, so a Float32 problem stays Float32.
    @testset "Float32 MassActionJump keeps Float32 state" begin
        T, Λ = 1.0f0, 60.0f0
        maj = MassActionJump([[1 => 1]], [[1 => -1]]; param_idxs = [1])
        jprob = JumpProblem(DiscreteProblem(Float32[100], (0.0f0, T), Float32[0.5]),
            Direct(), maj)
        sol = solve(jprob, BoundedSSA(; rate_bound = Λ);
            rng = StableRNG(2), saveat = Float32[0.0, 0.5, 1.0])
        @test all(u -> eltype(u) === Float32, sol.u)
        @test all(u -> all(isfinite, u), sol.u)
    end

    # --- absorbing / zero-propensity state: no 0/0 in channel selection ----------
    # Starting extinct with two death channels, every candidate sees total propensity 0; the
    # selection denominator stays ≥ Λ, so the absorbing state is unchanged and no NaN appears.
    @testset "zero-propensity state does not divide by zero" begin
        T, Λ = 1.0, 20.0
        u0 = [0]
        μ = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (integ.u[1] -= 1; nothing))
        ν = ConstantRateJump((u, p, t) -> p[2] * u[1], integ -> (integ.u[1] -= 1; nothing))
        jprob = JumpProblem(DiscreteProblem(u0, (0.0, T), [1.0, 1.0]), Direct(), μ, ν)
        sol = solve(jprob, BoundedSSA(; rate_bound = Λ); rng = StableRNG(7), saveat = [
            0.0, 0.5, 1.0])
        @test sol.u[end] == u0                          # absorbing state is unchanged
        @test all(isfinite, sol.t)
        @test all(u -> all(isfinite, u), sol.u)
    end

    @testset "solve RNG and seed" begin
        T, u0, μ, Λ = 1.0, 100, 0.5, 60.0
        saveat = 0.0:0.1:T
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        jp = JumpProblem(DiscreteProblem([u0], (0.0, T), [μ]), Direct(), death)
        alg = BoundedSSA(; rate_bound = Λ)
        @test supports_solve_rng(jp, alg)
        a = solve(jp, alg; rng = StableRNG(99), seed = 1, saveat)
        rand(Random.default_rng(), 10)
        b = solve(jp, alg; rng = StableRNG(99), seed = 2, saveat)
        @test a.t == b.t
        @test a.u == b.u
        @test solve(jp, alg; seed = 12345, saveat).u ==
              solve(jp, alg; seed = 12345, saveat).u
    end

    @testset "parameterized mass-action rates use stoichiometric scaling" begin
        reaction = MassActionJump([[1 => 2]], [[1 => -2]]; param_idxs = [1])
        jp = JumpProblem(DiscreteProblem([2.0f0], (0.0f0, 10.0f0), [1.0f0]), Direct(), reaction)
        sol = solve(jp, BoundedSSA(; rate_bound = 1.0f0); rng = Xoshiro(42))
        @test sol.u[end] == [0.0f0]
        @test eltype(sol.u[end]) === Float32
    end

    @testset "Float16 mass-action coefficients keep a positive scaled rate" begin
        reaction = MassActionJump([[1 => 8]], [[2 => 1]]; param_idxs = [1])
        p = Float16[0.0001]
        jp = JumpProblem(DiscreteProblem([20.0, 0.0], (0.0, 10.0), p), Direct(), reaction)
        sol = solve(jp, BoundedSSA(; rate_bound = 20.0); seed = 1)
        expected = 10 * Float64(p[1]) * binomial(20, 8)
        @test successful_retcode(sol)
        @test sol.u[end][1] == 20
        @test abs(sol.u[end][2] - expected) < 6 * sqrt(expected)
    end

    @testset "insufficient reactants have zero propensity" begin
        reaction = MassActionJump([6.0], [[1 => 3]], [[1 => -3, 2 => 1]])
        prob = JumpProblem(DiscreteProblem([0.5, 0.0], (0.0, 100.0)), Direct(), reaction)
        sol = solve(prob, BoundedSSA(; rate_bound = 1.0); seed = 1)
        @test successful_retcode(sol)
        @test sol.u[end] == [0.5, 0.0]
    end

    @testset "callbacks must be empty" begin
        jump = ConstantRateJump((u, p, t) -> 5.0, i -> (i.u[1] += 1; nothing))
        cb = DiscreteCallback((u, t, i) -> true, i -> (i.u[2] = 99; nothing))
        discrete = DiscreteProblem([0, 0], (0.0, 2.0))
        prob = JumpProblem(discrete, Direct(), jump)
        stored = JumpProblem(discrete, Direct(), jump; callback = cb)
        alg = BoundedSSA(; rate_bound = 6.0)
        @test_throws ArgumentError solve(stored, alg; seed = 1)
        @test_throws ArgumentError solve(prob, alg; seed = 1, callback = cb)
        @test successful_retcode(solve(prob, alg; seed = 1, callback = CallbackSet()))
        @test successful_retcode(solve(
            stored, alg; seed = 1, callback = nothing, merge_callbacks = false))
    end

    @testset "propensity precision is independent of state storage" begin
        discrete = DiscreteProblem([0.0f0], (0.0, 100.0), [0.0f0])
        jump = ConstantRateJump((u, p, t) -> 0.1, i -> (i.u[1] += 1; nothing))
        mapper!(dest, maj, p) = (dest[1] = 0.1; nothing)
        reaction = MassActionJump([Pair{Int, Int}[]], [[1 => 1]];
            param_mapper = mapper!, scale_rates = false)
        alg = BoundedSSA(; rate_bound = 0.100000001)
        for channel in (jump, reaction)
            sol = solve(JumpProblem(discrete, Direct(), channel), alg; seed = 1)
            @test successful_retcode(sol)
            @test sol.u[end][1] > 0
            @test eltype(sol.u[end]) === Float32
        end
    end

    @testset "custom mappers receive a concrete rate vector" begin
        calls = Ref(0)
        function mapper!(dest::Vector{Float64}, maj, p)
            calls[] += 1
            dest[2] = 0.0
            dest[1] = 16_777_217
            dest[2] += 0.0
            return nothing
        end
        jump = MassActionJump(
            [Pair{Int, Int}[], Pair{Int, Int}[]], [[1 => 1], [1 => 1]];
            param_mapper = mapper!, scale_rates = false
        )
        Λ = 16_777_216.0f0
        discrete = DiscreteProblem([0.0f0], (0.0, 100.0 / Λ))
        jprob = JumpProblem(discrete, Direct(), jump)
        @test_throws ArgumentError solve(jprob, BoundedSSA(; rate_bound = Λ); seed = 1)
        @test calls[] == 1
    end

    @testset "mixed-precision rates are promoted before summing" begin
        rates = (0.1f0, 0.2f0, 1.0e-9)
        jumps = map(rates) do rate
            ConstantRateJump((u, p, t) -> rate, i -> (i.u[1] += 1; nothing))
        end
        prob = JumpProblem(DiscreteProblem([0.0f0], (0.0, 100.0)), Direct(), jumps...)
        sol = solve(prob, BoundedSSA(; rate_bound = 0.3f0); seed = 1)
        @test successful_retcode(sol)
        @test sol.u[end][1] > 0
        @test eltype(sol.u[end]) === Float32
    end

    @testset "bound checking sums rates at the chosen precision" begin
        main = ConstantRateJump((u, p, t) -> 1.0f0, i -> (i.u[1] += 1; nothing))
        extra = ConstantRateJump((u, p, t) -> 2.0f0^-25, i -> (i.u[1] += 1; nothing))
        prob = JumpProblem(DiscreteProblem([0.0], (0.0, 100.0)), Direct(), main, extra)
        @test_throws ArgumentError solve(prob, BoundedSSA(; rate_bound = 1.0f0); seed = 1)
    end

    @testset "integer and floating-point rates retain precision when combined" begin
        Λ = 16_777_216.0f0
        main = ConstantRateJump((u, p, t) -> 16_777_217, i -> (i.u[1] += 1; nothing))
        extra = ConstantRateJump((u, p, t) -> 0.0, i -> (i.u[1] += 1; nothing))
        prob = JumpProblem(
            DiscreteProblem([0.0f0], (0.0, 100.0 / Λ)), Direct(), main, extra
        )
        @test_throws ArgumentError solve(prob, BoundedSSA(; rate_bound = Λ); seed = 1)
    end

    @testset "callbacks can return wider rates after the first candidate" begin
        calls = Ref(0)
        narrow_then_wide(u, p, t) = (calls[] += 1; calls[] == 1 ? 1.0f0 : 1.0)
        jump = ConstantRateJump(narrow_then_wide, i -> (i.u[1] += 1; nothing))
        prob = JumpProblem(DiscreteProblem([0.0f0], (0.0, 100.0)), Direct(), jump)
        sol = solve(prob, BoundedSSA(; rate_bound = 1.0f0); seed = 1)
        @test calls[] > 1
        @test only(sol.u[end]) == calls[]
        @test eltype(sol.u[end]) === Float32
    end

    @testset "a wider bound selects higher rate precision" begin
        Λ = big"1.0"
        rate = Λ + big"1e-30"
        jump = ConstantRateJump((u, p, t) -> rate, i -> (i.u[1] += 1; nothing))
        prob = JumpProblem(DiscreteProblem([0.0], (0.0, 100.0)), Direct(), jump)
        @test_throws ArgumentError solve(prob, BoundedSSA(; rate_bound = Λ); seed = 1)
    end

    @testset "wide mass-action rates scale large Float32 populations" begin
        reaction = MassActionJump([1.0e-40], [[1 => 2]], [[2 => 1]]; scale_rates = false)
        discrete = DiscreteProblem([1.0f20, 0.0f0], (0.0, 100.0), [0.0f0])
        prob = JumpProblem(discrete, Direct(), reaction)
        sol = solve(prob, BoundedSSA(; rate_bound = 2.0); seed = 1)
        @test successful_retcode(sol)
        @test sol.u[end][1] == discrete.u0[1]
        @test sol.u[end][2] > 0
        @test eltype(sol.u[end]) === Float32
    end

    @testset "wide state updates are independent of parameter precision" begin
        rate(u, p, t) = (1 - u[1]) * p[1]
        affect!(i) = (i.u[1] += 1; i.u[2] += 1.0e40; nothing)
        jp = JumpProblem(DiscreteProblem([0.0, 0.0], (0.0, 10.0), Float32[1]),
            Direct(), ConstantRateJump(rate, affect!))
        sol = solve(jp, BoundedSSA(; rate_bound = 1.0); seed = 1)
        @test sol.u[end] == [1.0, 1.0e40]
    end

    @testset "mass-action increments use the working state type" begin
        stoich = 65_536
        jump = MassActionJump([Pair{Int, Int}[]], [[1 => 1, 2 => stoich]];
            param_idxs = [1], scale_rates = false)
        prob = DiscreteProblem(Float16[0, 0], (0.0, 10.0), [1.0])
        sol = solve(JumpProblem(prob, Direct(), jump), BoundedSSA(; rate_bound = 1.0); seed = 1)
        firings, product = sol.u[end]
        @test firings > 0
        @test product == stoich * firings
    end

    @testset "Float16 channel selection preserves the total propensity" begin
        reactions = 2048
        rate = Float16(2.0^-12)
        reactants = fill(Pair{Int, Int}[], reactions)
        changes = fill([1 => 1], reactions)
        mass_action = MassActionJump(fill(rate, reactions), reactants, changes;
            scale_rates = false)
        jp = JumpProblem(DiscreteProblem([0.0], (0.0, 4096.0), Float16[1]),
            Direct(), mass_action)
        sol = solve(jp, BoundedSSA(; rate_bound = Float16(1)); seed = 1)
        expected = 4096.0 * reactions * rate
        @test abs(only(sol.u[end]) - expected) < 6 * sqrt(expected)
    end

    @testset "array state shape is preserved" begin
        initial = zeros(2, 2)
        rate(u, p, t) = u[1, 2] < 2 ? 1.0 : 0.0
        affect!(i) = (i.u[1, 2] += 1; nothing)
        jp = JumpProblem(DiscreteProblem(initial, (0.0, 50.0)),
            Direct(), ConstantRateJump(rate, affect!))
        sol = solve(jp, BoundedSSA(; rate_bound = 1.0); seed = 1)
        @test sol.u[end] == [0.0 2.0; 0.0 0.0]
        @test iszero(initial)
    end

    @testset "state initialization uses parameter types without summing values" begin
        jump = ConstantRateJump((u, p, t) -> 1.0, i -> (i.u[1] += 1; nothing))
        alg = BoundedSSA(; rate_bound = 1.0)
        for p in ((), fill(floatmax(Float64), 2), Float32[1])
            prob = DiscreteProblem([16_777_217], (0.0, 10.0), p)
            sol = solve(JumpProblem(prob, Direct(), jump), alg; seed = 1)
            @test sol.u[1] == prob.u0
            @test only(sol.u[end]) > only(prob.u0)
        end
    end

    @testset "integer propensities do not wrap during bound checking" begin
        bound = typemax(Int)
        rate = bound ÷ 2 + 100_000
        jump = ConstantRateJump((u, p, t) -> rate, i -> (i.u[1] += 1; nothing))
        discrete = DiscreteProblem([0], (0.0, 100.0 / bound))
        prob = JumpProblem(discrete, Direct(), jump, jump)
        @test_throws ArgumentError solve(prob, BoundedSSA(; rate_bound = bound); seed = 1)
    end

    @testset "tight bound with a trailing zero-rate channel" begin
        active = ConstantRateJump((u, p, t) -> 1.0, i -> (i.u[1] += 1; nothing))
        inactive = ConstantRateJump((u, p, t) -> 0.0, i -> (i.u[2] += 1; nothing))
        prob = JumpProblem(DiscreteProblem([0, 0], (0.0, 10.0)), Direct(), active, inactive)
        sol = solve(prob, BoundedSSA(; rate_bound = 1.0); seed = 1)
        @test successful_retcode(sol)
        @test sol.u[end][1] > 0
        @test iszero(sol.u[end][2])
    end

    # --- scalar states are rejected early with a clear message -------------------
    @testset "scalar states are rejected" begin
        death = ConstantRateJump((u, p, t) -> 0.5, integ -> (integ.u -= 1; nothing))
        jp = JumpProblem(DiscreteProblem(10.0, (0.0, 1.0)), Direct(), death)
        @test_throws ArgumentError solve(jp, BoundedSSA(; rate_bound = 10.0))
        err = try
            solve(jp, BoundedSSA(; rate_bound = 10.0))
            nothing
        catch e
            e
        end
        @test occursin("array-valued state", sprint(showerror, err))
    end

    # --- guards ------------------------------------------------------------------
    @testset "guards" begin
        @test_throws ArgumentError BoundedSSA()                     # missing rate_bound
        @test_throws ArgumentError BoundedSSA(; rate_bound = 0.0)   # non-positive bound
    end

    # --- non-additive ConstantRateJump affects are rejected, not simulated incorrectly ----
    # BoundedSSA infers a constant additive net change Δ from `affect!` by probing it at
    # two states. State-dependent affects that produce different Δ values are rejected.
    #
    # Time- and parameter-dependent affects are also unsupported, but are not necessarily
    # detectable by this inference, so we deliberately do not assert that they throw.
    @testset "non-additive affects are rejected" begin
        # Self state-dependence: Δ = u[1].
        doubling = ConstantRateJump(
            (u, p, t) -> p[1],
            integ -> (integ.u[1] *= 2; nothing)
        )

        jp1 = JumpProblem(
            DiscreteProblem([10], (0.0, 1.0), [0.5]),
            Direct(),
            doubling
        )

        err = try
            solve(jp1, BoundedSSA(; rate_bound = 10.0))
            nothing
        catch e
            e
        end

        @test err isa ArgumentError
        @test err isa ArgumentError &&
              occursin("additive", sprint(showerror, err))

        # Cross-component state-dependence:
        # Δu[1] depends on the current value of u[2].
        coupled = ConstantRateJump(
            (u, p, t) -> p[1],
            integ -> (integ.u[1] += integ.u[2]; nothing)
        )

        jp2 = JumpProblem(
            DiscreteProblem([10, 5], (0.0, 1.0), [0.5]),
            Direct(),
            coupled
        )

        @test_throws ArgumentError solve(
            jp2,
            BoundedSSA(; rate_bound = 10.0)
        )
    end

    # Parameter container forms: the parameter extraction / state-seeding path must not
    # assume that `p` is a mutable Vector. Each ordinary solve exercises `_bssa_tunables(p)`
    # and the `z = 0 * sum(...)` seed for one supported container form. This is API/type
    # coverage, not another statistical validation, so a single seeded solve per form
    # suffices: we assert the pure-death invariants rather than a Monte-Carlo mean.
    # StochasticAD differentiation coverage lives in stochasticad_tests.jl.
    @testset "parameter container forms" begin
        T, u0 = 0.5, 100
        sat = [0.0, T]
        # Solve once, reproducibly, and check the container form solves and preserves the
        # pure-death invariants. `Λ` here is only the uniformization bound — it is never used
        # to derive the model's physics, so a loose bound must give the same invariants as a
        # tight one.
        function checksolve(jprob, Λ)
            sol = solve(jprob, BoundedSSA(; rate_bound = Λ); seed = 1, saveat = sat)
            @test sol.u[1][1] == u0                 # state at t0 is the initial condition
            @test all(isfinite, sol.u[end])
            @test 0 <= sol.u[end][1] <= u0          # pure death stays within [0, u0]
        end

        # NullParameters
        death0 = ConstantRateJump(
            (u, p, t) -> u[1],
            integ -> (integ.u[1] -= 1; nothing)
        )
        jp0 = JumpProblem(
            DiscreteProblem([u0], (0.0, T)),
            Direct(),
            death0
        )
        checksolve(jp0, Float64(u0))

        # Scalar
        deaths = ConstantRateJump(
            (u, p, t) -> p * u[1],
            integ -> (integ.u[1] -= 1; nothing)
        )
        jps = JumpProblem(
            DiscreteProblem([u0], (0.0, T), 0.5),
            Direct(),
            deaths
        )
        checksolve(jps, 0.5 * u0)

        # Tuple
        deatht = ConstantRateJump(
            (u, p, t) -> p[1] * u[1],
            integ -> (integ.u[1] -= 1; nothing)
        )
        jpt = JumpProblem(
            DiscreteProblem([u0], (0.0, T), (0.5,)),
            Direct(),
            deatht
        )
        checksolve(jpt, 0.5 * u0)

        # SciMLStructures
        deathx = ConstantRateJump(
            (u, p, t) -> p.tunables[1] * u[1],
            integ -> (integ.u[1] -= 1; nothing)
        )
        jpx = JumpProblem(
            DiscreteProblem(
                [u0],
                (0.0, T),
                BSSATunable([0.5])
            ),
            Direct(),
            deathx
        )
        checksolve(jpx, 0.5 * u0)
    end

    # --- a too-small rate_bound is reported with a BoundedSSA-specific error -------
    # If Λ underbounds the total propensity, uniformization would need an accept probability
    # total/Λ > 1. BoundedSSA detects this at the offending candidate event and throws a
    # clear ArgumentError naming the total, the bound and the time, rather than letting
    # `Bernoulli` fail with a generic domain error — and it does NOT clamp the probability
    # (which would silently change the sampled process).
    @testset "rate_bound violation is reported clearly" begin
        # rate = u[1] with u0 = 100 gives total propensity 100 at t0, but Λ = 50 underbounds
        # it. Uniformization first draws candidate times ~ Poisson(Λ·ΔT); under the fixed
        # StableRNG below there is at least one candidate, and the first candidate — evaluated
        # at u0 — already has total = 100 > Λ, so the violation is reported reproducibly.
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        jp = JumpProblem(DiscreteProblem([100], (0.0, 1.0), [1.0]), Direct(), death)
        # run the failing solve once, then inspect the captured error
        err = try
            solve(jp, BoundedSSA(; rate_bound = 50.0); rng = StableRNG(1))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("BoundedSSA rate_bound violated", msg)   # identifying diagnostic
        @test occursin("50.0", msg)                             # the supplied rate bound Λ
        @test occursin("100.0", msg)                            # the offending total propensity
    end
end
