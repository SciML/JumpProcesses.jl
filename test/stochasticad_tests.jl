using JumpProcesses, StochasticAD, Distributions, SciMLStructures
using Statistics, Random, Test

# Tests for BoundedSSA — a uniformization (thinning) SSA for jump-only
# ConstantRateJump/MassActionJump DiscreteProblems that composes with StochasticAD.
# Solver tests exercise the public interface:
#     solve(jprob, BoundedSSA(; rate_bound); saveat = ...)
# To differentiate, the JumpProblem is (re)built with the StochasticTriple parameter
# inside the estimator closure, then solved — no internal helpers are called.
# Runs in an isolated environment (GROUP=StochasticAD): needs only JumpProcesses +
# StochasticAD + Distributions (no ODE solver).

# per-partial StochasticAD gradient with fixed seeds (reproducible)
function sad_partial(f, p0, k; N)
    s = Vector{Float64}(undef, N)
    for i in 1:N
        Random.seed!(i)
        s[i] = derivative_estimate(p0[k]) do pk
            p = [j == k ? pk : oftype(pk, p0[j]) for j in eachindex(p0)]
            f(p)
        end
    end
    return mean(s), std(s) / sqrt(N)
end

# primal Monte-Carlo mean + standard error
function pmean(f; N)
    s = [f() for _ in 1:N]
    return mean(s), std(s) / sqrt(N)
end

# A minimal SciMLStructures parameter object standing in for an MTK/Catalyst
# `MTKParameters`: its differentiable tunables live in `.tunables`. Used to check that
# BoundedSSA seeds from and differentiates through the tunable portion of a *structured*
# parameter, not only plain `Vector`s. Only the `Tunable` portion is implemented.
struct TunableParams{T}
    tunables::T
end
SciMLStructures.isscimlstructure(::TunableParams) = true
function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::TunableParams)
    p.tunables, TunableParams, true
end

@testset "BoundedSSA StochasticAD (public solve interface)" begin

    # --- Test A: pure death, STATE-DEPENDENT rate (the case that matters) ------
    # rate = μ·u ; E[u(T)] = u0·e^{-μT} ; d/dμ E[u(T)] = -T·u0·e^{-μT}
    # A naive `while t<T` SSA returns 0 here; uniformization recovers the value.
    @testset "pure death (state-dependent)" begin
        T, u0, μ0, Λ = 1.0, 100, 0.5, 60.0     # Λ ≥ μ·u0 = 50, with margin
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        analytic = -T * u0 * exp(-μ0 * T)
        g, se = sad_partial([μ0], 1; N = 4000) do p
            jp = JumpProblem(DiscreteProblem([u0], (0.0, T), p), Direct(), death)
            solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
        end
        @test abs(g - analytic) < 4 * se     # event-count derivative captured
        @test abs(g) > 1.0                    # explicitly NOT the zero a naive SSA gives
    end

    # --- Test B: reversible conversion A <-> B, multi-channel, globally bounded ----
    # A --> B at rate α*A; B --> A at rate β*B; A + B = N is conserved.
    # Hence total propensity α*A + β*B <= N*max(α, β), giving a finite global bound.
    #
    # E[A(T)] = m∞ + (A0 - m∞)exp(-(α+β)T),
    # where m∞ = βN/(α+β). Test both analytic parameter derivatives below.
    @testset "reversible conversion A<->B (conserved, globally bounded)" begin
        T, N_tot, A0, α0, β0, Λ = 1.0, 40, 30, 1.0, 0.5, 60.0

        # At the nominal parameters, α·A + β·B ≤ N·max(α,β) = 40.
        # Λ = 60 is fixed and leaves margin for the local AD perturbation.
        B0 = N_tot - A0
        conv = ConstantRateJump((u, p, t) -> p[1] * u[1],
            integ -> (integ.u[1] -= 1; integ.u[2] += 1; nothing))   # A --> B, rate α·A
        rev = ConstantRateJump((u, p, t) -> p[2] * u[2],
            integ -> (integ.u[2] -= 1; integ.u[1] += 1; nothing))   # B --> A, rate β·B
        s = α0 + β0
        decay = exp(-s * T)
        minf = β0 * N_tot / s
        # analytic ∂E[A(T)]/∂α and ∂E[A(T)]/∂β
        dα = (-β0 * N_tot / s^2) * (1 - decay) - (A0 - minf) * T * decay
        dβ = (α0 * N_tot / s^2) * (1 - decay) - (A0 - minf) * T * decay
        analytic = [dα, dβ]
        for k in 1:2
            g,
            se = sad_partial([α0, β0], k; N = 4000) do p
                jp = JumpProblem(DiscreteProblem([A0, B0], (0.0, T), p), Direct(), conv, rev)
                solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
            end
            @test abs(g - analytic[k]) < 4 * se
        end
    end

    # --- Test C: saveat returns the path at intermediate times (primal) --------
    # pure death: E[u(s)] = u0·e^{-μs} at every save time s.
    @testset "saveat path (intermediate times)" begin
        T, u0, μ0, Λ = 1.0, 100, 0.5, 60.0
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        jprob = JumpProblem(DiscreteProblem([u0], (0.0, T), [μ0]), Direct(), death)
        sat = [0.0, 0.5, 1.0]
        for (idx, s) in enumerate(sat)
            m, se = pmean(N = 4000) do
                solve(jprob, BoundedSSA(; rate_bound = Λ); saveat = sat).u[idx][1]
            end
            # `s = 0` is deterministic (u(0) = u0, se = 0); the `+ 1e-9` keeps the
            # zero-variance point from failing `0 < 0`.
            @test abs(m - u0 * exp(-μ0 * s)) <= 4 * se + 1e-9
        end
    end

    # --- Test D: primal mean matches the stock SSA -----------------------------
    @testset "primal mean matches stock SSAStepper" begin
        T, u0, μ0, Λ = 1.0, 100, 0.4, 60.0
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        jprob = JumpProblem(DiscreteProblem([u0], (0.0, T), [μ0]), Direct(), death)
        mb, seb = pmean(N = 4000) do
            solve(jprob, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
        end
        ms, ses = pmean(N = 4000) do
            solve(jprob, SSAStepper()).u[end][1]
        end
        @test abs(mb - u0 * exp(-μ0 * T)) < 4 * seb
        @test abs(mb - ms) < 4 * sqrt(seb^2 + ses^2)      # agree within combined MC error
    end

    # --- Test E: solve interface — full path + piecewise-constant interpolation -
    @testset "solve returns a full path + interpolates" begin
        T, u0, μ0, Λ = 1.0, 100, 0.5, 60.0
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        jprob = JumpProblem(DiscreteProblem([u0], (0.0, T), [μ0]), Direct(), death)
        sol = solve(jprob, BoundedSSA(; rate_bound = Λ); saveat = [0.0, 0.5, 1.0])
        @test sol.t == [0.0, 0.5, 1.0]
        @test length(sol.u) == 3
        @test sol.u[1][1] == u0                    # state at t0 is the initial condition
        @test 0 <= sol.u[end][1] <= u0
        @test sol(0.25)[1] == sol.u[1][1]          # piecewise-constant interpolation
    end

    # --- Test F: SciMLStructures parameter object (MTK/Catalyst tunables) -------
    # Same pure-death gradient as Test A, but the parameter is a structured
    # SciMLStructures object; BoundedSSA must differentiate through its tunable portion.
    @testset "SciMLStructures tunable parameters" begin
        T, u0, μ0, Λ = 1.0, 100, 0.5, 60.0
        death = ConstantRateJump((u, p, t) -> p.tunables[1] * u[1],
            integ -> (integ.u[1] -= 1; nothing))
        analytic = -T * u0 * exp(-μ0 * T)
        g,
        se = sad_partial([μ0], 1; N = 4000) do p
            jp = JumpProblem(DiscreteProblem([u0], (0.0, T), TunableParams(p)), Direct(), death)
            solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
        end
        @test abs(g - analytic) < 4 * se
        @test abs(g) > 1.0
    end

    # --- Test G: MassActionJump, state-dependent rate, differentiated -----------
    # pure death X --> 0 at rate μ, as a MassActionJump with the rate constant taken
    # from p (param_idxs). Same analytic as Test A; exercises the MA propensity +
    # param_mapper differentiation path (no evalrxrate, no boolean on the population).
    @testset "MassActionJump pure death (differentiated)" begin
        T, u0, μ0, Λ = 1.0, 100, 0.5, 60.0
        majump = MassActionJump([[1 => 1]], [[1 => -1]]; param_idxs = [1])
        analytic = -T * u0 * exp(-μ0 * T)
        g, se = sad_partial([μ0], 1; N = 4000) do p
            jp = JumpProblem(DiscreteProblem([u0], (0.0, T), p), Direct(), majump)
            solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
        end
        @test abs(g - analytic) < 4 * se
        @test abs(g) > 1.0
    end

    @testset "custom mass-action mapper preserves stochastic coefficients" begin
        function mapper!(dest::AbstractVector{<:Real}, maj, p)
            dest[1] = p[1]
            dest[2] = 0.125
            return nothing
        end
        jump = MassActionJump(
            [Pair{Int, Int}[], Pair{Int, Int}[]], [[1 => 1], [2 => 1]];
            param_mapper = mapper!, scale_rates = false
        )
        T = 5.0
        estimate, se = sad_partial([0.5f0], 1; N = 600) do p
            discrete = DiscreteProblem([0.0f0, 0.0f0], (0.0, T), p)
            prob = JumpProblem(discrete, Direct(), jump)
            return solve(prob, BoundedSSA(; rate_bound = 1.0f0)).u[end][1]
        end
        @test abs(estimate - T) < 4 * se
    end

    @testset "mixed-precision state updates preserve a differentiated invariant" begin
        change = 16_777_217
        rate(u, p, t) = (1 - u[1]) * p[1]
        affect!(i) = (i.u[1] += 1; i.u[2] += change; nothing)
        jump = ConstantRateJump(rate, affect!)
        Random.seed!(1)
        estimate = derivative_estimate(0.5f0) do p
            prob = JumpProblem(DiscreteProblem([0.0, 0.0], (0.0, 2.0), [p]), Direct(), jump)
            u = solve(prob, BoundedSSA(; rate_bound = 1.0); seed = 1).u[end]
            return u[2] - change * u[1]
        end
        @test iszero(estimate)
    end

    @testset "widening the rate buffer preserves stochastic perturbations" begin
        varied = ConstantRateJump((u, p, t) -> p[1], i -> (i.u[1] += 1; nothing))
        fixed = ConstantRateJump((u, p, t) -> 0.125, i -> nothing)
        T = 5.0
        estimate, se = sad_partial([0.5f0], 1; N = 600) do p
            discrete = DiscreteProblem([0.0f0], (0.0, T), p)
            prob = JumpProblem(discrete, Direct(), varied, fixed)
            return only(solve(prob, BoundedSSA(; rate_bound = 1.0f0)).u[end])
        end
        # The mean population is p[1] * T, so its derivative is T.
        @test abs(estimate - T) < 4 * se
    end

    @testset "insufficient reactants have zero rate derivative" begin
        initial = [0.5, 0.0]
        reaction = MassActionJump([[1 => 3]], [[1 => -3, 2 => 1]]; param_idxs = [1])
        product = derivative_estimate(6.0) do rate
            prob = JumpProblem(DiscreteProblem(initial, (0.0, 100.0), [rate]), Direct(), reaction)
            solve(prob, BoundedSSA(; rate_bound = 1.0); seed = 1).u[end][2]
        end
        @test iszero(product)
    end

    # --- Test H: order-2 MassActionJump, primal mean matches the stock SSA -------
    # dimerization 2X --> 0 at rate k; propensity = (k/2!)·u·(u-1). Validates the
    # falling-factorial propensity (order > 1) AND the combinatoric rate scaling against
    # SSAStepper/evalrxrate. max propensity ≈ (k/2)·u0·(u0-1) = 12.25 < Λ.
    @testset "MassActionJump dimerization (order 2, primal vs SSAStepper)" begin
        T, u0, k0, Λ = 1.0, 50, 0.01, 20.0
        majump = MassActionJump([[1 => 2]], [[1 => -2]]; param_idxs = [1])
        jprob = JumpProblem(DiscreteProblem([u0], (0.0, T), [k0]), Direct(), majump)
        mb, seb = pmean(N = 4000) do
            solve(jprob, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
        end
        ms, ses = pmean(N = 4000) do
            solve(jprob, SSAStepper()).u[end][1]
        end
        @test abs(mb - ms) < 4 * sqrt(seb^2 + ses^2)
    end

    # --- Regression: reversible NATURAL boundary A0=N, B0=0 -------------------
    # B0 = 0 gives the B->A channel zero propensity at t = 0; it must get probability exactly 0
    # (no negative-B alternate trajectory). Both derivatives must match the analytic values.
    @testset "reversible natural boundary (A0=N, B0=0)" begin
        T, N, k1_0, k2_0, Λ = 1.0, 100, 1.0, 0.5, 130.0     # Λ = N·max(k1,k2)_box with margin
        conv = ConstantRateJump((u, p, t) -> p[1] * u[1],
            integ -> (integ.u[1] -= 1; integ.u[2] += 1; nothing))   # A --> B
        rev = ConstantRateJump((u, p, t) -> p[2] * u[2],
            integ -> (integ.u[2] -= 1; integ.u[1] += 1; nothing))   # B --> A
        s = k1_0 + k2_0
        q = exp(-s * T)
        # A0=N, B0=0  ⇒  A(T) ~ Binomial(N, pAA),  pAA = k2/s + (k1/s) q
        analytic = [N * (k2_0 * (q - 1) / s^2 - (k1_0 * T / s) * q),      # d/dk1 E[A(T)]
            N * (k1_0 * (1 - q) / s^2 - (k1_0 * T / s) * q)]             # d/dk2 E[A(T)]
        for k in 1:2
            g,
            se = sad_partial([k1_0, k2_0], k; N = 4000) do p
                jp = JumpProblem(DiscreteProblem([N, 0], (0.0, T), p), Direct(), conv, rev)
                solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
            end
            @test abs(g - analytic[k]) < 4 * se
        end
    end

    # --- Regression: pure death frequently absorbing at X=0 (zero total propensity) ----
    # With X small and T long, trajectories commonly reach X=0 (a0=0) well before the final
    # candidate; the solver must keep producing null events with no 0/0, NaN, or AD exception.
    @testset "pure death absorbing (X reaches 0)" begin
        T, N, μ0, Λ = 3.0, 5, 1.0, 7.5     # μ_max = 1.5, Λ = μ_max·N
        death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (
            integ.u[1] -= 1; nothing))
        analytic = -N * T * exp(-μ0 * T)
        g, se = sad_partial([μ0], 1; N = 4000) do p
            jp = JumpProblem(DiscreteProblem([N], (0.0, T), p), Direct(), death)
            solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
        end
        @test abs(g - analytic) < 4 * se
    end

    # --- Regression: Float32 at the boundary keeps Float32 (no accidental Float64 promotion) --
    @testset "Float32 boundary reversible (primal)" begin
        T, N, Λ = 1.0f0, 100, 130.0f0
        conv = ConstantRateJump((u, p, t) -> p[1] * u[1],
            integ -> (integ.u[1] -= 1; integ.u[2] += 1; nothing))
        rev = ConstantRateJump((u, p, t) -> p[2] * u[2],
            integ -> (integ.u[2] -= 1; integ.u[1] += 1; nothing))
        jp = JumpProblem(DiscreteProblem(Float32[N, 0], (0.0f0, T), Float32[1.0, 0.5]), Direct(), conv, rev)
        sol = solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T])
        @test eltype(sol.u[end]) === Float32          # stayed Float32, no promotion
        @test 0 <= sol.u[end][1] <= N
    end

    # --- guards: misuse should error, not silently mislead ---------------------
    @testset "guards" begin
        T = 1.0
        # missing rate_bound on the algorithm
        @test_throws ArgumentError BoundedSSA()
        # non-additive (state-dependent) affect
        weird = ConstantRateJump((u, p, t) -> p[1], integ -> (integ.u[1] *= 2; nothing))
        jp_w = JumpProblem(DiscreteProblem([10], (0.0, T), [0.5]), Direct(), weird)
        @test_throws ArgumentError solve(jp_w, BoundedSSA(; rate_bound = 10.0))
    end
end

@testset "reactant availability under a stochastic perturbation" begin
    derivative = derivative_estimate(0.0) do p
        pop = 0.5 + 2 * rand(Xoshiro(12), Bernoulli(p))
        JumpProcesses._bssa_apply_reactant(1.0, pop, 3)
    end
    @test derivative == 1.875
end
