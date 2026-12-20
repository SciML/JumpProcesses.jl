using Test, JumpProcesses, DiffEqBase, OrdinaryDiffEq, SciMLBase, LinearAlgebra, LinearSolve
using OrdinaryDiffEqBDF
using FastBroadcast
using ForwardDiff
using RecursiveArrayTools
using SparseArrays
using StableRNGs

rng = StableRNG(123)

# Check that the new broadcast norm gives the same result as the old one
rand_array = ExtendedJumpArray{Float64, 1, Vector{Float64}, Vector{Float64}}(rand(rng, 5),
    rand(rng, 2))
old_norm = Base.FastMath.sqrt_fast(DiffEqBase.UNITLESS_ABS2(rand_array) /
                                   max(DiffEqBase.recursive_length(rand_array), 1))
new_norm = DiffEqBase.ODE_DEFAULT_NORM(rand_array, 0.0)
@test old_norm ≈ new_norm

dual_array = ExtendedJumpArray(
    ForwardDiff.Dual.(rand(rng, 5), 1.0),
    ForwardDiff.Dual.(rand(rng, 2), 1.0)
)
dual_norm = DiffEqBase.ODE_DEFAULT_NORM(dual_array, ForwardDiff.Dual(0.0, 1.0))
@test ForwardDiff.value(dual_norm) ≈ DiffEqBase.ODE_DEFAULT_NORM(
    ExtendedJumpArray(
        ForwardDiff.value.(dual_array.u),
        ForwardDiff.value.(dual_array.jump_u)
    ), 0.0
)

# Check for an ExtendedJumpArray where the types differ (Float64/Int64)
rand_array = ExtendedJumpArray{Float64, 1, Vector{Float64}, Vector{Int64}}(rand(rng, 5),
    rand(rng, 1:1000,
        2))
old_norm = Base.FastMath.sqrt_fast(DiffEqBase.UNITLESS_ABS2(rand_array) /
                                   max(DiffEqBase.recursive_length(rand_array), 1))
new_norm = DiffEqBase.ODE_DEFAULT_NORM(rand_array, 0.0)
@test old_norm ≈ new_norm

# Check that we no longer allocate. Run inside function so @allocated works properly
norm_check_alloc(jump_array, t) = @allocated DiffEqBase.ODE_DEFAULT_NORM(jump_array, t)
norm_check_alloc(rand_array, 0.0);
@test 0 == norm_check_alloc(rand_array, 0.0)

## Broadcasting
bc_eja_1 = ExtendedJumpArray(rand(rng, 10), rand(rng, 2))
bc_eja_2 = ExtendedJumpArray(rand(rng, 10), rand(rng, 2))
bc_out = ExtendedJumpArray(zeros(10), zeros(2))

# Test that broadcasting gives the same output as non-broadcasted math
@test bc_eja_1 + bc_eja_2 ≈ bc_eja_1 .+ bc_eja_2
@test 3.14 * bc_eja_1 + 2.7 * bc_eja_2 ≈ 3.14 .* bc_eja_1 .+ 2.7 .* bc_eja_2

# Test that non-allocating (copyto!) gives the same result, both w/ and w/o the dot macro
bc_out .= 3.14 .* bc_eja_1 + 2.7 .* bc_eja_2
@test bc_out ≈ 3.14 * bc_eja_1 + 2.7 * bc_eja_2
@. bc_out = 3.14 * bc_eja_1 + 2.7 * bc_eja_2
@test bc_out ≈ 3.14 * bc_eja_1 + 2.7 * bc_eja_2

# Test that mismatched arrays cannot be broadcasted
bc_mismatch = ExtendedJumpArray(rand(rng, 8), rand(rng, 4))
@test_throws DimensionMismatch bc_mismatch+bc_eja_1
@test_throws DimensionMismatch bc_mismatch .+ bc_eja_1

# Test that datatype mixing persists through broadcasting
bc_dtype_1 = ExtendedJumpArray(rand(rng, 10), rand(rng, 1:10, 2))
bc_dtype_2 = ExtendedJumpArray(rand(rng, 10), rand(rng, 1:10, 2))
result = bc_dtype_1 + bc_dtype_2 * 2
@test eltype(result.jump_u) == Int
out_result = ExtendedJumpArray(zeros(10), zeros(2))
out_result .= bc_dtype_1 .+ bc_dtype_2 .* 2
@test eltype(result.jump_u) == Int
@test out_result ≈ result

# Test that fast broadcasting also gives the correct results
@.. bc_out = 3.14 * bc_eja_1 + 2.7 * bc_eja_2
@test bc_out ≈ 3.14 * bc_eja_1 + 2.7 * bc_eja_2

# Test both the in-place and allocating problems (https://github.com/SciML/JumpProcesses.jl/issues/321)
# to check that an ExtendedJumpArray is not getting downgraded into a Vector
oop_test_rate(u, p, t) = exp(t)
function oop_test_affect!(integrator)
    integrator.u[1] += 1
    nothing
end
oop_test_jump = VariableRateJump(oop_test_rate, oop_test_affect!)

# Test in-place
u₀ = [0.0]
inplace_prob = ODEProblem((du, u, p, t) -> (du .= 0), u₀, (0.0, 2.0), nothing)
jump_prob = JumpProblem(inplace_prob, Direct(), oop_test_jump; vr_aggregator = VR_FRM())
sol = solve(jump_prob, Tsit5())
@test sol.retcode == ReturnCode.Success
sol.u

# Test out-of-place
u₀ = [0.0]
oop_prob = ODEProblem((u, p, t) -> [0.0], u₀, (0.0, 2.0), nothing) # only difference is use of OOP ode function
jump_prob = JumpProblem(oop_prob, Direct(), oop_test_jump)
sol = solve(jump_prob, Tsit5())
@test sol.retcode == ReturnCode.Success

# Test saveat https://github.com/SciML/JumpProcesses.jl/issues/179 and https://github.com/SciML/JumpProcesses.jl/issues/322
let
    f(du, u, p, t) = (du[1] = u[1]; nothing)
    prob = ODEProblem(f, [0.2], (0.0, 10.0))
    rate(u, p, t) = u[1]
    affect!(integrator) = (integrator.u.u[1] = integrator.u.u[1] / 2; nothing)
    jump = VariableRateJump(rate, affect!)
    jump_prob = JumpProblem(prob, Direct(), jump; vr_aggregator = VR_FRM())
    sol = solve(jump_prob, Tsit5(); saveat = 0.5)
    times = range(0.0, 10.0; step = 0.5)
    @test issubset(times, sol.t)
end

# Test for u0 promotion https://github.com/SciML/JumpProcesses.jl/issues/275
let
    p = (λ = 2.0, μ = 1.5)

    deathrate(u, p, t) = p.μ * u[1]
    deathaffect!(integrator) = (integrator.u[1] -= 1; integrator.u[2] += 1)
    deathvrj = VariableRateJump(deathrate, deathaffect!)

    rate1(u, p, t) = p.λ * (sin(pi * t / 2) + 1)
    affect1!(integrator) = (integrator.u[1] += 1)
    vrj = VariableRateJump(rate1, affect1!)

    function f!(du, u, p, t)
        du .= 0
        nothing
    end
    u₀ = [0, 0]
    oprob = ODEProblem(f!, u₀, (0.0, 10.0), p)
    jprob = JumpProblem(oprob, Direct(), vrj, deathvrj; vr_aggregator = VR_FRM())
    sol = solve(jprob, Tsit5())
    @test eltype(sol.u) <: ExtendedJumpArray{Float64, 1, Vector{Float64}, Vector{Float64}}
    @test SciMLBase.plottable_indices(sol.u[1]) == 1:length(u₀)
end

# Regression for https://github.com/SciML/JumpProcesses.jl/issues/592:
# mul!(c::ExtendedJumpArray, A, u) must clear c.jump_u when A only addresses
# the c.u portion. Otherwise stale scratchpad values pollute the jump-rate
# integral state in adaptive SDE solvers.
let rng = StableRNG(592)
    c = ExtendedJumpArray(rand(rng, 3), [1.0, 2.0, -3.0])   # pre-populated jump_u
    A = rand(rng, 3, 4)                                      # noise-rate-prototype-sized
    u = rand(rng, 4)
    expected_u = A * u
    mul!(c, A, u)
    @test c.u ≈ expected_u
    @test all(iszero, c.jump_u)                              # jump_u zeroed
end

# Full-state matrix case still scatters into both halves.
let rng = StableRNG(593)
    c = ExtendedJumpArray(zeros(3), [9.0, 9.0, 9.0])
    A = rand(rng, 6, 4)
    u = rand(rng, 4)
    full = A * u
    mul!(c, A, u)
    @test c.u ≈ full[1:3]
    @test c.jump_u ≈ full[4:6]
end

let rng = StableRNG(621)
    c = ExtendedJumpArray(zeros(3), zeros(1))
    A = UpperTriangular(rand(rng, 3, 3))
    u = rand(rng, 3)
    mul!(c, A, u)
    @test c.u ≈ A * u
    @test all(iszero, c.jump_u)
end

# Test ldiv! and lmul! for stiff solver support
let rng = StableRNG(456)
    u = rand(rng, 3)
    jump_u = rand(rng, 2)
    flat = [u; jump_u]

    # ldiv! with LU should modify eja in place and match plain vector result
    eja = ExtendedJumpArray(copy(u), copy(jump_u))
    A = rand(rng, 5, 5) + 5I
    F = lu(A)
    expected = F \ flat
    ldiv!(F, eja)
    @test vcat(eja.u, eja.jump_u) ≈ expected

    eja_tridiagonal = ExtendedJumpArray(copy(u), copy(jump_u))
    tridiagonal = Tridiagonal(fill(-1.0, 4), fill(5.0, 5), fill(-1.0, 4))
    tridiagonal_factorization = lu(tridiagonal)
    expected_tridiagonal = tridiagonal_factorization \ flat
    ldiv!(tridiagonal_factorization, eja_tridiagonal)
    @test vcat(eja_tridiagonal.u, eja_tridiagonal.jump_u) ≈ expected_tridiagonal

    @testset "Orthogonal factors on an extended state" begin
        for T in (Float64, ComplexF64)
            M = rand(rng, T, 5, 5)
            for Q in (qr(M).Q, qr(sparse(M)).Q, lq(M).Q, hessenberg(M).Q,
                hessenberg(Hermitian(M)).Q)
                for A in (Q, Q')
                    b = ExtendedJumpArray(T.(u), T.(jump_u))
                    @test lmul!(A, b) === b
                    @test vcat(b.u, b.jump_u) ≈ A * T.(flat)
                end
            end
        end
    end
end

# Integration test: stiff solver with QRFactorization and ExtendedJumpArray
let
    f!(du, u, p, t) = (du .= 0; nothing)
    rate(u, p, t) = 0.5
    affect!(integrator) = (integrator.u[1] += 1; nothing)
    vrj = VariableRateJump(rate, affect!)
    oprob = ODEProblem(f!, [0.0], (0.0, 1.0))
    jprob = JumpProblem(oprob, Direct(), vrj; vr_aggregator = VR_FRM())
    sol = solve(jprob, Rodas5P(linsolve = QRFactorization());
        rng = StableRNG(789))
    @test sol.retcode == ReturnCode.Success
end

# Subset getindex on an ExtendedJumpArray must return a dense array of the
# index shape: Julia 1.13's `_unsafe_getindex` verifies `axes(similar(...))`
# against the index shape, which the axes-ignoring `similar` violated.
let
    u = ExtendedJumpArray([1.0, 2.0, 3.0], [4.0])
    @test u[[1, 2, 3]] isa Vector{Float64}
    @test u[[1, 2, 3]] == [1.0, 2.0, 3.0]
    @test u[[4]] == [4.0]
    @test Vector(u[:]) == [1.0, 2.0, 3.0, 4.0]
    @test similar(u) isa ExtendedJumpArray
    @test copy(u) isa ExtendedJumpArray
end

# Field-forwarding copy / copyto! / fill!: must dispatch on ExtendedJumpArray
# (not AbstractArray scalar getindex) and match the generic path's values/types.
@testset "ExtendedJumpArray copy/copyto!/fill!" begin
    function generic_copy(A::ExtendedJumpArray)
        B = similar(A)
        @inbounds for i in eachindex(A)
            B[i] = A[i]
        end
        return B
    end
    function generic_copyto!(dest::ExtendedJumpArray, src::ExtendedJumpArray)
        @inbounds for i in eachindex(src)
            dest[i] = src[i]
        end
        return dest
    end
    function generic_fill!(A::ExtendedJumpArray, x)
        @inbounds for i in eachindex(A)
            A[i] = x
        end
        return A
    end

    let rng = StableRNG(850)
        src = ExtendedJumpArray(rand(rng, 5), rand(rng, 2))
        @test which(copy, (typeof(src),)).module === JumpProcesses
        @test which(copyto!, (typeof(src), typeof(src))).module === JumpProcesses
        @test which(fill!, (typeof(src), Float64)).module === JumpProcesses

        c = copy(src)
        g = generic_copy(src)
        @test c isa ExtendedJumpArray
        @test typeof(c) === typeof(g) === typeof(src)
        @test c == g == src
        @test c.u == src.u && c.jump_u == src.jump_u
        @test c.u !== src.u && c.jump_u !== src.jump_u

        dest = ExtendedJumpArray(zeros(5), zeros(2))
        dest_g = ExtendedJumpArray(zeros(5), zeros(2))
        @test copyto!(dest, src) === dest
        @test dest == generic_copyto!(dest_g, src) == src

        # Shape mismatch falls back to scalar indexed copy
        dest_mismatch = ExtendedJumpArray(zeros(4), zeros(3))
        @test length(dest_mismatch) == length(src)
        copyto!(dest_mismatch, src)
        @test Vector(dest_mismatch) == Vector(src)

        filled = ExtendedJumpArray(rand(rng, 5), rand(rng, 2))
        filled_g = ExtendedJumpArray(copy(filled.u), copy(filled.jump_u))
        @test fill!(filled, 3.14) === filled
        @test filled == generic_fill!(filled_g, 3.14)
        @test all(==(3.14), filled.u) && all(==(3.14), filled.jump_u)

        z = zero(src)
        @test z isa ExtendedJumpArray
        @test all(iszero, z.u) && all(iszero, z.jump_u)
        @test RecursiveArrayTools.recursivecopy(src) == src
        @test RecursiveArrayTools.recursivecopy(src) isa ExtendedJumpArray
    end

    # Matrix-valued u: field copy must preserve shape/type like the generic path
    let rng = StableRNG(851)
        src = ExtendedJumpArray(rand(rng, 2, 3), rand(rng, 2))
        c = copy(src)
        g = generic_copy(src)
        @test c isa ExtendedJumpArray
        @test typeof(c.u) === typeof(src.u) === Matrix{Float64}
        @test size(c.u) == size(src.u) == (2, 3)
        @test c == g == src
        @test c.u == src.u && c.jump_u == src.jump_u

        dest = ExtendedJumpArray(zeros(2, 3), zeros(2))
        copyto!(dest, src)
        @test dest == src
        @test dest.u isa Matrix{Float64} && size(dest.u) == (2, 3)

        fill!(dest, 0.0)
        @test all(iszero, dest) && all(iszero, dest.u) && all(iszero, dest.jump_u)
    end
end

@testset "ArrayPartition VariableRateJump property forwarding" begin
    eja = ExtendedJumpArray(ArrayPartition([1.0], [2.0]), [0.0])
    @test eja.u isa ArrayPartition
    @test eja.jump_u == [0.0]
    @test eja.x === eja.u.x
    @test allunique(propertynames(eja))
    @test :u in propertynames(eja)
    @test :jump_u in propertynames(eja)
    @test :x in propertynames(eja)

    for agg in (VR_FRM(), VR_FRM(; vector_callback = true), VR_Direct())
        jumps = Ref(0)
        function f!(du, u, p, t)
            du.x[1][1] = -u.x[1][1]
            du.x[2][1] = 0.0
            nothing
        end
        function affect!(integrator)
            jumps[] += 1
            integrator.u.x[2][1] += 1.0
            nothing
        end
        u0 = ArrayPartition([1.0], [1.0])
        ode = ODEProblem(f!, u0, (0.0, 1.0))
        jump = VariableRateJump((u, p, t) -> 10 * u[1], affect!)
        jump_prob = JumpProblem(ode, Direct(), jump; vr_aggregator = agg)
        sol = solve(jump_prob, Tsit5(); abstol = 1e-11, reltol = 1e-11, rng = StableRNG(57))
        @test sol.retcode == ReturnCode.Success
        @test jumps[] > 0
        @test isapprox(sol.u[end].x[1][1], exp(-1); rtol = 1e-9)
        @test sol.u[end].x[2][1] ≈ 1 + jumps[]
    end
end

@testset "DAE with VariableRateJump" begin
    function dae!(out, du, u, p, t)
        out .= du .+ u
        nothing
    end
    dae(du, u, p, t) = du .+ u
    rate(u, p, t) = u[1] + 1.0
    affect!(integrator) = (integrator.u[1] += 1; nothing)
    jump = VariableRateJump(rate, affect!)

    for (f, iip) in ((dae!, true), (dae, false))
        prob = DAEProblem{iip, SciMLBase.FullSpecialize}(
            f, [0.0], [0.0], (0.0, 0.1); differential_vars = [true]
        )
        jump_prob = JumpProblem(prob, Direct(), jump; vr_aggregator = VR_FRM())
        jprob = jump_prob.prob
        @test length(jprob.du0) == length(jprob.u0) == 2
        @test jprob.differential_vars == [true, true]
        @test SciMLBase.specialization(jprob.f) === SciMLBase.FullSpecialize

        u = ExtendedJumpArray([5.0], [3.0])
        du = ExtendedJumpArray([7.0], [11.0])
        if iip
            out0 = zero(jprob.u0)
            jprob.f(out0, jprob.du0, jprob.u0, jprob.p, 0.0)
            out = zero(jprob.u0)
            jprob.f(out, du, u, jprob.p, 0.0)

            sol = solve(jump_prob, DFBDF(); rng = StableRNG(626))
            @test sol.retcode == ReturnCode.Success
        else
            out0 = jprob.f(jprob.du0, jprob.u0, jprob.p, 0.0)
            out = jprob.f(du, u, jprob.p, 0.0)
        end
        @test all(iszero, out0)
        @test out == [12.0, 5.0]
    end
end
