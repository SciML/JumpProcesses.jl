using JumpProcesses: JumpProblem, VariableRateJump, solve
using OrdinaryDiffEqSymplecticRK: KahanLi8
using SciMLBase: DynamicalODEProblem, DynamicalSDEProblem, successful_retcode
using StochasticDiffEq: BAOAB
using Test: @test, @testset

@testset "General variable-rate jumps with dynamical solvers" begin
    drift!(dv, v, u, p, t) = fill!(dv, 0)
    velocity!(du, v, u, p, t) = copyto!(du, v)
    diffusion!(du, u, p, t) = fill!(du, 0)
    tspan = (0.0, 2.0)
    ode = DynamicalODEProblem(drift!, velocity!, [0.0], [0.0], tspan)
    sde = DynamicalSDEProblem(drift!, velocity!, diffusion!, [0.0], [0.0], tspan)

    for (prob, solver) in ((ode, KahanLi8()), (sde, BAOAB(gamma = 1.0)))
        @testset "$(typeof(solver))" begin
            jump_count = Ref(0)
            jump = VariableRateJump(
                (u, p, t) -> 4.0 + t, integrator -> begin
                    integrator.u.x[2][1] += 1
                    jump_count[] += 1
                end
            )
            sol = solve(JumpProblem(prob, jump), solver; dt = 0.1, seed = 1)
            @test successful_retcode(sol)
            @test sol.t[end] == last(tspan)
            @test jump_count[] > 0
            @test sol.u[end].x[2][1] == jump_count[]
        end
    end
end
