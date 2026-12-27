using JumpProcesses, Test

@testset "Validate constant-rate dependency graphs" begin
    n = 12
    prob = DiscreteProblem(zeros(Int, n), (0.0, 1.0), [1.5])
    samples = [digits(mask; base = 2, pad = n) for mask in 0:(2^n - 1) if count_ones(mask) <= 2]
    original_samples = deepcopy(samples)
    correct = [
        [i, n + i, n + mod1(i - 1, n), n + mod1(i + 1, n)]
            for i in 1:n
    ]
    stale = [[i, n + i] for i in 1:n]
    expected = sort!(
        [
            (j, n + mod1(mod1(j, n) + offset, n))
                for j in 1:(2n) for offset in (-1, 1)
        ]
    )

    for w in (0.0, 1.5)
        prob.p[1] = w
        adsorption = map(1:n) do i
            ConstantRateJump(
                (u, p, t) -> u[i] == 0 ? 1.0 : 0.0,
                integrator -> (integrator.u[i] = 1)
            )
        end
        desorption = map(1:n) do i
            l, r = mod1(i - 1, n), mod1(i + 1, n)
            ConstantRateJump(
                (u, p, t) -> u[i] == 1 ? exp(p[1] * (u[l] + u[r])) : 0.0,
                integrator -> (integrator.u[i] = 0)
            )
        end
        jumps = (adsorption..., desorption...)
        for (graph, missing) in (
                (correct, Tuple{Int, Int}[]),
                (stale, iszero(w) ? Tuple{Int, Int}[] : expected),
            )
            jprob = JumpProblem(
                prob, NRM(), jumps...;
                dependencies = JumpDependencies(; dep_graph = vcat(graph, graph))
            )
            @test validate_dep_graph(jprob; states = samples) == missing
            @test isempty(validate_dep_graph(jprob))
        end
        @test prob.u0 == zeros(Int, n)
        @test prob.p == [w]
        @test samples == original_samples
    end

    jump = ConstantRateJump((u, p, t) -> 1.0, integrator -> nothing)
    @test_throws ArgumentError validate_dep_graph(JumpProblem(prob, Direct(), jump))
end
