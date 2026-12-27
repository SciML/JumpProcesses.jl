mutable struct DepGraphProbe{U, P, T}
    u::U
    p::P
    t::T
end

"""
    validate_dep_graph(jprob::JumpProblem; states = (jprob.prob.u0,))

Return the sorted, unique pairs `(i, j)` missing from the dependency graph used by
`jprob` for which firing jump `i` changes the rate of jump `j` at a supplied state.
The problem must contain only [`ConstantRateJump`](@ref)s and use an aggregator
with a dependency graph, such as [`NRM`](@ref). An unsupported problem raises
`ArgumentError`.

Supply an iterable of valid states to check dependencies that only manifest away
from the initial condition. Each sample is evaluated at the initial time with the
problem's parameters. The check applies each jump with a positive rate to fresh
copies of the sample and parameters, then compares the undeclared rates before and
after the effect. It does not run a trajectory or consume the solver's RNG.

Rates must be deterministic and effects must use only the probe's `u`, `p`, and
`t` fields. Effects that call integrator methods, use randomness, or access or mutate
external state are outside this check's scope. An empty result means that no
missing edges were observed in the given samples.
"""
function validate_dep_graph(jprob::JumpProblem; states = (jprob.prob.u0,))
    jumps = jprob.constant_jumps
    aggregation = jprob.discrete_jump_aggregation
    if isempty(jumps) || aggregation === nothing || !needs_depgraph(jprob.aggregator)
        throw(ArgumentError("Validation requires constant-rate jumps and a dependency graph."))
    end
    graph = aggregation.dependencies.dep_graph
    n = length(jumps)
    if jprob.massaction_jump !== nothing || !isempty(jprob.variable_jumps) ||
            jprob.regular_jump !== nothing || length(graph) != n
        throw(ArgumentError("Dependency graph validation supports only constant-rate jumps."))
    end
    check_map(graph, :dep_graph, "jump", n, "jump", n)

    p, t = jprob.prob.p, first(jprob.prob.tspan)
    declared = [Set(dependents(graph, i)) for i in 1:n]
    missing = Set{Tuple{Int, Int}}()
    for u in states
        rates = map(jump -> jump.rate(u, p, t), jumps)
        for i in 1:n
            (rates[i] > 0 && length(declared[i]) < n) || continue
            sample, parameters = deepcopy((u, p))
            probe = DepGraphProbe(sample, parameters, t)
            jumps[i].affect!(probe)
            for j in 1:n
                j in declared[i] && continue
                if rates[j] != jumps[j].rate(probe.u, probe.p, t)
                    push!(missing, (i, j))
                end
            end
        end
    end
    return sort!(collect(missing))
end
