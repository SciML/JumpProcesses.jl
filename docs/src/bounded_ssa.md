# [Differentiable simulation with BoundedSSA](@id bounded_ssa)

`solve(jprob, BoundedSSA(; rate_bound = Λ); saveat = ...)` simulates a jump-only
`DiscreteProblem` with array-valued state, using uniformization. Candidate times
come from a homogeneous Poisson process of rate `Λ`. At each candidate, the solver
draws a reaction with probabilities `rateₖ(u, p, t)/Λ` and uses the remaining
probability for a null event. Thus each reaction fires at its original propensity,
and the candidate schedule is independent of differentiated parameters.
StochasticAD can propagate changes in the reaction selection to the saved states.

## Model requirements

  - Choose a finite positive constant `Λ` that bounds the total propensity in every
    reachable state over the full time span and throughout the parameter neighborhood
    used for differentiation. Reuse the same bound for every solve in a derivative
    estimate. A loose bound increases the number of null events. An observed
    violation throws an `ArgumentError` at the candidate time.
  - For candidate generation, the bound is represented in at least `Float32`
    precision, promoted with the original bound and the initial state's floating-point
    precision. The bound stays fixed throughout the solve. For reaction selection,
    the solver also promotes with the working state and evaluated propensity types,
    widening its reusable buffer when necessary. Wider rates can therefore retain
    their precision while the saved state retains its own type.
  - A [`ConstantRateJump`](@ref) must mutate only `integrator.u` by a fixed increment,
    independent of state, time, and parameters. The solver compares the increment
    inferred at two states to catch some violations of this contract. Rate functions
    may depend on the state and parameters and must support StochasticAD arithmetic
    when run with stochastic triples.
  - A [`MassActionJump`](@ref) gets its update from its stoichiometry. Its coefficients
    can carry a derivative when supplied through `param_idxs` or a compatible
    `param_mapper` that preserves stochastic triples. BoundedSSA preserves the
    scalar types written by custom mappers, including mixed coefficient types.
    Fixed coefficients contribute no derivative themselves.
  - Callbacks, continuous dynamics, and `VariableRateJump` are unsupported. The
    state retains its shape and uses a floating-point type promoted with the numeric
    parameter types. For SciMLStructures parameters, promotion uses the tunable portion.

The saved path follows [`SimpleTauLeaping`](@ref) conventions for `saveat`,
`save_start`, and `save_end`. The solution interpolates piecewise-constantly.
Supply `rng` or `seed` to control randomness.

## Example

For pure death at rate `μ*u[1]`, the population never exceeds its initial value,
so a fixed bound of 60 works in a neighborhood of `μ = 0.5` and `X0 = 100`.

```julia
using JumpProcesses, StochasticAD, Statistics, Random

T, X0, μ0, Λ = 1.0, 100, 0.5, 60.0
death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (integ.u[1] -= 1; nothing))

grad = mean(1:4000) do i
    Random.seed!(i)
    derivative_estimate(μ0) do μ
        jp = JumpProblem(DiscreteProblem([X0], (0.0, T), [μ]), Direct(), death)
        solve(jp, BoundedSSA(; rate_bound = Λ); saveat = [T]).u[end][1]
    end
end

grad ≈ -T * X0 * exp(-μ0 * T)
```
