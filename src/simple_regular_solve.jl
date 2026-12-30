"""
    SimpleTauLeaping()

Fixed-step tau-leaping algorithm for pure [`RegularJump`](@ref) problems.

Use `SimpleTauLeaping` with `JumpProblem(prob, PureLeaping(), regular_jump)` and pass
the timestep through the `dt` keyword to `solve`.

## Keyword Arguments

The algorithm constructor has no fields or keyword arguments. The `solve` method accepts:

  - `dt`: Required fixed timestep.
  - `rng`: Optional RNG used by this solve; takes precedence over `seed`.
  - `seed`: Optional seed used to construct a solve-local RNG.
  - `saveat`: Optional scalar interval or collection of save times.
  - `save_start`: Whether to save the initial time. Defaults follow SciML save conventions.
  - `save_end`: Whether to save the final time. Defaults follow SciML save conventions.

## Returns

  - A stateless `SciMLBase.AbstractDEAlgorithm` value.

## Examples

```julia
using JumpProcesses, DiffEqBase

rate!(out, u, p, t) = (out[1] = 0.1 * u[1])
affect!(du, u, p, t, counts, mark) = (du[1] = -counts[1])
rj = RegularJump(rate!, affect!, 1)

prob = DiscreteProblem([20], (0.0, 2.0))
jprob = JumpProblem(prob, PureLeaping(), rj)
sol = solve(jprob, SimpleTauLeaping(); dt = 0.1)
```
"""
struct SimpleTauLeaping <: SciMLBase.AbstractDEAlgorithm end

"""
    SimpleExplicitTauLeaping(; epsilon = 0.05)
    SimpleExplicitTauLeaping(epsilon)

Adaptive explicit tau-leaping algorithm for pure [`MassActionJump`](@ref) problems.

Use `SimpleExplicitTauLeaping` with `JumpProblem(prob, PureLeaping(), mass_action_jump)`.
The algorithm computes step sizes from the mass-action propensities and the error-control
parameter `epsilon`.

## Arguments

  - `epsilon`: Positive floating-point error-control parameter. Smaller values generally
    produce smaller steps.

## Fields

  - `epsilon`: Stored error-control parameter used by the adaptive leaping step selector.

## Returns

  - A `SciMLBase.AbstractDEAlgorithm` value.

## Examples

```julia
using JumpProcesses, DiffEqBase

maj = MassActionJump([0.1], [[1 => 1]], [[1 => -1]])
prob = DiscreteProblem([20], (0.0, 2.0))
jprob = JumpProblem(prob, PureLeaping(), maj)
sol = solve(jprob, SimpleExplicitTauLeaping())
```
"""
struct SimpleExplicitTauLeaping{T <: AbstractFloat} <: SciMLBase.AbstractDEAlgorithm
    epsilon::T  # Error control parameter
end

SimpleExplicitTauLeaping(; epsilon = 0.05) = SimpleExplicitTauLeaping(epsilon)

SciMLBase.supports_solve_rng(::JumpProblem, ::SimpleTauLeaping) = true
SciMLBase.supports_solve_rng(::JumpProblem, ::SimpleExplicitTauLeaping) = true

"""
    SimpleImplicitTauLeaping(; epsilon = 0.05)

An implicit tau-leaping method for stiff pure-jump problems.

Explicit tau-leaping is limited by the fastest reaction in the system, so a
stiff model forces a step size far smaller than the timescale of interest.
Each step here instead solves a nonlinear equation for the new state, which
lifts that restriction; see Rathinam et al. (2003) and Cao et al. (2004).

The deterministic part of the step is taken implicitly and the fluctuations are
then sampled with Poisson random variables, after which the step is rejected and
`tau` halved if it would drive a population negative.

```math
X(t + \\tau) = X(t) + \\sum_j \\nu_j a_j(X(t + \\tau)) \\tau
```

as in Rathinam et al. (2003) and Cao et al. (2004).

## Fields

$(FIELDS)

## Notes

  - Only works with `JumpProblem`s defined from `DiscreteProblem`s that contain
    only a `MassActionJump`, built with the `PureLeaping()` aggregator.
  - Supports `saveat`, `save_start` and `save_end`.

## Examples

```julia
using JumpProcesses

maj = MassActionJump([1.0, 1.0], [[1 => 1], [2 => 1]], [
    [1 => -1, 2 => 1], [1 => 1, 2 => -1]])
prob = DiscreteProblem([100, 100], (0.0, 10.0))
jprob = JumpProblem(prob, PureLeaping(), maj)
sol = solve(jprob, SimpleImplicitTauLeaping())
```
"""
struct SimpleImplicitTauLeaping{T <: AbstractFloat} <: SciMLBase.AbstractDEAlgorithm
    """
    Error control parameter used when selecting `tau`.
    """
    epsilon::T
end

SimpleImplicitTauLeaping(; epsilon = 0.05) = SimpleImplicitTauLeaping(epsilon)

SciMLBase.supports_solve_rng(::JumpProblem, ::SimpleImplicitTauLeaping) = true

"""
    SimpleTrapezoidalLeaping(; epsilon = 0.05)

An implicit trapezoidal tau-leaping method for stiff pure-jump problems.

The method averages the propensities at the current and new states,

```math
X(t + \\tau) = X(t) + \\sum_j \\nu_j \\frac{a_j(X(t)) + a_j(X(t + \\tau))}{2} \\tau.
```

This formulation damps the excessive stiffness of the fully implicit step and
keeps the equilibrium distribution closer to the exact one.

## Fields

$(FIELDS)

## Notes

  - Only works with `JumpProblem`s defined from `DiscreteProblem`s that contain
    only a `MassActionJump`, built with the `PureLeaping()` aggregator.
  - Supports `saveat`, `save_start` and `save_end`.

## Examples

```julia
using JumpProcesses

maj = MassActionJump([1.0, 1.0], [[1 => 1], [2 => 1]], [
    [1 => -1, 2 => 1], [1 => 1, 2 => -1]])
prob = DiscreteProblem([100, 100], (0.0, 10.0))
jprob = JumpProblem(prob, PureLeaping(), maj)
sol = solve(jprob, SimpleTrapezoidalLeaping())
```
"""
struct SimpleTrapezoidalLeaping{T <: AbstractFloat} <: SciMLBase.AbstractDEAlgorithm
    """
    Error control parameter used when selecting `tau`.
    """
    epsilon::T
end

SimpleTrapezoidalLeaping(; epsilon = 0.05) = SimpleTrapezoidalLeaping(epsilon)

SciMLBase.supports_solve_rng(::JumpProblem, ::SimpleTrapezoidalLeaping) = true

"""
$(TYPEDEF)

A tau-leaping method that switches between an explicit and an implicit step
according to whether the system currently looks stiff.

Explicit tau-leaping is efficient on non-stiff systems but is limited by the
fastest reaction, while an implicit step lifts that limit at the cost of a
nonlinear solve per step. This solver measures stiffness at each step and pays
for the implicit step only when it is needed, following Cao et al. (2007).

Stiffness is judged from the spread of the propensities, or, when
`eigenvalue_check` is set, from the eigenvalue ratio of the Jacobian of the
drift. When a step is taken implicitly the tau-selection tolerance is relaxed by
`implicit_epsilon_factor`, since the implicit step is not restricted by the fast
timescale it damps.

The implicit step itself is whichever algorithm is passed as `implicit_alg`,
either [`SimpleImplicitTauLeaping`](@ref) or [`SimpleTrapezoidalLeaping`](@ref).

## Fields

$(FIELDS)

## Notes

  - Only works with `JumpProblem`s defined from `DiscreteProblem`s that contain
    only a `MassActionJump`, built with the `PureLeaping()` aggregator.
  - Supports `saveat`, `save_start` and `save_end`.

## Examples

```julia
using JumpProcesses

maj = MassActionJump([1.0, 1.0], [[1 => 1], [2 => 1]], [
    [1 => -1, 2 => 1], [1 => 1, 2 => -1]])
prob = DiscreteProblem([100, 100], (0.0, 10.0))
jprob = JumpProblem(prob, PureLeaping(), maj)

sol = solve(jprob, SimpleAdaptiveTauLeaping())
sol = solve(jprob, SimpleAdaptiveTauLeaping(implicit_alg = SimpleTrapezoidalLeaping()))
```
"""
struct SimpleAdaptiveTauLeaping{T <: AbstractFloat, A <: SciMLBase.AbstractDEAlgorithm} <:
       SciMLBase.AbstractDEAlgorithm
    """
    Error control parameter used when selecting `tau`.
    """
    epsilon::T
    """
    The algorithm used for steps that are taken implicitly.
    """
    implicit_alg::A
    """
    Whether to judge stiffness from the eigenvalues of the drift Jacobian.
    """
    eigenvalue_check::Bool
    """
    Eigenvalue ratio above which the system counts as stiff.
    """
    stiffness_ratio_threshold::T
    """
    Factor relaxing `epsilon` when a step is taken implicitly.
    """
    implicit_epsilon_factor::T
end

function SimpleAdaptiveTauLeaping(;
        epsilon = 0.05, implicit_alg = SimpleImplicitTauLeaping(),
        eigenvalue_check = false, stiffness_ratio_threshold = 1.0e4,
        implicit_epsilon_factor = 10.0)
    SimpleAdaptiveTauLeaping(epsilon, implicit_alg, eigenvalue_check,
        stiffness_ratio_threshold, implicit_epsilon_factor)
end

SciMLBase.supports_solve_rng(::JumpProblem, ::SimpleAdaptiveTauLeaping) = true

function validate_pure_leaping_inputs(jump_prob::JumpProblem, alg)
    if !(jump_prob.aggregator isa PureLeaping)
        @warn "When using $alg, please pass PureLeaping() as the aggregator to the \
        JumpProblem, i.e. call JumpProblem(::DiscreteProblem, PureLeaping(),...). \
        Passing $(jump_prob.aggregator) is deprecated and will be removed in the next breaking release."
    end
    isempty(jump_prob.jump_callback.continuous_callbacks) &&
        isempty(jump_prob.jump_callback.discrete_callbacks) &&
        isempty(jump_prob.constant_jumps) &&
        isempty(jump_prob.variable_jumps) &&
        get_num_majumps(jump_prob.massaction_jump) == 0 &&
        jump_prob.regular_jump !== nothing
end

function validate_pure_leaping_inputs(
        jump_prob::JumpProblem,
        alg::Union{
            SimpleExplicitTauLeaping, SimpleImplicitTauLeaping,
            SimpleTrapezoidalLeaping, SimpleAdaptiveTauLeaping
        }
)
    if !(jump_prob.aggregator isa PureLeaping)
        @warn "When using $alg, please pass PureLeaping() as the aggregator to the \
        JumpProblem, i.e. call JumpProblem(::DiscreteProblem, PureLeaping(),...). \
        Passing $(jump_prob.aggregator) is deprecated and will be removed in the next breaking release."
    end
    isempty(jump_prob.jump_callback.continuous_callbacks) &&
        isempty(jump_prob.jump_callback.discrete_callbacks) &&
        isempty(jump_prob.constant_jumps) &&
        isempty(jump_prob.variable_jumps) &&
        jump_prob.massaction_jump !== nothing
end

"""
    _process_saveat(saveat, tspan, save_start, save_end)

Process `saveat` into a sorted vector of strictly interior save times (excluding
both `tspan` endpoints), and resolve `save_start`/`save_end` defaults following
OrdinaryDiffEq conventions.

A missing or empty schedule saves each step. Endpoint saving is controlled by
the returned `save_start`/`save_end`
flags. When the user passes `nothing` for these, defaults are:

  - No saveat or saveat is a Number: `true` for both.
  - saveat is a collection: `true` if the corresponding endpoint is `in` the collection.
"""
function _process_saveat(saveat, tspan, save_start, save_end)
    t0, tf = tspan
    if isnothing(saveat)
        saveat_vec = Vector{typeof(t0)}()
        save_everystep = true
        _save_start = something(save_start, true)
        _save_end = something(save_end, true)
    elseif saveat isa Number
        saveat_vec = collect((t0 + saveat):saveat:tf)
        save_everystep = false
        if !isempty(saveat_vec) && last(saveat_vec) == tf
            pop!(saveat_vec)
        end
        _save_start = something(save_start, true)
        _save_end = something(save_end, true)
    else
        saveat_vec = sort!(collect(saveat))
        save_everystep = isempty(saveat_vec)
        _save_start = something(save_start, insorted(t0, saveat_vec))
        _save_end = something(save_end, insorted(tf, saveat_vec))
        lo = searchsortedlast(saveat_vec, t0) + 1
        hi = searchsortedfirst(saveat_vec, tf) - 1
        saveat_vec = saveat_vec[lo:hi]
    end
    return saveat_vec, _save_start, _save_end, save_everystep
end

function DiffEqBase.solve(jump_prob::JumpProblem, alg::SimpleTauLeaping;
        seed = nothing, rng = nothing,
        dt = error("dt is required for SimpleTauLeaping."),
        saveat = nothing, save_start = nothing, save_end = nothing)
    validate_pure_leaping_inputs(jump_prob, alg) ||
        error("SimpleTauLeaping can only be used with PureLeaping JumpProblems with only RegularJumps.")

    prob = jump_prob.prob
    _rng = resolve_rng(rng, seed)

    rj = jump_prob.regular_jump
    rate = rj.rate # rate function rate(out,u,p,t)
    numjumps = rj.numjumps # used for size information (# of jump processes)
    c = rj.c # matrix-free operator c(u_buffer, uprev, tprev, counts, p, mark)

    if !isnothing(rj.mark_dist) == nothing # https://github.com/JuliaDiffEq/DifferentialEquations.jl/issues/250
        error("Mark distributions are currently not supported in SimpleTauLeaping")
    end

    u0 = copy(prob.u0)
    du = similar(u0)
    rate_cache = zeros(float(eltype(u0)), numjumps)

    tspan = prob.tspan
    p = prob.p

    n = Int((tspan[2] - tspan[1]) / dt) + 1

    saveat_times, save_start, save_end, save_everystep =
        _process_saveat(saveat, tspan, save_start, save_end)

    if save_start
        usave = [copy(u0)]
        tsave = typeof(tspan[1])[tspan[1]]
    else
        usave = typeof(u0)[]
        tsave = typeof(tspan[1])[]
    end
    save_idx = 1

    # Pre-allocate working buffers — swap each step to avoid copying
    uprev = u0          # u0 is already a copy
    u_new = similar(u0)
    counts = zero(rate_cache)

    for i in 2:n
        tprev = tspan[1] + (i - 2) * dt
        t_new = tprev + dt
        rate(rate_cache, uprev, p, tprev)
        rate_cache .*= dt
        counts .= pois_rand.((_rng,), rate_cache)
        c(du, uprev, p, tprev, counts, mark)
        u_new .= du .+ uprev

        # Save logic — only allocate (via copy) when actually saving
        if save_everystep
            push!(usave, copy(u_new))
            push!(tsave, t_new)
        else
            while save_idx <= length(saveat_times) && t_new >= saveat_times[save_idx]
                push!(usave, copy(u_new))
                push!(tsave, saveat_times[save_idx])
                save_idx += 1
            end
        end

        uprev, u_new = u_new, uprev
    end

    # Save endpoint if requested and not already saved
    if save_end && (isempty(tsave) || tsave[end] != tspan[2])
        push!(usave, copy(uprev))
        push!(tsave, tspan[2])
    end

    sol = SciMLBase.build_solution(prob, alg, tsave, usave,
        calculate_error = false, retcode = ReturnCode.Success,
        interp = SciMLBase.ConstantInterpolation(tsave, usave))
end

# Compute the highest order of reaction (HOR) for each reaction j, as per Cao et al. (2006), Section IV.
# HOR is the sum of stoichiometric coefficients of reactants in reaction j.
# Extract the element type from reactant_stoch to avoid hardcoding type assumptions.
function compute_hor(reactant_stoch, numjumps)
    # Taken from the type rather than from an element: a zero order reaction has an
    # empty reactant stoichiometry, and `first` of that throws.
    stoch_type = eltype(eltype(eltype(reactant_stoch)))
    hor = zeros(stoch_type, numjumps)
    for j in 1:numjumps
        order = sum(
            stoch for (spec_idx, stoch) in reactant_stoch[j]; init = zero(stoch_type))
        if order > 3
            error("Reaction $j has order $order, which is not supported (maximum order is 3).")
        end
        hor[j] = order
    end
    return hor
end

# Precompute reaction conditions for each species i, including:
# - max_hor: the highest order of reaction (HOR) where species i is a reactant.
# - max_stoich: the maximum stoichiometry (nu_ij) in reactions with max_hor.
# Used to optimize compute_gi, as per Cao et al. (2006), Section IV, equation (27).
function precompute_reaction_conditions(reactant_stoch, hor, numspecies, numjumps)
    hor_type = eltype(hor)
    max_hor = zeros(hor_type, numspecies)
    max_stoich = zeros(hor_type, numspecies)
    for j in 1:numjumps
        for (spec_idx, stoch) in reactant_stoch[j]
            if stoch > 0  # Species is a reactant
                if hor[j] > max_hor[spec_idx]
                    max_hor[spec_idx] = hor[j]
                    max_stoich[spec_idx] = stoch
                elseif hor[j] == max_hor[spec_idx]
                    max_stoich[spec_idx] = max(max_stoich[spec_idx], stoch)
                end
            end
        end
    end
    return max_hor, max_stoich
end

# Compute g_i for species i to bound the relative change in propensity functions,
# as per Cao et al. (2006), Section IV, equation (27).
# g_i is determined by the highest order of reaction (HOR) and maximum stoichiometry (nu_ij) where species i is a reactant:
# - HOR = 1 (first-order, e.g., S_i -> products): g_i = 1
# - HOR = 2 (second-order):
#   - nu_ij = 1 (e.g., S_i + S_k -> products): g_i = 2
#   - nu_ij = 2 (e.g., 2S_i -> products): g_i = 2 + 1/(x_i - 1)
# - HOR = 3 (third-order):
#   - nu_ij = 1 (e.g., S_i + S_k + S_m -> products): g_i = 3
#   - nu_ij = 2 (e.g., 2S_i + S_k -> products): g_i = (3/2) * (2 + 1/(x_i - 1))
#   - nu_ij = 3 (e.g., 3S_i -> products): g_i = 3 + 1/(x_i - 1) + 2/(x_i - 2)
# Uses precomputed max_hor and max_stoich to reduce work to O(num_species) per timestep.
function compute_gi(u, max_hor, max_stoich, i, t)
    one_max_hor = one(1 / one(eltype(u)))

    if max_hor[i] == 0  # No reactions involve species i as a reactant
        return one_max_hor
    elseif max_hor[i] == 1
        return one_max_hor
    elseif max_hor[i] == 2
        if max_stoich[i] == 1
            return 2 * one_max_hor
        else # if max_stoich[i] == 2
            return u[i] > one_max_hor ?
                   2 * one_max_hor + one_max_hor / (u[i] - one_max_hor) : 2 * one_max_hor  # Fallback to 2 if x_i <= 1
        end
    elseif max_hor[i] == 3
        if max_stoich[i] == 1
            return 3 * one_max_hor
        elseif max_stoich[i] == 2
            return u[i] > one_max_hor ?
                   (3 * one_max_hor / 2) *
                   (2 * one_max_hor + one_max_hor / (u[i] - one_max_hor)) : 3 * one_max_hor  # Fallback to 3 if x_i <= 1
        else # if max_stoich[i] == 3
            return u[i] > 2 * one_max_hor ?
                   3 * one_max_hor + one_max_hor / (u[i] - one_max_hor) +
                   2 * one_max_hor / (u[i] - 2 * one_max_hor) : 3 * one_max_hor  # Fallback to 3 if x_i <= 2
        end
    end
    return one_max_hor  # Default case
end

# Compute the tau-leaping step-size using equation (20) from Cao et al. (2006):
# tau = min_{i in I_rs} { max(epsilon * x_i / g_i, 1) / |mu_i(x)|, max(epsilon * x_i / g_i, 1)^2 / sigma_i^2(x) }
# where mu_i(x) and sigma_i^2(x) are defined in equations (9a) and (9b):
# mu_i(x) = sum_j nu_ij * a_j(x), sigma_i^2(x) = sum_j nu_ij^2 * a_j(x)
# I_rs is the set of reactant species (assumed to be all species here, as critical reactions are not specified).
function compute_tau(
        u, rate_cache, nu, hor, p, t, epsilon, rate, dtmin, max_hor, max_stoich, numjumps)
    rate(rate_cache, u, p, t)
    if all(<=(0), rate_cache)  # Handle case where all rates are zero or negative
        return dtmin
    end
    tau = typemax(typeof(t))
    for i in 1:length(u)
        mu = zero(eltype(u))
        sigma2 = zero(eltype(u))
        for j in 1:size(nu, 2)
            mu += nu[i, j] * rate_cache[j] # Equation (9a)
            sigma2 += nu[i, j]^2 * rate_cache[j] # Equation (9b)
        end
        gi = compute_gi(u, max_hor, max_stoich, i, t)
        bound = max(epsilon * u[i] / gi, one(eltype(u))) # max(epsilon * x_i / g_i, 1)
        mu_term = abs(mu) > 0 ? bound / abs(mu) : typemax(typeof(t)) # First term in equation (8)
        sigma_term = sigma2 > 0 ? bound^2 / sigma2 : typemax(typeof(t)) # Second term in equation (8)
        tau = min(tau, mu_term, sigma_term) # Equation (8)
    end
    return max(tau, dtmin)
end

# Function to generate a mass action rate function
function massaction_rate(maj, maj_rates, numjumps)
    return (out, u, p, t) -> begin
        for j in 1:numjumps
            out[j] = evalrxrate(u, j, maj, maj_rates)
        end
    end
end

function explicit_tau_stoichiometry(::Type{T}, net_stoch, numspecies, numjumps) where {T}
    offsets = zeros(Int, numspecies + 1)
    offsets[1] = 1
    next = zeros(Int, numspecies)
    for j in 1:numjumps
        for (i, _) in net_stoch[j]
            if next[i] != j
                offsets[i + 1] += 1
                next[i] = j
            end
        end
    end
    for i in 1:numspecies
        offsets[i + 1] += offsets[i]
        next[i] = offsets[i]
    end
    entries = Vector{Pair{Int, T}}(undef, last(offsets) - 1)
    for j in 1:numjumps
        for (i, coeff) in net_stoch[j]
            k = next[i]
            # Dense assignment keeps the last coefficient for a species in a reaction.
            if k > offsets[i] && first(entries[k - 1]) == j
                entries[k - 1] = j => convert(T, coeff)
            else
                entries[k] = j => convert(T, coeff)
                next[i] += 1
            end
        end
    end
    return (; offsets, entries)
end

@inline function explicit_tau_moments(entries, lo, hi, rate_cache, finite_rates)
    mu = sigma2 = zero(eltype(rate_cache))
    if finite_rates
        @inbounds for k in lo:hi
            j, coeff = entries[k]
            a = rate_cache[j]
            mu += coeff * a
            sigma2 += coeff^2 * a
        end
    else
        # Implicit zeros must also be multiplied by nonfinite rates.
        k = lo
        @inbounds for j in eachindex(rate_cache)
            coeff = if k <= hi && first(entries[k]) == j
                value = last(entries[k])
                k += 1
                value
            else
                zero(eltype(rate_cache))
            end
            a = rate_cache[j]
            mu += coeff * a
            sigma2 += coeff^2 * a
        end
    end
    return mu, sigma2
end

function compute_explicit_tau(u, rate_cache, rows, t, epsilon, dtmin, max_hor, max_stoich)
    finite_rates = all(isfinite, rate_cache)
    tau = typemax(typeof(t))
    (; offsets, entries) = rows
    for i in 1:length(u)
        @inbounds lo, hi = offsets[i], offsets[i + 1] - 1
        mu, sigma2 = explicit_tau_moments(entries, lo, hi, rate_cache, finite_rates)
        gi = compute_gi(u, max_hor, max_stoich, i, t)
        bound = max(epsilon * u[i] / gi, one(eltype(u)))
        mu_term = abs(mu) > 0 ? bound / abs(mu) : typemax(typeof(t))
        sigma_term = sigma2 > 0 ? bound^2 / sigma2 : typemax(typeof(t))
        tau = min(tau, mu_term, sigma_term)
    end
    return max(tau, dtmin)
end

function simple_explicit_tau_leaping_loop!(
        prob, alg, u_current, u_new, t_current, t_end, p, rng,
        rate, c, rows, max_hor, max_stoich, numjumps, epsilon,
        dtmin, saveat_times, usave, tsave, du, counts, rate_cache, rate_effective, maj,
        save_end, save_everystep
    )
    save_idx = 1

    while t_current < t_end
        rate(rate_cache, u_current, p, t_current)
        if all(<=(0), rate_cache)  # No reactions can occur, step to final time
            t_current = t_end
            break
        end
        tau = compute_explicit_tau(u_current, rate_cache, rows, t_current,
            epsilon, dtmin, max_hor, max_stoich)
        tau = min(tau, t_end - t_current)
        if !isempty(saveat_times) && save_idx <= length(saveat_times) &&
           t_current + tau > saveat_times[save_idx]
            tau = saveat_times[save_idx] - t_current
        end
        # Calculate Poisson random numbers only for positive rates
        rate_effective .= rate_cache .* tau
        for j in eachindex(counts)
            if rate_effective[j] <= zero(eltype(rate_effective))
                counts[j] = zero(eltype(counts))
            else
                counts[j] = pois_rand(rng, rate_effective[j])
            end
        end
        du .= 0
        if c !== nothing
            c(du, u_current, p, t_current, counts, nothing)
        else
            for j in 1:numjumps
                for (spec_idx, stoch) in maj.net_stoch[j]
                    du[spec_idx] += stoch * counts[j]
                end
            end
        end
        u_new .= u_current .+ du
        if any(<(0), u_new)
            # Halve tau to avoid negative populations, as per Cao et al. (2006), Section 3.3
            tau /= 2
            continue
        end
        t_new = t_current + tau

        # Save state at a requested time or when saving every step
        if save_everystep ||
           (save_idx <= length(saveat_times) && t_new >= saveat_times[save_idx])
            push!(usave, copy(u_new))
            push!(tsave, t_new)
            if !isempty(saveat_times) && t_new >= saveat_times[save_idx]
                save_idx += 1
            end
        end

        u_current .= u_new
        t_current = t_new
    end

    # Save endpoint if requested and not already saved
    if save_end && (isempty(tsave) || tsave[end] != t_end)
        push!(usave, copy(u_current))
        push!(tsave, t_end)
    end
end

function DiffEqBase.solve(jump_prob::JumpProblem, alg::SimpleExplicitTauLeaping;
        seed = nothing, rng = nothing,
        dtmin = nothing,
        saveat = nothing, save_start = nothing, save_end = nothing)
    validate_pure_leaping_inputs(jump_prob, alg) ||
        error("SimpleExplicitTauLeaping can only be used with PureLeaping JumpProblem with a MassActionJump.")

    prob = jump_prob.prob
    _rng = resolve_rng(rng, seed)
    tspan = prob.tspan

    if dtmin === nothing
        dtmin = 1e-10 * one(typeof(tspan[2]))
    end

    maj = jump_prob.massaction_jump
    numjumps = get_num_majumps(maj)
    maj_rates = Vector{typeof(tspan[2])}(undef, numjumps)
    fill_scaled_rates!(maj_rates, maj, prob.p)
    rj = jump_prob.regular_jump
    # Extract rates
    rate = rj !== nothing ? rj.rate : massaction_rate(maj, maj_rates, numjumps)
    c = rj !== nothing ? rj.c : nothing
    u0 = copy(prob.u0)
    p = prob.p

    saveat_times, save_start, save_end, save_everystep =
        _process_saveat(saveat, tspan, save_start, save_end)

    # Initialize current state and saved history
    u_current = copy(u0)
    u_new = similar(u0)
    t_current = tspan[1]
    if save_start
        usave = [copy(u0)]
        tsave = [tspan[1]]
    else
        usave = typeof(u0)[]
        tsave = typeof(tspan[1])[]
    end
    rate_cache = zeros(float(eltype(u0)), numjumps)
    rate_effective = similar(rate_cache)
    counts = zero(rate_cache)
    du = similar(u0)
    t_end = tspan[2]
    epsilon = alg.epsilon

    rows = explicit_tau_stoichiometry(eltype(rate_cache), maj.net_stoch, length(u0), numjumps)
    # Extract reactant stoichiometry for hor and gi
    reactant_stoch = maj.reactant_stoch
    hor = compute_hor(reactant_stoch, numjumps)
    max_hor, max_stoich = precompute_reaction_conditions(
        reactant_stoch, hor, length(u0), numjumps)

    simple_explicit_tau_leaping_loop!(
        prob, alg, u_current, u_new, t_current, t_end, p, _rng,
        rate, c, rows, max_hor, max_stoich, numjumps, epsilon,
        dtmin, saveat_times, usave, tsave, du, counts, rate_cache, rate_effective, maj,
        save_end, save_everystep
    )

    sol = SciMLBase.build_solution(prob, alg, tsave, usave,
        calculate_error = false, retcode = ReturnCode.Success,
        interp = SciMLBase.ConstantInterpolation(tsave, usave))
    return sol
end

function implicit_equation!(resid, u_new, params)
    (; u_current, rate_new, rate_current, nu, p, t, tau, rate, numjumps, alg) = params

    rate(rate_new, u_new, p, t + tau)
    resid .= u_new .- u_current

    if alg isa SimpleImplicitTauLeaping
        for j in 1:numjumps
            for spec_idx in axes(nu, 1)
                resid[spec_idx] -= nu[spec_idx, j] * rate_new[j] * tau
            end
        end
    else
        rate(rate_current, u_current, p, t)
        half = one(eltype(rate_new)) / 2
        for j in 1:numjumps
            for spec_idx in axes(nu, 1)
                resid[spec_idx] -= nu[spec_idx, j] * half *
                                   (rate_new[j] + rate_current[j]) * tau
            end
        end
    end
    return nothing
end

function solve_implicit(
        u_current, rate_new, rate_current, nu, p, t, tau, rate, numjumps,
        alg
)
    u_guess = convert(Vector{float(eltype(u_current))}, u_current)
    params = (; u_current, rate_new, rate_current, nu, p, t, tau, rate, numjumps, alg)
    prob = NonlinearProblem(implicit_equation!, u_guess, params)
    sol = solve(
        prob, SimpleNewtonRaphson(autodiff = AutoFiniteDiff());
        abstol = 1.0e-6, reltol = 1.0e-6
    )
    return sol.u, SciMLBase.successful_retcode(sol)
end

function simple_implicit_tau_leaping_loop!(
        prob, alg, u_current, u_new, t_current, t_end, p, rng,
        rate, nu, hor, max_hor, max_stoich, numjumps, epsilon,
        dtmin, saveat_times, usave, tsave, du, counts, rate_cache, rate_current, maj,
        save_end, save_everystep
)
    save_idx = 1

    # Upper bound carried across iterations. Unlike the explicit loop, whose
    # retries redraw the Poisson counts, the implicit solve is deterministic in
    # (u_current, tau): retrying at an unchanged tau would fail identically, so a
    # rejected step has to shrink this bound to make progress.
    tau_cap = typemax(typeof(t_current))

    while t_current < t_end
        rate(rate_cache, u_current, p, t_current)
        if all(<=(0), rate_cache)  # No reactions can occur, step to final time
            t_current = t_end
            break
        end
        tau = compute_tau(
            u_current, rate_cache, nu, hor, p, t_current,
            epsilon, rate, dtmin, max_hor, max_stoich, numjumps
        )
        tau = min(tau, tau_cap, t_end - t_current)
        if !isempty(saveat_times) && save_idx <= length(saveat_times) &&
           t_current + tau > saveat_times[save_idx]
            tau = saveat_times[save_idx] - t_current
        end

        u_predicted, converged = solve_implicit(
            u_current, rate_cache, rate_current, nu, p,
            t_current, tau, rate, numjumps, alg
        )
        if !converged
            if tau <= dtmin
                error(
                    "$(nameof(typeof(alg))) failed to converge at t = $t_current " *
                    "with the smallest permitted step dtmin = $dtmin."
                )
            end
            tau_cap = tau / 2
            continue
        end

        # Sample the leap using the propensities at the implicitly predicted state.
        rate(rate_cache, u_predicted, p, t_current + tau)
        for j in eachindex(counts)
            scaled = rate_cache[j] * tau
            counts[j] = scaled <= zero(scaled) ? zero(eltype(counts)) :
                        pois_rand(rng, scaled)
        end

        du .= 0
        for j in 1:numjumps
            for (spec_idx, stoch) in maj.net_stoch[j]
                du[spec_idx] += stoch * counts[j]
            end
        end
        u_new .= u_current .+ du
        if any(<(0), u_new)
            # Halve tau to avoid negative populations, as per Cao et al. (2006), Section 3.3
            tau <= dtmin && break
            tau_cap = tau / 2
            continue
        end
        t_new = t_current + tau

        if save_everystep ||
           (save_idx <= length(saveat_times) && t_new >= saveat_times[save_idx])
            push!(usave, copy(u_new))
            push!(tsave, t_new)
            if !isempty(saveat_times) && t_new >= saveat_times[save_idx]
                save_idx += 1
            end
        end

        u_current .= u_new
        t_current = t_new
        tau_cap = typemax(typeof(t_current))  # release the bound after a good step
    end

    if save_end && (isempty(tsave) || tsave[end] != t_end)
        push!(usave, copy(u_current))
        push!(tsave, t_end)
    end
    return nothing
end

function DiffEqBase.solve(
        jump_prob::JumpProblem,
        alg::Union{SimpleImplicitTauLeaping, SimpleTrapezoidalLeaping};
        seed = nothing, rng = nothing,
        dtmin = nothing,
        saveat = nothing, save_start = nothing, save_end = nothing
)
    validate_pure_leaping_inputs(jump_prob, alg) ||
        error("$(nameof(typeof(alg))) can only be used with PureLeaping JumpProblem with a MassActionJump.")

    prob = jump_prob.prob
    _rng = resolve_rng(rng, seed)
    tspan = prob.tspan

    if dtmin === nothing
        dtmin = 1.0e-10 * one(typeof(tspan[2]))
    end

    maj = jump_prob.massaction_jump
    numjumps = get_num_majumps(maj)
    maj_rates = Vector{typeof(tspan[2])}(undef, numjumps)
    fill_scaled_rates!(maj_rates, maj, prob.p)
    rate = massaction_rate(maj, maj_rates, numjumps)
    u0 = copy(prob.u0)
    p = prob.p

    saveat_times, save_start, save_end, save_everystep =
        _process_saveat(saveat, tspan, save_start, save_end)

    u_current = copy(u0)
    u_new = similar(u0)
    t_current = tspan[1]
    if save_start
        usave = [copy(u0)]
        tsave = [tspan[1]]
    else
        usave = typeof(u0)[]
        tsave = typeof(tspan[1])[]
    end
    rate_cache = zeros(float(eltype(u0)), numjumps)
    rate_current = similar(rate_cache)
    counts = zero(rate_cache)
    du = similar(u0)
    t_end = tspan[2]
    epsilon = alg.epsilon

    nu = zeros(float(eltype(u0)), length(u0), numjumps)
    for j in 1:numjumps
        for (spec_idx, stoch) in maj.net_stoch[j]
            nu[spec_idx, j] = stoch
        end
    end
    reactant_stoch = maj.reactant_stoch
    hor = compute_hor(reactant_stoch, numjumps)
    max_hor, max_stoich = precompute_reaction_conditions(
        reactant_stoch, hor, length(u0), numjumps
    )

    simple_implicit_tau_leaping_loop!(
        prob, alg, u_current, u_new, t_current, t_end, p, _rng,
        rate, nu, hor, max_hor, max_stoich, numjumps, epsilon,
        dtmin, saveat_times, usave, tsave, du, counts, rate_cache, rate_current, maj,
        save_end, save_everystep
    )

    sol = SciMLBase.build_solution(
        prob, alg, tsave, usave,
        calculate_error = false, retcode = ReturnCode.Success,
        interp = SciMLBase.ConstantInterpolation(tsave, usave)
    )
    return sol
end

# Select tau for an implicit step. The implicit step is not restricted by the
# fast timescale it damps, so the tolerance is relaxed by
# `implicit_epsilon_factor` and applied at the state the explicit step would
# have reached, per Cao et al. (2007), Section III.A.
function compute_tau_implicit(u, rate_cache, nu, hor, p, t, epsilon, rate, dtmin,
        max_hor, max_stoich, numjumps, implicit_epsilon_factor)
    tau_explicit = compute_tau(
        u, rate_cache, nu, hor, p, t, epsilon, rate, dtmin, max_hor, max_stoich, numjumps)

    u_predict = float.(u)
    rate(rate_cache, u, p, t)
    for j in 1:numjumps
        for spec_idx in axes(nu, 1)
            u_predict[spec_idx] += nu[spec_idx, j] * rate_cache[j] * tau_explicit
        end
    end
    u_predict .= max.(u_predict, zero(eltype(u_predict)))

    relaxed_epsilon = epsilon * implicit_epsilon_factor
    tau = compute_tau(u_predict, rate_cache, nu, hor, p, t + tau_explicit,
        relaxed_epsilon, rate, dtmin, max_hor, max_stoich, numjumps)
    return max(tau, dtmin)
end

# Jacobian of the drift dX/dt = sum_j nu_j a_j(X), i.e. nu * (da/dX). Note this
# is the numspecies x numspecies matrix whose eigenvalues measure stiffness; the
# propensity Jacobian da/dX alone is numjumps x numspecies and is not square in
# general, so its eigenvalues are not defined.
# Reference: Cao et al. (2007), Section III.B
function compute_drift_jacobian(u, rate, nu, numjumps, numspecies, p, t)
    T = float(eltype(u))
    sqrteps = sqrt(eps(T))
    da = zeros(T, numjumps, numspecies)
    rate_cache = zeros(T, numjumps)
    rate_plus = zeros(T, numjumps)
    rate(rate_cache, u, p, t)
    u_plus = float.(collect(u))
    for i in 1:numspecies
        h_i = sqrteps * max(abs(u[i]), one(T))
        u_plus[i] = u[i] + h_i
        rate(rate_plus, u_plus, p, t)
        for j in 1:numjumps
            da[j, i] = (rate_plus[j] - rate_cache[j]) / h_i
        end
        u_plus[i] = u[i]
    end
    return nu * da
end

# Decide whether the system currently looks stiff, either from the spread of the
# propensities or from the eigenvalue ratio of the drift Jacobian.
# Reference: Cao et al. (2007), Section III.B
function is_stiff(rate_cache, u, epsilon, eigenvalue_check, stiffness_ratio_threshold,
        p, t, rate, nu, numjumps, numspecies)
    positive_rates = Iterators.filter(>(zero(eltype(rate_cache))), rate_cache)
    count(_ -> true, positive_rates) <= 1 && return false

    if eigenvalue_check
        J = compute_drift_jacobian(u, rate, nu, numjumps, numspecies, p, t)
        magnitudes = Iterators.filter(>(1e-10), abs.(real.(LinearAlgebra.eigvals(J))))
        count(_ -> true, magnitudes) <= 1 && return false
        # Stiffness ratio threshold, Petzold (1983), SIAM J. Sci. Stat. Comput. 4(1), 136-148
        return maximum(magnitudes) / minimum(magnitudes) > stiffness_ratio_threshold
    end

    # Propensity ratio threshold, Cao et al. (2007), Section III.B
    return maximum(positive_rates) / minimum(positive_rates) > epsilon * sum(u)
end

function dense_tau_stoichiometry(::Type{T}, rows, numjumps) where {T}
    (; offsets, entries) = rows
    numspecies = length(offsets) - 1
    nu = zeros(T, numspecies, numjumps)
    for i in 1:numspecies
        for k in offsets[i]:(offsets[i + 1] - 1)
            j, stoch = entries[k]
            nu[i, j] = stoch
        end
    end
    return nu
end

function simple_adaptive_tau_leaping_loop!(
        prob, alg, u_current, u_new, t_current, t_end, p, rng,
        rate, rows, hor, max_hor, max_stoich, numjumps, numspecies, epsilon,
        dtmin, saveat_times, usave, tsave, du, counts, rate_cache, rate_effective,
        rate_current, maj, implicit_alg, eigenvalue_check, stiffness_ratio_threshold,
        implicit_epsilon_factor, save_end, save_everystep
)
    save_idx = 1
    retcode = ReturnCode.Success
    # Eigenvalue detection needs the dense matrix even before a branch is selected.
    T = eltype(rate_cache)
    nu = eigenvalue_check ? dense_tau_stoichiometry(T, rows, numjumps) : nothing

    # Upper bound carried across iterations. An explicit retry redraws the
    # Poisson counts and so eventually succeeds at an unchanged tau, but the
    # implicit solve is deterministic in (u_current, tau): retrying it at the
    # same tau would fail identically, so a rejected implicit step has to shrink
    # this bound to make progress.
    tau_cap = typemax(typeof(t_current))

    while t_current < t_end
        rate(rate_cache, u_current, p, t_current)
        if all(<=(0), rate_cache)  # No reactions can occur, step to final time
            t_current = t_end
            break
        end

        use_implicit = is_stiff(
            rate_cache, u_current, epsilon, eigenvalue_check,
            stiffness_ratio_threshold, p, t_current, rate, nu, numjumps, numspecies
        )

        tau = if use_implicit
            if nu === nothing
                nu = dense_tau_stoichiometry(T, rows, numjumps)
            end
            compute_tau_implicit(
                u_current, rate_cache, nu, hor, p, t_current,
                epsilon, rate, dtmin, max_hor, max_stoich, numjumps,
                implicit_epsilon_factor
            )
        else
            compute_explicit_tau(
                u_current, rate_cache, rows, t_current, epsilon, dtmin, max_hor, max_stoich
            )
        end
        tau = min(tau, tau_cap, t_end - t_current)
        if !isempty(saveat_times) && save_idx <= length(saveat_times) &&
           t_current + tau > saveat_times[save_idx]
            tau = saveat_times[save_idx] - t_current
        end

        if use_implicit
            # Recompute the propensities at u_current: compute_tau_implicit
            # leaves rate_cache holding the values at its predicted state.
            rate(rate_cache, u_current, p, t_current)
            u_predicted, converged = solve_implicit(
                u_current, rate_cache, rate_current, nu, p, t_current, tau, rate,
                numjumps, implicit_alg
            )
            if !converged
                tau <= dtmin &&
                    error("SimpleAdaptiveTauLeaping failed to converge at t = $t_current " *
                          "with the smallest permitted step dtmin = $dtmin.")
                tau_cap = tau / 2
                continue
            end
            # Sample the leap from the propensities at the predicted state.
            rate(rate_cache, u_predicted, p, t_current + tau)
        end

        rate_effective .= max.(rate_cache .* tau, zero(eltype(rate_cache)))
        for j in eachindex(counts)
            counts[j] = if rate_effective[j] <= zero(eltype(rate_effective))
                zero(eltype(counts))
            else
                pois_rand(rng, rate_effective[j])
            end
        end

        du .= zero(eltype(du))
        for j in 1:numjumps
            for (spec_idx, stoch) in maj.net_stoch[j]
                du[spec_idx] += stoch * counts[j]
            end
        end
        u_new .= u_current .+ du
        if any(<(0), u_new)
            # Halve tau to avoid negative populations, as per Cao et al. (2006), Section 3.3
            if tau <= dtmin
                retcode = ReturnCode.DtLessThanMin
                break
            end
            use_implicit && (tau_cap = tau / 2)
            continue
        end
        t_new = t_current + tau

        # Save state at a requested time or when saving every step
        if save_everystep ||
           (save_idx <= length(saveat_times) && t_new >= saveat_times[save_idx])
            push!(usave, copy(u_new))
            push!(tsave, t_new)
            if !isempty(saveat_times) && t_new >= saveat_times[save_idx]
                save_idx += 1
            end
        end

        u_current .= u_new
        t_current = t_new
        tau_cap = typemax(typeof(t_current))  # release the bound after a good step
    end

    endpoint = retcode == ReturnCode.Success ? t_end : t_current
    if save_end && (isempty(tsave) || tsave[end] != endpoint)
        push!(usave, copy(u_current))
        push!(tsave, endpoint)
    end
    return retcode
end

function DiffEqBase.solve(
        jump_prob::JumpProblem, alg::SimpleAdaptiveTauLeaping;
        seed = nothing, rng = nothing,
        dtmin = nothing,
        saveat = nothing, save_start = nothing, save_end = nothing
)
    validate_pure_leaping_inputs(jump_prob, alg) ||
        error("SimpleAdaptiveTauLeaping can only be used with PureLeaping JumpProblem with a MassActionJump.")

    prob = jump_prob.prob
    _rng = resolve_rng(rng, seed)
    tspan = prob.tspan

    if dtmin === nothing
        dtmin = 1.0e-10 * one(typeof(tspan[2]))
    end

    maj = jump_prob.massaction_jump
    numjumps = get_num_majumps(maj)
    maj_rates = Vector{typeof(tspan[2])}(undef, numjumps)
    fill_scaled_rates!(maj_rates, maj, prob.p)
    rate = massaction_rate(maj, maj_rates, numjumps)
    u0 = copy(prob.u0)
    p = prob.p

    saveat_times, save_start, save_end, save_everystep =
        _process_saveat(saveat, tspan, save_start, save_end)

    # Initialize current state and saved history
    u_current = copy(u0)
    u_new = similar(u0)
    t_current = tspan[1]
    if save_start
        usave = [copy(u0)]
        tsave = [tspan[1]]
    else
        usave = typeof(u0)[]
        tsave = typeof(tspan[1])[]
    end
    numspecies = length(u0)
    rate_cache = zeros(float(eltype(u0)), numjumps)
    rate_effective = similar(rate_cache)
    rate_current = similar(rate_cache)
    counts = zero(rate_cache)
    du = similar(u0)
    t_end = tspan[2]

    rows = explicit_tau_stoichiometry(eltype(rate_cache), maj.net_stoch, numspecies, numjumps)
    # Extract reactant stoichiometry for hor and gi
    reactant_stoch = maj.reactant_stoch
    hor = compute_hor(reactant_stoch, numjumps)
    max_hor, max_stoich = precompute_reaction_conditions(
        reactant_stoch, hor, numspecies, numjumps
    )

    retcode = simple_adaptive_tau_leaping_loop!(
        prob, alg, u_current, u_new, t_current, t_end, p, _rng,
        rate, rows, hor, max_hor, max_stoich, numjumps, numspecies, alg.epsilon,
        dtmin, saveat_times, usave, tsave, du, counts, rate_cache, rate_effective,
        rate_current, maj, alg.implicit_alg, alg.eigenvalue_check,
        alg.stiffness_ratio_threshold, alg.implicit_epsilon_factor, save_end, save_everystep
    )

    sol = SciMLBase.build_solution(
        prob, alg, tsave, usave,
        calculate_error = false, retcode = retcode,
        interp = SciMLBase.ConstantInterpolation(tsave, usave)
    )
    return sol
end

"""
    EnsembleGPUKernel()
    EnsembleGPUKernel(backend)

Ensemble algorithm marker for GPU execution of tau-leaping ensemble simulations.

## Arguments

  - `backend`: Optional KernelAbstractions-compatible backend. `nothing` requests the
    default backend selected by the extension.

## Fields

  - `backend`: Backend object used by the GPU extension.
  - `cpu_offload`: Fraction of trajectories to offload to CPU execution.

## Random number generation

For multiple trajectories, kernel ensembles use backend-local RNGs and reject
explicit host `rng` and `rng_func` keywords. The `seed` solve keyword is supported
with the KernelAbstractions CPU backend and seeds Julia's task-local generator.
CPU-kernel replay with the same seed requires the same thread count, workload
(including trajectory count), CPU backend settings, and Julia and package
versions. Identical trajectories across thread counts are not guaranteed. These
conditions apply to CPU kernel execution; CPU ensemble algorithms that explicitly
assign RNGs to trajectories have their own RNG behavior.

Device backends reject `seed` with `ArgumentError`. Seed the device RNG through
the backend's API, such as `CUDA.seed!`, before calling `solve`.

With `trajectories = 1`, execution delegates to `EnsembleSerial()` on the CPU
and accepts its usual `rng`, `seed`, and ensemble `rng_func` keywords.

## Aliasing

Kernels always build device-owned state. For multiple trajectories, the removed
`alias_jump` keyword raises its migration error, and the `alias_jumps` keyword and any
`alias` value other than `nothing` raise an `ArgumentError`, whether passed to `solve` or
stored on the problem wrapped by the `JumpProblem`. Kernels never expose an integrator, so
`SSAStepper(; save_uprev = true)` also raises an `ArgumentError`. With
`trajectories = 1`, the serial solver's rules apply: `SSAStepper` supports `alias` and
`save_uprev`, while the tau-leaping solvers reject both alias keywords.

## Returns

  - A `SciMLBase.EnsembleAlgorithm` value for use as the ensemble algorithm argument to
    `solve`.

## Examples

```julia
using JumpProcesses

ensemble_alg = EnsembleGPUKernel()
```
"""
struct EnsembleGPUKernel{Backend} <: SciMLBase.EnsembleAlgorithm
    backend::Backend
    cpu_offload::Float64
end

function EnsembleGPUKernel(backend)
    EnsembleGPUKernel(backend, 0.0)
end

function EnsembleGPUKernel()
    EnsembleGPUKernel(nothing, 0.0)
end
