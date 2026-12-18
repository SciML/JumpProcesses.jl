
"""
    RateBounds(; lrate, urate, rateinterval = Inf)

Computed bounds on a jump's rate for a fixed state bracket `[ulow, uhigh]` at time `t`.

## Fields

$(FIELDS)

## Notes

  - The rates must satisfy `lrate <= rate(v, p, s) <= urate` for every `v` with `ulow .<= v .<= uhigh` and `s` in `[t, t + rateinterval]`.
  - At least one of `lrate` or `urate` must be given. An omitted bound defaults to the trivially valid one: `zero` below and `typemax` above.
  - For `ConstantRateJump`s, `rateinterval` is always `Inf`, as rates do not explicitly depend on `t`.

## Examples

Increasing rate in one species but decreasing in another:

```julia
rate(u, p, t) = p[1] * u[1] / (1 + u[2])
function bounds(ulow, uhigh, u, p, t)
    RateBounds(lrate = p[1] * ulow[1] / (1 + uhigh[2]),
        urate = p[1] * uhigh[1] / (1 + ulow[2]))
end
```

Extremas lying inside the bracket:

```julia
rate(u, p, t) = p[1] * u[1] * (p[2] - u[1])
function bounds(ulow, uhigh, u, p, t)
    L = p[1] * max(abs(p[2] - 2*ulow[1]), abs(p[2] - 2*uhigh[1]))
    δr = L * max(u[1] - ulow[1], uhigh[1] - u[1])
    r = rate(u, p, t)
    RateBounds(lrate = max(r - δr, zero(r)), urate = r + δr)
end
```

Rate that depends on time:

```julia
rate(u, p, t) = p[1] * u[1] * exp(-p[2] * t)
function bounds(ulow, uhigh, u, p, t)
    Δ = p[3]
    RateBounds(lrate = p[1] * ulow[1] * exp(-p[2] * (t + Δ)),
        urate = p[1] * uhigh[1] * exp(-p[2] * t),
        rateinterval = Δ)
end
```
"""
struct RateBounds{R, T}
    """
    Lower bound of the rate.
    """
    lrate::R
    """
    Upper bound of the rate.
    """
    urate::R
    """
    Time window over which the bounds hold.
    """
    rateinterval::T
end

function RateBounds(; lrate = nothing, urate = nothing, rateinterval = Inf)
    (lrate === nothing && urate === nothing) &&
        error("`RateBounds` requires at least one of `lrate` or `urate`.")
    l = lrate === nothing ? zero(urate) : lrate
    u = urate === nothing ? typemax(lrate) : urate
    RateBounds(promote(l, u)..., rateinterval)
end

"""
    RateBoundFunctions(; bounds, lrate, urate)

Rate bound functions stored on a jump.

Each function takes `(ulow, uhigh, u, p, t)` and returns a [`RateBounds`](@ref) over the state bracket `[ulow, uhigh]`. Most aggregators call `bounds`. `lrate` and `urate` are exposed only for aggregators that benefit from the separation.

## Fields

$(FIELDS)

## Notes

  - All fields are optional, but an aggregator errors at initialization if the form it consumes is missing.
"""
struct RateBoundFunctions{B, L, U}
    """
    Computes both bounds in a single call.
    """
    bounds::B
    """
    Computes the lower bound.
    """
    lrate::L
    """
    Computes the upper bound.
    """
    urate::U
end

function RateBoundFunctions(; bounds = nothing, lrate = nothing, urate = nothing)
    RateBoundFunctions(bounds, lrate, urate)
end

hasbounds(::Nothing) = false
hasbounds(::RateBoundFunctions{Nothing}) = false
hasbounds(::RateBoundFunctions) = true

haslrate(::Nothing) = false
haslrate(::RateBoundFunctions{B, Nothing}) where {B} = false
haslrate(::RateBoundFunctions) = true

hasurate(::Nothing) = false
hasurate(::RateBoundFunctions{B, L, Nothing}) where {B, L} = false
hasurate(::RateBoundFunctions) = true

"""
$(TYPEDEF)

Defines a jump process with a rate (i.e. hazard, intensity, or propensity) that
does not *explicitly* depend on time. More precisely, one where the rate
function is constant *between* the occurrence of jumps. For detailed examples
and usage information, see the

  - [Tutorial](https://docs.sciml.ai/JumpProcesses/stable/tutorials/discrete_stochastic_example/)

## Fields

$(FIELDS)

## Examples

Suppose `u[1]` gives the number of particles and `p[1]` the probability per time
each particle can decay away. A corresponding `ConstantRateJump` for this jump
process is

```julia
rate(u, p, t) = p[1]*u[1]
affect!(integrator) = integrator.u[1] -= 1
crj = ConstantRateJump(rate, affect!)
```

Notice, here that `rate` changes in time, but is constant between the occurrence
of jumps (when `u[1]` will decrease).

Rate bounds may be supplied separately, for use with bracketing aggregators such as `RSSA`:

```julia
rate(u, p, t) = p[1] * u[1] / (1 + u[2])
affect!(integrator) = integrator.u[1] -= 1
function bounds(ulow, uhigh, u, p, t)
    RateBounds(lrate = p[1]*ulow[1] / (1+uhigh[2]),
        urate = p[1]*uhigh[1] / (1+ulow[2]))
end
crj = ConstantRateJump(rate, affect!; bounds)
```

A jump that changes the state by a fixed amount may be defined by its net stoichiometry
instead of an `affect!`:

```julia
rate(u, p, t) = p[1] * u[1]
crj = ConstantRateJump(rate; net_stoch = [1 => -1, 2 => 1])
```

The indices of the species the rate depends on may be given with `ratedeps`, for use in
generating dependency graphs:

```julia
rate(u, p, t) = p[1] * u[1] / (1 + u[2])
crj = ConstantRateJump(rate, affect!; ratedeps = [1, 2])
```

## Notes

  - When rate bounds are not supplied, they are computed by evaluating the rate at `ulow`
    and `uhigh`. These bounds are only correct if the rate is monotonic with respect to
    state, i.e. increasing in all species or decreasing in all species.
  - `ConstantRateJump`s with a `net_stoch` must precede those with a custom `affect!`.
  - All `net_stoch`s of the `ConstantRateJump`s in a `JumpProblem` must have the same type.
  - Dependency graphs can only be generated when every `ConstantRateJump` has both a
    `net_stoch` and `ratedeps`.
"""
struct ConstantRateJump{F1, F2, B <: Union{Nothing, RateBoundFunctions},
    D <: Union{Nothing, Vector{<:Integer}}} <: AbstractJump
    """
    Function `rate(u,p,t)` that returns the jump's current rate.
    """
    rate::F1
    """
    Function `affect(integrator)` that updates the state for one occurrence of the jump.
    """
    affect!::F2
    """
    Optional `RateBoundFunctions` holding user supplied bracketing functions.
    """
    bounds::B
    """
    Optional vector of indices of the species the rate depends on, used to build
    dependency graphs. An empty vector means the rate does not depend on the state. All
    `ConstantRateJump`s in a `JumpProblem` must use the same vector type.
    """
    ratedeps::D
end

ConstantRateJump(rate, affect!, bounds) = ConstantRateJump(rate, affect!, bounds, nothing)

function ConstantRateJump(
        rate, affect!; bounds = nothing, lrate = nothing, urate = nothing,
        ratedeps = nothing)
    if bounds === nothing && lrate === nothing && urate === nothing
        ConstantRateJump(rate, affect!, nothing, ratedeps)
    elseif bounds isa RateBoundFunctions
        (lrate === nothing && urate === nothing) ||
            error("Pass either a `RateBoundFunctions` or individual `lrate`/`urate` functions, not both.")
        ConstantRateJump(rate, affect!, bounds, ratedeps)
    else
        ConstantRateJump(rate, affect!, RateBoundFunctions(bounds, lrate, urate), ratedeps)
    end
end

Base.@propagate_inbounds function apply_net_stoch!(u::AbstractArray, net_stoch)
    for (spec, change) in net_stoch
        u[spec] += change
    end
    nothing
end

function apply_net_stoch(u::SVector, net_stoch)
    for (spec, change) in net_stoch
        u = setindex(u, u[spec] + change, spec)
    end
    u
end

function apply_net_stoch(u::Number, net_stoch)
    for (spec, change) in net_stoch
        u = u[spec] + change
    end
    u
end

Base.@propagate_inbounds function apply_net_stoch!(
        integrator::SciMLBase.DEIntegrator, net_stoch)
    apply_net_stoch!(integrator, integrator.u, net_stoch)
end

function apply_net_stoch!(integrator::SciMLBase.DEIntegrator, u::Union{SVector, Number},
        net_stoch)
    integrator.u = apply_net_stoch(u, net_stoch)
    nothing
end

Base.@propagate_inbounds function apply_net_stoch!(
        ::SciMLBase.DEIntegrator, u, net_stoch)
    apply_net_stoch!(u, net_stoch)
end

struct StoichiometricAffect{S}
    net_stoch::S
end

(a::StoichiometricAffect)(integrator) = apply_net_stoch!(integrator, a.net_stoch)

function ConstantRateJump(rate; net_stoch, kwargs...)
    ConstantRateJump(rate, StoichiometricAffect(net_stoch); kwargs...)
end

get_net_stoch(c::ConstantRateJump) = get_net_stoch(c.affect!)
get_net_stoch(a::StoichiometricAffect) = a.net_stoch
get_net_stoch(_) = nothing

get_ratedeps(c::ConstantRateJump) = c.ratedeps

function hasdependencies(c::ConstantRateJump)
    get_ratedeps(c) !== nothing && get_net_stoch(c) !== nothing
end

function check_constant_rate_jumps(crjs, u0)
    crjs = collect(something(crjs, ()))
    custom_affect = [get_net_stoch(crj) === nothing for crj in crjs]
    first_custom = findfirst(custom_affect)
    misplaced = first_custom === nothing ? nothing :
                findnext(!, custom_affect, first_custom)
    misplaced === nothing || throw(ArgumentError("ConstantRateJump $misplaced has a \
        net_stoch but follows ConstantRateJump $first_custom, which has a custom affect!. \
        ConstantRateJumps with a net_stoch must come before those with a custom affect!."))
    ratedeps_types = unique(typeof.(filter(!isnothing, map(get_ratedeps, crjs))))
    length(ratedeps_types) <= 1 || throw(ArgumentError("The ratedeps of all \
        ConstantRateJumps must have the same type, got $ratedeps_types."))
    net_stoch_types = unique(typeof.(filter(!isnothing, map(get_net_stoch, crjs))))
    length(net_stoch_types) <= 1 || throw(ArgumentError("The net_stochs of all \
        ConstantRateJumps must have the same type, got $net_stoch_types."))
    check_species_indices(crjs, u0)
end

function check_species_indices(crjs, u0)
    for (i, crj) in enumerate(something(crjs, ()))
        net_stoch = something(get_net_stoch(crj), ())
        ratedeps = something(get_ratedeps(crj), ())
        (all(((spec, _),) -> is_species_index(spec, u0), net_stoch) &&
         all(spec -> is_species_index(spec, u0), ratedeps)) ||
            throw(ArgumentError("The species indices in the net_stoch and ratedeps of \
                ConstantRateJump $i must be integers in 1:$(num_variables(u0))."))
    end
    nothing
end

function is_species_index(spec, u0)
    spec isa Integer && !(spec isa Bool) && 1 <= spec <= num_variables(u0)
end

hasbounds(c::ConstantRateJump) = hasbounds(c.bounds)
haslrate(c::ConstantRateJump) = haslrate(c.bounds)
hasurate(c::ConstantRateJump) = hasurate(c.bounds)

check_jump_bounds(::ConstantRateJump{F1, F2, Nothing}, i, agg) where {F1, F2} = nothing
function check_jump_bounds(c::ConstantRateJump, i, agg)
    hasbounds(c) ||
        error("$(nameof(typeof(agg))) requires a joint rate bound. Pass `bounds` when constructing `ConstantRateJump` $i.")
    nothing
end

check_jump_lrate(::ConstantRateJump{F1, F2, Nothing}, i, agg) where {F1, F2} = nothing
function check_jump_lrate(c::ConstantRateJump, i, agg)
    haslrate(c) ||
        error("$(nameof(typeof(agg))) requires a lower rate bound. Pass `lrate` when constructing `ConstantRateJump` $i.")
    nothing
end

check_jump_urate(::ConstantRateJump{F1, F2, Nothing}, i, agg) where {F1, F2} = nothing
function check_jump_urate(c::ConstantRateJump, i, agg)
    hasurate(c) ||
        error("$(nameof(typeof(agg))) requires an upper rate bound. Pass `urate` when constructing `ConstantRateJump` $i.")
    nothing
end

@inline function cjump_brackets(c::ConstantRateJump, ulow, uhigh, u, p, t)
    b = c.bounds.bounds(ulow, uhigh, u, p, t)
    (b.lrate, b.urate)
end
# fallback assumes the rate is monotonic in the state; it would be cleaner to demand
# user-specified bounds for decreasing rates and only handle the increasing case by default
@inline function cjump_brackets(c::ConstantRateJump{F1, F2, Nothing},
        ulow, uhigh, u, p, t) where {F1, F2}
    rlow = c.rate(ulow, p, t)
    rhigh = c.rate(uhigh, p, t)
    rlow <= rhigh ? (rlow, rhigh) : (rhigh, rlow)
end

@inline lower_rate_bound(c::ConstantRateJump, ulow, uhigh, u, p, t) = c.bounds.lrate(
    ulow, uhigh, u, p, t).lrate
@inline lower_rate_bound(c::ConstantRateJump{F1, F2, Nothing}, ulow, uhigh, u, p,
    t) where {F1, F2} = min(c.rate(ulow, p, t), c.rate(uhigh, p, t))

@inline upper_rate_bound(c::ConstantRateJump, ulow, uhigh, u, p, t) = c.bounds.urate(
    ulow, uhigh, u, p, t).urate
@inline upper_rate_bound(c::ConstantRateJump{F1, F2, Nothing}, ulow, uhigh, u, p,
    t) where {F1, F2} = max(c.rate(ulow, p, t), c.rate(uhigh, p, t))

"""
$(TYPEDEF)

Defines a jump process with a rate (i.e. hazard, intensity, or propensity) that may
explicitly depend on time. More precisely, one where the rate function is allowed to change
*between* the occurrence of jumps. For detailed examples and usage information, see the

  - [Tutorial](https://docs.sciml.ai/JumpProcesses/stable/tutorials/discrete_stochastic_example/)

Note that two types of `VariableRateJump`s are currently supported, with different
performance characteritistics.

  - A general `VariableRateJump` or `VariableRateJump` will refer to one in which only `rate`
    and `affect` functions are specified.

      + These are the most general in what they can represent, but require the use of an
        `ODEProblem` or `SDEProblem` whose underlying timestepper handles their evolution in
        time (via the callback interface).
      + This is the least performant jump type in simulations.

  - Bounded `VariableRateJump`s require passing the keyword arguments `urate` and
    `rateinterval`, corresponding to functions `urate(u, p, t)` and `rateinterval(u, p, t)`,
    see below. These must calculate a time window over which the rate function is bounded by a
    constant. Note that it is ok if the rate bound would be violated within the time interval
    due to a change in `u` arising from another `ConstantRateJump`, `MassActionJump` or
    *bounded* `VariableRateJump` being executed, as the chosen aggregator will then handle
    recalculating the rate bound and interval. *However, if the bound could be violated within
    the time interval due to a change in `u` arising from continuous dynamics such as a
    coupled ODE, SDE, or a general `VariableRateJump`, bounds should not be given.* This
    ensures the jump is classified as a general `VariableRateJump` and properly handled. One
    can also optionally provide a lower bound function, `lrate(u, p, t)`, via the `lrate`
    keyword argument. This can lead to increased performance. The validity of the lower bound
    should hold under the same conditions and rate interval as `urate`.

      + Bounded `VariableRateJump`s can currently be used in the `Coevolve` aggregator, and
        can therefore be efficiently simulated in pure-jump `DiscreteProblem`s using the
        `SSAStepper` time-stepper.
      + These can be substantially more performant than general `VariableRateJump`s without
        the rate bound functions.

Reemphasizing, the additional user provided functions leveraged by bounded
`VariableRateJumps`, `urate(u, p, t)`, `rateinterval(u, p, t)`, and the optional `lrate(u, p, t)` require that

  - For `s` in `[t, t + rateinterval(u, p, t)]`, we have that `lrate(u, p, t) <= rate(u, p, s) <= urate(u, p, t)`.
  - `rateinterval(u, p, t)` is positive, with `t + rateinterval(u, p, t) > t`, at every time
    `t` before the end time `T` of the time span. It may reach zero at `T`, as `T - t` does.
    A zero-length interval before then is invalid and can make the solve loop forever.
  - It is ok if these bounds would be violated during the time window due to another
    `ConstantRateJump`, `MassActionJump` or bounded `VariableRateJump` occurring. However,
    they must remain valid if `u` changes for any other reason (for example, due to
    continuous dynamics like ODEs, SDEs, or general `VariableRateJump`s).

## Fields

$(FIELDS)

## Examples

Suppose `u[1]` gives the number of particles and `t*p[1]` the probability per time each
particle can decay away. A corresponding `VariableRateJump` for this jump process is

```julia
rate(u, p, t) = t*p[1]*u[1]
affect!(integrator) = integrator.u[1] -= 1
vrj = VariableRateJump(rate, affect!)
```

To define a bounded `VariableRateJump` that can be used with supporting aggregators such as
`Coevolve`, we must define bounds and a rate interval:

```julia
rateinterval(u, p, t) = (1 / p[1]) * 2
rate(u, p, t) = t * p[1] * u[1]
lrate(u, p, t) = rate(u, p, t)
urate(u, p, t) = rate(u, p, t + rateinterval(u, p, t))
affect!(integrator) = integrator.u[1] -= 1
vrj = VariableRateJump(rate, affect!; lrate = lrate, urate = urate,
    rateinterval = rateinterval)
```

## Notes

  - When using an aggregator that supports bounded `VariableRateJump`s, `DiscreteProblem` can
    be used. Otherwise, `ODEProblem` or `SDEProblem` must be used.
  - **When not using aggregators that support bounded `VariableRateJump`s, or when there are
    general `VariableRateJump`s, `integrator`s store an effective state type that wraps the
    main state vector.** See [`ExtendedJumpArray`](@ref) for details on using this object. In
    this case all `ConstantRateJump`, `VariableRateJump` and callback `affect!` functions
    receive an integrator with `integrator.u` an [`ExtendedJumpArray`](@ref).
  - Salis H., Kaznessis Y.,  Accurate hybrid stochastic simulation of a system of coupled
    chemical or biochemical reactions, Journal of Chemical Physics, 122 (5),
    DOI:10.1063/1.1835951 is used for calculating jump times with `VariableRateJump`s within
    ODE/SDE integrators.
"""
struct VariableRateJump{R, F, R2, R3, R4, I, T, T2} <: AbstractJump
    """
    Function `rate(u,p,t)` that returns the jump's current rate given state
    `u`, parameters `p` and time `t`.
    """
    rate::R
    """
    Function `affect!(integrator)` that updates the state for one occurrence
    of the jump given `integrator`.
    """
    affect!::F
    """
    Optional function `lrate(u, p, t)` that computes a lower bound on the rate in the
    interval `t` to `t + rateinterval(u, p, t)` at time `t` given state `u` and parameters
    `p`. This bound must rigorously hold during the time interval as long as another
    `ConstantRateJump`, `MassActionJump`, or *bounded* `VariableRateJump` has not been
    sampled. When using aggregators that support bounded `VariableRateJump`s, currently only
    `Coevolve`, providing a lower-bound can lead to improved performance.
    """
    lrate::R2
    """
    Optional function `urate(u, p, t)` for general `VariableRateJump`s, but is required
    to define a bounded `VariableRateJump`, which can be used with supporting aggregators,
    currently only `Coevolve`, and offers improved computational performance. Computes an
    upper bound for the rate in the interval `t` to `t + rateinterval(u, p, t)` at time `t`
    given state `u` and parameters `p`. This bound must rigorously hold during the time
    interval as long as another `ConstantRateJump`, `MassActionJump`, or *bounded*
    `VariableRateJump` has not been sampled.
    """
    urate::R3
    """
    Optional function `rateinterval(u, p, t)` for general `VariableRateJump`s, but is
    required to define a bounded `VariableRateJump`, which can be used with supporting
    aggregators, currently only `Coevolve`, and offers improved computational performance.
    Computes the time interval from time `t` over which the `urate` and `lrate` bounds will
    hold, `t` to `t + rateinterval(u, p, t)`, given state `u` and parameters `p`. This bound
    must rigorously hold during the time interval as long as another `ConstantRateJump`,
    `MassActionJump`, or *bounded* `VariableRateJump` has not been sampled. The interval
    must be positive at every time before the end of the time span; a zero-length interval
    is invalid.
    """
    rateinterval::R4
    idxs::I
    rootfind::Bool
    interp_points::Int
    save_positions::Tuple{Bool, Bool}
    abstol::T
    reltol::T2
end

isbounded(::VariableRateJump) = true
isbounded(::VariableRateJump{R, F, R2, Nothing}) where {R, F, R2} = false
haslrate(::VariableRateJump) = true
haslrate(::VariableRateJump{R, F, Nothing}) where {R, F} = false
nullrate(u, p, t::T) where {T <: Number} = zero(T)

"""
```
function VariableRateJump(rate, affect!; lrate = nothing, urate = nothing,
                                         rateinterval = nothing, rootfind = true,
                                         idxs = nothing,
                                         save_positions = (false, true),
                                         interp_points = 10,
                                         abstol = 1e-12, reltol = 0)
```
"""
function VariableRateJump(rate, affect!;
        lrate = nothing, urate = nothing,
        rateinterval = nothing, rootfind = true,
        idxs = nothing,
        save_positions = (false, true),
        interp_points = 10,
        abstol = 1e-12, reltol = 0)
    if !(urate !== nothing && rateinterval !== nothing) &&
       !(urate === nothing && rateinterval === nothing)
        error("`urate` and `rateinterval` must both be `nothing`, or must both be defined.")
    end

    if lrate !== nothing
        (urate !== nothing) ||
            error("If a lower bound rate, `lrate`, is given than an upper bound rate, `urate`, and rate interval, `rateinterval`, must also be provided.")
    end

    VariableRateJump(rate, affect!, lrate, urate, rateinterval, idxs, rootfind,
        interp_points, save_positions, abstol, reltol)
end

"""
$(TYPEDEF)

Representation for encoding rates and multiple simultaneous jumps for use in τ-leaping type
methods.

### Constructors

  - `RegularJump(rate, c, numjumps; mark_dist = nothing)`

## Fields

$(FIELDS)

## Examples

```julia
function rate!(out, u, p, t)
    out[1] = (0.1 / 1000.0) * u[1] * u[2]
    out[2] = 0.01u[2]
    nothing
end

const dc = zeros(3,2)
function c(du, u, p, t, counts, mark)
    mul!(du, dc, counts)
    nothing
end

rj = RegularJump(rate!, c, 2)

## Notes
- `mark_dist` is not currently used or supported in τ-leaping methods.
```
"""
struct RegularJump{iip, R, C, MD}
    """
    Function `rate!(rate_vals, u, p, t)` that returns the current rates, i.e.
    intensities or propensities, for all possible jumps in `rate_vals`.
    """
    rate::R
    """
    Function `c(du, u, p, t, counts, mark)` that executes the `i`th jump `counts[i]` times,
    saving the output in `du[i]`.
    """
    c::C
    """
    Number of jumps in the system.
    """
    numjumps::Int
    """
    A distribution for marks. Not currently used or supported.
    """
    mark_dist::MD
    function RegularJump{iip}(rate, c, numjumps::Int; mark_dist = nothing) where {iip}
        new{iip, typeof(rate), typeof(c), typeof(mark_dist)}(rate, c, numjumps, mark_dist)
    end
end

DiffEqBase.isinplace(::RegularJump{iip, R, C, MD}) where {iip, R, C, MD} = iip

function RegularJump(rate, c, numjumps::Int; kwargs...)
    RegularJump{DiffEqBase.isinplace(rate, 4)}(rate, c, numjumps; kwargs...)
end

# deprecate old call
function RegularJump(rate, c, dc::AbstractMatrix; constant_c = false, mark_dist = nothing)
    @warn("The RegularJump interface has changed to be matrix-free. See the documentation for more details.")
    function _c(du, u, p, t, counts, mark)
        c(dc, u, p, t, mark)
        mul!(du, dc, counts)
    end
    RegularJump{true}(rate, _c, size(dc, 2); mark_dist = mark_dist)
end

"""
$(TYPEDEF)

Optimized representation for `ConstantRateJump`s that can be represented in mass
action form, offering improved performance within jump algorithms compared to
`ConstantRateJump`. For detailed examples and usage information, see the

  - [Main
    Docs](https://docs.sciml.ai/JumpProcesses/stable/jump_types/#Defining-a-Mass-Action-Jump)
  - [Tutorial](https://docs.sciml.ai/JumpProcesses/stable/tutorials/discrete_stochastic_example/)

### Constructors

  - `MassActionJump(reactant_stoich, net_stoich; scale_rates = true, param_idxs = nothing)`

Here `reactant_stoich` denotes the reactant stoichiometry for each reaction and
`net_stoich` the net stoichiometry for each reaction.

## Fields

$(FIELDS)

## Keyword Arguments

  - `scale_rates = true`, whether to rescale the reaction rate constants according
    to the stoichiometry.
  - `nocopy = false`, whether the `MassActionJump` can alias the `scaled_rates` and
    `reactant_stoch` from the input. Note, if `scale_rates=true` this will
    potentially modify both of these.
  - `param_idxs = nothing`, indexes in the parameter vector, `JumpProblem.prob.p`,
    that correspond to each reaction's rate; a scalar index is accepted for one reaction.
  - `param_mapper = nothing`, an alternative to `param_idxs`: a callable
    `(dest, maj, params)` that fills the final scaled working rates in `dest` and
    returns `nothing`. It must not mutate the definition or input parameters.
  - `rescale_rates_on_update = scale_rates`, the scaling policy used by the built-in
    parameter mapper. Custom mappers implement their own scaling and should honor
    this policy when mapping unscaled coefficients; pre-scaled output must not be
    scaled again.

See the tutorial and main docs for details.

## Examples

An SIR model with `S + I --> 2I` at rate β as the first reaction and `I --> R`
at rate ν as the second reaction can be encoded by

```julia
p = (β = 1e-4, ν = 0.01)
u0 = [999, 1, 0]       # (S,I,R)
tspan = (0.0, 250.0)
rateidxs = [1, 2]           # i.e. [β,ν]
reactant_stoich = [
    [1 => 1, 2 => 1],         # 1*S and 1*I
    [2 => 1]                  # 1*I
]
net_stoich = [
    [1 => -1, 2 => 1],        # -1*S and 1*I
    [2 => -1, 3 => 1]         # -1*I and 1*R
]
maj = MassActionJump(reactant_stoich, net_stoich; param_idxs = rateidxs)
prob = DiscreteProblem(u0, tspan, p)
jprob = JumpProblem(prob, Direct(), maj)
```

## Notes

  - By default, fixed reaction rates are rescaled when constructing the `MassActionJump`;
    the built-in parameter mapper rescales rates when filling each solver's working
    buffer at initialization/reset, as explained in the [main
    docs](https://docs.sciml.ai/JumpProcesses/stable/jump_types/#Defining-a-Mass-Action-Jump).
    Disable this with the kwarg `scale_rates=false`.
  - Also see the [main
    docs](https://docs.sciml.ai/JumpProcesses/stable/jump_types/#Defining-a-Mass-Action-Jump)
    for how to specify reactions with no products or no reactants.
  - For non-spatial problems the state `u` must be a `Vector` or an `SVector` of integers
    or floats; scalar and other states are not supported. Spatial problems, built by
    passing `hopping_constants` and a `spatial_system` to `JumpProblem`, use a species ×
    sites `Matrix{Int}`. `NSM` and `DirectCRDirect` keep the matrix, while other
    aggregators flatten it into a `Vector`. See the [supported state
    types](https://docs.sciml.ai/JumpProcesses/stable/jump_solve/#ssa_state_types).
"""
struct MassActionJump{T, S, U, V} <: AbstractMassActionJump
    """
    The stored (scaled) fixed reaction rate constants, or `nothing` for a
    parameter-mapped definition. Numeric working rates live in solver/aggregator
    buffers and are refreshed at initialization/reset. Stored definition arrays
    can be shared across remade problems; do not mutate them during concurrent
    solves. Prefer parameter indices or a custom mapper for rates that change.
    """
    scaled_rates::T
    """
    The reactant stoichiometry vectors.
    """
    reactant_stoch::S
    """
    The net stoichiometry vectors.
    """
    net_stoch::U
    """
    Parameter mapping functor to identify reaction rate constants with parameters in `p` vectors.
    """
    param_mapper::V
    """
    Whether the built-in mapper callable should apply stoichiometric scaling to rates.
    """
    rescale_rates_on_update::Bool

    function MassActionJump{T, S, U, V}(rates::T, rs_in::S, ns::U, pmapper::V,
            scale_rates::Bool, useiszero::Bool,
            nocopy::Bool,
            rescale_rates_on_update::Bool = scale_rates) where {
            T <: AbstractVector, S, U, V}
        sr = nocopy ? rates : copy(rates)
        rs = nocopy ? rs_in : copy(rs_in)
        for i in eachindex(rs)
            if useiszero && (length(rs[i]) == 1) && iszero(rs[i][1][1])
                rs[i] = typeof(rs[i])()
            end
        end

        if scale_rates && !isempty(sr)
            scalerates!(sr, rs)
        end
        new(sr, rs, ns, pmapper, rescale_rates_on_update)
    end
    function MassActionJump{Nothing, Vector{S},
            Vector{U}, V}(::Nothing, rs_in::Vector{S},
            ns::Vector{U}, pmapper::V,
            scale_rates::Bool,
            useiszero::Bool,
            nocopy::Bool,
            rescale_rates_on_update::Bool = scale_rates) where {S <: AbstractVector,
            U <: AbstractVector, V}
        rs = nocopy ? rs_in : copy(rs_in)
        for i in eachindex(rs)
            if useiszero && (length(rs[i]) == 1) && iszero(rs[i][1][1])
                rs[i] = typeof(rs[i])()
            end
        end
        new(nothing, rs, ns, pmapper, rescale_rates_on_update)
    end
    function MassActionJump{T, S, U, V}(rate::T, rs_in::S, ns::U, pmapper::V,
            scale_rates::Bool, useiszero::Bool,
            nocopy::Bool,
            rescale_rates_on_update::Bool = scale_rates) where {T <: Number, S, U, V}
        rs = rs_in
        if useiszero && (length(rs) == 1) && iszero(rs[1][1])
            rs = typeof(rs)()
        end
        sr = scale_rates ? scalerate(rate, rs) : rate
        new(sr, rs, ns, pmapper, rescale_rates_on_update)
    end
    function MassActionJump{Nothing, S, U, V}(::Nothing, rs_in::S, ns::U, pmapper::V,
            scale_rates::Bool, useiszero::Bool,
            nocopy::Bool,
            rescale_rates_on_update::Bool = scale_rates) where {S, U, V}
        rs = rs_in
        if useiszero && (length(rs) == 1) && iszero(rs[1][1])
            rs = typeof(rs)()
        end
        new(nothing, rs, ns, pmapper, rescale_rates_on_update)
    end
end
function MassActionJump(usr::T, rs::S, ns::U, pmapper::V; scale_rates = true,
        useiszero = true, nocopy = false,
        rescale_rates_on_update = scale_rates) where {T, S, U, V}
    MassActionJump{T, S, U, V}(usr, rs, ns, pmapper, scale_rates, useiszero, nocopy,
        rescale_rates_on_update)
end
function MassActionJump(usr::T, rs, ns; scale_rates = true, useiszero = true,
        nocopy = false, rescale_rates_on_update = scale_rates) where {T <: AbstractVector}
    MassActionJump(usr, rs, ns, nothing; scale_rates, useiszero, nocopy,
        rescale_rates_on_update)
end
function MassActionJump(usr::T, rs, ns; scale_rates = true, useiszero = true,
        nocopy = false, rescale_rates_on_update = scale_rates) where {T <: Number}
    MassActionJump(usr, rs, ns, nothing; scale_rates, useiszero, nocopy,
        rescale_rates_on_update)
end

# with parameter indices or mapping, multiple jump case
function MassActionJump(rs, ns; param_idxs = nothing, param_mapper = nothing,
        scale_rates = true, useiszero = true, nocopy = false,
        rescale_rates_on_update = scale_rates)
    if param_mapper === nothing
        (param_idxs === nothing) &&
            error("If no parameter indices are given via param_idxs, an explicit parameter mapping must be passed in via param_mapper.")
        pmapper = MassActionJumpParamMapper(param_idxs isa Integer ? [param_idxs] :
                                            param_idxs)
    else
        (param_idxs !== nothing) &&
            error("Only one of param_idxs and param_mapper should be passed.")
        pmapper = param_mapper
    end

    MassActionJump(nothing, nocopy ? rs : copy(rs), ns, pmapper; scale_rates, useiszero,
        nocopy = true, rescale_rates_on_update)
end

using_params(maj::MassActionJump{T, S, U, Nothing}) where {T, S, U} = false
using_params(maj::MassActionJump) = true
using_params(maj::Nothing) = false
"""
    get_num_majumps(jumps) -> Int

Return the number of mass-action jumps represented by a jump container.

## Arguments

  - `jumps`: A [`MassActionJump`](@ref), [`SpatialMassActionJump`](@ref),
    [`JumpSet`](@ref), or `nothing`.

## Returns

  - The number of mass-action reaction channels. `nothing` returns `0`.

## Examples

```julia
using JumpProcesses

maj = MassActionJump([1.0], [[1 => 1]], [[1 => -1]])
get_num_majumps(maj) == 1
get_num_majumps(nothing) == 0
```
"""
@inline get_num_majumps(maj::MassActionJump) = length(maj.net_stoch)
@inline get_num_majumps(maj::Nothing) = 0

"""
    MassActionJumpParamMapper{U}

Default parameter mapper for parameterized `MassActionJump`s (those constructed
with `param_idxs` instead of explicit `scaled_rates`). Stores the indices into
the parameter vector `p` that correspond to each reaction's rate constant.

Implements the in-place mapper callable API:

    (mapper)(dest::AbstractVector, maj::MassActionJump, params)

which is called by [`fill_scaled_rates!`](@ref) during aggregator initialization
and reinitialization to populate the working rate vector from parameters.

`dest` must contain the final scaled coefficients for each reaction. The
built-in mapper extracts parameter values and applies stoichiometric scaling
via `scalerates!` when `maj.rescale_rates_on_update` is `true`.

Custom mappers (e.g. ModelingToolkitBase's `JumpSysMajParamMapper`) should
implement this 3-arg callable to support parameterized `MassActionJump`s.
They own their scaling policy: `fill_scaled_rates!` does not scale their output
again. A mapper producing pre-scaled coefficients should use `scale_rates = false`
and avoid applying the stoichiometric factors a second time.
"""
struct MassActionJumpParamMapper{U}
    param_idxs::U
end

function (mapper::MassActionJumpParamMapper{U})(dest::AbstractVector,
        maj::MassActionJump, params) where {U <: AbstractArray}
    @inbounds for i in eachindex(dest)
        dest[i] = params[mapper.param_idxs[i]]
    end
    maj.rescale_rates_on_update && scalerates!(dest, maj.reactant_stoch)
    nothing
end

function to_collection(ratemap::MassActionJumpParamMapper)
    MassActionJumpParamMapper(copy(ratemap.param_idxs))
end

function Base.merge!(pmap1::MassActionJumpParamMapper{U},
        pmap2::MassActionJumpParamMapper{U}) where {U <: AbstractVector}
    append!(pmap1.param_idxs, pmap2.param_idxs)
end

"""
    fill_scaled_rates!(dest::AbstractVector, maj::MassActionJump, params)

Fill `dest` with the current scaled rates for the mass action jump. Dispatches on the
`scaled_rates` type parameter of `maj`:

  - `T = Nothing` (parameterized MAJ): delegates to `maj.param_mapper(dest, maj, params)`.
  - `T <: AbstractVector` (non-parameterized MAJ): copies `maj.scaled_rates` into `dest`.
"""
function fill_scaled_rates!(dest::AbstractVector, maj::MassActionJump{Nothing}, params)
    maj.param_mapper(dest, maj, params)
    nothing
end

function fill_scaled_rates!(dest::AbstractVector, maj::MassActionJump{T},
        params) where {T <: AbstractVector}
    dest .= maj.scaled_rates
    nothing
end

fill_scaled_rates!(dest, maj::Nothing, params) = nothing

"""
$(TYPEDEF)

Defines a collection of jumps that should collectively be included in a simulation.

## Fields

$(FIELDS)

## Examples

Here we construct two jumps, store them in a `JumpSet`, and then simulate the resulting
process.

```julia
using JumpProcesses, OrdinaryDiffEq

rate1(u, p, t) = p[1]
affect1!(integrator) = (integrator.u[1] += 1)
crj = ConstantRateJump(rate1, affect1!)

rate2(u, p, t) = (t/(1+t))*p[2]*u[1]
affect2!(integrator) = (integrator.u[1] -= 1)
vrj = VariableRateJump(rate2, affect2!)

jset = JumpSet(crj, vrj)

f!(du, u, p, t) = (du .= 0)
u0 = [0.0]
p = (20.0, 2.0)
tspan = (0.0, 200.0)
oprob = ODEProblem(f!, u0, tspan, p)
jprob = JumpProblem(oprob, Direct(), jset)
sol = solve(jprob, Tsit5())
```
"""
struct JumpSet{T1, T2, T3, T4} <: AbstractJump
    """
    Collection of [`VariableRateJump`](@ref)s
    """
    variable_jumps::T1
    """
    Collection of [`ConstantRateJump`](@ref)s
    """
    constant_jumps::T2
    """
    Collection of [`RegularJump`](@ref)s
    """
    regular_jump::T3
    """
    Collection of [`MassActionJump`](@ref)s
    """
    massaction_jump::T4
end
function JumpSet(vj, cj, rj, maj::MassActionJump{S, T, U, V}) where {S <: Number, T, U, V}
    JumpSet(vj, cj, rj, check_majump_type(maj))
end
function JumpSet(vj::AbstractJump, cj::AbstractJump, rj::AbstractJump,
        maj::MassActionJump{S, T, U, V}) where {S <: Number, T, U, V}
    JumpSet(vj, cj, rj, check_majump_type(maj))
end
function JumpSet(vj, cj, rj,
        maj::MassActionJump{Nothing, T, U, V}) where {
        T <: AbstractArray{<:Pair}, U <: AbstractArray{<:Pair}, V}
    JumpSet(vj, cj, rj, check_majump_type(maj))
end
function JumpSet(vj::AbstractJump, cj::AbstractJump, rj::AbstractJump,
        maj::MassActionJump{Nothing, T, U, V}) where {
        T <: AbstractArray{<:Pair}, U <: AbstractArray{<:Pair}, V}
    JumpSet(vj, cj, rj, check_majump_type(maj))
end

JumpSet(jump::ConstantRateJump) = JumpSet((), (jump,), nothing, nothing)
JumpSet(jump::VariableRateJump) = JumpSet((jump,), (), nothing, nothing)
JumpSet(jump::RegularJump) = JumpSet((), (), jump, nothing)
JumpSet(jump::AbstractMassActionJump) = JumpSet((), (), nothing, jump)
function JumpSet(; variable_jumps = (), constant_jumps = (),
        regular_jumps = nothing, massaction_jumps = nothing)
    JumpSet(variable_jumps, constant_jumps, regular_jumps, massaction_jumps)
end
JumpSet(jb::Nothing) = JumpSet()

# For Varargs, use recursion to make it type-stable
function JumpSet(jumps::AbstractJump...)
    JumpSet(split_jumps((), (), nothing, nothing, jumps...)...)
end

# handle vector of mass action jumps
function JumpSet(vjs, cjs, rj, majv::Vector{T}) where {T <: MassActionJump}
    if isempty(majv)
        error("JumpSets do not accept empty mass action jump collections; use \"nothing\" instead.")
    end

    if any(m -> using_params(m) && !(m.param_mapper isa MassActionJumpParamMapper), majv)
        error("Cannot merge MassActionJumps backed by custom parameter mappers. " *
              "Construct a single MassActionJump with all reactions instead.")
    end

    sr_val = majv[1].rescale_rates_on_update
    if !all(m -> m.rescale_rates_on_update == sr_val, majv)
        error("Cannot merge MassActionJumps with different rescale_rates_on_update settings.")
    end
    maj = setup_majump_to_merge(majv[1].scaled_rates, majv[1].reactant_stoch,
        majv[1].net_stoch, majv[1].param_mapper, sr_val)
    for i in 2:length(majv)
        massaction_jump_combine(maj, majv[i])
    end

    JumpSet(vjs, cjs, rj, maj)
end

@inline get_num_majumps(jset::JumpSet) = get_num_majumps(jset.massaction_jump)
@inline num_majumps(jset::JumpSet) = get_num_majumps(jset)

@inline function num_crjs(jset::JumpSet)
    (jset.constant_jumps !== nothing) ? length(jset.constant_jumps) : 0
end

@inline function num_vrjs(jset::JumpSet)
    (jset.variable_jumps !== nothing) ? length(jset.variable_jumps) : 0
end

@inline function num_bndvrjs(jset::JumpSet)
    (jset.variable_jumps !== nothing) ? count(isbounded, jset.variable_jumps) : 0
end

@inline function num_continvrjs(jset::JumpSet)
    (jset.variable_jumps !== nothing) ? count(!isbounded, jset.variable_jumps) : 0
end

num_jumps(jset::JumpSet) = num_majumps(jset) + num_crjs(jset) + num_vrjs(jset)
num_discretejumps(jset::JumpSet) = num_majumps(jset) + num_crjs(jset) + num_bndvrjs(jset)
num_cdiscretejumps(jset::JumpSet) = num_majumps(jset) + num_crjs(jset)

@inline split_jumps(vj, cj, rj, maj) = vj, cj, rj, maj
@inline function split_jumps(vj, cj, rj, maj, v::VariableRateJump, args...)
    split_jumps((vj..., v), cj, rj, maj, args...)
end
@inline function split_jumps(vj, cj, rj, maj, c::ConstantRateJump, args...)
    split_jumps(vj, (cj..., c), rj, maj, args...)
end
@inline function split_jumps(vj, cj, rj, maj, c::RegularJump, args...)
    split_jumps(vj, cj, regular_jump_combine(rj, c), maj, args...)
end
@inline function split_jumps(vj, cj, rj, maj, c::MassActionJump, args...)
    split_jumps(vj, cj, rj, massaction_jump_combine(maj, c), args...)
end
@inline function split_jumps(vj, cj, rj, maj, j::JumpSet, args...)
    split_jumps((vj..., j.variable_jumps...),
        (cj..., j.constant_jumps...),
        regular_jump_combine(rj, j.regular_jump),
        massaction_jump_combine(maj, j.massaction_jump), args...)
end

regular_jump_combine(rj1::RegularJump, rj2::Nothing) = rj1
regular_jump_combine(rj1::Nothing, rj2::RegularJump) = rj2
regular_jump_combine(rj1::Nothing, rj2::Nothing) = rj1
function regular_jump_combine(rj1::RegularJump, rj2::RegularJump)
    error("Only one regular jump is allowed in a JumpSet")
end

# functionality to merge two mass action jumps together
function check_majump_type(maj::MassActionJump{S, T, U, V}) where {S <: Number, T, U, V}
    setup_majump_to_merge(maj.scaled_rates, maj.reactant_stoch, maj.net_stoch,
        maj.param_mapper, maj.rescale_rates_on_update)
end
function check_majump_type(maj::MassActionJump{Nothing, T, U, V}) where {T, U, V}
    setup_majump_to_merge(maj.scaled_rates, maj.reactant_stoch, maj.net_stoch,
        maj.param_mapper, maj.rescale_rates_on_update)
end

# if given containers of rates and stoichiometry directly create a jump
# copy arrays since majump_merge! will mutate them in-place
function setup_majump_to_merge(
        sr::T, rs::AbstractVector{S}, ns::AbstractVector{U}, pmapper,
        rescale_rates_on_update::Bool) where {T <: AbstractVector, S <: AbstractArray,
        U <: AbstractArray}
    MassActionJump(copy(sr), copy(rs), copy(ns), pmapper;
        scale_rates = false, nocopy = true, rescale_rates_on_update)
end

# if just given the data for one jump (and not in a container) wrap in a vector
function setup_majump_to_merge(sr::S, rs::T, ns::U, pmapper,
        rescale_rates_on_update::Bool) where {S <: Number, T <: AbstractArray,
        U <: AbstractArray}
    MassActionJump([sr], [rs], [ns],
        (pmapper === nothing) ? pmapper : to_collection(pmapper);
        scale_rates = false, rescale_rates_on_update)
end

# if no rate field setup yet — collection case (rs is already Vector{<:AbstractArray})
# copy arrays and mapper since majump_merge! will mutate them in-place
function setup_majump_to_merge(::Nothing, rs::AbstractVector{S}, ns::AbstractVector{U},
        pmapper,
        rescale_rates_on_update::Bool) where {S <: AbstractArray, U <: AbstractArray}
    pm = (pmapper === nothing) ? nothing : deepcopy(pmapper)
    MassActionJump(nothing, copy(rs), copy(ns), pm;
        scale_rates = false, nocopy = true, rescale_rates_on_update)
end

# if no rate field setup yet — single reaction case (wrap in a vector)
function setup_majump_to_merge(::Nothing, rs::T, ns::U, pmapper,
        rescale_rates_on_update::Bool) where {T <: AbstractArray, U <: AbstractArray}
    MassActionJump(nothing, [rs], [ns],
        (pmapper === nothing) ? pmapper : to_collection(pmapper);
        scale_rates = false, rescale_rates_on_update)
end

# when given a collection of reactions to add to maj
function majump_merge!(maj::MassActionJump{U, <:AbstractVector{V}, <:AbstractVector{W}, X},
        sr::U, rs::AbstractVector{V}, ns::AbstractVector{W},
        param_mapper) where {U <: Union{AbstractVector, Nothing},
        V <: AbstractVector, W <: AbstractVector, X}
    (U <: AbstractVector) && append!(maj.scaled_rates, sr)
    append!(maj.reactant_stoch, rs)
    append!(maj.net_stoch, ns)
    if maj.param_mapper === nothing
        (param_mapper === nothing) ||
            error("Error, trying to merge a MassActionJump with a parameter mapping to one without a parameter mapping.")
    else
        merge!(maj.param_mapper, param_mapper)
    end
    maj
end

# when given a single jump's worth of data to add to maj
function majump_merge!(maj::MassActionJump{U, V, W, X}, sr::T, rs::S1, ns::S2,
        param_mapper) where {T <: Union{Number, Nothing},
        S1 <: AbstractArray, S2 <: AbstractArray,
        U <: Union{AbstractVector{T}, Nothing},
        V <: AbstractVector{S1},
        W <: AbstractVector{S2}, X}
    (T <: Number) && push!(maj.scaled_rates, sr)
    push!(maj.reactant_stoch, rs)
    push!(maj.net_stoch, ns)
    if maj.param_mapper === nothing
        (param_mapper === nothing) ||
            error("Error, trying to merge a MassActionJump with a parameter mapping to one without a parameter mapping.")
    else
        merge!(maj.param_mapper, param_mapper)
    end

    maj
end

# when maj only stores a single jump's worth of data (and not in a collection)
# create a new jump with the merged data stored in vectors
function majump_merge!(maj::MassActionJump{T, S, U, V}, sr::T, rs::S, ns::U,
        param_mapper::V) where {T <: Union{Number, Nothing},
        S <: AbstractArray{<:Pair},
        U <: AbstractArray{<:Pair}, V}
    rates = (T <: Nothing) ? nothing : [maj.scaled_rates, sr]
    if maj.param_mapper === nothing
        (param_mapper === nothing) ||
            error("Error, trying to merge a MassActionJump with a parameter mapping to one without a parameter mapping.")
        return MassActionJump(rates, [maj.reactant_stoch, rs], [maj.net_stoch, ns],
            param_mapper; scale_rates = false,
            rescale_rates_on_update = maj.rescale_rates_on_update)
    else
        return MassActionJump(rates, [maj.reactant_stoch, rs], [maj.net_stoch, ns],
            merge(maj.param_mapper, param_mapper); scale_rates = false,
            rescale_rates_on_update = maj.rescale_rates_on_update)
    end
end

massaction_jump_combine(maj1::MassActionJump, maj2::Nothing) = maj1
massaction_jump_combine(maj1::Nothing, maj2::Nothing) = maj1
# copy the MAJ so it is safe to mutate during subsequent merges
function massaction_jump_combine(maj1::Nothing, maj2::MassActionJump)
    setup_majump_to_merge(maj2.scaled_rates, maj2.reactant_stoch, maj2.net_stoch,
        maj2.param_mapper, maj2.rescale_rates_on_update)
end
function uses_custom_mapper(maj)
    using_params(maj) && !(maj.param_mapper isa MassActionJumpParamMapper)
end

function massaction_jump_combine(maj1::MassActionJump, maj2::MassActionJump)
    # Check the two jumps separately: looping over a tuple of differently typed jumps
    # allocates on every merge.
    (uses_custom_mapper(maj1) || uses_custom_mapper(maj2)) &&
        error("Cannot merge MassActionJumps backed by custom parameter mappers. " *
              "Construct a single MassActionJump with all reactions instead.")
    (using_params(maj1) == using_params(maj2)) ||
        error("Cannot merge a MassActionJump that has fixed rates with one that has a " *
              "parameter mapping (`param_idxs` or `param_mapper`). Give every jump " *
              "fixed rates, or every jump a parameter mapping.")
    (maj1.rescale_rates_on_update == maj2.rescale_rates_on_update) ||
        error("Cannot merge MassActionJumps with different rescale_rates_on_update settings.")
    majump_merge!(maj1, maj2.scaled_rates, maj2.reactant_stoch, maj2.net_stoch,
        maj2.param_mapper)
end

##### helper methods for unpacking rates and affects! from constant jumps #####
function get_jump_info_tuples(jumps)
    if (jumps !== nothing) && !isempty(jumps)
        rates = ((c.rate for c in jumps)...,)
        affects! = ((c.affect! for c in jumps)...,)
    else
        rates = ()
        affects! = ()
    end

    rates, affects!
end

function get_jump_info_fwrappers(u, p, t, jumps)
    RateWrapper = FunctionWrappers.FunctionWrapper{typeof(t),
        Tuple{typeof(u), typeof(p), typeof(t)}}

    if (jumps !== nothing) && !isempty(jumps)
        rates = [RateWrapper(c.rate) for c in jumps]
        affects! = Any[(x -> (c.affect!(x); nothing)) for c in jumps]
    else
        rates = Vector{RateWrapper}()
        affects! = Any[]
    end

    rates, affects!
end

function get_jump_bracket_fwrappers(u, p, t, jumps, agg)
    BracketWrapper = FunctionWrappers.FunctionWrapper{Tuple{typeof(t), typeof(t)},
        Tuple{typeof(u), typeof(u), typeof(u), typeof(p), typeof(t)}}

    if (jumps !== nothing) && !isempty(jumps)
        for (i, c) in enumerate(jumps)
            check_jump_bounds(c, i, agg)
        end
        [BracketWrapper(make_bracket_fn(c)) for c in jumps]
    else
        Vector{BracketWrapper}()
    end
end

function make_bracket_fn(c::ConstantRateJump)
    (ulow, uhigh, u, p, t) -> cjump_brackets(c, ulow, uhigh, u, p, t)
end

function get_jump_lrate_fwrappers(u, p, t, jumps, agg)
    BoundWrapper = FunctionWrappers.FunctionWrapper{typeof(t),
        Tuple{typeof(u), typeof(u), typeof(u), typeof(p), typeof(t)}}

    if (jumps !== nothing) && !isempty(jumps)
        for (i, c) in enumerate(jumps)
            check_jump_lrate(c, i, agg)
        end
        [BoundWrapper(make_lrate_fn(c)) for c in jumps]
    else
        Vector{BoundWrapper}()
    end
end

function get_jump_urate_fwrappers(u, p, t, jumps, agg)
    BoundWrapper = FunctionWrappers.FunctionWrapper{typeof(t),
        Tuple{typeof(u), typeof(u), typeof(u), typeof(p), typeof(t)}}

    if (jumps !== nothing) && !isempty(jumps)
        for (i, c) in enumerate(jumps)
            check_jump_urate(c, i, agg)
        end
        [BoundWrapper(make_urate_fn(c)) for c in jumps]
    else
        Vector{BoundWrapper}()
    end
end

function make_lrate_fn(c::ConstantRateJump)
    (ulow, uhigh, u, p, t) -> lower_rate_bound(c, ulow, uhigh, u, p, t)
end

function make_urate_fn(c::ConstantRateJump)
    (ulow, uhigh, u, p, t) -> upper_rate_bound(c, ulow, uhigh, u, p, t)
end
