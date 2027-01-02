"""
    BoundedSSA(; rate_bound)

Uniformization SSA for array-valued, pure jump `DiscreteProblem`s with additive
`ConstantRateJump` affects or mass-action jumps. The total propensity must stay
below the finite positive, parameter-independent `rate_bound` throughout the solve.
A constant candidate rate lets StochasticAD differentiate expectations over saved
states. Supports `saveat`, `save_start` and `save_end` with constant interpolation.
The problem's aggregator is unused. Callbacks are unsupported.

See the [BoundedSSA guide](@ref bounded_ssa) for the bound and state contracts.

## Examples

```julia
using JumpProcesses
death = ConstantRateJump((u, p, t) -> p[1] * u[1], integ -> (integ.u[1] -= 1; nothing))
prob = DiscreteProblem([100], (0.0, 1.0), [0.5])
jump_prob = JumpProblem(prob, Direct(), death)
sol = solve(jump_prob, BoundedSSA(; rate_bound = 60.0); saveat = 0.1)
```
"""
struct BoundedSSA{B} <: SciMLBase.AbstractDEAlgorithm
    rate_bound::B

    function BoundedSSA(rate_bound::B) where {B}
        isfinite(rate_bound) && rate_bound > 0 ||
            throw(ArgumentError("BoundedSSA rate_bound must be finite and positive, got $rate_bound."))
        return new{B}(rate_bound)
    end
end

function BoundedSSA(; rate_bound = nothing)
    isnothing(rate_bound) ?
    throw(ArgumentError("BoundedSSA requires rate_bound.")) : BoundedSSA(rate_bound)
end

SciMLBase.supports_solve_rng(::JumpProblem, ::BoundedSSA) = true

# minimal integrator stand-in so a ConstantRateJump `affect!` can be probed
mutable struct BoundedSSAShim{U, P, T}
    u::U
    p::P
    t::T
end

function _bssa_net_change(affect!, ubase, p, t0)
    u = collect(ubase)
    affect!(BoundedSSAShim(u, p, t0))
    return u .- ubase
end

# net state change of a ConstantRateJump, checked to be the same from a shifted state
function _bssa_additive_change(jump, u0, p, t0)
    base = collect(u0)
    Δ = _bssa_net_change(jump.affect!, base, p, t0)
    Δ2 = _bssa_net_change(jump.affect!, base .+ one(eltype(base)), p, t0)
    isapprox(Δ, Δ2) || throw(
        ArgumentError(
        "BoundedSSA supports only additive affects (a constant net state change), " *
        "but a jump's affect! gave a state-dependent change ($Δ vs $Δ2 from a " *
        "shifted state)."
    )
    )
    return Δ
end

function _bssa_parameter_zero(p, ::Type{T}) where {T}
    p isa SciMLBase.NullParameters && return zero(T)
    tunables = SciMLStructures.isscimlstructure(p) ?
               SciMLStructures.canonicalize(SciMLStructures.Tunable(), p)[1] : p
    return mapreduce(zero, +, tunables isa Number ? (tunables,) : tunables; init = zero(T))
end

function _bssa_apply_reactant(rate, pop, stoich)
    # `max` propagates the availability cutoff through StochasticAD's perturbed states.
    for j in 0:(stoich - 1)
        rate *= max(pop - j, zero(pop))
    end
    return rate
end

function _bssa_ma_rate(u, maj, scaled_rates, r)
    val = scaled_rates[r]
    for (spec, s) in maj.reactant_stoch[r]
        val = _bssa_apply_reactant(val, u[spec], s)
    end
    return val
end

# The mapper interface accepts arbitrary real outputs, but each backing vector
# stores values of one concrete type. Slots record the type group and offset.
mutable struct BoundedSSARateStorage
    slots::Vector{Tuple{Int, Int}}
    groups::Tuple
end

BoundedSSARateStorage(n) = BoundedSSARateStorage(fill((0, 0), n), ())

struct BoundedSSAMappedRates{G <: Tuple}
    slots::Vector{Tuple{Int, Int}}
    groups::G
end

function Base.getindex(rates::Union{BoundedSSARateStorage, BoundedSSAMappedRates}, i::Int)
    group, offset = rates.slots[i]
    group == 0 && throw(UndefRefError())
    return rates.groups[group][offset]
end

function Base.setindex!(rates::BoundedSSARateStorage, rate::T, i::Int) where {T}
    old_group, old_offset = rates.slots[i]
    group = findfirst(values -> values isa Vector{T}, rates.groups)
    if isnothing(group)
        rates.groups = (rates.groups..., T[])
        group = length(rates.groups)
    end
    values = rates.groups[group]::Vector{T}
    if group == old_group
        values[old_offset] = rate
    else
        push!(values, rate)
        rates.slots[i] = (group, length(values))
    end
    return rates
end

struct BoundedSSAMapperDestination <: AbstractVector{Real}
    storage::BoundedSSARateStorage
end

Base.IndexStyle(::Type{BoundedSSAMapperDestination}) = IndexLinear()
Base.size(dest::BoundedSSAMapperDestination) = size(dest.storage.slots)
Base.getindex(dest::BoundedSSAMapperDestination, i::Int) = dest.storage[i]
function Base.setindex!(dest::BoundedSSAMapperDestination, rate::Real, i::Int)
    dest.storage[i] = rate
    return dest
end

_bssa_ma_rates(::Nothing, p, T) = nothing

function _bssa_ma_rates(maj, p, T)
    n = get_num_majumps(maj)
    if !using_params(maj) && isconcretetype(eltype(maj.scaled_rates))
        return maj.scaled_rates
    end
    mapper = maj.param_mapper
    if mapper isa MassActionJumpParamMapper
        R = mapreduce(i -> typeof(p[i]), promote_type, mapper.param_idxs; init = T)
        if isconcretetype(R)
            rates = Vector{R}(undef, n)
            fill_scaled_rates!(rates, maj, p)
            return rates
        end
    end
    rates = BoundedSSARateStorage(n)
    dest = BoundedSSAMapperDestination(rates)
    fill_scaled_rates!(dest, maj, p)
    # Homogeneous custom outputs can use the same direct indexing as fixed rates.
    if length(rates.groups) == 1
        return collect(eltype(only(rates.groups)), dest)
    end
    return BoundedSSAMappedRates(rates.slots, rates.groups)
end

function _bssa_promote_rates!(rates, pending, ::Type{R}) where {R}
    isconcretetype(R) ||
        throw(ArgumentError("BoundedSSA propensities must promote to a common concrete type."))
    promoted = eltype(rates) === R ? rates : similar(rates, R)
    for k in eachindex(pending.slots)
        if !iszero(first(pending.slots[k]))
            promoted[k] = pending[k]
        elseif promoted !== rates
            promoted[k] = rates[k]
        end
    end
    fill!(pending.slots, (0, 0))
    foreach(empty!, pending.groups)
    return promoted
end

function _bssa_fill_rates!(rates::Vector{R}, pending, cj, maj, ma_rates, u, p, t) where {R}
    rate_type = R
    staged = false
    nc = length(cj)
    n = length(rates) - 1
    for k in 1:n
        rate = k <= nc ? cj[k].rate(u, p, t) : _bssa_ma_rate(u, maj, ma_rates, k - nc)
        if rate isa R
            rates[k] = rate
        else
            rate_type = promote_type(rate_type, typeof(rate))
            exact_integer = rate_type === R && rate isa Integer && R <: AbstractFloat &&
                            convert(R, rate) == rate
            if rate_type === R &&
               (rate isa Union{Float16, Float32, Float64} || exact_integer)
                rates[k] = rate
            else
                # Preserve the original value until all the rate types are known.
                if isempty(pending.slots)
                    resize!(pending.slots, n)
                    fill!(pending.slots, (0, 0))
                end
                pending[k] = rate
                staged = true
            end
        end
    end
    return staged ? _bssa_promote_rates!(rates, pending, rate_type) : rates
end

function _bssa_sample!(rates::Vector{R}, Λ, rng, tm) where {R}
    bound = convert(R, Λ)
    active = @view rates[1:(end - 1)]
    total = sum(active)
    total <= bound || throw(
        ArgumentError(
        "BoundedSSA rate_bound violated: total propensity $total exceeds $Λ at time $tm."
    )
    )
    active ./= bound
    rates[end] = (bound - total) / bound
    # StochasticAD propagates both the draw and indexing with its sampled channel.
    return rand(rng, Categorical(rates; check_args = false))
end

function DiffEqBase.solve(
        jump_prob::JumpProblem, alg::BoundedSSA;
        seed = nothing, rng = nothing, saveat = nothing, save_start = nothing, save_end = nothing,
        tspan = jump_prob.prob.tspan, merge_callbacks = true, kwargs...
)
    prob = jump_prob.prob
    prob isa DiscreteProblem ||
        throw(ArgumentError("BoundedSSA requires a DiscreteProblem."))
    options = DiffEqBase.merge_problem_kwargs(jump_prob; merge_callbacks, kwargs...)
    is_empty_callback(get(options, :callback, nothing)) ||
        throw(ArgumentError("BoundedSSA does not support callbacks."))
    u0, p = prob.u0, prob.p
    u0 isa AbstractArray ||
        throw(ArgumentError("BoundedSSA requires an array-valued state."))
    vj = jump_prob.variable_jumps
    (isnothing(vj) || isempty(vj)) ||
        throw(ArgumentError("BoundedSSA does not support VariableRateJumps."))
    cj = something(jump_prob.constant_jumps, ())
    maj = jump_prob.massaction_jump
    nc, nm = length(cj), get_num_majumps(maj)
    n = nc + nm
    n > 0 || throw(ArgumentError("BoundedSSA requires at least one jump."))

    t0, tf = first(tspan), last(tspan)
    times, ss, se = _process_saveat(saveat, (t0, tf), save_start, save_end)
    ts = typeof(t0)[]
    ss && push!(ts, t0)
    append!(ts, times)
    se && push!(ts, tf)

    u = collect(u0) .+ _bssa_parameter_zero(p, float(eltype(u0)))
    us = ss ? [copy(u)] : typeof(u)[]
    changes = zeros(eltype(u), length(u), n + 1)
    for k in 1:nc
        changes[:, k] .= vec(_bssa_additive_change(cj[k], u0, p, t0))
    end
    for r in 1:nm
        executerx!(view(changes, :, nc + r), r, maj)
    end

    rng = resolve_rng(rng, seed)
    # The candidate schedule uses the input state type, independently of parameter AD.
    initial_type = float(eltype(u0))
    bound_type = promote_type(Float32, typeof(float(alg.rate_bound)))
    if isconcretetype(initial_type) && initial_type <: AbstractFloat
        bound_type = promote_type(bound_type, initial_type)
    end
    Λ = convert(bound_type, alg.rate_bound)
    duration = tf - t0
    candidates = sort!(t0 .+ duration .* rand(rng, pois_rand(rng, Λ * duration)))
    ma_rates = _bssa_ma_rates(maj, p, bound_type)
    state_type = eltype(u)
    rate_type = isconcretetype(state_type) ? promote_type(bound_type, state_type) :
                bound_type
    rates = Vector{isconcretetype(rate_type) ? rate_type : bound_type}(undef, n + 1)
    pending = BoundedSSARateStorage(0)
    increments = eachrow(changes)
    save_idx = 1
    for tm in candidates
        while save_idx <= length(times) && times[save_idx] < tm
            push!(us, copy(u))
            save_idx += 1
        end
        rate_time = t0 isa AbstractFloat ? oftype(t0, tm) : tm
        rates = _bssa_fill_rates!(rates, pending, cj, maj, ma_rates, u, p, rate_time)
        channel = _bssa_sample!(rates, Λ, rng, tm)
        for i in eachindex(increments)
            u[i] += increments[i][channel]
        end
    end
    while length(us) < length(ts)
        push!(us, copy(u))
    end
    return SciMLBase.build_solution(
        prob, alg, ts, us;
        dense = true, interp = SciMLBase.ConstantInterpolation(ts, us),
        calculate_error = false, stats = DiffEqBase.Stats(0), retcode = ReturnCode.Success
    )
end
