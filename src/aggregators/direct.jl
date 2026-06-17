mutable struct DirectJumpAggregation{T, S, F1, F2} <:
               AbstractSSAJumpAggregator{T, S, F1, F2}
    next_jump::Int
    prev_jump::Int
    next_jump_time::T
    end_time::T
    cur_rates::Vector{T}
    sum_rate::T
    ma_jumps::S
    maj_rates::Vector{T}
    rates::F1
    affects!::F2
    save_positions::Tuple{Bool, Bool}
end
function DirectJumpAggregation(nj::Int, njt::T, et::T, crs::Vector{T}, sr::T, maj::S,
        rs::F1, affs!::F2, sps::Tuple{Bool, Bool};
        maj_rates = Vector{T}(undef, get_num_majumps(maj)),
        kwargs...) where {T, S, F1, F2}
    affecttype = F2 <: Tuple ? F2 : Any
    DirectJumpAggregation{T, S, F1, affecttype}(nj, nj, njt, et, crs, sr, maj, maj_rates,
        rs, affs!, sps)
end

# the fields that `isolated_copy` shares; it copies the others (see `shared_fields`)
function shared_fields(::Type{<:DirectJumpAggregation})
    (:ma_jumps, :rates, :affects!, :save_positions)
end

############################# Required Functions #############################

# creating the JumpAggregation structure (tuple-based constant jumps)
function aggregate(aggregator::Direct, u, p, t, end_time, constant_jumps,
        ma_jumps, save_positions; kwargs...)

    # handle constant jumps using tuples
    rates, affects! = get_jump_info_tuples(constant_jumps)

    build_jump_aggregation(DirectJumpAggregation, u, p, t, end_time, ma_jumps,
        rates, affects!, save_positions; kwargs...)
end

# creating the JumpAggregation structure (function wrapper-based constant jumps)
function aggregate(aggregator::DirectFW, u, p, t, end_time, constant_jumps,
        ma_jumps, save_positions; kwargs...)

    # handle constant jumps using function wrappers
    rates, affects! = get_jump_info_fwrappers(u, p, t, constant_jumps)

    build_jump_aggregation(DirectJumpAggregation, u, p, t, end_time, ma_jumps,
        rates, affects!, save_positions; kwargs...)
end

# set up a new simulation and calculate the first jump / jump time
function initialize!(p::DirectJumpAggregation, integrator, u, params, t::Number)
    p.end_time = integrator.sol.prob.tspan[2]
    fill_scaled_rates!(p.maj_rates, p.ma_jumps, params)
    generate_jumps!(p, integrator, u, params, t)
    nothing
end

# execute one jump, changing the system state
@inline function execute_jumps!(p::DirectJumpAggregation, integrator, u, params, t,
        affects!)
    update_state!(p, integrator, u, affects!)
    nothing
end

# calculate the next jump / jump time
function generate_jumps!(p::DirectJumpAggregation, integrator, u, params, t)
    rng = get_rng(integrator)
    p.sum_rate, ttnj = time_to_next_jump(p, u, params, t, rng)
    p.next_jump_time = add_fast(t, ttnj)
    @inbounds p.next_jump = searchsortedfirst(p.cur_rates, rand(rng) * p.sum_rate)
    nothing
end

######################## SSA specific helper routines ########################

# Fill `cur_rates` with the *raw* (non-cumulative) per-channel rates: mass-action
# rates first (indices `1:get_num_majumps(majumps)`), then constant-jump rates.
# Shared by `Direct`'s `time_to_next_jump` (which then forms the running
# cumulative sum used for channel sampling) and by the StochasticAD bounded SSA
# path (which uses the raw rates directly). Tuple rates use the type-stable
# recursive `fill_cur_rates`; function-wrapper rates use a plain loop. This is the
# one place per-channel rates are computed, so a generic (e.g. StochasticTriple)
# rate type flows through it unchanged.
@inline function fill_cur_rates!(cur_rates, u, p, t, majumps, rates::Tuple, maj_rates = nothing)
    nma = get_num_majumps(majumps)
    @inbounds for i in 1:nma
        cur_rates[i] = evalrxrate(u, i, majumps, maj_rates)
    end
    isempty(rates) || fill_cur_rates(u, p, t, cur_rates, nma + 1, rates)
    nothing
end

@inline function fill_cur_rates!(cur_rates, u, p, t, majumps, rates::AbstractArray, maj_rates = nothing)
    nma = get_num_majumps(majumps)
    @inbounds for i in 1:nma
        cur_rates[i] = evalrxrate(u, i, majumps, maj_rates)
    end
    @inbounds for k in eachindex(rates)
        cur_rates[nma + k] = rates[k](u, p, t)
    end
    nothing
end

# tuple-based constant jumps
function time_to_next_jump(p::DirectJumpAggregation{T, S, F1}, u, params,
        t, rng) where {T, S, F1 <: Tuple}
    cur_rates = p.cur_rates
    fill_cur_rates!(cur_rates, u, params, t, p.ma_jumps, p.rates, p.maj_rates)

    # form the running cumulative sum used by `generate_jumps!` for channel sampling
    prev_rate = zero(t)
    @inbounds for i in eachindex(cur_rates)
        cur_rates[i] = add_fast(cur_rates[i], prev_rate)
        prev_rate = cur_rates[i]
    end

    @inbounds sum_rate = cur_rates[end]
    sum_rate, randexp(rng) / sum_rate
end

# Unrolled at compile time: recursive splatting over `rates...` is only inferred for
# tuples of up to 32 elements, beyond which every rate evaluation is dynamically dispatched.
@generated function fill_cur_rates(u, p, t, cur_rates, idx, rates::Tuple)
    body = Expr(:block)
    for i in 1:fieldcount(rates)
        push!(body.args, :(@inbounds cur_rates[idx + $(i - 1)] = rates[$i](u, p, t)))
    end
    push!(body.args, :(return nothing))
    return body
end

# function wrapper-based constant jumps
function time_to_next_jump(p::DirectJumpAggregation{T, S, F1}, u, params,
        t, rng) where {T, S, F1 <: AbstractArray}
    cur_rates = p.cur_rates
    fill_cur_rates!(cur_rates, u, params, t, p.ma_jumps, p.rates, p.maj_rates)

    # form the running cumulative sum used by `generate_jumps!` for channel sampling
    prev_rate = zero(t)
    @inbounds for i in eachindex(cur_rates)
        cur_rates[i] = add_fast(cur_rates[i], prev_rate)
        prev_rate = cur_rates[i]
    end

    @inbounds sum_rate = cur_rates[end]
    sum_rate, randexp(rng) / sum_rate
end
