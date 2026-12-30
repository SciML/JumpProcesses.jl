mutable struct ExtrandeJumpAggregation{T, S, F} <: AbstractSSAJumpAggregator{T, S, F, Any}
    next_jump::Int
    prev_jump::Int
    next_jump_time::T
    end_time::T
    cur_rates::Vector{T}
    sum_rate::T
    ma_jumps::S
    maj_rates::Vector{T}
    rates::F
    affects!::Any
    upper_rates::F
    rateintervals::F
    save_positions::Tuple{Bool, Bool}
end

function ExtrandeJumpAggregation(
        nj, njt, et, crs, sr, maj, rates, affects!, save_positions;
        maj_rates, upper_rates, rateintervals, kwargs...
)
    return ExtrandeJumpAggregation(
        nj, nj, njt, et, crs, sr, maj, maj_rates, rates, affects!,
        upper_rates, rateintervals, save_positions
    )
end

function shared_fields(::Type{<:ExtrandeJumpAggregation})
    return (:ma_jumps, :rates, :affects!, :upper_rates, :rateintervals, :save_positions)
end

function aggregate(
        ::Extrande, u, p, t, end_time, constant_jumps, ma_jumps, save_positions;
        variable_jumps = (), kwargs...
)
    rates, affects! = get_jump_info_fwrappers(u, p, t, (
        constant_jumps..., variable_jumps...))
    RateWrapper = eltype(rates)
    upper_rates = RateWrapper[j.urate for j in variable_jumps]
    rateintervals = RateWrapper[j.rateinterval for j in variable_jumps]
    return build_jump_aggregation(
        ExtrandeJumpAggregation, u, p, t, end_time, ma_jumps, rates,
        affects!, save_positions; upper_rates, rateintervals, kwargs...
    )
end

function initialize!(p::ExtrandeJumpAggregation, integrator, u, params, t::Number)
    p.end_time = integrator.sol.prob.tspan[2]
    fill_scaled_rates!(p.maj_rates, p.ma_jumps, params)
    generate_jumps!(p, integrator, u, params, t)
    return nothing
end

@inline function execute_jumps!(
        p::ExtrandeJumpAggregation, integrator, u, params, t, affects!)
    update_state!(p, integrator, u, affects!)
    return nothing
end

function generate_jumps!(p::ExtrandeJumpAggregation, integrator, u, params, t)
    (; cur_rates, ma_jumps, maj_rates, rates, upper_rates, rateintervals, end_time) = p
    rng = get_rng(integrator)
    nma = length(maj_rates)
    nconstant = length(rates) - length(upper_rates)
    fixed_rate = zero(t)
    @inbounds for i in 1:nma
        fixed_rate += evalrxrate(u, i, ma_jumps, maj_rates)
        cur_rates[i] = fixed_rate
    end
    @inbounds for i in 1:nconstant
        fixed_rate += rates[i](u, params, t)
        cur_rates[nma + i] = fixed_rate
    end

    while t < end_time
        window_end = end_time
        bound = fixed_rate
        @inbounds for i in eachindex(upper_rates)
            window_end = min(window_end, t + rateintervals[i](u, params, t))
            bound += upper_rates[i](u, params, t)
        end
        window_end > t ||
            throw(ArgumentError("Extrande rate intervals must advance time at t = $t."))
        isfinite(bound) && bound >= zero(bound) ||
            throw(ArgumentError("Extrande requires a finite, nonnegative total rate bound."))

        proposal = iszero(bound) ? typemax(t) : t + randexp(rng) / bound
        if proposal >= window_end
            t = window_end
            continue
        end

        t = proposal
        total_rate = fixed_rate
        @inbounds for i in (nconstant + 1):length(rates)
            total_rate += rates[i](u, params, t)
            cur_rates[nma + i] = total_rate
        end
        threshold = rand(rng) * bound
        if threshold < total_rate
            p.next_jump = searchsortedlast(cur_rates, threshold) + 1
            p.next_jump_time = t
            p.sum_rate = total_rate
            return nothing
        end
    end

    p.next_jump = 0
    p.next_jump_time = typemax(t)
    p.sum_rate = zero(t)
    return nothing
end
