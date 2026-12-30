# site chosen with DirectCR, rx or hop chosen with RSSA

############################ DirectCRRSSA ###################################
#NOTE state vector u is a matrix. u[i,j] is species i, site j
#NOTE hopping_constants is a matrix. hopping_constants[i,j] is species i, site j
mutable struct DirectCRRSSAJumpAggregation{T, BD, M, J, RX, HOP, DEPS, SS,
    U <: PriorityTable, S, F1, F2} <: AbstractSSAJumpAggregator{T, S, F1, F2}
    next_jump::SpatialJump{J}
    prev_jump::SpatialJump{J}
    next_jump_time::T
    end_time::T
    bracket_data::BD
    u_low_high::LowHigh{M} # species bracketing
    rx_rates::LowHigh{RX}
    hop_rates::LowHigh{HOP}
    site_rates_high::Vector{T} # we do not need site_rates_low
    save_positions::Tuple{Bool, Bool}
    dependencies::DEPS #the maps are the same for each site
    spatial_system::SS
    numspecies::Int #number of species
    rt::U
    rates::F1 # legacy, not used
    affects!::F2 # legacy, not used
end

function DirectCRRSSAJumpAggregation(nj::SpatialJump{J}, njt::T, et::T, bd::BD,
        u_low_high::LowHigh{M}, rx_rates::LowHigh{RX},
        hop_rates::LowHigh{HOP}, site_rates_high::Vector{T},
        sps::Tuple{Bool, Bool}, spatial_system::SS;
        num_specs, minrate = convert(T, MINJUMPRATE),
        dependencies, kwargs...) where {J, T, BD, RX, HOP, SS, M}

    # mapping from jump rate to group id
    minexponent = exponent(minrate)

    # use the largest power of two that is <= the passed in minrate
    minrate = 2.0^minexponent
    ratetogroup = rate -> priortogid(rate, minexponent)

    # construct an empty initial priority table -- we'll reset this in init
    rt = PriorityTable(ratetogroup, zeros(T, 1), minrate, 2 * minrate)

    DirectCRRSSAJumpAggregation{T, BD, M, J, RX, HOP, typeof(dependencies), SS,
        typeof(rt), Nothing, Nothing, Nothing}(nj, nj, njt, et, bd, u_low_high,
        rx_rates, hop_rates, site_rates_high, sps, dependencies, spatial_system,
        num_specs, rt, nothing, nothing)
end

# the fields that `isolated_copy` shares; it copies the others (see `shared_fields`)
function shared_fields(::Type{<:DirectCRRSSAJumpAggregation})
    (:rates, :affects!, :save_positions, :dependencies, :spatial_system, :numspecies,
        :bracket_data)
end

############################# Required Functions ##############################
# creating the JumpAggregation structure (function wrapper-based constant jumps)
function aggregate(aggregator::DirectCRRSSA, starting_state, p, t, end_time,
        constant_jumps, ma_jumps, save_positions; hopping_constants,
        spatial_system, bracket_data = nothing, kwargs...)
    T = typeof(end_time)
    num_species = size(starting_state, 1)
    majumps = ma_jumps
    if majumps === nothing
        majumps = MassActionJump(Vector{T}(),
            Vector{Vector{Pair{Int, Int}}}(),
            Vector{Vector{Pair{Int, Int}}}())
    end

    next_jump = SpatialJump{Int}(typemax(Int), typemax(Int), typemax(Int)) #a placeholder
    next_jump_time = typemax(T)
    rx_rates = LowHigh(RxRates(num_sites(spatial_system), majumps),
        RxRates(num_sites(spatial_system), majumps);
        do_copy = false) # do not copy ma_jumps
    hop_rates = LowHigh(HopRates(hopping_constants, spatial_system),
        HopRates(hopping_constants, spatial_system);
        do_copy = false) # do not copy hopping_constants
    site_rates_high = zeros(T, num_sites(spatial_system))
    bd = (bracket_data === nothing) ? BracketData{T, eltype(starting_state)}() :
         bracket_data
    u_low_high = LowHigh(starting_state)

    DirectCRRSSAJumpAggregation(next_jump, next_jump_time, end_time, bd, u_low_high,
        rx_rates, hop_rates, site_rates_high, save_positions, spatial_system;
        num_specs = num_species, kwargs...)
end

# set up a new simulation and calculate the first jump / jump time
function initialize!(p::DirectCRRSSAJumpAggregation, integrator, u, params, t::Number)
    p.end_time = integrator.sol.prob.tspan[2]
    fill_rates_and_get_times!(p, integrator, t)
    generate_jumps!(p, integrator, u, params, t)
    nothing
end

# calculate the next jump / jump time
function generate_jumps!(p::DirectCRRSSAJumpAggregation, integrator, u, params, t)
    (; rt, site_rates_high, rx_rates, hop_rates, spatial_system) = p
    rng = get_rng(integrator)
    sum_rate = groupsum(rt)
    time_delta = zero(t)
    nrejected = 0
    check_interval = max(16, length(site_rates_high))
    while true
        site = sample(rt, site_rates_high, rng)
        if iszero(site)
            resum!(rt, site_rates_high)
            sum_rate = groupsum(rt)
            if iszero(sum_rate)
                p.next_jump_time = typemax(t)
                return nothing
            end
            continue
        end
        jump = sample_jump_direct(rx_rates.high, hop_rates.high, site, spatial_system, rng)
        time_delta += randexp(rng)
        if accept_jump(p, u, jump, rng)
            p.next_jump_time = t + time_delta / sum_rate
            p.next_jump = jump
            break
        end
        nrejected += 1
        if nrejected == check_interval
            nrejected = 0
            no_jump_before_end!(p, u, params, t, time_delta / sum_rate) && return nothing
        end
    end
    return nothing
end

function all_rates_zero(p::DirectCRRSSAJumpAggregation, u, params, t)
    (; rx_rates, hop_rates, spatial_system) = p
    for site in 1:num_sites(spatial_system)
        for rx in 1:num_rxs(rx_rates.low)
            evalrxrate(rx_rates.low, u, rx, site) > 0 && return false
        end
        for species in 1:(p.numspecies)
            evalhoprate(hop_rates.low, u, species, site, spatial_system) > 0 && return false
        end
    end
    return true
end

# execute one jump, changing the system state
function execute_jumps!(p::DirectCRRSSAJumpAggregation, integrator, u, params, t,
        affects!)
    update_state!(p, integrator)
    update_dependent_rates!(p, integrator, t)
    nothing
end

######################## SSA specific helper routines ########################
# Return true if the sampled jump is accepted.
@inline function accept_jump(p, u, jump, rng)
    is_hop(p, jump) ? accept_hop(p, u, jump, rng) : accept_rx(p, u, jump, rng)
end

function accept_hop(p, u, jump, rng)
    (; hop_rates, spatial_system) = p
    species, site = jump.jidx, jump.src
    acceptance_threshold = rand(rng) * hop_rate(hop_rates.high, species, site)
    if hop_rate(hop_rates.low, species, site) > acceptance_threshold
        return true
    else
        # compute the real rate. Could have used hop_rates.high as well.
        real_rate = evalhoprate(hop_rates.low, u, species, site, spatial_system)
        return real_rate > acceptance_threshold
    end
end

function accept_rx(p, u, jump, rng)
    rx_rates = p.rx_rates
    rx, site = reaction_id_from_jump(p, jump), jump.src
    acceptance_threshold = rand(rng) * rx_rate(rx_rates.high, rx, site)
    if rx_rate(rx_rates.low, rx, site) > acceptance_threshold
        return true
    else
        # compute the real rate. Could have used rx_rates.high as well.
        real_rate = evalrxrate(rx_rates.low, u, rx, site)
        return real_rate > acceptance_threshold
    end
end

"""
    fill_rates_and_get_times!(aggregation::DirectCRRSSAJumpAggregation, integrator, t)

reset all structs, reevaluate all rates, repopulate the priority table
"""
function fill_rates_and_get_times!(
        aggregation::DirectCRRSSAJumpAggregation, integrator, t)
    (; bracket_data, u_low_high, spatial_system, rx_rates, hop_rates, site_rates_high, rt) = aggregation
    u = integrator.u
    update_u_brackets!(u_low_high, bracket_data, u)

    fill_scaled_rates!(rx_rates.low.maj_rates, rx_rates.low.ma_jumps, integrator.p)
    fill_scaled_rates!(rx_rates.high.maj_rates, rx_rates.high.ma_jumps, integrator.p)
    reset!(rx_rates)
    reset!(hop_rates)
    fill!(site_rates_high, zero(eltype(site_rates_high)))

    rxs = 1:num_rxs(rx_rates.low)
    species = 1:(aggregation.numspecies)

    for site in 1:num_sites(spatial_system)
        update_rx_rates!(rx_rates, rxs, u_low_high, integrator, site)
        update_hop_rates!(hop_rates, species, u_low_high, site, spatial_system)
        site_rates_high[site] = total_site_rate(rx_rates.high, hop_rates.high, site)
    end

    # setup PriorityTable
    reset!(rt)
    for (pid, priority) in enumerate(site_rates_high)
        insert!(rt, pid, priority)
    end
    nothing
end

"""
    update_dependent_rates!(p, integrator, t)

recalculate jump rates for jumps that depend on the just executed jump (p.prev_jump)
"""
function update_dependent_rates!(p::DirectCRRSSAJumpAggregation, integrator, t)
    jump = p.prev_jump
    if is_hop(p, jump)
        update_brackets!(p, integrator, jump.jidx, (jump.src, jump.dst))
    else
        rx = reaction_id_from_jump(p, jump)
        update_brackets!(p, integrator,
            dependents(p.dependencies.jumptovars_map, rx), jump.src)
    end
end

function update_brackets!(p, integrator, species_to_update, sites_to_update)
    (; rx_rates, hop_rates, site_rates_high, u_low_high, bracket_data, spatial_system) = p
    vartojumps_map = p.dependencies.vartojumps_map
    u = integrator.u
    for site in sites_to_update, species in species_to_update
        if !is_inside_brackets(u_low_high, u, species, site)
            update_u_brackets!(u_low_high, bracket_data, u, species, site)
            update_rx_rates!(rx_rates, dependents(vartojumps_map, species), u_low_high,
                integrator, site)
            update_hop_rate!(hop_rates, species, u_low_high, site, spatial_system)

            oldrate = site_rates_high[site]
            site_rates_high[site] = total_site_rate(rx_rates.high, hop_rates.high, site)
            update!(p.rt, site, oldrate, site_rates_high[site])
        end
    end
    nothing
end

"""
    num_constant_rate_jumps(aggregator::DirectCRRSSAJumpAggregation)

number of constant rate jumps
"""
num_constant_rate_jumps(aggregator::DirectCRRSSAJumpAggregation) = 0
