###############################################################################
# Stochiometry for a given reaction is a vector of pairs mapping species id to
# stochiometric coefficient.
###############################################################################

@inline function evalrxrate(speciesvec::AbstractVector{T}, rxidx,
        majump::MassActionJump, maj_rates::AbstractVector{R})::R where {T <: Integer, R}
    val = one(T)
    @inbounds for specstoch in majump.reactant_stoch[rxidx]
        specpop = speciesvec[specstoch[1]]
        val *= specpop
        @inbounds for k in 2:specstoch[2]
            specpop -= one(specpop)
            val *= specpop
        end
    end

    @inbounds return val * maj_rates[rxidx]
end

@inline function evalrxrate(speciesvec::AbstractVector{T}, rxidx,
        majump::MassActionJump, maj_rates::AbstractVector{R})::R where {T <: Real, R}
    val = one(T)
    @inbounds for specstoch in majump.reactant_stoch[rxidx]
        specpop = speciesvec[specstoch[1]]
        val *= specpop
        @inbounds for k in 2:specstoch[2]
            specpop -= one(specpop)
            val *= specpop
        end
        # we need to check the smallest rate law term is positive
        # i.e. for an order k reaction: x - k + 1 > 0
        (specpop <= 0) && return zero(R)
    end

    @inbounds return val * maj_rates[rxidx]
end

@inline function executerx!(speciesvec::AbstractVector{T}, rxidx::S,
        majump::M) where {T, S, M <: AbstractMassActionJump}
    @inbounds net_stoch = majump.net_stoch[rxidx]
    @inbounds for specstoch in net_stoch
        speciesvec[specstoch[1]] += specstoch[2]
    end
    nothing
end

@inline function executerx(speciesvec::SVector{T}, rxidx::S,
        majump::M) where {T, S, M <: AbstractMassActionJump}
    @inbounds net_stoch = majump.net_stoch[rxidx]
    @inbounds for specstoch in net_stoch
        speciesvec = setindex(speciesvec, speciesvec[specstoch[1]] + specstoch[2],
            specstoch[1])
    end
    speciesvec

    #=
    map(net_stoch) do stoch
        @inbounds speciesvec[stoch[1]] + stoch[2]
    end
    =#
end

function scalerates!(unscaled_rates::AbstractVector{U},
        stochmat::AbstractVector{V}) where {U, S, T, W <: Pair{S, T},
        V <: AbstractVector{W}}
    @inbounds for i in eachindex(unscaled_rates)
        coef = one(T)
        @inbounds for specstoch in stochmat[i]
            coef *= factorial(specstoch[2])
        end
        unscaled_rates[i] /= coef
    end
    nothing
end

function scalerates!(unscaled_rates::AbstractMatrix{U},
        stochmat::AbstractVector{V}) where {U, S, T, W <: Pair{S, T},
        V <: AbstractVector{W}}
    @inbounds for i in axes(unscaled_rates, 1)
        coef = one(T)
        @inbounds for specstoch in stochmat[i]
            coef *= factorial(specstoch[2])
        end
        @view(unscaled_rates[i, :]) ./= coef
    end
    nothing
end

function scalerate(unscaled_rate::U,
        stochmat::AbstractVector{Pair{S, T}}) where {U <: Number, S, T}
    coef = one(T)
    @inbounds for specstoch in stochmat
        coef *= factorial(specstoch[2])
    end
    unscaled_rate /= coef
end

###############################################################################
# dependency graph when MassActionJump uses pairs to represent (species,stoich)
###############################################################################

# map from species to reactions depending on that species
# uses a Vector instead of a Set as the latter requires isEqual,
# and by using an underlying Dict can be slower for small numbers
# of dependencies
function var_to_jumps_map(numspec, ma_jumps::AbstractMassActionJump)
    numrxs = get_num_majumps(ma_jumps)

    # map from a species to reactions that depend on it
    spec_to_dep_rxs = [Vector{Int}() for n in 1:numspec]
    for rx in 1:numrxs
        for (spec, stoch) in ma_jumps.reactant_stoch[rx]
            deps = spec_to_dep_rxs[spec]
            (isempty(deps) || last(deps) != rx) && push!(deps, rx)
        end
    end

    spec_to_dep_rxs
end

"""
make a map from reactions to dependent species
"""
function jump_to_vars_map(majumps)
    [[s for (s, c) in majumps.net_stoch[i]] for i in 1:get_num_majumps(majumps)]
end

# dependency graph is a map from a reaction to a vector of reactions
# that should depend on species it changes
function make_dependency_graph(numspec, ma_jumps::AbstractMassActionJump)
    numrxs = get_num_majumps(ma_jumps)
    spec_to_dep_rxs = var_to_jumps_map(numspec, ma_jumps)

    dep_graph = Vector{Vector{Int}}(undef, numrxs)
    scratch = Vector{Int}(undef, numrxs)
    # Stamp each discovered dependency with the current row index.
    seen = zeros(Int, numrxs)
    for rx in 1:numrxs
        len = 0
        previous = 0
        sorted = true
        for (spec, _) in ma_jumps.net_stoch[rx]
            deps = spec_to_dep_rxs[spec]
            @inbounds for dependent_rx in deps
                if seen[dependent_rx] != rx
                    seen[dependent_rx] = rx
                    len += 1
                    scratch[len] = dependent_rx
                    sorted &= previous < dependent_rx
                    previous = dependent_rx
                end
            end
        end
        if seen[rx] != rx
            len += 1
            scratch[len] = rx
            sorted &= previous < rx
        end
        row = copyto!(Vector{Int}(undef, len), 1, scratch, 1, len)
        sorted || sort!(row)
        dep_graph[rx] = row
    end
    return dep_graph
end

# update dependency graph to make sure jumps depend on themselves
function add_self_dependencies!(dg; dosort = true)
    for (i, jump_deps) in enumerate(dg)
        if !any(y -> isequal(y, i), jump_deps)
            push!(jump_deps, i)
            dosort && sort!(jump_deps)
        end
    end
end
