#! format: off
using JumpProcesses, SafeTestsets, Pkg

const GROUP = get(ENV, "GROUP", "All")

function activate_gpu_env()
    Pkg.activate("gpu")
    Pkg.develop(PackageSpec(path = dirname(@__DIR__)))
    Pkg.instantiate()
end

# Isolated environment for the StochasticAD extension tests. StochasticAD pins
# old transitive deps (e.g. ForwardDiff 0.10) that conflict with the modern
# OrdinaryDiffEq stack, so it is kept out of the main test target and run here
# in its own project (no ODE solver needed -- the extension never calls `solve`).
function activate_stochasticad_env()
    Pkg.activate(joinpath(@__DIR__, "stochasticad"))
    Pkg.develop(PackageSpec(path = dirname(@__DIR__)))
    Pkg.instantiate()
end

@time begin
    if GROUP == "QA"
        @time @safetestset "QA Tests" begin include("qa.jl") end
    end
    
    if GROUP == "All" || GROUP == "InterfaceI"
        @time @safetestset "Precompile workload" begin include("precompile_workload.jl") end
        @time @safetestset "Constant Rate Tests" begin include("constant_rate.jl") end
        @time @safetestset "Variable Rate Tests" begin include("variable_rate.jl") end
        @time @safetestset "ExtendedJumpArray Tests" begin include("extended_jump_array.jl") end
        @time @safetestset "FunctionWrapper Tests" begin include("functionwrappers.jl") end
        @time @safetestset "Specialization Tests" begin include("specialization.jl") end
        @time @safetestset "Monte Carlo Tests" begin include("monte_carlo_test.jl") end
        @time @safetestset "Split Coupled Tests" begin include("splitcoupled.jl") end
        @time @safetestset "SSA Tests" begin include("ssa_tests.jl") end
        @time @safetestset "SSA Aggregator Smoke Tests" begin include("ssa_aggregator_smoke.jl") end
        @time @safetestset "SortingDirect retained search order" begin include("sortingdirect_reuse.jl") end
        @time @safetestset "Tau Leaping Tests" begin include("regular_jumps.jl") end
        @time @safetestset "Simple SSA Callback Test" begin include("ssa_callback_test.jl") end
        @time @safetestset "SIR Discrete Callback Test" begin include("sir_model.jl") end
        @time @safetestset "Callback Merging Tests" begin include("callbacks.jl") end
        @time @safetestset "Linear Reaction SSA Test" begin include("linearreaction_test.jl") end
        @time @safetestset "Mass Action Jump Tests; Gene Expr Model" begin include("geneexpr_test.jl") end
        @time @safetestset "Mass Action Jump Tests; Nonlinear Rx Model" begin include("bimolerx_test.jl") end
        @time @safetestset "Mass Action Jump Tests; Special Cases" begin include("degenerate_rx_cases.jl") end
        @time @safetestset "Mass Action Jump Tests; Floating Point Inputs" begin include("fp_unknowns.jl") end
        @time @safetestset "scale_rates Field Tests" begin include("scale_rates_field_test.jl") end
        @time @safetestset "Mass-action working state" begin include("massaction_state.jl") end
        @time @safetestset "Direct allocations test" begin include("allocations.jl") end
        @time @safetestset "Bracketing Tests" begin include("bracketing.jl") end
        @time @safetestset "Composition-Rejection Table Tests" begin include("table_test.jl") end
        @time @safetestset "Extinction test" begin include("extinction_test.jl") end
        @time @safetestset "Every rate zero" begin include("zero_rates.jl") end
        @time @safetestset "Running rate sums" begin include("running_rate_sums.jl") end
        @time @safetestset "Jump dependencies" begin include("jump_dependencies.jl") end
        @time @safetestset "BoundedSSA Tests" begin include("bounded_ssa.jl") end
    end
    if GROUP == "All" || GROUP == "InterfaceII"
        @time @safetestset "Saveat Regression test" begin include("saveat_regression.jl") end
        @time @safetestset "SSAIntegrator evaluation and save_uprev" begin include("ssa_integrator_evaluation.jl") end
        @time @safetestset "Save_positions test" begin include("save_positions.jl") end
        @time @safetestset "RNG kwarg tests" begin include("rng_kwarg_tests.jl") end
        @time @safetestset "Stochastic dispatch tests" begin include("stochastic_dispatch.jl") end
        @time @safetestset "Jump-diffusion replay and jump state" begin include("jump_diffusion_state.jl") end
        @time @safetestset "Jump-state ownership and alias controls" begin include("jump_state_ownership.jl") end
        @time @safetestset "isolated_copy" begin include("isolated_copy.jl") end
        @time @safetestset "Ensemble Uniqueness test" begin include("ensemble_uniqueness.jl") end
        @time @safetestset "Ensemble Problem Tests" begin include("ensemble_problems.jl") end
        @time @safetestset "A + B <--> C" begin include("reversible_binding.jl") end
        @time @safetestset "Remake tests" begin include("remake_test.jl") end
        @time @safetestset "ExtendedJumpArray remake tests" begin include("extended_jump_array_remake.jl") end
        @time @safetestset "Symbol based problem indexing" begin include("jprob_symbol_indexing.jl") end
        @time @safetestset "Long time accuracy test" begin include("longtimes_test.jl") end
        @time @safetestset "Jumps tied with the current time" begin include("tied_jumps.jl") end
        @time @safetestset "Hawkes process" begin include("hawkes_test.jl") end
        @time @safetestset "Reaction rates" begin include("spatial/reaction_rates.jl") end
        @time @safetestset "Hop rates" begin include("spatial/hop_rates.jl") end
        @time @safetestset "Topology" begin include("spatial/topology.jl") end
        @time @safetestset "Spatial bracketing Tests" begin include("spatial/bracketing.jl") end
        @time @safetestset "Spatial A + B <--> C" begin include("spatial/ABC.jl") end
        @time @safetestset "Spatially Varying Reaction Rates" begin include("spatial/spatial_majump.jl") end
        @time @safetestset "Pure diffusion" begin include("spatial/diffusion.jl") end
        @time @safetestset "SSA kernel on the CPU backend" begin include("kernelabstractions_ssa.jl") end
        @time @safetestset "Explicit tau-leaping kernel on the CPU backend" begin include("kernelabstractions_explicit_tau.jl") end
    end

    if GROUP == "All" || GROUP == "ThreadSafety"
        @time @safetestset "Thread Safety test (threaded)" begin include("thread_safety.jl") end
        @time @safetestset "Jump-state ownership (threaded)" begin include("jump_state_ownership.jl") end
        @time @safetestset "isolated_copy (threaded)" begin include("isolated_copy.jl") end
    end

    if GROUP == "CUDA"
        activate_gpu_env()
        @time @safetestset "GPU Tau Leaping test" begin include("gpu/regular_jumps.jl") end
        @time @safetestset "GPU SSA test" begin include("gpu/ssa.jl") end
        @time @safetestset "GPU Explicit Tau Leaping test" begin include("gpu/explicit_tau.jl") end
    end

    if GROUP == "StochasticAD"
        # Set up the isolated `stochasticad` project, then run its tests in a fresh
        # Julia process so it does not clash with the main test environment. If the
        # tests fail, `run` makes the overall suite fail too.
        activate_stochasticad_env()
        @time run(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__, "stochasticad")) $(joinpath(@__DIR__, "stochasticad_tests.jl"))`)
    end

    if GROUP == "Correctness"
        activate_gpu_env()
    end
end
