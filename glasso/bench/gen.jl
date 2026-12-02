# Generate a benchmark problem:
#
#     julia --project=. bench/gen.jl <outdir> <family> <args...> [--N 5000] [--seed 1]
#
# families:
#     chain <n>
#     grid2 <k>            k × k grid
#     grid3 <k>            k × k × k grid
#     cluster <n> <nc> <deg>
#     suitesparse <group> <name>
#
# Writes Y.bin (n × N samples), theta.coo (ground truth) and meta.toml,
# where λ is chosen so that the thresholded pattern has as many off-diagonal
# nonzeros as the ground truth (Zhang–Fattahi–Sojoudi 2018, case study 2).

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra, Random

function main(args)
    N = 5000; seed = 1; pos = String[]
    i = 1

    while i <= length(args)
        if args[i] == "--N"
            N = parse(Int, args[i + 1]); i += 2
        elseif args[i] == "--seed"
            seed = parse(Int, args[i + 1]); i += 2
        else
            push!(pos, args[i]); i += 1
        end
    end

    out, family = pos[1], pos[2]; rest = pos[3:end]
    rng = MersenneTwister(seed)
    mkpath(out)

    Θ = if family == "chain"
        chain_precision(parse(Int, rest[1]))
    elseif family == "grid2"
        k = parse(Int, rest[1]); grid_precision((k, k); rng)
    elseif family == "grid3"
        k = parse(Int, rest[1]); grid_precision((k, k, k); rng)
    elseif family == "cluster"
        cluster_precision(parse(Int, rest[1]), parse(Int, rest[2]), parse(Float64, rest[3]); rng)
    elseif family == "suitesparse"
        cache = joinpath(@__DIR__, "..", "data", "suitesparse")
        pattern_precision(suitesparse_pattern(rest[1], rest[2], cache); rng)
    else
        error("unknown family $family")
    end

    n = size(Θ, 1)
    edges = (nnz(Θ) - n) ÷ 2
    @info "sampling" family n edges N
    t_sample = @elapsed Y = sample(Θ, N; rng)
    write_matrix(joinpath(out, "Y.bin"), Y)
    write_coo(joinpath(out, "theta.coo"), Θ)

    t_lambda = @elapsed λ = choose_lambda(center!(Y), edges)
    @info "chose λ" λ t_sample t_lambda

    write_meta(joinpath(out, "meta.toml"), Dict(
        "family" => family, "args" => rest, "n" => n, "N" => N, "seed" => seed,
        "edges" => edges, "lambda" => λ))
end

main(ARGS)
