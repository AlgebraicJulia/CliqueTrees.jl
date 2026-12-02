# Score a solver's output with solver-independent measures:
#
#     julia --project=. -t <threads> bench/check.jl <problemdir> <resultdir>...
#
# Appends objective, KKT residual (sampled columns, relative to λ), nnz and
# support F1 to each result.toml.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra

function main(args)
    dir = args[1]
    meta = read_meta(joinpath(dir, "meta.toml"))
    λ = meta["lambda"]
    Y = center!(read_matrix(joinpath(dir, "Y.bin")))
    Θ = read_coo(joinpath(dir, "theta.coo"))

    for res in args[2:end]
        X = read_coo(joinpath(res, "X.coo"))
        istril(X) && (X = X + tril(X, -1)')
        istriu(X) && (X = X + triu(X, 1)')
        r = read_meta(joinpath(res, "result.toml"))
        r["objective"] = objective(X, Y, λ)
        r["kkt_rel"] = kkt_residual(X, Y, λ)
        r["nnz_offdiag"] = (nnz(X) - count(!iszero, diag(X))) ÷ 2
        r["support_f1"] = support_f1(X, Θ)
        write_meta(joinpath(res, "result.toml"), r)
        println(res, " => ", r)
    end
end

main(ARGS)
