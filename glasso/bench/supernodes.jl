# Supernode structure, CliqueTrees vs CHOLMOD, on the same matrix and ordering:
#
#     julia --project=. bench/supernodes.jl <resultdir>...
#
# Reports the number of supernodes and the flop-weighted mean front size.

using CliqueTrees, CliqueTrees.Multifrontal, SparseArrays, LinearAlgebra
using SparseArrays: CHOLMOD
using CliqueTrees: neighbors, vertices

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness

function cliquetrees_fronts(F)
    S = F.L.S                                    # symbolic factorization
    sizes = Tuple{Int, Int}[]

    for f in vertices(S.res)
        r = length(neighbors(S.res, f)); s = length(neighbors(S.sep, f))
        push!(sizes, (r, s))
    end

    return sizes
end

function cholmod_nsuper(Fc)
    c = unsafe_load(pointer(Fc))
    return Int(c.nsuper)
end

for res in ARGS
    X = read_coo(joinpath(res, "X.coo")); istril(X) && (X = X + tril(X, -1)')
    A = Symmetric(X, :L)
    F = ChordalCholesky{:L}(A)
    sizes = cliquetrees_fronts(F)
    flops = [r * (r + s)^2 for (r, s) in sizes]
    wmean = sum(flops[k] * (sizes[k][1] + sizes[k][2]) for k in eachindex(sizes)) / sum(flops)
    small = count(((r, s),) -> r <= 4, sizes)
    Fc = cholesky(sparse(A); perm = collect(F.perm))
    println("$(basename(dirname(res))): n = $(size(X, 1))  CliqueTrees supernodes = $(length(sizes)) ($(small) with ≤ 4 columns), flop-weighted mean front = $(round(Int, wmean))   CHOLMOD supernodes = $(cholmod_nsuper(Fc))")
end
