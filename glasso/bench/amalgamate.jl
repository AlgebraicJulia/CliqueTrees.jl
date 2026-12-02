# Relaxed supernode amalgamation, as a pattern transformation:
#
#     julia --project=. -t <threads> bench/amalgamate.jl <resultdir>...
#
# CliqueTrees' maximal supernodes are nearly nodal on irregular patterns, so
# each column pushes its whole (large) update matrix to the parent. Merge a
# supernode into its parent when the parent is the next supernode and the
# explicit zeros this adds are small (CHOLMOD's rule: nrelax = (4, 16, 48),
# zrelax = (0.8, 0.1, 0.05)), and pad the pattern so the merged columns share
# one structure. The padded pattern is chordal; its maximal supernodes (same
# ordering) are the relaxed supernodes, so no numeric code changes.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra
include(joinpath(@__DIR__, "glasso.jl"))       # relaxed_groups, amalgamate

function best(f; reps = 3)
    f()
    return minimum(@elapsed(f()) for _ in 1:reps)
end

function main(args)
    for res in args
        X = read_coo(joinpath(res, "X.coo")); istril(X) && (X = X + tril(X, -1)')
        A = Symmetric(X, :L)
        F = ChordalCholesky{:L}(A)
        nnzL = nnz(sparse(triangular(F))); nsn = length(vertices(F.L.S.res))
        t0 = best(() -> cholesky!(copy(F)))

        Pad, ngroups = amalgamate(sparse(A), F)
        Fp = ChordalCholesky{:L}(Symmetric(Pad, :L); alg = collect(F.perm))   # = relaxed_symbolic(A)
        nnzLp = nnz(sparse(triangular(Fp))); nsp = length(vertices(Fp.L.S.res))
        t1 = best(() -> cholesky!(copy(Fp)))

        Fr = ChordalCholesky{:L}(A; snd = Relaxed())
        nnzLr = nnz(sparse(triangular(Fr))); nsr = length(vertices(Fr.L.S.res))
        tr = best(() -> cholesky!(copy(Fr)))

        Fc = cholesky(sparse(A); perm = collect(F.perm))
        tc = best(() -> cholesky!(Fc, sparse(A)))

        println("$(basename(dirname(res))): CliqueTrees maximal: $nsn supernodes, nnz(L) $nnzL, $(round(t0; digits = 3)) s | " *
            "padded: $nsp supernodes, nnz(L) $nnzLp, $(round(t1; digits = 3)) s | " *
            "Relaxed(): $nsr supernodes, nnz(L) $nnzLr, $(round(tr; digits = 3)) s | CHOLMOD $(round(tc; digits = 3)) s")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
