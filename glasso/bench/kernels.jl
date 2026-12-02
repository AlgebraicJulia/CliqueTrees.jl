# Factorization throughput, CliqueTrees vs CHOLMOD, on the same matrix:
#
#     julia --project=. -t <threads> bench/kernels.jl <problemdir> <resultdir>
#
# Uses the estimate X from a result (its sparsity pattern and values). Times
# the numeric Cholesky factorization only (symbolic analysis done once,
# excluded), with CliqueTrees' ordering and with CHOLMOD's own ordering.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra
using CliqueTrees, CliqueTrees.Multifrontal
using CliqueTrees.Multifrontal: triangular

function best(f; reps = 3)
    f()
    return minimum(@elapsed(f()) for _ in 1:reps)
end

function main(args)
    dir, res = args
    X = read_coo(joinpath(res, "X.coo"))
    istril(X) && (X = X + tril(X, -1)')
    n = size(X, 1)
    A = Symmetric(X, :L)
    println("$(basename(dir)): n = $n, nnz(X) = $(nnz(X)), threads = $(Threads.nthreads()), BLAS threads = $(BLAS.get_num_threads())")

    # CliqueTrees: symbolic once, then numeric factorizations of a copy
    F0 = ChordalCholesky{:L}(A)
    nnzL = nnz(sparse(triangular(F0)))
    tct = best(() -> cholesky!(copy(F0)))
    println("  CliqueTrees   numeric: $(round(tct; digits = 3)) s   nnz(L) = $nnzL")

    # CHOLMOD with CliqueTrees' ordering, then with its own ordering
    perm = collect(F0.perm)
    S = sparse(A)

    Fc = cholesky(S; perm)
    tcm = best(() -> cholesky!(Fc, S))
    println("  CHOLMOD (same ordering) numeric: $(round(tcm; digits = 3)) s   nnz(L) = $(nnz(sparse(Fc.L)))")

    Fd = cholesky(S)
    tcd = best(() -> cholesky!(Fd, S))
    println("  CHOLMOD (own ordering)  numeric: $(round(tcd; digits = 3)) s   nnz(L) = $(nnz(sparse(Fd.L)))")

    println("  ratio CliqueTrees / CHOLMOD (same ordering): $(round(tct / tcm; digits = 2))")
end

main(ARGS)
