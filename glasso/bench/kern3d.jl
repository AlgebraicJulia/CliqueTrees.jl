# Factorization throughput on a 3D Laplacian, CliqueTrees vs CHOLMOD, by
# ordering and BLAS thread count:
#
#     julia --project=. -t <threads> bench/kern3d.jl <k>
using CliqueTrees, CliqueTrees.Multifrontal, SparseArrays, LinearAlgebra, Metis
using CliqueTrees.Multifrontal: triangular

function lap3(k)
    n = k^3; lin = LinearIndices((k, k, k)); I = Int[]; J = Int[]
    for c in CartesianIndices((k, k, k)), d in 1:3
        if c[d] < k
            e = CartesianIndex(ntuple(t -> t == d ? 1 : 0, 3))
            push!(I, lin[c + e]); push!(J, lin[c])
        end
    end
    E = sparse(I, J, -1.0, n, n); E = E + E'
    return E + spdiagm(0 => fill(7.0, n))
end

best(f) = (f(); minimum(@elapsed(f()) for _ in 1:3))

A = lap3(parse(Int, ARGS[1])); n = size(A, 1)
println("3D Laplacian n = $n, threads = $(Threads.nthreads())")
for (name, alg) in (("AMF (default)", CliqueTrees.AMF()), ("METIS", CliqueTrees.METIS()))
    F0 = ChordalCholesky{:L}(Symmetric(A, :L); alg)
    nnzL = nnz(sparse(triangular(F0)))
    perm = collect(F0.perm)
    Fc = cholesky(A; perm)
    for bt in (1, 4, 8, 16)
        BLAS.set_num_threads(bt)
        tct = best(() -> cholesky!(copy(F0)))
        tcm = best(() -> cholesky!(Fc, A))
        println("  $name: nnz(L) = $nnzL   BLAS threads $bt:  CliqueTrees $(round(tct; digits = 3)) s   CHOLMOD $(round(tcm; digits = 3)) s   ratio $(round(tct / tcm; digits = 1))")
    end
end
