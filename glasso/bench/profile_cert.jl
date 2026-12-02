# Profile the certificate's parts at scale:
#
#     julia --project=. -t 16 bench/profile_cert.jl <problemdir> <resultdir>
#
# Splits the time between the covariance GEMM and the multi-RHS solves, for
# several chunk sizes.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra
include(joinpath(@__DIR__, "glasso.jl"))

function main(args)
    dir, res = args
    λ = read_meta(joinpath(dir, "meta.toml"))["lambda"]
    Y = center!(read_matrix(joinpath(dir, "Y.bin")))
    X = read_coo(joinpath(res, "X.coo")); istril(X) && (X = X + tril(X, -1)')
    n, N = size(Y)
    F = cholesky!(ChordalCholesky{:L}(Symmetric(X)))
    println("n = $n, nnz(L) = $(nnz(sparse(triangular(F)))), threads = $(Threads.nthreads())")

    BLAS.set_num_threads(Threads.nthreads())
    Y * view(Y, 1:64, :)'
    t = @elapsed for j0 in 1:4096:n
        jr = j0:min(j0 + 4095, n); Y * view(Y, jr, :)'
    end
    println("covariance GEMM over all columns: $(round(t; digits = 2)) s")

    BLAS.set_num_threads(1)

    for chunk in (32, 64, 128, 256, 512)
        cols = collect(Iterators.partition(1:min(n, 8192), chunk))
        t = @elapsed Threads.@threads for jr in cols
            B = zeros(n, length(jr))
            for (c, j) in enumerate(jr); B[j, c] = 1; end
            ldiv!(F, B)
        end
        println("solves, chunk $chunk: $(round(t * n / min(n, 8192); digits = 1)) s extrapolated to all n columns")
    end
end

main(ARGS)
