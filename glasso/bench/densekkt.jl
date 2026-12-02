# Dense KKT audit of a result (diagnostic, n ≲ 2 × 10⁴):
#
#     julia --project=. -t <threads> bench/densekkt.jl <problemdir> <resultdir>
#
# Lists every violated optimality condition with |Sᵢⱼ|/λ, so screening misses
# can be told apart from unconverged solves.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra, Printf

function main(args)
    dir, res = args
    λ = read_meta(joinpath(dir, "meta.toml"))["lambda"]
    Y = center!(read_matrix(joinpath(dir, "Y.bin")))
    n, N = size(Y)
    S = Y * Y' ./ (N - 1)
    X = read_coo(joinpath(res, "X.coo"))
    istril(X) && (X = X + tril(X, -1)')
    W = inv(cholesky(Symmetric(Matrix(X))))

    nz = 0; zv = 0; worst = 0.0; rows = String[]

    for j in 1:n, i in j:n
        x = X[i, j]; g = S[i, j] - W[i, j]
        r = iszero(x) ? max(abs(g) - λ, 0.0) : abs(g + copysign(λ, x))
        worst = max(worst, r)

        if r > 1e-6 * λ
            iszero(x) ? (zv += 1) : (nz += 1)
            length(rows) < 40 && push!(rows, @sprintf("(%d,%d) x=%.2e |S|/λ=%.3f W/λ=%.3f r/λ=%.2e", i, j, x, abs(S[i, j]) / λ, W[i, j] / λ, r / λ))
        end
    end

    println("$res: violations on support $nz, at zeros $zv, max r/λ = $(worst / λ)")
    foreach(println, rows)
end

main(ARGS)
