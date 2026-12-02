using CliqueTrees, CliqueTrees.Multifrontal, Krylov
using CliqueTrees.Multifrontal: complete!
using LinearAlgebra, SparseArrays, Random

# precision matrix of a k × k grid (non-chordal)
function grid_precision(k::Int; rho::Float64 = 0.2)
    n = k * k; I = Int[]; J = Int[]
    idx(a, b) = (b - 1) * k + a

    for b in 1:k, a in 1:k
        a < k && (push!(I, idx(a, b)); push!(J, idx(a + 1, b)))
        b < k && (push!(I, idx(a, b)); push!(J, idx(a, b + 1)))
    end

    E = sparse(I, J, fill(-rho, length(I)), n, n)
    return E + E' + spdiagm(0 => ones(n))
end

function sample_covariance(Θ::SparseMatrixCSC, N::Int; rng = Random.default_rng())
    L = cholesky(Symmetric(Matrix(Θ))).L
    Z = randn(rng, N, size(Θ, 1)) / L'   # rows ~ N(0, Θ⁻¹)
    Z .-= sum(Z; dims = 1) ./ N
    return Symmetric(Z' * Z ./ N)
end

function soft_threshold(C::AbstractMatrix, λ::Real)
    n = size(C, 1); I = Int[]; J = Int[]; V = Float64[]

    for j in 1:n, i in j:n
        c = C[i, j]

        if i == j
            push!(I, i); push!(J, j); push!(V, c)
        elseif abs(c) > λ
            push!(I, i); push!(J, j); push!(V, c - sign(c) * λ)
        end
    end

    return sparse(I, J, V, n, n)   # lower triangle
end

# optimality: X ≻ 0, X = 0 off G, X⁻¹ = Cλ on G
function kkt(X::AbstractMatrix, Cλ::SparseMatrixCSC)
    S = inv(Symmetric(Matrix(X)))
    G = Symmetric(Cλ, :L)
    onG = 0.0; offG = 0.0

    for j in axes(X, 2), i in axes(X, 1)
        if iszero(G[i, j]) && i != j
            offG = max(offG, abs(X[i, j]))
        else
            onG = max(onG, abs(S[i, j] - G[i, j]))
        end
    end

    return (; primal_infeas = offG, dual_infeas = onG, posdef = isposdef(Symmetric(Matrix(X))))
end

function run(k, N, λ)
    Θ = grid_precision(k)
    C = sample_covariance(Θ, N; rng = MersenneTwister(1))
    Cλ = soft_threshold(C, λ)
    M = Symmetric(Cλ, :L)
    F = ChordalCholesky{:L}(M)
    m = (nnz(Cλ) - size(Cλ, 1))
    t = @elapsed complete!(F, M)
    X = sparse(F)
    r = kkt(X, Cλ)
    println("k=$k n=$(k^2) N=$N λ=$λ  offdiag(G)=$m  t=$(round(t; digits=3))s  ", r)
end

run(5, 2000, 0.05)
for (k, N, λ) in ((10, 400, 0.1), (20, 1000, 0.08), (30, 2000, 0.06))
    run(k, N, λ)
end
