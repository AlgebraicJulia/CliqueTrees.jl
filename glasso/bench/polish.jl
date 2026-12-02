# Experiment: correct the sign pattern of thresholding + MDMC until the
# graphical lasso optimality conditions hold.
#
#     julia --project=. -t <threads> bench/polish.jl <problemdir> [--maxouter 30] [--flip]
#
# Graphical lasso restricted to a support G with signs σ on G is the MDMC
# problem with data C_σ = S + λσ on G (and Sᵢᵢ + λ on the diagonal).
# Thresholding guesses σ = -sign(S). Each round we solve the MDMC, then
#
#     Xᵢⱼ σᵢⱼ < 0           (i, j) ∈ G   →  drop from G   (or flip σ with --flip)
#     |Sᵢⱼ - Wᵢⱼ| > λ        (i, j) ∉ G   →  add with σᵢⱼ = sign(Wᵢⱼ - Sᵢⱼ)
#
# Optimality is checked densely (S, W = X⁻¹ in full), so this is a diagnostic
# for n ≲ 2 × 10⁴, not a method.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra, Random, Printf
using CliqueTrees, CliqueTrees.Multifrontal, Krylov
using CliqueTrees.Multifrontal: complete!

function mdmc(S::Matrix{Float64}, σ::Dict{Tuple{Int, Int}, Int8}, λ::Real; tol::Real)
    n = size(S, 1); I = collect(1:n); J = collect(1:n); V = [S[i, i] + λ for i in 1:n]

    for ((i, j), s) in σ
        push!(I, i); push!(J, j); push!(V, S[i, j] + λ * s)
    end

    C = sparse(I, J, V, n, n)
    M = Symmetric(C, :L)
    F = ChordalCholesky{:L}(M)
    t = @elapsed complete!(F, M; tol)
    Xe = sparse(F)                  # on the chordal embedding
    X, infeas = project(Xe, sparse(M))
    return X, Xe, t, infeas
end

function main(args)
    dir = args[1]
    maxouter = "--maxouter" in args ? parse(Int, args[findfirst(==("--maxouter"), args) + 1]) : 30
    flip = "--flip" in args
    λ = read_meta(joinpath(dir, "meta.toml"))["lambda"]
    Y = center!(read_matrix(joinpath(dir, "Y.bin")))
    n, N = size(Y)
    S = Y * Y' ./ (N - 1)

    # thresholding guess
    σ = Dict{Tuple{Int, Int}, Int8}()

    for j in 1:n, i in (j + 1):n
        abs(S[i, j]) > λ && (σ[(i, j)] = -Int8(sign(S[i, j])))
    end

    @printf("%s  n=%d  λ=%.4g  threads=%d  flip=%s\n", dir, n, λ, Threads.nthreads(), flip)
    @printf("%5s %8s %10s %16s %8s %8s %8s %10s %9s\n",
        "round", "|G|", "t_mdmc", "objective", "sign", "zero", "zero∈G̃", "kkt/λ", "infeas")

    t_total = 0.0
    seen = Set{UInt}()

    for round in 1:maxouter
        X, Xe, t, infeas = try
            mdmc(S, σ, λ; tol = 1e-7)
        catch e
            println("MDMC failed: ", e); break
        end

        t_total += t
        Xd = Matrix(Symmetric(X, :L))
        W = inv(cholesky(Symmetric(Xd)))
        obj = dot(S, Xd) - logdet(cholesky(Symmetric(Xd))) + λ * sum(abs, Xd)

        badsign = [(i, j) for ((i, j), s) in σ if X[i, j] * s < 0]
        badzero = Tuple{Int, Int, Int8}[]; inemb = 0; kkt = 0.0

        for j in 1:n, i in (j + 1):n
            g = S[i, j] - W[i, j]

            if haskey(σ, (i, j))
                x = X[i, j]
                r = iszero(x) ? max(abs(g) - λ, 0.0) : abs(g + copysign(λ, x))
                kkt = max(kkt, r)
            else
                r = max(abs(g) - λ, 0.0)
                kkt = max(kkt, r)

                if r > 1e-6 * λ
                    push!(badzero, (i, j, Int8(sign(-g))))
                    inemb += !iszero(Xe[i, j])
                    iszero(Xe[i, j]) && @printf("      outside G̃: |S|/λ = %.3f  |W|/λ = %.3f\n", abs(S[i, j]) / λ, abs(W[i, j]) / λ)
                end
            end
        end

        @printf("%5d %8d %10.3f %16.8f %8d %8d %8d %10.2e %9.1e\n",
            round, length(σ), t, obj, length(badsign), length(badzero), inemb, kkt / λ, infeas)

        isempty(badsign) && isempty(badzero) && break

        h = hash(sort!(collect(σ)))
        h in seen && (println("cycle detected"); break)
        push!(seen, h)

        for e in badsign
            flip ? (σ[e] = -σ[e]) : delete!(σ, e)
        end

        for (i, j, s) in badzero
            σ[(i, j)] = s
        end
    end

    @printf("total MDMC time %.3f s\n", t_total)
end

main(ARGS)
