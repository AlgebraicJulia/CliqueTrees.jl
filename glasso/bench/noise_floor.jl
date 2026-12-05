# Statistical noise floor of the graphical lasso estimate, to compare with solver tolerances.
#
#     julia --project=. -t 16 bench/noise_floor.jl <problemdir> <outfile.toml> [--m 30] [--seed 1]
#
# Delete-one jackknife over m randomly chosen samples (exact LOO would need N solves):
#   X̂    the estimate on all N samples (solved to the box solver's tight tolerance)
#   X̂₋ᵢ  the estimate without sample i
#   jackknife standard error   SE = sqrt((N - 1)/m · Σᵢ ‖X̂₋ᵢ - X̄‖²)    (X̄ the mean of the X̂₋ᵢ)
# Reported, all relative:
#   rse_frob      ‖SE‖_F / ‖X̂‖_F (entrywise SE, Frobenius norm)
#   gap_noise     objective gap f(X̂ + D) - f(X̂), |f(X̂)|-relative, for perturbations D = sqrt(N - 1)(X̂₋ᵢ - X̄)
#                 of one jackknife standard error (mean over i): the objective accuracy that is
#                 statistically meaningless; a solver whose objective error is far below it is "exact enough"
#   loo_nll       leave-one-out CV score: mean over i of yᵢᵀ X̂₋ᵢ yᵢ - logdet X̂₋ᵢ, and its standard error
# Each X̂₋ᵢ differs from X̂ by O(1/N): it needs a tight solve (the box solver's default) to be resolved.
include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra, Random, TOML, Printf, Statistics
include(joinpath(@__DIR__, "glasso.jl"))
include(joinpath(@__DIR__, "boxsolve.jl"))

opt(args, name, default) = (k = findfirst(==(name), args); k === nothing ? default : parse(Int, args[k + 1]))

sym(X) = (istril(X) && (X = X + transpose(tril(X, -1))); istriu(X) && (X = X + transpose(triu(X, 1))); X)

function logdet_spd(X::SparseMatrixCSC)
    F = cholesky(Symmetric(X, :L); check = false)
    issuccess(F) || return NaN
    return logdet(F)
end

# f(X) for points that may leave the cone: NaN when not positive definite
function objective_safe(X, Y, λ)
    ld = logdet_spd(X)
    isfinite(ld) || return NaN
    return objective(X, Y, λ)
end

function main(args)
    dir, out = args[1], args[2]
    m = opt(args, "--m", 30); seed = opt(args, "--seed", 1)
    λ = TOML.parsefile(joinpath(dir, "meta.toml"))["lambda"]
    Y = center!(read_matrix(joinpath(dir, "Y.bin"))); n, N = size(Y)

    t = @elapsed X0, _ = glasso_box(copy(Y), λ; verbose = false)
    X0 = sym(X0); f0 = objective(X0, Y, λ)
    @printf("%s: n %d, N %d, λ %.4g | full solve %.1f s, f = %.12e, nnz %d\n", basename(dir), n, N, λ, t, f0, nnz(X0))

    idx = randperm(MersenneTwister(seed), N)[1:m]
    Xs = SparseMatrixCSC{Float64, Int}[]; nll = Float64[]

    for (c, i) in enumerate(idx)
        keep = [k for k in 1:N if k != i]
        t = @elapsed Xi, _ = glasso_box(Y[:, keep], λ; verbose = false)
        Xi = sym(Xi); push!(Xs, Xi)
        y = Y[:, i]
        push!(nll, dot(y, Xi * y) - logdet_spd(Xi))
        @printf("   LOO %2d/%d (sample %d): %.1f s, ‖X̂₋ᵢ - X̂‖/‖X̂‖ = %.2e\n", c, m, i, t, norm(Xi - X0) / norm(X0), )
        flush(stdout)
    end

    Xbar = sum(Xs) / m
    se2 = (N - 1) / m * sum(X -> (X - Xbar) .^ 2, Xs)          # entrywise jackknife variance (sparse)
    rse = sqrt(sum(se2)) / norm(X0)
    gaps = Float64[]

    for X in Xs
        D = sqrt(N - 1) * (X - Xbar)
        f = objective_safe(X0 + D, Y, λ)
        isfinite(f) && push!(gaps, (f - f0) / abs(f0))
    end

    gap = isempty(gaps) ? NaN : mean(gaps)
    loo = mean(nll); loo_se = std(nll) / sqrt(m)
    @printf("noise floor: rse_frob %.3e | gap_noise %.3e (%d of %d perturbed points in the cone) | LOO NLL %.6f ± %.2e (rel SE %.2e)\n",
        rse, gap, length(gaps), m, loo, loo_se, loo_se / abs(loo))

    mkpath(dirname(out))
    open(out, "w") do io
        TOML.print(io, Dict("problem" => basename(dir), "n" => n, "N" => N, "lambda" => λ, "m" => m, "seed" => seed,
            "objective" => f0, "rse_frob" => rse, "gap_noise" => gap, "gap_noise_npoints" => length(gaps),
            "loo_nll" => loo, "loo_nll_se" => loo_se, "loo_indices" => idx))
    end
end

main(ARGS)
