# Thresholding + max-det matrix completion (CliqueTrees, CPU):
#
#     julia --project=. -t <threads> bench/run_ours.jl <problemdir> <outdir> [--tol 1e-7] [--polish]
#         [--band-solves] [--no-relax] [--band-tight-only] [--full-cert] [--box] [--certify]
#
# With --box, solve the box-constrained dual on the chordal pattern
# (boxsolve.jl) instead; uncertified unless --certify.
#
# With --polish, run the sign-corrected solver (glasso.jl) instead of plain
# thresholding + MDMC.
#
# Writes X.coo and result.toml. Timings are end-to-end from the raw samples Y.

include(joinpath(@__DIR__, "Harness.jl"))
using .Harness, SparseArrays, LinearAlgebra, Random
using CliqueTrees, CliqueTrees.Multifrontal, Krylov
using CliqueTrees.Multifrontal: complete!, triangular

include(joinpath(@__DIR__, "glasso.jl"))
include(joinpath(@__DIR__, "boxsolve.jl"))

function solve(Y::Matrix{Float64}, λ::Real; tol::Real, relax::Bool = true)
    t_center = @elapsed center!(Y)
    t_cov = @elapsed Cλ = threshold_covariance(Y, λ; diagshift = λ)
    M = Symmetric(Cλ, :L)
    t_symb = @elapsed F = relax ? relaxed_symbolic(M) : ChordalCholesky{:L}(M)
    t_num = @elapsed complete!(F, M; tol)
    t_out = @elapsed X = sparse(F)

    # X lives on the chordal embedding; its fill entries (outside G) are zero
    # up to the solver tolerance, so project onto G and record what was dropped
    X, infeas = project(X, sparse(M))

    stats = Dict{String, Any}(
        "infeas_fill" => infeas,
        "time_center" => t_center, "time_cov" => t_cov, "time_symbolic" => t_symb,
        "time_numeric" => t_num, "time_extract" => t_out,
        "time_total" => t_center + t_cov + t_symb + t_num + t_out,
        "nnz_threshold" => nnz(Cλ), "nnz_factor" => nnz(sparse(triangular(F))))

    return X, stats
end

function main(args)
    dir, out = args[1], args[2]
    polish = "--polish" in args
    tol = "--tol" in args ? parse(Float64, args[findfirst(==("--tol"), args) + 1]) : (polish ? 1e-12 : 1e-7)
    meta = read_meta(joinpath(dir, "meta.toml"))
    λ = meta["lambda"]
    mkpath(out)

    # warm up the compiler on a small problem of the same kind
    Θ = chain_precision(50)
    # defaults: no per-round band screening, relaxed supernodes
    # (--no-band-solves and --relax are accepted and are the defaults)
    band_solves = "--band-solves" in args
    band_loose = !("--band-tight-only" in args)
    cert = "--full-cert" in args ? :full : :band
    relax = !("--no-relax" in args)
    box = "--box" in args
    certify = "--certify" in args
    go(Y, λ) = box ? glasso_box(Y, λ; verbose = false, relax, certify) :
        polish ? glasso(Y, λ; tol, verbose = false, band_solves, band_loose, cert, relax) : solve(Y, λ; tol, relax)
    go(sample(Θ, 100; rng = MersenneTwister(0)), 0.3)

    Y = read_matrix(joinpath(dir, "Y.bin"))
    X, stats = go(Y, λ)

    write_coo(joinpath(out, "X.coo"), sparse(Symmetric(X, :L)))
    stats["solver"] = box ? "ours-box" : polish ? (band_solves ? "ours-polish" : "ours-polish-nobs") : "ours"
    stats["cert"] = string(cert)
    stats["relax"] = relax
    stats["tol"] = tol
    stats["threads"] = Threads.nthreads()
    stats["blas_threads"] = BLAS.get_num_threads()
    write_meta(joinpath(out, "result.toml"), stats)
    println(stats)
end

main(ARGS)
