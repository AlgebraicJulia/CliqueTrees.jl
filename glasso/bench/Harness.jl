module Harness

using LinearAlgebra, SparseArrays, Random, TOML, Printf

export chain_precision, grid_precision, cluster_precision, pattern_precision, suitesparse_pattern,
    sample, center!, foreach_tile, choose_lambda, threshold_covariance, band_covariance,
    write_matrix, read_matrix, write_coo, read_coo, write_meta, read_meta,
    objective, kkt_residual, support_f1, project

# ===== ground-truth precision matrices =====

# QUIC/BigQUIC chain: Θᵢᵢ = 1.25, Θᵢ,ᵢ₊₁ = -0.5
function chain_precision(n::Int)
    return spdiagm(-1 => fill(-0.5, n - 1), 0 => fill(1.25, n), 1 => fill(-0.5, n - 1))
end

# Zhang–Fattahi–Sojoudi (2018), case study 2: off-diagonals uniform in [-1, 1],
# corrupted to zero w.p. 0.3, diagonal 1 + Σⱼ |Θᵢⱼ|. The input pattern is
# taken from the strict lower triangle of `P`.
function pattern_precision(P::SparseMatrixCSC; rng = Random.default_rng(), drop = 0.3)
    n = size(P, 1); I = Int[]; J = Int[]; V = Float64[]
    rows = rowvals(P)

    for j in 1:n, p in nzrange(P, j)
        i = rows[p]

        if i > j && rand(rng) >= drop
            push!(I, i); push!(J, j); push!(V, 2rand(rng) - 1)
        end
    end

    E = sparse(I, J, V, n, n)
    E = E + E'
    d = 1 .+ vec(sum(abs, E; dims = 2))
    return E + spdiagm(0 => d)
end

function grid_pattern(dims::NTuple{D, Int}) where {D}
    n = prod(dims); I = Int[]; J = Int[]
    lin = LinearIndices(dims)

    for c in CartesianIndices(dims), d in 1:D
        if c[d] < dims[d]
            e = CartesianIndex(ntuple(k -> k == d ? 1 : 0, D))
            push!(I, lin[c + e]); push!(J, lin[c])
        end
    end

    return sparse(I, J, true, n, n)
end

grid_precision(dims::NTuple; kw...) = pattern_precision(grid_pattern(dims); kw...)

# BigQUIC-style clustered random graph: `nc` clusters, average degree `deg`,
# fraction `inner` of edges within clusters.
function cluster_precision(n::Int, nc::Int, deg::Real; inner = 0.9, rng = Random.default_rng(), kw...)
    m = round(Int, n * deg / 2); I = Int[]; J = Int[]
    csize = cld(n, nc)

    for _ in 1:m
        i = rand(rng, 1:n)

        if rand(rng) < inner
            c = (i - 1) ÷ csize
            j = rand(rng, (c * csize + 1):min(n, (c + 1) * csize))
        else
            j = rand(rng, 1:n)
        end

        i == j && continue
        push!(I, max(i, j)); push!(J, min(i, j))
    end

    return pattern_precision(sparse(I, J, true, n, n); rng, kw...)
end

# pattern of a SuiteSparse matrix, fetched from the UF CISE mirror
function suitesparse_pattern(group::String, name::String, dir::String)
    mtx = joinpath(dir, name, "$name.mtx")

    if !isfile(mtx)
        url = "https://www.cise.ufl.edu/research/sparse/MM/$group/$name.tar.gz"
        tgz = joinpath(dir, "$name.tar.gz")
        mkpath(dir)
        run(`curl -s -L --fail -o $tgz $url`)
        run(`tar -xzf $tgz -C $dir`)
        rm(tgz)
    end

    A = read_mtx_pattern(mtx)
    return A .| A'
end

function read_mtx_pattern(path::String)
    open(path) do io
        header = lowercase(readline(io))
        line = readline(io)

        while startswith(line, '%')
            line = readline(io)
        end

        m, n, nz = parse.(Int, split(line))
        I = Vector{Int}(undef, nz); J = Vector{Int}(undef, nz)

        for k in 1:nz
            f = split(readline(io))
            I[k] = parse(Int, f[1]); J[k] = parse(Int, f[2])
        end

        @assert m == n "SuiteSparse pattern must be square"
        return sparse(I, J, true, n, n)
    end
end

# ===== sampling =====

# N samples from N(0, Θ⁻¹), returned as an n × N matrix (columns are samples)
function sample(Θ::SparseMatrixCSC, N::Int; rng = Random.default_rng())
    F = cholesky(Symmetric(Θ, :L))     # Θ[p, p] = L Lᵀ
    L = sparse(F.L); p = F.p
    Z = randn(rng, size(Θ, 1), N)
    Y = similar(Z)
    Y[p, :] = UpperTriangular(copy(L')) \ Z
    return Y
end

function center!(Y::Matrix)
    Y .-= sum(Y; dims = 2) ./ size(Y, 2)
    return Y
end

# ===== tiled sample covariance S = Y Yᵀ / (N - 1), Y centered =====

# Calls f(ir, jr, B) with B = S[ir, jr] for column blocks jr covering the
# lower triangle (ir = first(jr):n). Never stores more than `maxbuf` entries.
function foreach_tile(f, Y::Matrix{Float64}; maxbuf::Int = 1 << 28)
    n, N = size(Y)
    block = clamp(maxbuf ÷ n, 64, n)
    buf = Matrix{Float64}(undef, n, block)
    scale = 1 / (N - 1)

    for j0 in 1:block:n
        jr = j0:min(j0 + block - 1, n)
        ir = j0:n
        B = view(buf, 1:length(ir), 1:length(jr))
        mul!(B, view(Y, ir, :), view(Y, jr, :)', scale, false)
        f(ir, jr, B)
    end

    return
end

# Threaded scan over the columns of a tile; `g(i, j, s)` is called for every
# lower-triangular entry and the per-task results are merged with `op`.
function scan_tile(g, init, op, ir, jr, B)
    chunks = Iterators.partition(eachindex(jr), cld(length(jr), Threads.nthreads()))

    tasks = map(chunks) do cols
        Threads.@spawn begin
            acc = init()

            for c in cols
                j = jr[c]

                for r in (j - first(ir) + 1):length(ir)
                    acc = g(acc, ir[r], j, B[r, c])
                end
            end

            acc
        end
    end

    return reduce(op, fetch.(tasks))
end

# λ such that #{i > j : |Sᵢⱼ| > λ} ≈ target, via a log-spaced histogram
function choose_lambda(Y::Matrix{Float64}, target::Int; nbins = 20000, lo = 1e-8, hi = 1e2)
    edges = exp.(range(log(lo), log(hi); length = nbins + 1))
    counts = zeros(Int, nbins + 1)

    foreach_tile(Y) do ir, jr, B
        h = scan_tile(() -> zeros(Int, nbins + 1), +, ir, jr, B) do acc, i, j, s
            if i > j
                k = searchsortedlast(edges, abs(s))
                acc[clamp(k, 1, nbins + 1)] += 1
            end
            acc
        end
        counts .+= h
    end

    above = reverse(cumsum(reverse(counts)))   # above[k] = #{|s| ≥ edges[k]}
    k = findfirst(≤(target), above)
    return k === nothing ? hi : edges[k]
end

# Soft-thresholded covariance, lower triangle. With `diagshift = λ` the result
# corresponds to graphical lasso with the diagonal also penalized (as in SQUIC).
function threshold_covariance(Y::Matrix{Float64}, λ::Real; diagshift::Real = 0.0)
    A = band_covariance(Y, λ)
    rows = rowvals(A); vals = nonzeros(A)

    for j in axes(A, 2), p in nzrange(A, j)
        s = vals[p]
        vals[p] = rows[p] == j ? s + diagshift : s - copysign(λ, s)
    end

    return A
end

# Raw covariance entries with |Sᵢⱼ| > μ, plus the diagonal (lower triangle).
#
# Default: FP32 prefilter. Column tiles of the lower triangle in FP32 (one SGEMM each, twice the FP64
# rate) select candidates with a worst-case error margin, and every candidate is recomputed in FP64
# and tested exactly, so the pattern is the FP64 one (up to the rounding of the FP64 dot products).
# An entry is a candidate if
#     |s̃ᵢⱼ| > (N - 1) μ - τ wᵢ wⱼ,   τ = 1.1 (2u + (N + 2) u),   u = 2⁻²⁴,   wᵢ = ‖yᵢ‖,
# a bound on the FP32 dot product of the rounded rows (|Σ yᵢₖ yⱼₖ| ≤ ‖yᵢ‖‖yⱼ‖). Same rule as the GPU
# (cuglasso cg_band_covariance, CG_MATH_FP32_PREFILTER). GLASSO_COV=fp64 selects the plain FP64 tiles.
# `Yt` (N × n, = Yᵀ) may be passed to avoid a copy.
function band_covariance(Y::Matrix{Float64}, μ::Real; Yt::Union{Nothing, Matrix{Float64}} = nothing,
        prefilter::Bool = get(ENV, "GLASSO_COV", "fp32") != "fp64", maxbuf::Int = 1 << 28)
    prefilter || return band_covariance_fp64(Y, μ)
    n, N = size(Y); T = Threads.nthreads()
    Yt = isnothing(Yt) ? copy(Y') : Yt
    Y32 = Matrix{Float32}(Y)
    w = Vector{Float64}(undef, n)
    Threads.@threads for i in 1:n
        @inbounds w[i] = sqrt(coldot(Yt, i, i))
    end
    u = 2.0^-24; τ = 1.1 * (2u + (N + 2) * u)
    cut = (N - 1) * μ; scale = 1 / (N - 1)

    block = clamp(maxbuf ÷ n, 64, n)
    buf = Matrix{Float32}(undef, n, block)
    colrows = [Int32[] for _ in 1:block]; colvals = [Float64[] for _ in 1:block]
    colptr = Vector{Int}(undef, n + 1); colptr[1] = 1
    rowval = Int32[]; nzval = Float64[]
    sizehint!(rowval, 16n); sizehint!(nzval, 16n)

    for j0 in 1:block:n
        jr = j0:min(j0 + block - 1, n); nc = length(jr)
        ir = j0:n
        B = view(buf, 1:length(ir), 1:nc)
        mul!(B, view(Y32, ir, :), view(Y32, jr, :)')

        Threads.@threads :dynamic for c in 1:nc
            j = jr[c]; r0 = j - j0 + 1
            rows = colrows[c]; vals = colvals[c]
            empty!(rows); empty!(vals)
            wj = w[j]
            push!(rows, j); push!(vals, coldot(Yt, j, j) * scale)       # diagonal, exact

            @inbounds for r in (r0 + 1):length(ir)
                i = j0 + r - 1
                if abs(B[r, c]) > cut - τ * w[i] * wj
                    s = coldot(Yt, i, j) * scale
                    abs(s) > μ && (push!(rows, i); push!(vals, s))
                end
            end
        end

        for c in 1:nc
            append!(rowval, colrows[c]); append!(nzval, colvals[c])
            colptr[jr[c] + 1] = length(rowval) + 1
        end
    end

    return SparseMatrixCSC(n, n, colptr, Vector{Int}(rowval), nzval)
end

# column dot product Ytᵢ · Ytⱼ, single-threaded (called from inside threaded loops: no nested BLAS)
@inline function coldot(Yt::Matrix{Float64}, i::Int, j::Int)
    N = size(Yt, 1); a = (i - 1) * N; b = (j - 1) * N
    s1 = s2 = s3 = s4 = 0.0; k = 1

    @inbounds while k + 3 <= N
        s1 = muladd(Yt[a + k], Yt[b + k], s1); s2 = muladd(Yt[a + k + 1], Yt[b + k + 1], s2)
        s3 = muladd(Yt[a + k + 2], Yt[b + k + 2], s3); s4 = muladd(Yt[a + k + 3], Yt[b + k + 3], s4)
        k += 4
    end

    @inbounds while k <= N
        s1 = muladd(Yt[a + k], Yt[b + k], s1); k += 1
    end

    return (s1 + s2) + (s3 + s4)
end

# Plain FP64 tiles. Each tile's columns are split over threads; each thread scans its columns
# and appends to its own typed buffers, which are concatenated per tile.
function band_covariance_fp64(Y::Matrix{Float64}, μ::Real)
    n = size(Y, 1); T = Threads.nthreads()
    I = Int[]; J = Int[]; V = Float64[]
    bufs = [(Int[], Int[], Float64[]) for _ in 1:T]

    foreach_tile(Y) do ir, jr, B
        nc = length(jr); i0 = first(ir)

        Threads.@threads :static for t in 1:T
            bi, bj, bv = bufs[t]
            empty!(bi); empty!(bj); empty!(bv)

            for c in t:T:nc
                j = jr[c]
                r0 = j - i0 + 1
                push!(bi, j); push!(bj, j); push!(bv, B[r0, c])   # diagonal

                @inbounds for r in (r0 + 1):length(ir)
                    s = B[r, c]

                    if abs(s) > μ
                        push!(bi, ir[r]); push!(bj, j); push!(bv, s)
                    end
                end
            end
        end

        for (bi, bj, bv) in bufs
            append!(I, bi); append!(J, bj); append!(V, bv)
        end
    end

    return sparse(I, J, V, n, n)
end

# keep the entries of X in the pattern of G; return the largest one dropped
function project(X::SparseMatrixCSC, G::SparseMatrixCSC)
    I = Int[]; J = Int[]; V = Float64[]; worst = 0.0

    for j in axes(X, 2)
        gr = view(rowvals(G), nzrange(G, j))

        for p in nzrange(X, j)
            i = rowvals(X)[p]; v = nonzeros(X)[p]

            if insorted(i, gr)
                push!(I, i); push!(J, j); push!(V, v)
            else
                worst = max(worst, abs(v))
            end
        end
    end

    return sparse(I, J, V, size(X)...), worst
end

# ===== I/O =====

function write_matrix(path::String, Y::Matrix{Float64})
    open(path, "w") do io
        write(io, Int64(size(Y, 1)), Int64(size(Y, 2)))
        write(io, Y)
    end
end

function read_matrix(path::String)
    open(path) do io
        m = read(io, Int64); n = read(io, Int64)
        Y = Matrix{Float64}(undef, m, n)
        read!(io, Y)
        return Y
    end
end

# full symmetric sparse matrix as 1-based COO: n, nnz, I, J, V
function write_coo(path::String, A::SparseMatrixCSC)
    I, J, V = findnz(A)

    open(path, "w") do io
        write(io, Int64(size(A, 1)), Int64(length(V)))
        write(io, Int64.(I), Int64.(J), Float64.(V))
    end
end

function read_coo(path::String)
    open(path) do io
        n = read(io, Int64); m = read(io, Int64)
        I = Vector{Int64}(undef, m); J = Vector{Int64}(undef, m); V = Vector{Float64}(undef, m)
        read!(io, I); read!(io, J); read!(io, V)
        return sparse(I, J, V, n, n)
    end
end

write_meta(path::String, d::AbstractDict) = open(io -> TOML.print(io, d; sorted = true), path, "w")
read_meta(path::String) = TOML.parsefile(path)

# ===== solver-independent quality measures =====
#
# All for graphical lasso with the diagonal penalized:
#
#     f(X) = tr(SX) - logdet X + λ Σᵢⱼ |Xᵢⱼ|
#

# Sᵢⱼ for each stored entry of X
function covariance_on(X::SparseMatrixCSC, Y::Matrix{Float64})
    N = size(Y, 2); Yt = copy(Y')
    S = similar(X); rows = rowvals(X); vals = nonzeros(S)

    Threads.@threads for j in 1:size(X, 2)
        for p in nzrange(X, j)
            vals[p] = dot(view(Yt, :, rows[p]), view(Yt, :, j)) / (N - 1)
        end
    end

    return S
end

function objective(X::SparseMatrixCSC, Y::Matrix{Float64}, λ::Real)
    F = cholesky(Symmetric(X))
    S = covariance_on(X, Y)
    return dot(nonzeros(S), nonzeros(X)) - logdet(F) + λ * sum(abs, nonzeros(X))
end

# Distance from 0 to the subdifferential of f, on `ncols` random columns:
#
#     Xᵢⱼ ≠ 0:   |Sᵢⱼ - Wᵢⱼ + λ sign Xᵢⱼ|
#     Xᵢⱼ = 0:   max(|Sᵢⱼ - Wᵢⱼ| - λ, 0)
#
# where W = X⁻¹. Returns the maximum, relative to λ.
function kkt_residual(X::SparseMatrixCSC, Y::Matrix{Float64}, λ::Real; ncols = 32, rng = MersenneTwister(0))
    n, N = size(Y)
    F = cholesky(Symmetric(X))
    cols = randperm(rng, n)[1:min(ncols, n)]
    worst = 0.0

    for j in cols
        e = zeros(n); e[j] = 1
        w = F \ e
        s = Y * Y[j, :] ./ (N - 1)
        x = Vector(X[:, j])

        for i in 1:n
            g = s[i] - w[i]
            r = iszero(x[i]) ? max(abs(g) - λ, 0.0) : abs(g + copysign(λ, x[i]))
            worst = max(worst, r)
        end
    end

    return worst / λ
end

# F1 score of the recovered off-diagonal support against the truth
function support_f1(X::SparseMatrixCSC, Θ::SparseMatrixCSC; tol = 0.0)
    est = Set((i, j) for (i, j, v) in zip(findnz(X)...) if i > j && abs(v) > tol)
    tru = Set((i, j) for (i, j, v) in zip(findnz(Θ)...) if i > j && v != 0)
    tp = length(intersect(est, tru))
    prec = tp / max(length(est), 1); rec = tp / max(length(tru), 1)
    return 2prec * rec / max(prec + rec, eps())
end

end
