# Graphical lasso by thresholding + MDMC with sign correction.
#
#     minimize tr(SX) - logdet X + λ Σᵢⱼ |Xᵢⱼ|      (diagonal penalized, as in SQUIC)
#
# Restricted to a support G with signs σ on G, this is the MDMC problem with
# data C_σ = S + λσ on G (Sᵢᵢ + λ on the diagonal). Thresholding guesses
# G = {|Sᵢⱼ| > λ}, σ = -sign(S). Each round solves the MDMC and corrects
#
#     Xᵢⱼ σᵢⱼ < 0,   (i, j) ∈ G   →  drop (i, j) from G
#     |Sᵢⱼ - Wᵢⱼ| > λ, (i, j) ∉ G   →  add (i, j) with σᵢⱼ = sign(Wᵢⱼ - Sᵢⱼ)
#
# where W = X⁻¹. When no correction is needed the KKT conditions hold.
#
# The second test is exact on the chordal embedding G̃, where W comes from
# a selected inversion, and on the band (1 - δ)λ < |Sᵢⱼ| ≤ λ, where W is
# computed by solves. Entries outside both are assumed to satisfy it; the
# sampled KKT check in check.jl audits this.
#
# Dropping entries keeps the embedding, so the next round reuses the
# symbolic factorization and warm starts from the previous W.

using CliqueTrees, CliqueTrees.Multifrontal, Krylov
using CliqueTrees.Multifrontal: complete!, triangular, selinv!
using CliqueTrees: neighbors, vertices, Relaxed

# ===== relaxed supernode amalgamation =====
#
# CliqueTrees' maximal supernodes are nearly nodal on irregular patterns, so
# each column pushes its whole update matrix to the parent. Merge a supernode
# into its parent when the parent is the next supernode and the explicit
# zeros this adds are small (CHOLMOD's rule), and pad the pattern so merged
# columns share one structure. The padded pattern is chordal, and its maximal
# supernodes under the same ordering are the relaxed supernodes.

# groups of consecutive supernodes to merge, CHOLMOD's relaxed rule
function relaxed_groups(S; nrelax = (4, 16, 48), zrelax = (0.8, 0.1, 0.05))
    nf = length(vertices(S.res))
    ncol = [length(neighbors(S.res, f)) for f in 1:nf]
    cnt = [ncol[f] + length(neighbors(S.sep, f)) for f in 1:nf]   # first-column count
    zeros_ = zeros(Float64, nf)
    head = collect(1:nf)                                          # group of each supernode
    merged = falses(nf)

    for j in 1:(nf - 1)
        p = S.pnt[j]
        p == j + 1 || continue                                    # parent must follow j
        nj = ncol[j]; np = ncol[p]; ns = nj + np
        extra = nj * (nj + cnt[p] - cnt[j])                       # zeros added to j's columns
        total = ns * (nj + cnt[p]) - ns * (ns - 1) ÷ 2
        z = (zeros_[j] + zeros_[p] + extra) / total

        ok = ns <= nrelax[1] ||
            (ns <= nrelax[2] && z < zrelax[1]) ||
            (ns <= nrelax[3] && z < zrelax[2]) ||
            z < zrelax[3]

        if ok
            ncol[p] = ns; cnt[p] = nj + cnt[p]; zeros_[p] += zeros_[j] + extra
            merged[j] = true
        end
    end

    # group = maximal run j, j+1, ..., p of merged supernodes ending at an unmerged one
    groups = Vector{Vector{Int}}()
    run = Int[]

    for f in 1:nf
        push!(run, f)

        if !merged[f]
            push!(groups, run); run = Int[]
        end
    end

    return groups
end

# padded pattern (original ordering, lower triangle, explicit zeros) for A
function amalgamate(A::SparseMatrixCSC, F; kw...)
    S = F.L.S; n = size(A, 1); perm = F.perm
    groups = relaxed_groups(S; kw...)
    I = Int[]; J = Int[]

    for g in groups
        cols = reduce(vcat, [collect(neighbors(S.res, f)) for f in g])
        rows = vcat(cols, collect(neighbors(S.sep, last(g))))

        for (a, c) in enumerate(cols), r in rows[a:end]
            i, j = perm[r], perm[c]
            i < j && ((i, j) = (j, i))
            push!(I, i); push!(J, j)
        end
    end

    # one sparse() call: adding matrices would drop the explicit zeros
    Ia, Ja, Va = findnz(tril(A))
    P = sparse([Ia; I], [Ja; J], [Va; zeros(length(I))], n, n)
    return P, length(groups)
end

# symbolic factorization of the pattern of A with relaxed supernodes
# (CliqueTrees' Relaxed partition; `amalgamate` above is the earlier
# pattern-padding version, kept for comparison in bench/amalgamate.jl)
# GLASSO_RELAX: "default" (Relaxed() defaults), "fund" (no merging: Fundamental), or
# "n1,n2,n3,z1,z2,z3" (Relaxed thresholds). Merging pads fronts with zeros: cheaper factorizations,
# but the fisher products' triangular work grows with nn³ (bayer01: 3.7 vs 1.6 TFLOP per product).
function relax_snd()
    r = get(ENV, "GLASSO_RELAX", "default")
    r == "default" && return Relaxed()
    r == "fund" && return Fundamental()
    v = split(r, ",")
    return Relaxed(; n1 = parse(Int, v[1]), n2 = parse(Int, v[2]), n3 = parse(Int, v[3]),
        z1 = parse(Float64, v[4]), z2 = parse(Float64, v[5]), z3 = parse(Float64, v[6]))
end

function relaxed_symbolic(A::Symmetric; kw...)
    return ChordalCholesky{:L}(A; snd = relax_snd(), kw...)
end

# position of (i, j) in the column j of A, or 0
function findentry(A::SparseMatrixCSC, i::Integer, j::Integer)
    r = nzrange(A, j)
    k = searchsortedfirst(view(rowvals(A), r), i)
    return k <= length(r) && rowvals(A)[r[k]] == i ? r[k] : 0
end

# Wᵢⱼ for the given pairs, by solving X w = eⱼ for each distinct column;
# column chunks are distributed over threads with single-threaded BLAS
function inverse_entries(F, pairs::Vector{Tuple{Int, Int}}; chunk = 64)
    n = size(F, 1)
    bycol = Dict{Int, Vector{Int}}()

    for (k, (i, j)) in enumerate(pairs)
        push!(get!(bycol, j, Int[]), k)
    end

    cols = collect(keys(bycol)); out = zeros(length(pairs))
    chunks = collect(Iterators.partition(cols, chunk))
    T = Threads.nthreads()
    nblas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)

    try
        Threads.@threads :static for t in 1:T
            B = zeros(n, chunk)

            for k in t:T:length(chunks)
                cs = chunks[k]; Bk = view(B, :, 1:length(cs))
                fill!(Bk, 0)

                for (c, j) in enumerate(cs)
                    Bk[j, c] = 1
                end

                ldiv!(F, Bk)

                for (c, j) in enumerate(cs), q in bycol[j]
                    out[q] = Bk[pairs[q][1], c]
                end
            end
        end
    finally
        BLAS.set_num_threads(nblas)
    end

    return out, length(cols)
end

# f(P) for P supported on σ ∪ diag, factored on an existing symbolic
# factorization; returns Inf if P is not positive definite
function objective_on(F, P::SparseMatrixCSC, Sentry, λ::Real)
    Fp = try
        cholesky!(copyto!(copy(F), Symmetric(P)))
    catch e
        e isa PosDefException || rethrow()
        return Inf
    end

    issuccess(Fp) || return Inf
    val = -logdet(Fp)

    for j in axes(P, 2), p in nzrange(P, j)
        i = rowvals(P)[p]; x = nonzeros(P)[p]
        val += Sentry(i, j) * x + λ * abs(x)
    end

    return val
end

# Exact certificate without a second covariance pass. The first pass stored
# Sb = {|Sᵢⱼ| > (1 - δ)λ} (the band), so every pair outside the band has
# |Sᵢⱼ| ≤ (1 - δ)λ and can violate |Sᵢⱼ - Wᵢⱼ| ≤ λ only if |Wᵢⱼ| > δλ. Stream
# W = X⁻¹ by column chunks (multi-RHS solves) and test
#
#     band or support pairs:           exactly (S from Sb, or a dot product)
#     other pairs with |Wᵢⱼ| > δλ:      exactly (S by a dot product)
#     other pairs with |Wᵢⱼ| ≤ δλ:      certified by the bound (residual 0)
#
# Returns the largest residual (relative to λ) and the violated zeros.
function certify_band(F, X::SparseMatrixCSC, Sb::SparseMatrixCSC, Yt::Matrix{Float64}, λ::Real, δ::Real;
        chunk = 64, rtol = 1e-9)
    n = size(X, 1); N = size(Yt, 1)
    chunks = collect(Iterators.partition(1:n, chunk))
    T = Threads.nthreads()
    results = Vector{Tuple{Float64, Vector{Tuple{Int, Int, Int8, Float64}}, Int}}(undef, T)
    nblas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)

    try
        Threads.@threads :static for t in 1:T
            B = zeros(n, chunk); x = zeros(n); sv = fill(NaN, n)
            w = 0.0; a = Tuple{Int, Int, Int8, Float64}[]; ndot = 0

            for k in t:T:length(chunks)
                jr = chunks[k]; Bk = view(B, :, 1:length(jr))
                fill!(Bk, 0)

                for (c, j) in enumerate(jr)
                    Bk[j, c] = 1
                end

                ldiv!(F, Bk)                                # W[:, jr]

                for (c, j) in enumerate(jr)
                    for p in nzrange(X, j)
                        x[rowvals(X)[p]] = nonzeros(X)[p]
                    end

                    for p in nzrange(Sb, j)
                        sv[rowvals(Sb)[p]] = nonzeros(Sb)[p]
                    end

                    for i in j:n
                        wi = Bk[i, c]; si = sv[i]

                        if iszero(x[i])
                            if isnan(si)
                                abs(wi) <= δ * λ && continue        # certified by the bound
                                si = dot(view(Yt, :, i), view(Yt, :, j)) / (N - 1); ndot += 1
                            end

                            g = si - wi
                            r = max(abs(g) - λ, 0.0)
                            r > rtol * λ && push!(a, (i, j, -Int8(sign(g)), r))
                        else
                            if isnan(si)
                                si = dot(view(Yt, :, i), view(Yt, :, j)) / (N - 1); ndot += 1
                            end

                            r = abs(si - wi + copysign(λ, x[i]))
                        end

                        w = max(w, r)
                    end

                    for p in nzrange(X, j)
                        x[rowvals(X)[p]] = 0
                    end

                    for p in nzrange(Sb, j)
                        sv[rowvals(Sb)[p]] = NaN
                    end
                end
            end

            results[t] = (w, a, ndot)
        end
    finally
        BLAS.set_num_threads(nblas)
    end

    return maximum(first, results) / λ, reduce(vcat, getindex.(results, 2)), sum(last, results)
end

# Second-order prediction of the MDMC solution on the thresholded pattern:
# with Cλ = D + T (D diagonal, T off-diagonal), (D + T)⁻¹ ≈ D⁻¹ - D⁻¹TD⁻¹ +
# D⁻¹TD⁻¹TD⁻¹, so Xᵢⱼ has the wrong sign (that of Tᵢⱼ) when the two-step sum
# Σₖ TᵢₖTₖⱼ/Dₖₖ through common neighbours outweighs Tᵢⱼ. Returns the entries
# of σ predicted to be dropped in round 1.
function predict_wrong_signs(σ::Dict{Tuple{Int, Int}, Int8}, Sentry, d::Vector{Float64}, λ::Real)
    n = length(d); I = Int[]; J = Int[]; V = Float64[]

    for ((i, j), s) in σ
        t = Sentry(i, j) + λ * s                           # soft-thresholded value
        push!(I, i, j); push!(J, j, i); push!(V, t, t)
    end

    T = sparse(I, J, V, n, n)
    T2 = T * spdiagm(0 => 1 ./ d) * T
    return [(i, j) for ((i, j), s) in σ if (T2[i, j] - T[i, j]) * s < 0]
end

# strict lower triangle of the chordal embedding of F, in the original
# ordering, as a structural pattern (sparse(F) may drop exact zeros)
function embedding(F)
    T = copy(F); fill!(triangular(T), 1)
    Ip, Jp, _ = findnz(sparse(triangular(T)))
    p = F.perm; n = size(F, 1)
    I = Int[]; J = Int[]

    for k in eachindex(Ip)
        i, j = p[Ip[k]], p[Jp[k]]
        i == j && continue
        i < j && ((i, j) = (j, i))
        push!(I, i); push!(J, j)
    end

    return sparse(I, J, true, n, n)
end

# Warm start across a change of embedding: the projected inverse of the
# previous solution Xold on the new embedding. Entries in the old embedding
# come from its selected inverse Wold; the rest from solves with Xold.
# Returns a factorization object sharing the symbolic factorization of F0.
function transfer(F0, Fold, Wold::SparseMatrixCSC, Eold::SparseMatrixCSC)
    n = size(F0, 1)
    T = copy(F0); fill!(triangular(T), 1)
    Ip, Jp, _ = findnz(sparse(triangular(T)))          # embedding, permuted
    perm = F0.perm
    I = similar(Ip); J = similar(Jp); V = zeros(length(Ip))
    pairs = Tuple{Int, Int}[]; slots = Int[]

    for k in eachindex(Ip)
        i, j = minmax(perm[Ip[k]], perm[Jp[k]]) |> reverse
        I[k] = i; J[k] = j

        if i == j || findentry(Eold, i, j) > 0
            V[k] = Wold[i, j]
        else
            push!(pairs, (i, j)); push!(slots, k)
        end
    end

    V[slots] = first(inverse_entries(Fold, pairs))
    copyto!(T, Symmetric(sparse(I, J, V, n, n), :L))
    return T, length(pairs)
end

# X restricted to the support σ (and the diagonal)
function estimate(F, σ::Dict{Tuple{Int, Int}, Int8})
    I, J, V = findnz(sparse(F))
    sel = [k for k in eachindex(V) if I[k] == J[k] || haskey(σ, (max(I[k], J[k]), min(I[k], J[k])))]
    return sparse(I[sel], J[sel], V[sel], size(F)...)
end

# Exact certificate over all pairs: stream S and W = X⁻¹ by column chunks
# (one GEMM and one multi-RHS solve per chunk) and evaluate
#
#     Xᵢⱼ ≠ 0:   |Sᵢⱼ - Wᵢⱼ + λ sign Xᵢⱼ|
#     Xᵢⱼ = 0:   max(|Sᵢⱼ - Wᵢⱼ| - λ, 0)
#
# Returns the largest residual (relative to λ) and the violated zeros with
# their signs and sizes. The fronts are small, so the solves are memory
# bound: each thread takes every T-th chunk with single-threaded BLAS and
# preallocated buffers, and only the rows i ≥ j of S are formed.
function certify(F, X::SparseMatrixCSC, Y::Matrix{Float64}, λ::Real; chunk = 64, rtol = 1e-9)
    n, N = size(Y)
    chunks = collect(Iterators.partition(1:n, chunk))
    T = Threads.nthreads()
    results = Vector{Tuple{Float64, Vector{Tuple{Int, Int, Int8, Float64}}}}(undef, T)
    nblas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)

    try
        Threads.@threads :static for t in 1:T
            B = zeros(n, chunk); Sk = zeros(n, chunk); x = zeros(n)
            w = 0.0; a = Tuple{Int, Int, Int8, Float64}[]

            for k in t:T:length(chunks)
                jr = chunks[k]; m = length(jr); j0 = first(jr)
                Bk = view(B, :, 1:m)
                fill!(Bk, 0)

                for (c, j) in enumerate(jr)
                    Bk[j, c] = 1
                end

                ldiv!(F, Bk)                                # W[:, jr]
                Sv = view(Sk, j0:n, 1:m)
                mul!(Sv, view(Y, j0:n, :), view(Y, jr, :)', 1 / (N - 1), false)

                for (c, j) in enumerate(jr)
                    for p in nzrange(X, j)
                        x[rowvals(X)[p]] = nonzeros(X)[p]
                    end

                    for i in j:n
                        g = Sk[i, c] - Bk[i, c]

                        if iszero(x[i])
                            r = max(abs(g) - λ, 0.0)
                            r > rtol * λ && push!(a, (i, j, -Int8(sign(g)), r))
                        else
                            r = abs(g + copysign(λ, x[i]))
                        end

                        w = max(w, r)
                    end

                    for p in nzrange(X, j)
                        x[rowvals(X)[p]] = 0
                    end
                end
            end

            results[t] = (w, a)
        end
    finally
        BLAS.set_num_threads(nblas)
    end

    return maximum(first, results) / λ, reduce(vcat, last.(results))
end

# MDMC by homotopy, for when the zero-fill start is not feasible: solve with
# data D + τT (diagonal D, off-diagonal T) for τ: 0 → 1, warm starting each
# solve from the previous one. τ = 0 is always feasible. Returns the
# factorization at τ = 1, or nothing if τ stalls (no PD completion, up to
# the step resolution).
function complete_homotopy(F0, M::Symmetric; tol, gtol = 0.0, minstep = 1e-6)
    A = parent(M)
    Dg = spdiagm(0 => diag(A)); T = A - Dg
    τ = 0.0; step = 0.5; F = nothing; Wf = nothing

    while τ < 1
        τn = min(1.0, τ + step)
        Ft = copy(F0)

        ok = try
            complete!(Ft, Symmetric(Dg + τn * T, :L); tol = τn == 1 ? tol : 1e-3, gtol = τn == 1 ? gtol : 0.0, init = Wf); true
        catch e
            e isa PosDefException || rethrow()
            false
        end

        if ok
            τ = τn; F = Ft; Wf = selinv!(copy(Ft)); step = min(2step, 0.5)
        else
            step /= 4
            step < minstep && return nothing
        end
    end

    return F
end

# ===== monotone fallback (Algorithm F, ratio-test form) =====
#
# From a positive definite X in an orthant face, alternate
#
#   A. face step: X̃ = MDMC(supp X, sign X); move to the first sign crossing
#      of [X, X̃] and zero the entries that cross; repeat until X = X̃;
#   B. add step: violators of the exact certificate join with σ = sign(W - S);
#      D = X̃ - X with wrong-direction additions removed; ratio test on
#      supp X, then backtrack on f.
#
# f strictly decreases and face optima are never revisited, so this ends at
# the graphical lasso solution after finitely many MDMC solves (exact
# arithmetic). Used only when the plain loop is rejected, cycles, or is
# infeasible.

entry(X::SparseMatrixCSC, i, j) = (p = findentry(X, i, j); p > 0 ? nonzeros(X)[p] : 0.0)

function signs(X::SparseMatrixCSC)
    σ = Dict{Tuple{Int, Int}, Int8}()

    for j in axes(X, 2), p in nzrange(X, j)
        i = rowvals(X)[p]; v = nonzeros(X)[p]
        i > j && !iszero(v) && (σ[(i, j)] = Int8(sign(v)))
    end

    return σ
end

# MDMC on the working set σ. Warm started from `prev = (F, W, E)` of an
# earlier solve whose data contain these (a subset of a feasible working set
# is feasible, and the earlier W is a feasible starting point); falls back to
# a cold start. Returns (F, X̂ on σ, (F, W, E)) or nothing if infeasible.
function mdmc_once(σ, Sentry, d::Vector{Float64}, λ::Real; tol, gtol = 0.0, prev = nothing)
    n = length(d); I = collect(1:n); J = collect(1:n); V = copy(d)

    for ((i, j), s) in σ
        push!(I, i); push!(J, j); push!(V, Sentry(i, j) + λ * s)
    end

    M = Symmetric(sparse(I, J, V, n, n), :L)
    F0 = relaxed_symbolic(M)
    init = isnothing(prev) ? nothing : first(transfer(F0, prev...))
    F = copy(F0)

    try
        complete!(F, M; tol, gtol, init)
    catch e
        e isa PosDefException || rethrow()
        F = complete_homotopy(F0, M; tol, gtol)
        isnothing(F) && return nothing
    end

    X = sparse(F)
    Wf = selinv!(copy(F))
    W = sparse(Symmetric(sparse(triangular(Wf)), :L))[F.invp, F.invp]
    return F, estimate(F, σ), (F, W, embedding(F))
end

# zero the symmetric pairs `hit` of X
function zero_pairs!(X::SparseMatrixCSC, hit)
    for (i, j) in hit
        X[i, j] = 0; X[j, i] = 0
    end

    return dropzeros!(X)
end

# ratio test: largest t ≤ 1 keeping the signs of X on supp X along X + tD
function ratio(X::SparseMatrixCSC, D::SparseMatrixCSC)
    tc = 1.0; hit = Tuple{Int, Int}[]

    for ((i, j), s) in signs(X)
        x = entry(X, i, j); dx = entry(D, i, j)

        if s * (x + dx) < 0
            t = -x / dx

            if t < tc
                tc = t; empty!(hit); push!(hit, (i, j))
            elseif t == tc
                push!(hit, (i, j))
            end
        end
    end

    return tc, hit
end

function fallback(X::SparseMatrixCSC, Y::Matrix{Float64}, Sentry, d::Vector{Float64}, λ::Real;
        tol = 1e-14, gtol = 0.0, maxsolves = 10000, verbose = false, prev = nothing)
    nsolves = 0; F = nothing

    while nsolves < maxsolves
        # A. face optimum by ratio tests
        while true
            r = mdmc_once(signs(X), Sentry, d, λ; tol, gtol, prev); nsolves += 1
            isnothing(r) && error("fallback: face MDMC infeasible")
            F, Xt, prev = r
            tc, hit = ratio(X, Xt - X)
            X = zero_pairs!(X + tc * (Xt - X), tc < 1 ? hit : ())
            tc == 1 && break
        end

        # B. violators from the exact certificate
        Fx = cholesky!(copyto!(copy(F), Symmetric(X)))
        kkt, viol = certify(Fx, X, Y, λ)
        verbose && println("fallback: $nsolves solves, |supp| = $(length(signs(X))), violators = $(length(viol))")
        isempty(viol) && return X, nsolves, kkt
        sort!(viol; by = last, rev = true)

        F2 = nothing; Xt = nothing

        while true
            σ = signs(X)

            for (i, j, sg, _) in viol
                σ[(i, j)] = sg
            end

            r = mdmc_once(σ, Sentry, d, λ; tol, gtol, prev); nsolves += 1
            isnothing(r) || ((F2, Xt, prev) = r; break)
            length(viol) == 1 && error("fallback: a single addition is infeasible")
            resize!(viol, cld(length(viol), 2))
        end

        D = Xt - X

        for (i, j, sg, _) in viol
            sg * entry(D, i, j) < 0 && (D[i, j] = 0; D[j, i] = 0)
        end

        dropzeros!(D)
        tc, hit = ratio(X, D)
        f0 = objective_on(F2, X, Sentry, λ); t = tc

        while objective_on(F2, X + t * D, Sentry, λ) >= f0
            t /= 2
            t < 1e-14 && error("fallback: no decrease along the add direction")
        end

        X = zero_pairs!(X + t * D, t == tc ? hit : ())
    end

    error("fallback: no convergence after $maxsolves MDMC solves")
end

# With `embed_band`, the chordal embedding is built once on G ∪ band: W on the
# band then comes from the selected inversion and every round after the first
# is warm started. (Measured: the larger embedding makes each MDMC 10-40×
# slower, so it is off by default.)
#
# Without `band_solves`, rounds only screen the embedding and the final
# certificate finds any violations on the band. Without `band_loose`, the
# band is screened only in the tight stage.
function glasso(Y::Matrix{Float64}, λ::Real; tol = 1e-12, δ = 0.25, maxround = 20, verbose = true, embed_band = false, band_solves = true, loosetol = 1e-3, kkt_target = 1e-8, predict = true, max_rejected = 3, cgmaxiter = 100, maxiter = 50, band_loose = true, cert = :band, relax = true)
    n, N = size(Y)
    t0 = time()
    t_center = @elapsed center!(Y)
    t_cov = @elapsed Sb = band_covariance(Y, (1 - δ) * λ)
    Yt = copy(Y')
    Sentry(i, j) = (p = findentry(Sb, i, j); p > 0 ? nonzeros(Sb)[p] : dot(view(Yt, :, i), view(Yt, :, j)) / (N - 1))

    # thresholding guess
    σ = Dict{Tuple{Int, Int}, Int8}()

    for j in 1:n, p in nzrange(Sb, j)
        i = rowvals(Sb)[p]; s = nonzeros(Sb)[p]
        i > j && abs(s) > λ && (σ[(i, j)] = -Int8(sign(s)))
    end

    # drop the entries predicted to come out with the wrong sign
    npredicted = 0

    d = [Sb[i, i] + λ for i in 1:n]

    # a fill entry ΔX of the final X perturbs W by about W ΔX W: keep it below
    # 1e-10 λ (Wᵢᵢ = dᵢ)
    # (start at the target; tightened below if the certificate misses it)
    gtol = kkt_target * λ / maximum(d)^2

    if predict
        wrong = predict_wrong_signs(σ, Sentry, d, λ)
        npredicted = length(wrong)

        for e in wrong
            delete!(σ, e)
        end
    end

    F0 = nothing; E = nothing; W = nothing; Wf = nothing; F = nothing
    rounds = Dict{String, Any}[]
    t_mdmc = 0.0; t_check = 0.0; t_symb = 0.0; t_cert = 0.0
    added = Pair{Tuple{Int, Int}, Float64}[]
    certs = 0; kkt = NaN
    Flast = nothing; tight = loosetol <= tol   # last successful solve; tolerance stage

    # hybrid safeguard: accept a round only if the projection P of X̂ onto
    # its sign-consistent part is positive definite and strictly decreases
    # f below the best accepted value (starting from X = diag(1 / (Sᵢᵢ + λ)))
    fbest = sum(i -> log(Sb[i, i] + λ) + 1, 1:n)
    rejected = 0; seen = Set{UInt}()
    Pbest = spdiagm(0 => 1 ./ d)               # best accepted iterate
    fallen = false; nfallback = 0; prevbest = nothing

    for round in 1:maxround
        # C_σ, lower triangle
        I = collect(1:n); J = collect(1:n); V = [Sb[i, i] + λ for i in 1:n]

        for ((i, j), s) in σ
            push!(I, i); push!(J, j); push!(V, Sentry(i, j) + λ * s)
        end

        M = Symmetric(sparse(I, J, V, n, n), :L)

        # new symbolic factorization unless G ⊆ G̃
        warm = !isnothing(E) && all(((i, j),) -> findentry(E, i, j) > 0, keys(σ))

        F0old = F0; init = warm ? Wf : nothing; ntransfer = 0

        if !warm
            P = embed_band && isnothing(F0) ? Symmetric(Sb, :L) : M

            # keep the old embedding and its elimination ordering: the new
            # embedding is then the old one plus the fill caused by the
            # additions, and dropped entries stay in it as free variables
            t_symb += @elapsed F0 = if isnothing(F0old)
                relax ? relaxed_symbolic(P) : ChordalCholesky{:L}(P)
            else
                Ie, Je, _ = findnz(E); Im, Jm, Vm = findnz(parent(M))
                U = Symmetric(sparse([Im; Ie], [Jm; Je], [Vm; zeros(length(Ie))], n, n), :L)   # M ∪ G̃
                relax ? relaxed_symbolic(U; alg = collect(F0old.perm)) : ChordalCholesky{:L}(U; alg = collect(F0old.perm))
            end

            # warm start from the previous solution on the new embedding
            if !isnothing(Flast)
                t_symb += @elapsed init, ntransfer = transfer(F0, Flast, W, E)
            end
        end

        F = copy(F0)
        tolr = tight ? tol : loosetol
        hist = Tuple{Float64, Float64, Int, Float64}[]

        t = @elapsed ok = try
            complete!(F, M; tol = tolr, init, cgmaxiter, maxiter, gtol = tight ? gtol : 0.0, history = hist); true
        catch e
            e isa PosDefException || rethrow()
            false
        end

        # a failed cold start may still be feasible: path-follow from the diagonal
        if !ok
            t += @elapsed Fh = complete_homotopy(F0, M; tol = tolr, gtol = tight ? gtol : 0.0)
            isnothing(Fh) || (F = Fh; ok = true)
        end

        t_mdmc += t

        # Adding entries can make C_σ infeasible (no positive definite
        # completion); dropping cannot. Back off to the larger half of the
        # last additions and retry.
        if !ok
            if isempty(added)
                fallen = true; break
            end

            F0 = F0old
            sort!(added; by = last, rev = true)

            for (e, _) in added[(cld(length(added), 2) + 1):end]
                delete!(σ, e)
            end

            resize!(added, length(added) ÷ 2)
            verbose && println("infeasible: retrying with $(length(added)) additions")
            continue
        end

        Flast = F

        tc = @elapsed begin
            X = sparse(F)                                   # on G̃, full
            Wf = selinv!(copy(F))
            W = sparse(Symmetric(sparse(triangular(Wf)), :L))[F.invp, F.invp]
            E = embedding(F)                                # pattern of G̃

            badsign = [e for (e, s) in σ if X[e...] * s < 0]

            keep = copy(σ)

            for e in badsign
                delete!(keep, e)
            end

            P = estimate(F, keep)
            fP = objective_on(F, P, Sentry, λ)
            accepted = fP <= fbest + 1e-12 * abs(fbest)   # equality: fixed point
            accepted ? (fbest = min(fbest, fP); Pbest = P; prevbest = (F, W, E)) : (rejected += 1)
            add = Dict{Tuple{Int, Int}, Int8}(); viol = Dict{Tuple{Int, Int}, Float64}()

            # zero test on G̃ \ G: only |Wᵢⱼ| > δλ can violate when |Sᵢⱼ| ≤ (1-δ)λ
            for j in 1:n, p in nzrange(E, j)
                i = rowvals(E)[p]
                haskey(σ, (i, j)) && continue
                w = W[i, j]
                abs(w) <= δ * λ && findentry(Sb, i, j) == 0 && continue
                g = Sentry(i, j) - w
                abs(g) > λ * (1 + 1e-9) && (add[(i, j)] = -Int8(sign(g)); viol[(i, j)] = abs(g) - λ)
            end

            # zero test on the band outside G̃
            pairs = Tuple{Int, Int}[]

            for j in 1:n, p in nzrange(Sb, j)
                i = rowvals(Sb)[p]
                band_solves && (tight || band_loose) && i > j && !haskey(σ, (i, j)) && findentry(E, i, j) == 0 && push!(pairs, (i, j))
            end

            wb, ncols = inverse_entries(F, pairs)

            for (k, (i, j)) in enumerate(pairs)
                g = Sentry(i, j) - wb[k]
                abs(g) > λ * (1 + 1e-9) && (add[(i, j)] = -Int8(sign(g)); viol[(i, j)] = abs(g) - λ)
            end
        end

        t_check += tc
        outside = count(e -> findentry(E, e...) == 0, keys(add))

        push!(rounds, Dict{String, Any}("G" => length(σ), "warm" => warm, "transfer" => !isnothing(init) && !warm, "ntransfer" => ntransfer, "tol" => tolr, "newton" => length(hist), "cg" => sum(h -> h[3], hist; init = 0), "f_proj" => fP, "accepted" => accepted, "time_mdmc" => t, "time_check" => tc,
            "drop" => length(badsign), "add" => length(add), "add_outside" => outside, "band" => length(pairs), "band_cols" => ncols))

        verbose && println(rounds[end])

        # The safeguard rejected the round. Accepted rounds strictly decrease
        # f(P), so there are finitely many; allowing at most `max_rejected`
        # rejected rounds keeps the total finite. Then hand over.
        !accepted && rejected > max_rejected && (fallen = true; break)

        # screening found nothing: tighten the tolerance (warm re-solve on the
        # same support), then certify over all pairs
        if isempty(badsign) && isempty(add) && !tight
            tight = true
            continue
        end

        if isempty(badsign) && isempty(add)
            certs += 1
            # certify the returned estimate, refactored on the same symbolic
            t_cert += @elapsed begin
                Xhat = estimate(F, σ)
                # the certificate's solves are faster on maximal supernodes
                # when fronts are small, so refactor X̂ on its own symbolic
                Fx = relax ? cholesky!(ChordalCholesky{:L}(Symmetric(Xhat))) :
                    cholesky!(copyto!(copy(F), Symmetric(Xhat)))
                if cert === :band
                    kkt, missed, ndot = certify_band(Fx, Xhat, Sb, Yt, λ, δ)
                else
                    kkt, missed = certify(Fx, Xhat, Y, λ)
                end
            end
            verbose && println("certificate: KKT/λ = $kkt, missed zeros = $(length(missed))")
            rounds[end]["certificate"] = kkt
            rounds[end]["missed"] = length(missed)
            # certified up to the solver tolerance: tighten and re-solve warm
            if isempty(missed) && kkt > kkt_target && gtol > 1e-6 * kkt_target * λ / maximum(d)^2
                tol = max(tol / 1000, 1e-16); gtol /= 100
                verbose && println("KKT/λ = $kkt > $kkt_target: tightening to tol = $tol, gtol = $gtol")
                continue
            end

            isempty(missed) && break

            for (i, j, sg, r) in missed
                add[(i, j)] = sg; viol[(i, j)] = r
            end
        end

        # a repeated working set means the plain loop cycles: fall back
        h = hash(sort!(collect(σ)))

        if h in seen
            rounds[end]["cycle"] = true; fallen = true
            break
        end

        push!(seen, h)

        for e in badsign
            delete!(σ, e)
        end

        merge!(σ, add)
        added = [e => viol[e] for e in keys(add)]
    end

    if fallen
        verbose && println("falling back to the monotone method")
        t_mdmc += @elapsed Xhat, nfallback, kkt = fallback(Pbest, Y, Sentry, d, λ; tol, gtol, verbose, prev = prevbest)
    else
        Xhat = estimate(F, σ)
    end

    stats = Dict{String, Any}(
        "fallback" => fallen, "fallback_solves" => nfallback,
        "time_center" => t_center, "time_cov" => t_cov, "time_symbolic" => t_symb,
        "time_numeric" => t_mdmc, "time_check" => t_check, "time_certify" => t_cert,
        "certificates" => certs, "kkt_certified" => kkt, "rejected" => rejected, "predicted" => npredicted, "time_total" => time() - t0,
        "rounds" => length(rounds), "nnz_band" => nnz(Sb), "band_delta" => δ,
        "round_log" => rounds)

    return Xhat, stats
end
