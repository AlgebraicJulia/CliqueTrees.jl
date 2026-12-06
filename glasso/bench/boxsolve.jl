# Graphical lasso as a box-constrained dual on a chordal pattern.
#
#     maximize   logdet W
#     subject to |Wᵢⱼ - Sᵢⱼ| ≤ λ   for (i, j) in the embedding G̃,  Wᵢᵢ = Sᵢᵢ + λ
#
# with W the max-det completion of its entries on G̃. This is graphical lasso
# restricted to support G̃. Instead of pinning every entry of G to a guessed
# endpoint (MDMC + sign correction), every off-diagonal entry of G̃ moves in
# its interval; an entry ends at the upper bound (X > 0), the lower bound
# (X < 0), or strictly inside (X = 0). Solved by projected Newton-CG
# (Bertsekas) with CliqueTrees' kernels: the objective, gradient X and Hessian
# products are those of `complete!`, with every off-diagonal entry free.
# Violations outside G̃ are found by the certificate; G̃ is then extended and
# the solve continues.
#
# Prototype: mirrors complete_generic.jl using CliqueTrees internals.

using Krylov
include(joinpath(@__DIR__, "parfisher.jl"))         # defines MF = CliqueTrees.Multifrontal
# threaded copies / scatters of large update matrices in the multifrontal kernels: matrices with at
# least GLASSO_COLFOR_MIN entries. Off by default: Julia threads between multithreaded BLAS calls
# fight OpenBLAS's spinning threads (hcircuit numeric 21 s -> 74 s with 2^16)
MF.COLFOR_MIN[] = parse(Int, get(ENV, "GLASSO_COLFOR_MIN", string(typemax(Int) >> 1)))
# GLASSO_SYR2K=0: the separator update of the forward pass as two GEMMs (before: one SYR2K when na > nn)
MF.FWD_SYR2K[] = get(ENV, "GLASSO_SYR2K", "1") != "0"

mutable struct BoxProblem{F, L, H}
    F::F                        # factorization object; L = triangular(F)
    L::L
    B::L
    C::L
    Mptr::Vector{Int}
    Mval::Vector{Float64}
    Fval::Vector{Float64}
    Wval::Vector{Float64}
    fill::Vector{Int}
    H::H
    I::Vector{Int}              # variable k ↔ original pair (I[k], J[k]), I > J
    J::Vector{Int}
    lo::Vector{Float64}         # bounds in "dual units" (2 × entry value)
    hi::Vector{Float64}
    n::Int
end

# all off-diagonal entries of the embedding of F0 become boxed variables.
# Sᵢⱼ on the embedding is computed front by front (one GEMM per supernode:
# the front's rows against its residual columns), in the order in which
# complete_gen_fill! numbers the variables: for each front, for each residual
# column j, the residual rows below j, then the separator rows.
function box_setup(F0, d::Vector{Float64}, Yt::Matrix{Float64}, λ::Real)
    F = copy(F0); L = triangular(F); n = size(F, 1); N = size(Yt, 1)   # Yt: N × n
    Cd = MF.sympermute(sparse(1:n, 1:n, d, n, n), F.invp, 'L', 'L')
    copyto!(L, Cd)

    m = MF.half(MF.ndz(L.S) + MF.ncl(L.S)) + MF.nlz(L.S) - nnz(Cd)
    diag = CliqueTrees.FVector{Int}(undef, n)
    fill = CliqueTrees.FVector{Int}(undef, m)
    frow = CliqueTrees.FVector{Int}(undef, m)
    fcol = CliqueTrees.FVector{Int}(undef, m)
    MF.complete_gen_diag_ind!(diag, L.S)
    MF.complete_gen_fill!(fill, frow, fcol, diag, L.S, Cd, L.uplo)

    B = similar(L); C = similar(L)
    Mptr = CliqueTrees.FVector{Int}(undef, L.S.nMptr)
    Mval = CliqueTrees.FVector{Float64}(undef, L.S.nMval)
    Fval = CliqueTrees.FVector{Float64}(undef, L.S.nFval * L.S.nFval)
    Wval = CliqueTrees.FVector{Float64}(undef, L.S.nFval * L.S.nFval)
    prec = CliqueTrees.FVector{Float64}(undef, m)
    H = MF.CMPLHessian(L, B, C, Mptr, Mval, Fval, fill, frow, fcol, prec)

    perm = F.perm; S = L.S
    I = zeros(Int, m); J = zeros(Int, m); lo = zeros(m); hi = zeros(m)
    scale = 1 / (N - 1); k = 0
    G = zeros(N, 0); Sf = zeros(0, 0); rows = Int[]

    for f in vertices(S.res)
        empty!(rows)

        for v in neighbors(S.res, f)
            push!(rows, perm[v])
        end

        r = length(rows)

        for v in neighbors(S.sep, f)
            push!(rows, perm[v])
        end

        q = length(rows)
        q > size(G, 2) && (G = zeros(N, q))
        size(Sf, 1) < q || size(Sf, 2) < r ? (Sf = zeros(max(q, size(Sf, 1)), max(r, size(Sf, 2)))) : nothing

        # gather the front's columns contiguously, then one BLAS GEMM
        Gf = view(G, :, 1:q)

        for (a, v) in enumerate(rows)
            copyto!(view(Gf, :, a), view(Yt, :, v))
        end

        Sv = view(Sf, 1:q, 1:r)
        mul!(Sv, Gf', view(Gf, :, 1:r), scale, false)      # front block of S

        for c in 1:r, a in (c + 1):q
            k += 1
            i, j = rows[a], rows[c]
            i < j && ((i, j) = (j, i))
            I[k] = i; J[k] = j
            sv = Sv[a, c]
            lo[k] = 2 * (sv - λ); hi[k] = 2 * (sv + λ)
        end
    end

    k == m || error("box_setup: variable count mismatch ($k vs $m)")

    return BoxProblem(F, L, B, C, collect(Mptr), collect(Mval), collect(Fval), collect(Wval),
        collect(fill), H, I, J, lo, hi, n)
end

# f(y) = logdet X at the point y (entries of W on G̃); B ← chol of X
function box_eval!(P::BoxProblem, y)
    for k in eachindex(y)
        MF.setflatindex!(P.L, y[k] / 2, P.fill[k])
    end

    copyto!(P.B, P.L)
    info = MF.complete_impl!(P.Mptr, P.Mval, P.Fval, P.B)
    MF.ispositive(info) && return false, Inf
    return true, 2 * logdet(P.B)
end

# g = 2 X on the variables (f decreases along +g); preconditioner
function box_grad!(g, P::BoxProblem)
    copyto!(P.C, P.B)
    MF.unchol_impl!(P.Mptr, P.Mval, P.Fval, P.Wval, P.C, ones(P.n))
    MF.complete_gen_prec!(P.H)

    for k in eachindex(g)
        g[k] = 2 * MF.getflatindex(P.C, P.fill[k])
    end

    return g
end

# Hessian restricted to the free variables (identity on the fixed ones)
struct MaskedHessian{H}
    H::H
    free::BitVector
    tmp::Vector{Float64}
end

Base.size(M::MaskedHessian) = (length(M.free), length(M.free))
Base.eltype(::MaskedHessian) = Float64

function LinearAlgebra.mul!(c::AbstractVector{Float64}, M::MaskedHessian, b::AbstractVector{Float64})
    M.tmp .= b .* M.free
    mul!(c, M.H, M.tmp)

    for k in eachindex(c)
        M.free[k] || (c[k] = b[k])
    end

    return c
end

# Preconditioner from the inverse of the full-pattern Hessian: the CG
# operator is the dual Hessian restricted to the free entries; if every entry
# of the pattern were free, its exact inverse would be the opposite fisher
# map (inv = false), one multifrontal pass. Restricting that inverse to the
# free set is exact up to the fixed entries (the diagonal and the active
# bounds). Identity on the fixed entries, matching MaskedHessian.
struct InverseFisherPrec{P, S}
    P::P
    free::BitVector
    S::S                        # scratch triangular matrix
end

Base.size(M::InverseFisherPrec) = (length(M.free), length(M.free))
Base.eltype(::InverseFisherPrec) = Float64

function LinearAlgebra.mul!(z::AbstractVector{Float64}, M::InverseFisherPrec, r::AbstractVector{Float64})
    P = M.P; S = M.S
    fill!(S, 0)

    for k in eachindex(r)
        M.free[k] && MF.setflatindex!(S, r[k] / 2, P.fill[k])
    end

    MF.fisher_impl!(P.Mptr, P.Mval, P.Fval, P.B, P.L, S, Val(false))

    for k in eachindex(z)
        z[k] = M.free[k] ? 2 * MF.getflatindex(S, P.fill[k]) : r[k]
    end

    return z
end

# ===== CG in the factor's flat storage =====
#
# CG vectors live in the flat storage [Dval; Lval] of the triangular matrix,
# masked to the free variables, so each CG iteration is a vectorized copy in
# and out instead of an indexed scatter and gather. Entries outside the mask
# (diagonal, upper parts of diagonal blocks, fixed variables) see the
# identity, and their right-hand side is zero.

struct FlatHessian{P, T}
    P::P
    mask::Vector{Float64}
    S::T                        # scratch triangular matrix
    inv::Bool                   # false: Hessian product; true: inverse-fisher preconditioner
    pf::Union{Nothing, ParFisher{Float64}}   # tree-parallel passes (parfisher.jl); nothing: MF.fisher_impl!
    f32::Union{Nothing, Fisher32}            # FP32 products (refreshed per Newton step), shared by H and P
end

FlatHessian(P, mask, S, inv::Bool, f32 = nothing) = FlatHessian(P, mask, S, inv, isnothing(f32) ? parfisher(P) : nothing, f32)

# GLASSO_PARFISHER=1 selects the tree-parallel passes (parfisher.jl). Off by default: never faster
# end to end (hcircuit / juba40k / bayer01, 16 threads), the work is in mid-size fronts that need BLAS
# threads, and Julia threads between BLAS calls slow BLAS down
parallel_fisher() = Threads.nthreads() > 1 && get(ENV, "GLASSO_PARFISHER", "0") == "1"
parfisher(P) = parallel_fisher() ? ParFisher{Float64}(P.L) : nothing
# Hessian and preconditioner products in FP32 (default; GLASSO_FISHER_MATH=fp64 for FP64). Same
# objective to 1e-15 and the same Newton iterations on the suite; bayer01 numeric 207 s -> 128 s
fisher32(P) = get(ENV, "GLASSO_FISHER_MATH", "fp32") == "fp32" ? Fisher32(P.L; parallel = parallel_fisher()) : nothing

Base.size(M::FlatHessian) = (length(M.mask), length(M.mask))
Base.eltype(::FlatHessian) = Float64

function LinearAlgebra.mul!(c::AbstractVector{Float64}, M::FlatHessian, b::AbstractVector{Float64})
    P = M.P; S = M.S; mask = M.mask; nd = length(S.Dval)
    tmap(length(b)) do k                            # threaded: ~10⁸ entries on the large problems
        @inbounds if k <= nd
            S.Dval[k] = b[k] * mask[k] / 2
        else
            S.Lval[k - nd] = b[k] * mask[k] / 2
        end
    end
    if !isnothing(M.f32)
        fisher32!(M.f32, S, Val(!M.inv))
    elseif isnothing(M.pf)
        MF.fisher_impl!(P.Mptr, P.Mval, P.Fval, P.B, P.L, S, Val(!M.inv))
    else
        par_fisher!(M.pf, FisherWork{Float64}(P.Mptr, P.Mval, P.Fval), P.B, P.L, S, Val(!M.inv))
    end
    tmap(length(b)) do k
        @inbounds begin
            s = k <= nd ? S.Dval[k] : S.Lval[k - nd]
            c[k] = 2 * s * mask[k] + (1 - mask[k]) * b[k]
        end
    end
    return c
end

# f(k) for k in 1:n, threaded in contiguous chunks
function tmap(f::F, n::Int) where {F}
    nt = Threads.nthreads()
    if nt == 1 || n < 1 << 16
        for k in 1:n; f(k); end
        return
    end
    Threads.@threads :static for t in 1:nt
        for k in (1 + div((t - 1) * n, nt)):div(t * n, nt)
            f(k)
        end
    end
    return
end

# projected gradient (KKT residual) in dual units: interior |g|, at a bound
# only the component pointing into the box
function projgrad(y, g, lo, hi; tiny = 0.0)
    r = 0.0

    for k in eachindex(y)
        gk = g[k]
        atlo = y[k] <= lo[k] + tiny; athi = y[k] >= hi[k] - tiny
        rk = atlo ? max(gk, 0.0) : athi ? max(-gk, 0.0) : abs(gk)
        r = max(r, rk)
    end

    return r
end

# projected Newton-CG from a feasible y
function box_solve!(P::BoxProblem, y; tol = 1e-12, gtol = 1e-12, maxiter = 200, cgmaxiter = 200,
        alpha = 0.01, beta = 0.5, epsfix = 1e-3, history = nothing, precond = :inverse,
        timers = Dict{String, Float64}())
    m = length(y)
    for k in ("grad", "cg", "ls", "nls", "nhess", "nprec", "npass_grad")
        timers[k] = get(timers, k, 0.0)
    end
    # GLASSO_FTOL = rtol > 0: stop before a Newton step when the last accepted step decreased f by <= rtol |n - f|
    # (the C library's CUGLASSO_FTOL); 0 = off
    ftol = parse(Float64, get(ENV, "GLASSO_FTOL", "0"))
    lastdec = Inf
    ok, f = box_eval!(P, y)

    # an infeasible start falls back to the center of the box, Wᵢⱼ = Sᵢⱼ:
    # the projection of S + λI, which is positive definite, so its
    # restriction to G̃ always has a positive definite completion
    if !ok
        @. y = (P.lo + P.hi) / 2
        ok, f = box_eval!(P, y)
        ok || return false, y
    end
    g = zeros(m); d = zeros(m); yt = zeros(m)
    free = trues(m); prec = zeros(m)
    ws = Krylov.CgWorkspace(m, m, Vector{Float64})
    nflat = length(P.L.Dval) + length(P.L.Lval)
    mask = zeros(nflat); rflat = zeros(nflat); pflat = ones(nflat)
    f32 = fisher32(P)
    Hf = FlatHessian(P, mask, similar(P.L), false, f32)
    Pf = FlatHessian(P, mask, similar(P.L), true, f32)
    wsf = Krylov.CgWorkspace(nflat, nflat, Vector{Float64})
    # GLASSO_NEWTON = cg (default, Krylov.cg!) | precond (d = P g, no CG) | cgN (CG capped at N iterations)
    #               | pcg (own PCG: stop test on the unpreconditioned residual before applying M, so the last
    #                 iteration needs no preconditioner product) | pcgN (that, capped at N iterations)
    nd = get(ENV, "GLASSO_NEWTON", "cg")
    newtondir = nd == "precond" ? :precond : startswith(nd, "pcg") ? :pcg : :cg
    if newtondir === :pcg
        length(nd) > 3 && (cgmaxiter = parse(Int, nd[4:end]))
    elseif startswith(nd, "cg") && length(nd) > 2
        cgmaxiter = parse(Int, nd[3:end])
    end
    xs = zeros(nflat); rs = zeros(nflat); zs = zeros(nflat); ps = zeros(nflat); aps = zeros(nflat)
    pdir = zeros(nflat)

    for it in 1:maxiter
        timers["grad"] += @elapsed begin
            box_grad!(g, P)
            isnothing(f32) || refresh!(f32, P.B, P.L)   # this Newton step's factor and Σ in FP32
        end
        timers["ccur"] = 1.0                            # P.C holds X at y
        timers["npass_grad"] += 1
        pg = projgrad(y, g, P.lo, P.hi)
        if ftol > 0 && lastdec <= ftol * abs(P.n - f)
            return true, y
        end

        # ε-active set (Bertsekas): at a bound, with the step pointing out
        ε = min(epsfix, norm(clamp.(y .+ g, P.lo, P.hi) .- y, Inf))

        for k in 1:m
            atlo = y[k] - P.lo[k] <= ε && g[k] < 0
            athi = P.hi[k] - y[k] <= ε && g[k] > 0
            free[k] = !(atlo || athi)
            prec[k] = free[k] ? P.H.prec[k] : 1.0
        end

        # Newton step on the free variables (CG in flat storage), scaled
        # gradient on the fixed
        rhs = g .* free
        rtol = min(0.5, sqrt(norm(rhs)))
        fill!(mask, 0); fill!(rflat, 0); fill!(pflat, 1)

        for k in 1:m
            if free[k]
                q = P.fill[k]
                mask[q] = 1; rflat[q] = g[k]; pflat[q] = P.H.prec[k]
            end
        end

        tcg = time()
        ncg = 0
        if precond === :inverse && newtondir === :precond
            # the inverse-Fisher map is the exact inverse of the unmasked Hessian; with few variables
            # fixed it is close to the masked Newton step: one product instead of a CG solve
            mul!(pdir, Pf, rflat); timers["nprec"] += 1; ncg = 1
        elseif precond === :inverse && newtondir === :pcg
            # PCG with the stop test on ‖r‖ / ‖r₀‖ before the preconditioner: the same iterates as
            # Krylov.cg! with M (same α, β) but a different stop test, and no preconditioner product after
            # the last iteration
            fill!(xs, 0); copyto!(rs, rflat); r0 = norm(rs)
            mul!(zs, Pf, rs); timers["nprec"] += 1
            copyto!(ps, zs); rz = dot(rs, zs)
            while ncg < cgmaxiter
                mul!(aps, Hf, ps); timers["nhess"] += 1
                pap = dot(ps, aps)
                pap > 0 || break
                α = rz / pap
                @. xs += α * ps; @. rs -= α * aps
                ncg += 1
                (norm(rs) <= rtol * r0 || ncg >= cgmaxiter) && break
                mul!(zs, Pf, rs); timers["nprec"] += 1
                rzn = dot(rs, zs); β = rzn / rz; rz = rzn
                @. ps = zs + β * ps
            end
            copyto!(pdir, xs)
        elseif precond === :inverse
            Krylov.cg!(wsf, Hf, rflat; M = Pf, ldiv = false, atol = 0.0, rtol, itmax = cgmaxiter)
        else
            Krylov.cg!(wsf, Hf, rflat; M = Diagonal(pflat), ldiv = true, atol = 0.0, rtol, itmax = cgmaxiter)
        end

        timers["cg"] += time() - tcg
        sol = newtondir in (:precond, :pcg) && precond === :inverse ? pdir : Krylov.solution(wsf)
        if newtondir === :cg && precond === :inverse
            ncg = Krylov.iteration_count(wsf)
            timers["nhess"] += ncg; timers["nprec"] += ncg + 1
        end

        for k in 1:m
            d[k] = free[k] ? sol[P.fill[k]] : g[k] / P.H.prec[k]
        end

        drop = dot(rhs, d .* free)
        isnothing(history) || push!(history, (pg, drop, ncg, count(free)))
        drop < tol && pg < gtol && return true, y

        # projected Armijo search along y + t d
        t = 1.0; accepted = false; tls = time()

        while t > 1e-14
            @. yt = clamp(y + t * d, P.lo, P.hi)
            pred = 0.0

            for k in 1:m
                pred += free[k] ? t * g[k] * d[k] : g[k] * (yt[k] - y[k])
            end

            okt, ft = box_eval!(P, yt); timers["nls"] += 1

            if okt && (ft <= f - alpha * pred || (drop < 1e-6 && ft <= f + 1e-12 * abs(f)))
                lastdec = f - ft
                y .= yt; f = ft; accepted = true; timers["ccur"] = 0.0
                break
            end

            t *= beta
        end
        timers["ls"] += time() - tls

        if !accepted
            box_eval!(P, y)     # restore B at y
            return true, y
        end
    end

    # out of Newton steps: refresh X at y so the estimate can be read off P.C
    box_grad!(g, P); timers["ccur"] = 1.0
    return true, y
end

# the estimate (X on the diagonal and on the entries at a bound, both triangles) read off P.C, which
# holds X at y after box_grad! (box_solve! records whether it is current in timers["ccur"]): the same
# values estimate(P.F, σ) gets by refactoring and unfactorizing X, without those passes
function estimate_box(P::BoxProblem, y)
    S = P.L.S; perm = P.F.perm; n = P.n
    atb(k) = y[k] <= P.lo[k] || y[k] >= P.hi[k]
    nb = count(atb, eachindex(y))
    I = Vector{Int}(undef, n + 2nb); J = similar(I); V = Vector{Float64}(undef, n + 2nb); q = 0

    for f in vertices(S.res)
        nn = MF.eltypedegree(S.res, f); Dp = S.Dptr[f]

        for (r, v) in enumerate(neighbors(S.res, f))
            q += 1; I[q] = J[q] = perm[v]; V[q] = P.C.Dval[Dp + (r - 1) * nn + r - 1]
        end
    end

    for k in eachindex(y)
        atb(k) || continue
        x = MF.getflatindex(P.C, P.fill[k])
        q += 1; I[q] = P.I[k]; J[q] = P.J[k]; V[q] = x
        q += 1; I[q] = P.J[k]; J[q] = P.I[k]; V[q] = x
    end

    return sparse(I, J, V, n, n), nb
end

# graphical lasso by the boxed dual + certificate
function glasso_box(Y::Matrix{Float64}, λ::Real; δ = 0.25, maxext = 20, verbose = true, relax = true,
        tol = 1e-12, gtol = nothing, certify = false, precond = Symbol(get(ENV, "GLASSO_PRECOND", "inverse")),
        order = get(ENV, "GLASSO_ORDER", ""))
    n, N = size(Y)
    t0 = time()
    t_center = @elapsed center!(Y)
    # the band (1 - δ)λ < |S| is only needed by the certificate
    t_cov = @elapsed begin
        Yt = copy(Y')                                      # N × n, for S on the embedding
        Sb = band_covariance(Y, certify ? (1 - δ) * λ : λ; Yt)
    end
    d = [Sb[i, i] + λ for i in 1:n]
    gt = isnothing(gtol) ? 2e-10 * λ / maximum(d)^2 : gtol

    # initial pattern: the thresholded set
    t_pat = time()
    I0 = Int[]; J0 = Int[]

    for j in 1:n, p in nzrange(Sb, j)
        i = rowvals(Sb)[p]
        i > j && abs(nonzeros(Sb)[p]) > λ && (push!(I0, i); push!(J0, j))
    end

    pattern = sparse([I0; 1:n], [J0; 1:n], 1.0, n, n)
    t_pat = time() - t_pat
    F0 = nothing; P = nothing; y = Float64[]
    t_symb = 0.0; t_solve = 0.0; t_cert = 0.0; t_setup = 0.0
    log = Dict{String, Any}[]; kkt = NaN; Xhat = nothing; t_final = 0.0; tms = Dict{String, Float64}()

    for ext in 1:maxext
        perm = isnothing(F0) ? nothing : collect(F0.perm)
        t_symb += @elapsed F0 = if isnothing(perm) && !isempty(order)
            # GLASSO_ORDER: elimination algorithm by name (AMF default, AMD, METIS, MMD, ...)
            alg = getfield(CliqueTrees, Symbol(order))()
            relax ? relaxed_symbolic(Symmetric(pattern, :L); alg) : ChordalCholesky{:L}(Symmetric(pattern, :L); alg)
        elseif isnothing(perm)
            relax ? relaxed_symbolic(Symmetric(pattern, :L)) : ChordalCholesky{:L}(Symmetric(pattern, :L))
        else
            relax ? relaxed_symbolic(Symmetric(pattern, :L); alg = perm) : ChordalCholesky{:L}(Symmetric(pattern, :L); alg = perm)
        end

        Pold = P; yold = y
        t_setup += @elapsed P = box_setup(F0, d, Yt, λ)
        m = length(P.lo)

        # start: previous values where available (clamped), else the
        # thresholded value (the bound nearest zero) or 0
        y = zeros(m)
        old = isnothing(Pold) ? Dict{Tuple{Int, Int}, Float64}() :
            Dict((Pold.I[k], Pold.J[k]) => yold[k] for k in eachindex(yold))

        for k in 1:m
            v = get(old, (P.I[k], P.J[k]), nothing)

            if isnothing(v)
                s = (P.lo[k] + P.hi[k]) / 4               # Sᵢⱼ
                # GLASSO_START = thresh (default: the bound nearest zero) | center (W = S on the pattern)
                #              | shrink<a> (thresholded value scaled by a ∈ (0, 1], toward a diagonal W)
                st = get(ENV, "GLASSO_START", "thresh")
                v = abs(s) > λ ? 2 * (s - copysign(λ, s)) : 0.0
                if st == "center"
                    v = 2 * s
                elseif startswith(st, "shrink")
                    v *= parse(Float64, st[7:end])
                end
            end

            y[k] = clamp(v, P.lo[k], P.hi[k])
        end

        hist = Tuple{Float64, Float64, Int, Int}[]
        # GLASSO_MAXNEWTON caps the Newton steps (accuracy-vs-time experiments; default 200)
        maxit = parse(Int, get(ENV, "GLASSO_MAXNEWTON", "200"))
        t = @elapsed ok, y = box_solve!(P, y; tol, gtol = gt, history = hist, precond, timers = tms, maxiter = maxit)
        t_solve += t
        ok || error("boxed solve: infeasible start")

        # final factor of X on G̃; estimate = X on the entries at a bound
        tfin = time()
        if !certify && get(tms, "ccur", 0.0) == 1.0 && get(ENV, "GLASSO_FAST_ESTIMATE", "1") != "0"
            Xhat, nb = estimate_box(P, y)
            t_final += time() - tfin
            push!(log, Dict{String, Any}("vars" => m, "atbound" => nb, "newton" => length(hist),
                "cg" => sum(h -> h[3], hist; init = 0), "time_solve" => t))
            break
        end
        for k in eachindex(y)
            MF.setflatindex!(P.L, y[k] / 2, P.fill[k])
        end

        MF.complete_impl!(P.Mptr, P.Mval, P.Fval, P.L)
        σ = Dict{Tuple{Int, Int}, Int8}()

        for k in eachindex(y)
            y[k] <= P.lo[k] && (σ[(P.I[k], P.J[k])] = Int8(-1))
            y[k] >= P.hi[k] && (σ[(P.I[k], P.J[k])] = Int8(1))
        end

        Xhat = estimate(P.F, σ)
        t_final += time() - tfin

        if !certify
            push!(log, Dict{String, Any}("vars" => m, "atbound" => length(σ), "newton" => length(hist),
                "cg" => sum(h -> h[3], hist; init = 0), "time_solve" => t))
            break
        end

        t_cert += @elapsed begin
            Fx = cholesky!(ChordalCholesky{:L}(Symmetric(Xhat)))
            kkt, missed, _ = certify_band(Fx, Xhat, Sb, Yt, λ, δ)
        end

        push!(log, Dict{String, Any}("vars" => m, "atbound" => length(σ), "newton" => length(hist),
            "cg" => sum(h -> h[3], hist; init = 0), "time_solve" => t, "kkt" => kkt, "missed" => length(missed)))
        verbose && println(log[end])

        isempty(missed) && break

        # extend the pattern by the violations and continue warm
        Ip, Jp, _ = findnz(pattern)
        pattern = sparse([Ip; [v[1] for v in missed]], [Jp; [v[2] for v in missed]], 1.0, n, n)
    end

    stats = Dict{String, Any}("time_center" => t_center, "time_cov" => t_cov, "time_symbolic" => t_symb,
        "time_setup" => t_setup, "time_numeric" => t_solve, "time_pattern" => t_pat, "time_final" => t_final,
        "time_grad" => get(tms, "grad", 0.0), "time_cg" => get(tms, "cg", 0.0), "time_linesearch" => get(tms, "ls", 0.0),
        "linesearch_evals" => get(tms, "nls", 0.0), "time_certify" => t_cert,
        "n_hess" => get(tms, "nhess", 0.0), "n_prec" => get(tms, "nprec", 0.0), "n_grad" => get(tms, "npass_grad", 0.0),
        "kkt_certified" => kkt, "extensions" => length(log), "time_total" => time() - t0, "round_log" => log)

    return Xhat, stats
end
