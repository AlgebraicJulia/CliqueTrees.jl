# Tree-parallel fisher products for the CPU box solver.
#
# MF.fisher_impl! runs three passes over the clique tree (fwd: bottom-up, scale and bwd: top-down),
# one front at a time in postorder, with all parallelism inside BLAS. Most fronts are small: their
# BLAS calls cannot use many threads, so the passes scale poorly past a few threads (and get slower
# when BLAS spins up threads for tiny calls). Here the tree is split into
#     - a top part (the largest subtrees' roots, near the tree root): run serially, front by front,
#       with all BLAS threads (big fronts, BLAS-parallel), and
#     - disjoint subtrees below it: run in parallel, one subtree per task, BLAS single-threaded,
#       each with its own update-matrix stack and frontal workspace.
# Every front runs exactly the same kernel (MF.fisherroot_fwd_loop! / fisher_scale_loop! /
# fisherroot_bwd_loop!) on the same data as in the serial pass: the result is the same up to the
# rounding of BLAS calls run with a different thread count.
#
# Subtrees of a postordered tree are contiguous vertex ranges (first descendant .. root), so a task
# runs the serial pass loop over its range. The update matrix crossing a subtree root's edge is
# copied between the task's stack and the top part's stack at the point where the serial pass would
# push / pop it, so the top part's stack evolves exactly as in the serial pass.

const MF = CliqueTrees.Multifrontal

struct FisherWork{T}
    Uptr::Vector{Int}
    Uval::Vector{T}
    Fval::Vector{T}
end

# a top-part workspace of the full size (MF.fisher_impl!'s Mptr / Mval / Fval)
FisherWork{T}(L) where {T} = FisherWork{T}(zeros(Int, L.S.nMptr), zeros(T, L.S.nMval), zeros(T, L.S.nFval * L.S.nFval))

struct ParFisher{T}
    nf::Int
    na::Vector{Int}             # separator size per front
    tlo::Vector{Int}            # task k: subtree vertex range tlo[k]:troot[k]
    troot::Vector{Int}
    startof::Vector{Int}        # startof[j] = k if j == tlo[k], else 0
    rootof::Vector{Int}         # rootof[j] = k if j == troot[k], else 0
    xbuf::Vector{Vector{T}}     # update matrix across task k's root edge (na(root)²)
    pool::Channel{FisherWork{T}}
    ntop::Int                   # fronts in the top part
    nthreads::Int
end

# split weight of a front: flops of its dense kernels, up to a constant
frontcost(nn, na) = (nn + na)^3 + 1.0

function ParFisher{T}(L; nthreads::Int = Threads.nthreads(), grain::Int = 8, small::Int = 256) where {T}
    S = L.S
    res = S.res; rel = S.rel; chd = S.chd
    nf = length(CliqueTrees.vertices(res))
    na = [Int(MF.eltypedegree(rel, j)) for j in 1:nf]
    nn = [Int(MF.eltypedegree(res, j)) for j in 1:nf]
    parent = zeros(Int, nf); size_ = ones(Int, nf); W = [frontcost(nn[j], na[j]) for j in 1:nf]
    big = nn .+ na                  # largest front of the subtree

    for j in 1:nf, i in MF.neighbors(chd, j)
        parent[i] = j
    end

    for j in 1:nf                   # postorder: children before parents
        p = parent[j]
        p > 0 && (size_[p] += size_[j]; W[p] += W[j]; big[p] = max(big[p], big[j]))
    end

    # top-down split: take the heaviest subtree into the top part until every remaining subtree
    # weighs at most total / (grain · nthreads) and has no front larger than `small` (larger fronts
    # need BLAS threads: they stay in the top part)
    total = sum(W[j] for j in 1:nf if parent[j] == 0)
    limit = total / (grain * max(nthreads, 1))
    heap = [j for j in 1:nf if parent[j] == 0]
    tasks = Int[]; ntop = 0

    while !isempty(heap)
        k = argmax(W[heap]); r = heap[k]
        deleteat!(heap, k)

        split = W[r] > limit || big[r] > small

        if split && size_[r] > 1 && nthreads > 1
            ntop += 1
            append!(heap, MF.neighbors(chd, r))
        elseif split || nthreads == 1
            ntop += 1               # a single heavy front: top part
        else
            push!(tasks, r)
        end
    end

    sort!(tasks; by = r -> -W[r])   # heaviest first (dynamic scheduling)
    tlo = [r - size_[r] + 1 for r in tasks]
    startof = zeros(Int, nf); rootof = zeros(Int, nf)

    for (k, r) in enumerate(tasks)
        startof[tlo[k]] = k; rootof[r] = k
    end

    # per-task workspace: stack peak over both pass directions, largest front
    upeak = 0; fpeak = 0; dpeak = 0

    for (k, r) in enumerate(tasks)
        lo = tlo[k]
        s = 0; m = 0; d = 0; dm = 0                       # bottom-up
        for j in lo:r
            for i in MF.neighbors(chd, j)
                s -= na[i]^2; d -= 1
            end
            na[j] > 0 && (s += na[j]^2; d += 1)
            m = max(m, s); dm = max(dm, d)
            fpeak = max(fpeak, (nn[j] + na[j])^2)
        end
        s = na[r]^2; d = 1; m = max(m, s)                 # top-down, starting with the root's entry
        for j in r:-1:lo
            na[j] > 0 && (s -= na[j]^2; d -= 1)
            for i in MF.neighbors(chd, j)
                s += na[i]^2; d += 1
            end
            m = max(m, s); dm = max(dm, d)
        end
        upeak = max(upeak, m); dpeak = max(dpeak, dm)
    end

    npool = min(nthreads, length(tasks))
    pool = Channel{FisherWork{T}}(max(npool, 1))

    for _ in 1:npool
        put!(pool, FisherWork{T}(zeros(Int, dpeak + 2), zeros(T, max(upeak, 1)), zeros(T, max(fpeak, 1))))
    end

    xbuf = [zeros(T, na[r]^2) for r in tasks]
    return ParFisher{T}(nf, na, tlo, tasks, startof, rootof, xbuf, pool, ntop, nthreads)
end

function with_blas_threads(f, n)
    m = BLAS.get_num_threads()
    m == n || BLAS.set_num_threads(n)
    try
        f()
    finally
        m == n || BLAS.set_num_threads(m)
    end
end

function run_tasks!(f, pf::ParFisher)
    ntask = length(pf.troot)
    ntask == 0 && return
    with_blas_threads(1) do
        Threads.@threads :dynamic for k in 1:ntask
            ws = take!(pf.pool)
            try
                f(ws, k)
            finally
                put!(pf.pool, ws)
            end
        end
    end
    return
end

# push / pop a copy of an na × na update matrix on a stack
@inline function stack_push!(Uptr, Uval, ns, x, len)
    ns += 1; strt = Uptr[ns]; Uptr[ns + 1] = strt + len
    len > 0 && copyto!(Uval, strt, x, 1, len)
    return ns
end

@inline function stack_pop!(x, Uptr, Uval, ns, len)
    len > 0 && copyto!(x, 1, Uval, Uptr[ns], len)
    return ns - 1
end

# bottom-up pass: step(ws, ns, j) -> ns, on the task's or the top part's stack
function bottomup!(step, pf::ParFisher{T}, Wmain::FisherWork{T}) where {T}
    run_tasks!(pf) do ws, k
        local ns = 0; ws.Uptr[1] = 1         # local: not the top part's ns below

        for j in pf.tlo[k]:pf.troot[k]
            ns = step(ws, ns, j)
        end

        local len = pf.na[pf.troot[k]]^2      # the root's update: the only entry left (if na > 0)
        len > 0 && copyto!(pf.xbuf[k], 1, ws.Uval, ws.Uptr[1], len)
    end

    ns = 0; Wmain.Uptr[1] = 1; j = 1

    while j <= pf.nf
        k = pf.startof[j]

        if k > 0
            r = pf.troot[k]; len = pf.na[r]^2
            len > 0 && (ns = stack_push!(Wmain.Uptr, Wmain.Uval, ns, pf.xbuf[k], len))
            j = r + 1
        else
            ns = step(Wmain, ns, j); j += 1
        end
    end

    return
end

# top-down pass: step(ws, ns, j) -> (ns, info); info > 0 stops the pass
function topdown!(step, pf::ParFisher{T}, Wmain::FisherWork{T}) where {T}
    ns = 0; Wmain.Uptr[1] = 1; j = pf.nf

    while j >= 1
        k = pf.rootof[j]

        if k > 0
            len = pf.na[j]^2
            len > 0 && (ns = stack_pop!(pf.xbuf[k], Wmain.Uptr, Wmain.Uval, ns, len))
            j = pf.tlo[k] - 1
        else
            ns, info = step(Wmain, ns, j)
            info > 0 && return info
            j -= 1
        end
    end

    fail = Threads.Atomic{Int}(0)

    run_tasks!(pf) do ws, k
        local r = pf.troot[k]           # locals: not the top part's variables of the same names
        local len = pf.na[r]^2
        local ns = 0
        local info = 0
        ws.Uptr[1] = 1
        len > 0 && (ns = stack_push!(ws.Uptr, ws.Uval, ns, pf.xbuf[k], len))

        for j in r:-1:pf.tlo[k]
            ns, info = step(ws, ns, j)
            info > 0 && (Threads.atomic_max!(fail, info); return)
        end
    end

    return fail[]
end

# Y ← fisher map (as MF.fisher_impl!(Uptr, Uval, Fval, L, S, Y, Val(INV)))
function par_fisher!(pf::ParFisher{T}, Wmain::FisherWork{T}, L, S, Y, inv::Val{INV}) where {T, INV}
    LS = L.S
    fwd = (ws, ns, j) -> MF.fisherroot_fwd_loop!(ws.Uptr, ws.Uval, ws.Fval, LS.Dptr, LS.Lptr, L.Dval, L.Lval,
        Y.Dval, Y.Lval, LS.res, LS.rel, LS.chd, ns, j, L.uplo, inv)
    bwd = (ws, ns, j) -> (MF.fisherroot_bwd_loop!(ws.Uptr, ws.Uval, ws.Fval, LS.Dptr, LS.Lptr, L.Dval, L.Lval,
        Y.Dval, Y.Lval, LS.res, LS.rel, LS.chd, ns, j, L.uplo, inv), 0)
    scl = (ws, ns, j) -> MF.fisher_scale_loop!(ws.Uptr, ws.Uval, ws.Fval, LS.Dptr, LS.Lptr, L.Dval, L.Lval,
        S.Dval, S.Lval, Y.Dval, Y.Lval, LS.res, LS.rel, LS.chd, ns, j, L.uplo, inv)

    INV ? topdown!(bwd, pf, Wmain) : bottomup!(fwd, pf, Wmain)
    info = topdown!(scl, pf, Wmain)
    info > 0 && return info
    INV ? bottomup!(fwd, pf, Wmain) : topdown!(bwd, pf, Wmain)
    return 0
end

# ===== FP32 products =====
#
# The fisher products of one Newton step in single precision (as the GPU's FP32 / TF32 passes):
# FP32 copies of the factor B and of Σ (refreshed once per Newton step, after box_grad!), FP32 in
# and out (converted on the way). The CG iteration itself stays in FP64; the products are an
# inexact operator, as in any inexact Newton-CG. GLASSO_FISHER_MATH=fp32 selects it.
mutable struct Fisher32
    B::Any                      # FP32 copies (ChordalTriangular{..., Float32})
    S::Any
    Y::Any                      # FP32 scratch
    W::FisherWork{Float32}
    pf::Union{Nothing, ParFisher{Float32}}
end

function Fisher32(L; parallel::Bool = Threads.nthreads() > 1)
    B = similar(L, Float32); S = similar(L, Float32); Y = similar(L, Float32)
    return Fisher32(B, S, Y, FisherWork{Float32}(L), parallel ? ParFisher{Float32}(L) : nothing)
end

function refresh!(f::Fisher32, B, S)
    f.B.Dval .= B.Dval; f.B.Lval .= B.Lval
    f.S.Dval .= S.Dval; f.S.Lval .= S.Lval
    return f
end

# Y ← fisher map of Y (FP64 in and out), computed in FP32
function fisher32!(f::Fisher32, Y, inv::Val)
    f.Y.Dval .= Y.Dval; f.Y.Lval .= Y.Lval
    W = f.W
    if isnothing(f.pf)
        MF.fisher_impl!(W.Uptr, W.Uval, W.Fval, f.B, f.S, f.Y, inv)
    else
        par_fisher!(f.pf, W, f.B, f.S, f.Y, inv)
    end
    Y.Dval .= f.Y.Dval; Y.Lval .= f.Y.Lval
    return Y
end
