struct CMPLHessian{UPLO, T, I}
    A::FChordalTriangular{:N, UPLO, T, I}
    B::FChordalTriangular{:N, UPLO, T, I}
    C::FChordalTriangular{:N, UPLO, T, I}
    Mptr::FVector{I}
    Mval::FVector{T}
    Fval::FVector{T}
    fill::FVector{I}
    frow::FVector{I}
    fcol::FVector{I}
    prec::FVector{T}
end

function Base.size(H::CMPLHessian)
    return (length(H.fill), length(H.fill))
end

function Base.eltype(::CMPLHessian{UPLO, T}) where {UPLO, T}
    return T
end

function LinearAlgebra.mul!(c::AbstractVector{T}, H::CMPLHessian{UPLO, T, I}, b::AbstractVector{T}) where {UPLO, T, I}
    fill!(H.C, zero(T))

    for i in eachindex(H.fill)
        setflatindex!(H.C, b[i] / 2, H.fill[i])
    end

    info = fisher_impl!(H.Mptr, H.Mval, H.Fval, H.B, H.A, H.C, Val(true))

    ispositive(info) && throw(PosDefException(info))

    for i in eachindex(H.fill)
        c[i] = 2 * getflatindex(H.C, H.fill[i])
    end

    return c
end

function complete!(
        F::AbstractCholesky,
        A::HermOrSym;
        alpha::Real = 0.01,
        beta::Real = 0.5,
        tol::Real = 1e-7,
        maxiter::Integer = 50,
        cgmaxiter::Integer = 100,
        gtol::Real = 0,
        init::Union{Nothing, AbstractCholesky} = nothing,
        history::Union{Nothing, AbstractVector} = nothing,
    )
    C = sympermute(parent(A), F.invp, A.uplo, char(F.uplo))
    W = isnothing(init) ? nothing : triangular(init)
    F.info[] = complete!(triangular(F), C; alpha, beta, tol, maxiter, cgmaxiter, gtol, init = W, history)
    return F
end

function complete!(
        L::FChordalTriangular{:N, UPLO, T, I},
        A::SparseMatrixCSC;
        alpha::Real = 0.01,
        beta::Real = 0.5,
        tol::Real = 1e-7,
        maxiter::Integer = 50,
        cgmaxiter::Integer = 100,
        gtol::Real = 0,
        init::Union{Nothing, ChordalTriangular} = nothing,
        history::Union{Nothing, AbstractVector} = nothing,
    ) where {UPLO, T, I}
    copyto!(L, A)

    n = size(L, 1)
    m = half(ndz(L.S) + ncl(L.S)) + nlz(L.S) - nnz(A)
    diag = FVector{I}(undef, n)
    fill = FVector{I}(undef, m)
    frow = FVector{I}(undef, m)
    fcol = FVector{I}(undef, m)
    complete_gen_diag_ind!(diag, L.S)
    complete_gen_fill!(fill, frow, fcol, diag, L.S, A, L.uplo)

    B = similar(L)
    C = similar(L)

    Mptr = FVector{I}(undef, L.S.nMptr)
    Mval = FVector{T}(undef, L.S.nMval)
    Fval = FVector{T}(undef, L.S.nFval * L.S.nFval)
    Wval = FVector{T}(undef, L.S.nFval * L.S.nFval)

    dual = FVector{T}(undef, length(fill))
    grad = FVector{T}(undef, length(fill))
    prec = FVector{T}(undef, length(fill))
    workspace = cgworkspace(T, length(fill))
    H = CMPLHessian(L, B, C, Mptr, Mval, Fval, fill, frow, fcol, prec)
    #
    # warm start: read the fill entries of y from the projected
    # inverse `init` of a previous solution on the same chordal pattern
    #
    if isnothing(init)
        fill!(dual, zero(T))
    else
        init.S === L.S || throw(ArgumentError("init must share the symbolic factorization of F"))

        for i in eachindex(fill)
            dual[i] = 2 * getflatindex(init, fill[i])
        end
    end

    complete_gen_impl!(workspace, L, B, C, H, Mptr, Mval, Fval, Wval, fill, dual, grad,
        convert(Int, cgmaxiter), convert(Int, maxiter), convert(T, alpha), convert(T, beta), convert(T, tol), convert(T, gtol), history)

    return zero(I)
end

function complete_gen_prec!(H::CMPLHessian{UPLO, T, I}) where {UPLO, T, I}
    C = H.C

    for k in eachindex(H.fill)
        Xinvii = getflatindex(C, H.frow[k])
        Xinvjj = getflatindex(C, H.fcol[k])
        Xinvij = getflatindex(C, H.fill[k])
        H.prec[k] = Xinvii * Xinvjj + Xinvij * Xinvij
    end

    return
end

#
# Newton-CG for maximum determinant matrix completion.
#
# Let Ω ⊆ [n] × [n] index the specified entries, and let
#
#     P: Rⁿˣⁿ → R^Ω    denote projection onto Ω
#     E: R^Ω → Rⁿˣⁿ    denote extension by zero
#
# We solve the dual problem
#
#     maximize    logdet(C + E(y))
#     subject to  C + E(y) ≻ 0
#
# where y ∈ R^m are the fill entries. Let X be the max-det completion
# of C + E(y), and let ψ(S) = -logdet(S) be the dual barrier. Then
#
#     ∇f(y)     = -P ∇ψ(X)
#     ∇²f(y)[z] = -P ∇²ψ(X)[E(z)]
#
#
function complete_gen_impl!(
        workspace,
        A::ChordalTriangular{:N, UPLO, T, I},
        B::ChordalTriangular{:N, UPLO, T, I},
        C::ChordalTriangular{:N, UPLO, T, I},
        H::CMPLHessian{UPLO, T, I},
        Mptr::AbstractVector{I},
        Mval::AbstractVector{T},
        Fval::AbstractVector{T},
        Wval::AbstractVector{T},
        fill::AbstractVector{I},
        dual::AbstractVector{T},
        grad::AbstractVector{T},
        cgmaxiter::Int,
        maxiter::Int,
        alpha::T,
        beta::T,
        tol::T,
        gtol::T,
        history = nothing,
    ) where {UPLO, T, I}

    d = Ones{T}(size(A, 1))

    iter = 0; drop = typemax(T); gmax = typemax(T)
    #
    # stop when the Newton decrement is below `tol` and (if gtol > 0) the
    # gradient, which holds the fill entries of X, is below `gtol` in the
    # max norm
    #
    while iter < maxiter && (drop >= tol || (ispositive(gtol) && gmax >= gtol))
        iter += 1
        #
        #     A ← C + E(y)
        #
        for i in eachindex(fill)
            setflatindex!(A, dual[i] / 2, fill[i])
        end
        #
        #     B ← chol(-∇ψ(X))
        #
        copyto!(B, A)

        info = complete_impl!(Mptr, Mval, Fval, B)
        #
        # an infeasible warm start falls back to y ← 0
        #
        if ispositive(info) && isone(iter) && !iszero(dual)
            fill!(dual, zero(T)); iter = 0; continue
        end

        ispositive(info) && throw(PosDefException(info))
        #
        #     C ← -∇ψ(X)
        #
        copyto!(C, B)

        unchol_impl!(Mptr, Mval, Fval, Wval, C, d)

        complete_gen_prec!(H)
        #
        #     g ← ∇f(y) = -P ∇ψ(X)
        #
        for i in eachindex(fill)
            grad[i] = 2 * getflatindex(C, fill[i])
        end

        gmax = norm(grad, Inf) / 2

        #
        # inexact Newton: solve to relative accuracy η = min(1/2, √‖g‖),
        # which keeps superlinear convergence (Eisenstat–Walker)
        #
        rtol = min(convert(T, 0.5), sqrt(norm(grad)))
        #
        # solve for descent direction d:
        #
        #     ∇²f(y)[d] = g
        #
        desc = cgsolution(cg!(workspace, H, grad, H.prec, rtol, cgmaxiter))
        #
        # Newton decrement:
        #
        #     δ ← dᵀ g
        #
        drop = dot(desc, grad)
        cost = 2 * logdet(B)
        step = one(T)
        #
        # Armijo backtracking: find t such that C + E(y + t d) has a
        # positive definite completion and
        #
        #     f(y + t d) ≤ f(y) - α t δ
        #
        # Near the solution the decrease is below the rounding error of f, so
        # the test cannot be verified; f is self-concordant, so a full step is
        # safe once δ is small, and is taken whenever it stays feasible.
        #
        while step > eps(T)
            #
            #     A ← C + E(y + t d)
            #
            for i in eachindex(fill)
                setflatindex!(A, (step * desc[i] + dual[i]) / 2, fill[i])
            end
            #
            #     B ← chol(-∇ψ(X))
            #
            copyto!(B, A)

            info = complete_impl!(Mptr, Mval, Fval, B)

            if !ispositive(info) && (drop < convert(T, 1e-6) || 2 * logdet(B) <= cost - alpha * step * drop)
                break
            end

            step *= beta
        end
        #
        # no acceptable step: the direction is not a descent direction
        # to working precision, so stop at y
        #
        #
        # optional record: (gradient max norm, Newton decrement, CG iterations, step)
        #
        isnothing(history) || push!(history, (gmax, drop, cgiters(workspace), step))

        step > eps(T) || break
        #
        #     y ← y + t d
        #
        axpy!(step, desc, dual)
    end
    #
    #     A ← C + E(y)
    #
    for i in eachindex(fill)
        setflatindex!(A, dual[i] / 2, fill[i])
    end
    #
    #     A ← chol(-∇ψ(X))
    #
    info = complete_impl!(Mptr, Mval, Fval, A)

    ispositive(info) && throw(PosDefException(info))
    return
end

function complete_gen_diag_ind!(diag::AbstractVector{I}, S::ChordalSymbolic{I}) where {I}
    dp = one(I)

    for f in fronts(S)
        res = neighbors(S.res, f)
        deg = eltypedegree(S.res, f)
        off = first(res)

        for v in res
            diag[v] = dp + (v - off) * (deg + one(I))
        end

        dp += deg * deg
    end

    return
end

function complete_gen_fill!(fill::AbstractVector{I}, frow::AbstractVector{I}, fcol::AbstractVector{I}, diag::AbstractVector{I}, S::ChordalSymbolic{I}, C::SparseMatrixCSC, ::Val{:L}) where {I}
    fp = one(I)
    dp = one(I)
    lp = one(I) + convert(I, ndz(S))

    for f in fronts(S)
        res = neighbors(S.res, f)
        sep = neighbors(S.sep, f)

        for j in res
            cp = C.colptr[j]
            cpstop = C.colptr[j + one(I)]

            for i in res
                if cp < cpstop && i == rowvals(C)[cp]
                    cp += one(I)
                elseif i >= j
                    fill[fp] = dp; frow[fp] = diag[i]; fcol[fp] = diag[j]; fp += one(I)
                end

                dp += one(I)
            end

            for i in sep
                if cp < cpstop && i == rowvals(C)[cp]
                    cp += one(I)
                else
                    fill[fp] = lp; frow[fp] = diag[i]; fcol[fp] = diag[j]; fp += one(I)
                end

                lp += one(I)
            end
        end
    end

    return
end

function complete_gen_fill!(fill::AbstractVector{I}, frow::AbstractVector{I}, fcol::AbstractVector{I}, diag::AbstractVector{I}, S::ChordalSymbolic{I}, C::SparseMatrixCSC, ::Val{:U}) where {I}
    fp = one(I)
    dp = one(I)
    lp = one(I) + convert(I, ndz(S))

    for f in fronts(S)
        res = neighbors(S.res, f)
        sep = neighbors(S.sep, f)

        for j in res
            cp = C.colptr[j]
            cpstop = C.colptr[j + one(I)]

            for i in res
                while cp < cpstop && rowvals(C)[cp] < i
                    cp += one(I)
                end

                if cp < cpstop && i == rowvals(C)[cp]
                    cp += one(I)
                elseif i <= j
                    fill[fp] = dp; frow[fp] = diag[i]; fcol[fp] = diag[j]; fp += one(I)
                end

                dp += one(I)
            end
        end

        for j in sep
            cp = C.colptr[j]
            cpstop = C.colptr[j + one(I)]

            for i in res
                while cp < cpstop && rowvals(C)[cp] < i
                    cp += one(I)
                end

                if cp < cpstop && i == rowvals(C)[cp]
                    cp += one(I)
                else
                    fill[fp] = lp; frow[fp] = diag[i]; fcol[fp] = diag[j]; fp += one(I)
                end

                lp += one(I)
            end
        end
    end

    return
end
