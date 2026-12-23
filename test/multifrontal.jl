using CliqueTrees.Multifrontal: flatindices, setflatindex!, triangular, selinv!, complete!, fisherroot!, fisher!, amari!
using CliqueTrees.Multifrontal: adj, complete_dense!, gemm!, symm!, syrk!, tri, trmm!, trsm!

@testset "cholesky" begin
    matrices = ("685_bus", "Trefethen_500", "bcsstk26", "bcsstk13", "mhd1280b")

    for UPLO in (:L, :U), pivot in (NoPivot(), RowMaximum())
        for name in matrices
            M = readmatrix(name); n = size(M, 2)
            F0 = cholesky(M)

            b = rand(n)
            x = rand(n)
            B = rand(n, 4)
            X = rand(n, 4)
            C = rand(5, n)
            Y = rand(5, n)

            F = cholesky!(ChordalCholesky{UPLO}(M), pivot)
            @test isa(repr("text/plain", F), String)
            @test issuccess(F) == issuccess(F0)
            @test logdet(F) ≈ logdet(F0)
            @test det(F) ≈ det(F0)
            @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
            @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)
            @test isapprox(C, (C / F) * M; rtol=1e-6, atol=1e-14)
            @test isapprox(M * x, F * x; rtol=1e-6, atol=1e-14)
            @test isapprox(M * X, F * X; rtol=1e-6, atol=1e-14)
            @test isapprox(Y * M, Y * F; rtol=1e-6, atol=1e-14)

            F = ldlt!(ChordalLDLt{UPLO}(M), pivot)
            @test isa(repr("text/plain", F), String)
            @test issuccess(F) == issuccess(F0)
            @test logdet(F) ≈ logdet(F0)
            @test det(F) ≈ det(F0)
            @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
            @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)
            @test isapprox(C, (C / F) * M; rtol=1e-6, atol=1e-14)
            @test isapprox(M * x, F * x; rtol=1e-6, atol=1e-14)
            @test isapprox(M * X, F * X; rtol=1e-6, atol=1e-14)
            @test isapprox(Y * M, Y * F; rtol=1e-6, atol=1e-14)
        end

        M = SparseMatrixCSC{BigFloat}(readmatrix("nos4")); n = size(M, 2)

        b = rand(BigFloat, n)
        x = rand(BigFloat, n)
        B = rand(BigFloat, n, 4)
        X = rand(BigFloat, n, 4)
        C = rand(BigFloat, 5, n)
        Y = rand(BigFloat, 5, n)

        F = cholesky!(ChordalCholesky{UPLO}(M), pivot)
        @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
        @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)
        @test isapprox(C, (C / F) * M; rtol=1e-6, atol=1e-14)
        @test isapprox(M * x, F * x; rtol=1e-6, atol=1e-14)
        @test isapprox(M * X, F * X; rtol=1e-6, atol=1e-14)
        @test isapprox(Y * M, Y * F; rtol=1e-6, atol=1e-14)

        F = ldlt!(ChordalLDLt{UPLO}(M), pivot)
        @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
        @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)
        @test isapprox(C, (C / F) * M; rtol=1e-6, atol=1e-14)
        @test isapprox(M * x, F * x; rtol=1e-6, atol=1e-14)
        @test isapprox(M * X, F * X; rtol=1e-6, atol=1e-14)
        @test isapprox(Y * M, Y * F; rtol=1e-6, atol=1e-14)

        M = SparseMatrixCSC{Float64}(readmatrix("685_bus"))
        @inferred cholesky!(ChordalCholesky{UPLO}(M), pivot)
        @inferred ldlt!(ChordalLDLt{UPLO}(M), pivot)
        @test_call target_modules = (CliqueTrees,) cholesky!(ChordalCholesky{UPLO}(M), pivot)
        @test_call target_modules = (CliqueTrees,) ldlt!(ChordalLDLt{UPLO}(M), pivot)
        @test_opt target_modules = (CliqueTrees,) cholesky!(ChordalCholesky{UPLO}(M), pivot)
        @test_opt target_modules = (CliqueTrees,) ldlt!(ChordalLDLt{UPLO}(M), pivot)

        for name in ("685_bus", "bcsstk26")
            M = readmatrix(name); n = size(M, 2)
            b = rand(n)

            for A in (Symmetric(M, :L), M)
                F = cholesky!(ChordalCholesky{UPLO}(A), pivot)
                P = flatindices(F, A)

                fill!(F, 0)
                cholesky!(F; check=false)
                @test !issuccess(F)

                for (i, p) in enumerate(P)
                    iszero(p) && continue
                    setflatindex!(F, nonzeros(M)[i], p)
                end

                cholesky!(F)
                @test issuccess(F)
                @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)

                F = ldlt!(ChordalLDLt{UPLO}(A), pivot)
                P = flatindices(F, A)

                fill!(F, 0)
                ldlt!(F; check=false)
                @test !issuccess(F)

                for (i, p) in enumerate(P)
                    iszero(p) && continue
                    setflatindex!(F, nonzeros(M)[i], p)
                end

                ldlt!(F)
                @test issuccess(F)
                @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
            end
        end
    end
end

@testset "lowrank" begin
    for UPLO in (:L, :U)
        for (n, k, p) in ((60, 20, 0.1), (120, 40, 0.05))
            A = sprand(n, k, p)
            A[:, 1] .= rand(n)
            M = sparse(A * A' + I)
            b = rand(n)

            for mk in (() -> cholesky!(ChordalCholesky{UPLO}(M)),
                       () -> ldlt!(ChordalLDLt{UPLO}(M)))
                v = Vector(A[:, 1])
                F = mk(); lowrankupdate!(F, v);   @test Matrix(F) ≈ M + v * v'
                F = mk(); lowrankdowndate!(F, v); @test Matrix(F) ≈ M - v * v'
                @test isapprox(b, (M - v * v') * (F \ b); rtol=1e-6, atol=1e-12)
            end

            F = cholesky!(ChordalCholesky{UPLO}(M)); lowrankupdate!(F, A)
            @test Matrix(F) ≈ M + A * A'
            F = cholesky!(ChordalCholesky{UPLO}(M)); lowrankupdate!(F, Matrix(A))
            @test Matrix(F) ≈ M + A * A'
            F = cholesky!(ChordalCholesky{UPLO}(M)); lowrankdowndate!(F, A)
            @test Matrix(F) ≈ sparse(1.0I, n, n)
        end
    end

    A = SparseMatrixCSC{BigFloat}(sprand(40, 15, 0.1)); A[:, 1] .= rand(BigFloat, 40)
    M = sparse(A * A' + I)
    F = cholesky!(ChordalCholesky{:L}(M)); v = Vector(A[:, 1])
    lowrankupdate!(F, v); @test Matrix(F) ≈ M + v * v'

    A = sprand(60, 20, 0.1); A[:, 1] .= rand(60); M = sparse(A * A' + I)
    F = cholesky!(ChordalCholesky{:L}(M)); v = Vector(A[:, 1])
    @inferred lowrankupdate!(F, v)
end

@testset "cholesky (cholmod)" begin
    matrices = ("685_bus", "Trefethen_500", "bcsstk26", "bcsstk13", "mhd1280b")

    for name in matrices
        M = readmatrix(name); n = size(M, 2)
        F0 = cholesky(M)

        b = rand(n)
        B = rand(n, 4)

        F = ChordalCholesky(F0)
        @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
        @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)
    end
end

@testset "cholesky (dense)" begin
    for UPLO in (:L, :U), pivot in (NoPivot(), RowMaximum())
        for n in (10, 50, 100)
            A = rand(n, n)
            M = A' * A + I
            F0 = cholesky(M)

            b = rand(n)
            B = rand(n, 4)

            F = cholesky!(DenseCholeskyPivoted{UPLO}(copy(M)), pivot)
            @test isa(repr("text/plain", F), String)
            @test issuccess(F) == issuccess(F0)
            @test logdet(F) ≈ logdet(F0)
            @test det(F) ≈ det(F0)
            @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
            @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)

            F = ldlt!(DenseLDLtPivoted{UPLO}(copy(M)), pivot)
            @test isa(repr("text/plain", F), String)
            @test issuccess(F) == issuccess(F0)
            @test logdet(F) ≈ logdet(F0)
            @test det(F) ≈ det(F0)
            @test isapprox(b, M * (F \ b); rtol=1e-6, atol=1e-14)
            @test isapprox(B, M * (F \ B); rtol=1e-6, atol=1e-14)
        end
    end
end

@testset "regularization (dense)" begin
    A = rand(10, 10)
    A = A' * A
    A -= 1.0001 * minimum(eigvals(A)) * I
    signs = ones(size(A, 1))

    for UPLO in (:L, :U)
        for R in (GMW81, SE99)
            F = DenseCholesky{UPLO}(copy(A))
            cholesky!(F; reg=R())
            @test A ≈ Matrix(F) rtol=1e-3

            F = DenseCholeskyPivoted{UPLO}(copy(A))
            cholesky!(F, RowMaximum(); reg=R())
            @test A ≈ Matrix(F) rtol=1e-3

            F = DenseLDLt{UPLO}(copy(A))
            ldlt!(F; signs, reg=R())
            @test A ≈ Matrix(F) rtol=1e-3

            F = DenseLDLtPivoted{UPLO}(copy(A))
            ldlt!(F, RowMaximum(); signs, reg=R())
            @test A ≈ Matrix(F) rtol=1e-3
        end
    end

    A = Float64[
        1 1 2
        1 1 3
        2 3 1
    ]

    signs = [1, 1, 1]

    for UPLO in (:L, :U)
        F = DenseCholesky{UPLO}(copy(A))
        cholesky!(F; reg=GMW81())
        @test diag(F) ≈ [3.771, 5.750, 1.121] rtol=1e-3

        F = DenseLDLt{UPLO}(copy(A))
        ldlt!(F; signs, reg=GMW81())
        @test diag(F) ≈ [3.771, 5.750, 1.121] rtol=1e-3
    end
end

@testset "regularization (sparse)" begin
    A = readmatrix("msc01440")
    A -= 1.0001 * minimum(eigvals(Matrix(A))) * I
    signs = ones(size(A, 1))

    for UPLO in (:L, :U)
        for P in (NoPivot, RowMaximum)
            for R in (GMW81, SE99)
                F = ChordalCholesky{UPLO}(A)
                cholesky!(F, P(); reg=R())
                @test A ≈ Matrix(F) rtol=1e-3

                F = ChordalLDLt{UPLO}(A)
                ldlt!(F, P(); signs, reg=R())
                @test A ≈ Matrix(F) rtol=1e-3
            end
        end
    end

    C = readmatrix("662_bus")
    C -= 1.0001 * minimum(eigvals(Matrix(C))) * I
    B = sprand(size(A, 1), size(C, 1), .001)

    P = randperm(size(A, 1) + size(C, 1))
    A = [A B; B' -C][P, P]
    signs = [signs; -signs][P]

    for UPLO in (:L, :U)
        for P in (NoPivot, RowMaximum)
            for R in (GMW81, SE99)
                F = ChordalLDLt{UPLO}(A)
                ldlt!(F, P(); signs, reg=R())
                @test A ≈ Matrix(F) rtol=1e-3
            end
        end
    end

    A = [
        1 1 2
        1 1 3
        2 3 1
    ]

    signs = [1, 1, 1]

    for UPLO in (:L, :U)
        F = ChordalCholesky{UPLO}(A)
        cholesky!(F; reg=GMW81())
        @test diag(F) ≈ [3.771, 5.750, 1.121] rtol=1e-3

        F = ChordalLDLt{UPLO}(A)
        ldlt!(F; signs, reg=GMW81())
        @test diag(F) ≈ [3.771, 5.750, 1.121] rtol=1e-3
    end
end

@testset "semidefinite (pivoted)" begin
    # Sheaf Laplacian L = D'D where D is a coboundary operator (double integrator dynamics)
    # This matrix has a 6-dimensional null space, testing pivoted factorization on rank-deficient matrices
    h = 0.25
    ρ = [1 h h^2/2; 0 1 h]      # dynamics restriction map [A_d | B_d]
    σ = [-1 0 0; 0 -1 0]        # state projection map -[I | 0]
    D = spzeros(18, 24)
    D[1:2,   1:2]   = -I(2)                         # boundary edge
    D[3:4,   1:3]   = ρ;   D[3:4,   4:6]   = σ      # dynamics edges
    D[5:6,   4:6]   = ρ;   D[5:6,   7:9]   = σ
    D[7:8,   7:9]   = ρ;   D[7:8,   10:12] = σ
    D[9:10,  10:12] = ρ;   D[9:10,  13:15] = σ
    D[11:12, 13:15] = ρ;   D[11:12, 16:18] = σ
    D[13:14, 16:18] = ρ;   D[13:14, 19:21] = σ
    D[15:16, 19:21] = ρ;   D[15:16, 22:23] = σ[:, 1:2]
    D[17:18, 22:24] = ρ                              # last edge (no target projection)
    L = D' * D

    # Verify it's semidefinite with non-trivial null space
    eigs = eigvals(Matrix(L))
    @test minimum(eigs) ≈ 0 atol=1e-10
    @test count(e -> abs(e) < 1e-10, eigs) == 6  # 6-dimensional null space

    for UPLO in (:L, :U)
        # Pivoted Cholesky should handle semidefinite matrices
        F = ChordalCholesky{UPLO}(L)
        cholesky!(F, RowMaximum())
        @test L ≈ Matrix(F) rtol=1e-10

        # Pivoted LDLt should also work
        F = ChordalLDLt{UPLO}(L)
        ldlt!(F, RowMaximum())
        @test L ≈ Matrix(F) rtol=1e-10
    end
end

@testset "condition number" begin
    A = readmatrix("bcsstk26")
    F = cholesky!(ChordalCholesky(A))

    for p in (1, Inf)
        @test cond(F, p) ≈ cond(A, p) rtol=1
        @test cond(F.L, p) ≈ cond(sparse(F.L), p) rtol=1
        @test cond(F.U, p) ≈ cond(sparse(F.U), p) rtol=1
    end

    F = ldlt!(ChordalLDLt(A))

    for p in (1, Inf)
        @test cond(F, p) ≈ cond(A, p) rtol=1
        @test cond(F.L, p) ≈ cond(sparse(F.L), p) rtol=1
        @test cond(F.U, p) ≈ cond(sparse(F.U), p) rtol=1
    end
end

@testset "selinv" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name); n = size(M, 2)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            G = copy(F)
            N = F.P * inv(Matrix(M)) * F.P'

            L = triangular(F)
            selinv!(G)
            S = triangular(G)

            @test all(isapprox(N[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(S)...))

            complete!(G)

            @test all(isapprox(L[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(S)...))
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4")); n = size(M, 2)

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        G = copy(F)
        N = F.P * inv(Matrix(M)) * F.P'

        L = triangular(F)
        selinv!(G)
        S = triangular(G)

        @test all(isapprox(N[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(S)...))

        complete!(G)

        @test all(isapprox(L[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(S)...))
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    L = cholesky!(ChordalCholesky{:L}(M))
    U = cholesky!(ChordalCholesky{:U}(M))
    @inferred selinv!(L)
    @inferred selinv!(U)
    @test_call target_modules = (CliqueTrees,) selinv!(L)
    @test_call target_modules = (CliqueTrees,) selinv!(U)
    @test_opt target_modules = (CliqueTrees,) selinv!(L)
    @test_opt target_modules = (CliqueTrees,) selinv!(U)
end

@testset "complete" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            G = copy(F)

            selinv!(G)
            complete!(G)

            @test triangular(F) ≈ triangular(G)

            selinv!(G)
            complete!(G)

            @test triangular(F) ≈ triangular(G)
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        G = copy(F)

        selinv!(G)
        complete!(G)

        @test triangular(F) ≈ triangular(G)

        selinv!(G)
        complete!(G)

        @test triangular(F) ≈ triangular(G)
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    L = selinv!(cholesky!(ChordalCholesky{:L}(M)))
    U = selinv!(cholesky!(ChordalCholesky{:U}(M)))
    @inferred complete!(L)
    @inferred complete!(U)
    @test_call target_modules = (CliqueTrees,) complete!(L)
    @test_call target_modules = (CliqueTrees,) complete!(U)
    @test_opt target_modules = (CliqueTrees,) complete!(L)
    @test_opt target_modules = (CliqueTrees,) complete!(U)
end

@testset "fisherroot (inv=false)" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            S = selinv!(copy(F))

            Y = similar(F)
            rand!(Y.Dval)
            rand!(Y.Lval)
            Z = copy(Y)

            fisherroot!(Y, F, S; adj=false, inv=false)
            fisherroot!(Y, F, S; adj=true, inv=false)

            fisher!(Z, F, S; inv=false)

            @test triangular(Y) ≈ triangular(Z)
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        S = selinv!(copy(F))

        Y = similar(F)
        rand!(Y.Dval)
        rand!(Y.Lval)
        Z = copy(Y)

        fisherroot!(Y, F, S; adj=false, inv=false)
        fisherroot!(Y, F, S; adj=true, inv=false)

        fisher!(Z, F, S; inv=false)

        @test triangular(Y) ≈ triangular(Z)
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    F = cholesky!(ChordalCholesky(M))
    S = selinv!(copy(F))
    Y = copy(F)
    @inferred fisherroot!(Y, F, S; adj=false, inv=false)
    @inferred fisherroot!(Y, F, S; adj=true, inv=false)
    @test_call target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=false, inv=false)
    @test_call target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=true, inv=false)
    @test_opt target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=false, inv=false)
    @test_opt target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=true, inv=false)
end

@testset "fisherroot (inv=true)" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            S = selinv!(copy(F))

            Y = similar(F)
            rand!(Y.Dval)
            rand!(Y.Lval)
            Z = copy(Y)

            fisherroot!(Y, F, S; adj=true, inv=true)
            fisherroot!(Y, F, S; adj=false, inv=true)

            fisher!(Z, F, S; inv=true)

            @test triangular(Y) ≈ triangular(Z)
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        S = selinv!(copy(F))

        Y = similar(F)
        rand!(Y.Dval)
        rand!(Y.Lval)
        Z = copy(Y)

        fisherroot!(Y, F, S; adj=true, inv=true)
        fisherroot!(Y, F, S; adj=false, inv=true)

        fisher!(Z, F, S; inv=true)

        @test triangular(Y) ≈ triangular(Z)
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    F = cholesky!(ChordalCholesky(M))
    S = selinv!(copy(F))
    Y = copy(F)
    @inferred fisherroot!(Y, F, S; adj=true, inv=true)
    @inferred fisherroot!(Y, F, S; adj=false, inv=true)
    @test_call target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=true, inv=true)
    @test_call target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=false, inv=true)
    @test_opt target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=true, inv=true)
    @test_opt target_modules = (CliqueTrees,) fisherroot!(Y, F, S; adj=false, inv=true)
end

@testset "fisher (inv=false)" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            S = selinv!(copy(F))
            Sinv = F.P * inv(Matrix(M)) * F.P'

            Y = similar(F)
            rand!(Y.Dval)
            rand!(Y.Lval)
            Ym = Symmetric(Matrix(triangular(Y)), UPLO)
            fisher!(Y, F, S; inv=false)
            Yexact = Sinv * Ym * Sinv

            YT = triangular(Y)
            @test all(isapprox(Yexact[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(YT)...))
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        S = selinv!(copy(F))
        Sinv = F.P * inv(Matrix(M)) * F.P'

        Y = similar(F)
        rand!(Y.Dval)
        rand!(Y.Lval)
        Ym = Symmetric(Matrix(triangular(Y)), UPLO)
        fisher!(Y, F, S; inv=false)
        Yexact = Sinv * Ym * Sinv

        YT = triangular(Y)
        @test all(isapprox(Yexact[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(YT)...))
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    F = cholesky!(ChordalCholesky(M))
    S = selinv!(copy(F))
    Y = similar(F)
    rand!(Y.Dval)
    rand!(Y.Lval)
    @inferred fisher!(Y, F, S; inv=false)
    @test_call target_modules = (CliqueTrees,) fisher!(Y, F, S; inv=false)
    @test_opt target_modules = (CliqueTrees,) fisher!(Y, F, S; inv=false)
end

@testset "fisher (inv=true)" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            S = selinv!(copy(F))

            Y = similar(F)
            rand!(Y.Dval)
            rand!(Y.Lval)
            Z = copy(Y)

            fisher!(Y, F, S; inv=false)
            fisher!(Y, F, S; inv=true)

            @test triangular(Y) ≈ triangular(Z) rtol=1e-5 atol=1e-14
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        S = selinv!(copy(F))

        Y = similar(F)
        rand!(Y.Dval)
        rand!(Y.Lval)
        Z = copy(Y)

        fisher!(Y, F, S; inv=false)
        fisher!(Y, F, S; inv=true)

        @test triangular(Y) ≈ triangular(Z) rtol=1e-5 atol=1e-14
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    F = cholesky!(ChordalCholesky(M))
    S = selinv!(copy(F))
    Y = copy(F)
    @inferred fisher!(Y, F, S; inv=true)
    @test_call target_modules = (CliqueTrees,) fisher!(Y, F, S; inv=true)
    @test_opt target_modules = (CliqueTrees,) fisher!(Y, F, S; inv=true)
end

@testset "amari (inv=false)" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            S = selinv!(copy(F))
            Sinv = F.P * inv(Matrix(M)) * F.P'

            Y = similar(F)
            rand!(Y.Dval)
            rand!(Y.Lval)
  
            Z = similar(F)
            rand!(Z.Dval)
            rand!(Z.Lval)

            T = similar(F)

            Ym = Symmetric(Matrix(triangular(Y)), UPLO)
            Zm = Symmetric(Matrix(triangular(Z)), UPLO)

            amari!(T, Y, Z, F, S; inv=false)

            Texact = -(Sinv * Ym * Sinv * Zm * Sinv + Sinv * Zm * Sinv * Ym * Sinv)

            TT = triangular(T)
            @test all(isapprox(Texact[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(TT)...))
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        S = selinv!(copy(F))
        Sinv = F.P * inv(Matrix(M)) * F.P'

        Y = similar(F)
        rand!(Y.Dval)
        rand!(Y.Lval)

        Z = similar(F)
        rand!(Z.Dval)
        rand!(Z.Lval)

        T = similar(F)

        Ym = Symmetric(Matrix(triangular(Y)), UPLO)
        Zm = Symmetric(Matrix(triangular(Z)), UPLO)

        amari!(T, Y, Z, F, S; inv=false)

        Texact = -(Sinv * Ym * Sinv * Zm * Sinv + Sinv * Zm * Sinv * Ym * Sinv)

        TT = triangular(T)
        @test all(isapprox(Texact[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(TT)...))
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    F = cholesky!(ChordalCholesky(M))
    S = selinv!(copy(F))
    Y = similar(F)
    rand!(Y.Dval)
    rand!(Y.Lval)
    Z = similar(F)
    rand!(Z.Dval)
    rand!(Z.Lval)
    T = similar(F)
    @inferred amari!(T, Y, Z, F, S; inv=false)
    # @test_call target_modules = (CliqueTrees,) amari!(T, Y, Z, F, S; inv=false)
    # @test_opt target_modules = (CliqueTrees,) amari!(T, Y, Z, F, S; inv=false)
end

@testset "amari (inv=true)" begin
    matrices = ("nos4", "mesh3e1", "494_bus", "mhdb416", "685_bus")

    for name in matrices
        M = readmatrix(name)

        for UPLO in (:L, :U)
            F = cholesky!(ChordalCholesky{UPLO}(M))
            S = selinv!(copy(F))

            Y = similar(F)
            rand!(Y.Dval)
            rand!(Y.Lval)

            Z = similar(F)
            rand!(Z.Dval)
            rand!(Z.Lval)

            # Direct inv=true
            Y1 = copy(Y)
            Z1 = copy(Z)
            T1 = similar(F)
            amari!(T1, Y1, Z1, F, S; inv=true)

            # Roundtrip: fisher inv=true on inputs, amari inv=false, fisher inv=true on output, negate
            Y2 = copy(Y)
            Z2 = copy(Z)
            T2 = similar(F)
            fisher!(Y2, F, S; inv=true)
            fisher!(Z2, F, S; inv=true)
            amari!(T2, Y2, Z2, F, S; inv=false)
            fisher!(T2, F, S; inv=true)

            @test triangular(T1) ≈ triangular(T2)
        end
    end

    M = SparseMatrixCSC{BigFloat}(readmatrix("nos4"))

    for UPLO in (:L, :U)
        F = cholesky!(ChordalCholesky{UPLO}(M))
        S = selinv!(copy(F))

        Y = similar(F)
        rand!(Y.Dval)
        rand!(Y.Lval)

        Z = similar(F)
        rand!(Z.Dval)
        rand!(Z.Lval)

        # Direct inv=true
        Y1 = copy(Y)
        Z1 = copy(Z)
        T1 = similar(F)
        amari!(T1, Y1, Z1, F, S; inv=true)

        # Roundtrip
        Y2 = copy(Y)
        Z2 = copy(Z)
        T2 = similar(F)
        fisher!(Y2, F, S; inv=true)
        fisher!(Z2, F, S; inv=true)
        amari!(T2, Y2, Z2, F, S; inv=false)
        fisher!(T2, F, S; inv=true)

        @test triangular(T1) ≈ triangular(T2)
    end

    M = SparseMatrixCSC{Float64}(readmatrix("nos4"))
    F = cholesky!(ChordalCholesky(M))
    S = selinv!(copy(F))
    Y = copy(F)
    Z = copy(F)
    T = similar(F)
    @inferred amari!(T, Y, Z, F, S; inv=true)
    # @test_call target_modules = (CliqueTrees,) amari!(T, Y, Z, F, S; inv=true)
    # @test_opt target_modules = (CliqueTrees,) amari!(T, Y, Z, F, S; inv=true)
end

@testset "nullspace" begin
    using LinearAlgebra: nullspace

    for UPLO in (:L, :U)
        # Positive definite: B'B + I where B is square
        B = sprand(50, 50, 0.1)
        M = B' * B + I

        F = cholesky!(ChordalCholesky{UPLO}(Symmetric(M, UPLO)), RowMaximum())
        N = nullspace(F)
        @test size(N, 2) == 0

        F = ldlt!(ChordalLDLt{UPLO}(Symmetric(M, UPLO)), RowMaximum())
        N = nullspace(F)
        @test size(N, 2) == 0

        # Semidefinite: B'B where B is wide (m < n), nullity = n - m
        m, n = 50, 100
        B = sprand(m, n, 0.3)
        B[:, 1:m] += I  # guarantees full row rank
        M = B' * B

        F = cholesky!(ChordalCholesky{UPLO}(Symmetric(M, UPLO)), RowMaximum(); check=false)
        N = nullspace(F)
        @test size(N, 2) == n - m
        @test norm(M * N) < 1e-10

        F = ldlt!(ChordalLDLt{UPLO}(Symmetric(M, UPLO)), RowMaximum(); check=false)
        N = nullspace(F)
        @test size(N, 2) == n - m
        @test norm(M * N) < 1e-10
    end
end

@testset "kernels (complex)" begin
    T = Complex{BigFloat}

    for n in (10, 70)
        A = rand(T, n, n) / n + I
        H = A + A'

        for UPLO in (:L, :U)
            uplo = Val(UPLO)

            for TRANS in (:N, :C)
                X = zeros(T, n, n)
                syrk!(uplo, Val(TRANS), true, A, false, X)
                @test tri(uplo, Val(:N), X) ≈ tri(uplo, Val(:N), TRANS === :N ? A * A' : A' * A)
            end

            for SIDE in (:L, :R)
                side = Val(SIDE)

                if SIDE === :L
                    B = rand(T, n, 2)
                else
                    B = rand(T, 2, n)
                end

                X = zero(B)
                symm!(side, uplo, true, H, B, false, X)
                @test X ≈ (SIDE === :L ? H * B : B * H)

                for TRANS in (:N, :T, :C), DIAG in (:N, :U)
                    trans = Val(TRANS); diag = Val(DIAG)
                    L = adj(trans, Matrix(tri(uplo, diag, A)))

                    X = copy(B)
                    trmm!(side, uplo, trans, diag, true, A, X)
                    @test X ≈ (SIDE === :L ? L * B : B * L)
                    trsm!(side, uplo, trans, diag, true, A, X)
                    @test X ≈ B
                end
            end
        end
    end

    A = rand(T, 10, 10)
    B = rand(T, 10, 10)

    for TA in (:N, :T, :C), TB in (:N, :T, :C)
        X = zeros(T, 10, 10)
        gemm!(Val(TA), Val(TB), true, A, B, false, X)
        @test X ≈ adj(Val(TA), A) * adj(Val(TB), B)
    end
end

@testset "complex" begin
    n = 40

    for T in (ComplexF64, Complex{BigFloat}), UPLO in (:L, :U), snd in (Maximal(), Nodal())
        A = SparseMatrixCSC{T}(sprand(ComplexF64, n, n, 0.05))
        M = Hermitian(A * A' + I, UPLO)

        b = rand(T, n)
        B = rand(T, n, 4)
        C = rand(T, 5, n)

        for pivot in (NoPivot(), RowMaximum())
            for F in (cholesky!(ChordalCholesky{UPLO}(M; snd), pivot), ldlt!(ChordalLDLt{UPLO}(M; snd), pivot))
                @test Matrix(F) ≈ M
                @test M * (F \ b) ≈ b
                @test M * (F \ B) ≈ B
                @test (C / F) * M ≈ C
                @test F * b ≈ M * b
                @test F * B ≈ M * B
                @test C * F ≈ C * M
            end
        end

        F = cholesky!(ChordalCholesky{UPLO}(M; snd))
        S = selinv!(copy(F))
        N = F.P * inv(Matrix(M)) * F.P'

        @test tri(Val(UPLO), Val(:N), complete_dense!(zeros(T, n, n), triangular(S))) ≈ tri(Val(UPLO), Val(:N), N)
        @test all(isapprox(N[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(triangular(S))...))
        @test triangular(complete!(copy(S))) ≈ triangular(F)

        # directions with the sparsity pattern of M
        Y = copyto!(similar(F), Hermitian(A * Diagonal(rand(n)) * A', UPLO))
        Z = copyto!(similar(F), Hermitian(A * Diagonal(rand(n)) * A', UPLO))
        Ym = Hermitian(Matrix(triangular(Y)), UPLO)
        Zm = Hermitian(Matrix(triangular(Z)), UPLO)

        G = fisher!(copy(Y), F, S; inv=false)
        E = N * Ym * N
        @test all(isapprox(E[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(triangular(G))...))
        @test triangular(fisher!(copy(G), F, S; inv=true)) ≈ triangular(Y)

        R = fisherroot!(copy(Y), F, S; adj=false, inv=false)
        @test triangular(fisherroot!(copy(R), F, S; adj=true, inv=false)) ≈ triangular(G)
        @test triangular(fisherroot!(copy(R), F, S; adj=false, inv=true)) ≈ triangular(Y)

        G = amari!(similar(F), copy(Y), copy(Z), F, S; inv=false)
        E = -(N * Ym * N * Zm * N + N * Zm * N * Ym * N)
        @test all(isapprox(E[i, j], v; rtol=1e-6, atol=1e-14) for (i, j, v) in zip(findnz(triangular(G))...))
    end

    # M is nearly singular, and dot(M, fisher(M)) = n
    n = 12

    for UPLO in (:L, :U), snd in (Maximal(), Nodal())
        A = tril(triu(rand(ComplexF64, n, n), -5)) + I
        A[:, 6:7] *= 1e-5
        M = Hermitian(sparse(A * A'), UPLO)

        F = cholesky!(ChordalCholesky{UPLO}(M; snd))
        S = selinv!(copy(F))
        Y = copyto!(similar(F), M)
        G = fisher!(copy(Y), F, S; inv=false)

        Ym = Hermitian(Matrix(triangular(Y)), UPLO)
        Gm = Hermitian(Matrix(triangular(G)), UPLO)
        @test dot(Ym, Gm) ≈ n rtol=1e-3
        @test norm(imag(diag(triangular(G)))) < 1e-3
    end
end
