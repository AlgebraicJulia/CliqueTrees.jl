# Summarize every result under a problems directory as a Markdown table:
#
#     julia --project=. bench/table.jl <problemsroot>

using TOML, Printf

function main(args)
    root = args[1]
    println("| problem | n | λ | solver | total (s) | cov (s) | objective | Δobj vs best | KKT/λ | nnz | F1 |")
    println("|---|---|---|---|---|---|---|---|---|---|---|")

    for name in sort(readdir(root))
        dir = joinpath(root, name)
        isfile(joinpath(dir, "meta.toml")) || continue
        meta = TOML.parsefile(joinpath(dir, "meta.toml"))
        results = [(r, TOML.parsefile(joinpath(dir, r, "result.toml")))
            for r in sort(readdir(dir)) if isfile(joinpath(dir, r, "result.toml"))]
        results = filter(x -> haskey(x[2], "objective"), results)
        isempty(results) && continue
        best = minimum(x -> x[2]["objective"], results)

        for (r, d) in results
            @printf("| %s | %d | %.4g | %s | %.2f | %.2f | %.6f | %.1e | %.1e | %d | %.3f |\n",
                name, meta["n"], meta["lambda"], r, d["time_total"], get(d, "time_cov", NaN),
                d["objective"], (d["objective"] - best) / abs(best), d["kkt_rel"], d["nnz_offdiag"], d["support_f1"])
        end
    end
end

main(ARGS)
