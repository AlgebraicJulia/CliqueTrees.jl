"""SQUIC baseline:

    SQUIC_LIB_PATH=... OMP_NUM_THREADS=<threads> python bench/run_squic.py <problemdir> <outdir> [--tol 1e-3] [--tol-inv 1e-4]

Writes X.coo and result.toml in the same formats as run_ours.jl.
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import squic


def read_matrix(path):
    with open(path, "rb") as f:
        m, n = np.fromfile(f, dtype=np.int64, count=2)
        return np.fromfile(f, dtype=np.float64, count=m * n).reshape((n, m)).T  # m × n, Fortran order


def read_lambda(path):
    for line in open(path):
        key, _, val = line.partition("=")
        if key.strip() == "lambda":
            return float(val)
    raise KeyError("lambda")


def write_coo(path, A):
    A = sp.coo_matrix(A)
    with open(path, "wb") as f:
        np.array([A.shape[0], A.nnz], dtype=np.int64).tofile(f)
        (A.row.astype(np.int64) + 1).tofile(f)
        (A.col.astype(np.int64) + 1).tofile(f)
        A.data.astype(np.float64).tofile(f)


def opt(args, name, default):
    return float(args[args.index(name) + 1]) if name in args else default


def main(args):
    src, out = args[0], args[1]
    tol = opt(args, "--tol", 1e-3)
    tol_inv = opt(args, "--tol-inv", 1e-4)
    lam = read_lambda(os.path.join(src, "meta.toml"))
    os.makedirs(out, exist_ok=True)

    Y = read_matrix(os.path.join(src, "Y.bin"))

    t0 = time.perf_counter()
    X, W, times, objective, logdetX, trSX = squic.run(Y, lam, max_iter=100, tol=tol, tol_inv=tol_inv, verbose=0)
    wall = time.perf_counter() - t0

    write_coo(os.path.join(out, "X.coo"), X)

    stats = {
        "solver": "squic",
        "tol": tol,
        "tol_inv": tol_inv,
        "threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
        "time_total": wall,
        "time_squic_total": float(times[0]),
        "time_cov": float(times[1]),
        "time_newton": float(times[2]),
        "time_chol": float(times[3]),
        "time_inv": float(times[4]),
        "time_cd": float(times[5]),
        "newton_iters": int(np.size(objective)),
    }

    with open(os.path.join(out, "result.toml"), "w") as f:
        for k, v in sorted(stats.items()):
            f.write(f'{k} = "{v}"\n' if isinstance(v, str) else f"{k} = {v}\n")

    print(stats)


if __name__ == "__main__":
    main(sys.argv[1:])
