# glasso

Fast sparse graphical lasso solvers built on the chordal (multifrontal)
kernels of CliqueTrees.jl (this repository, branch `gpu-glasso`), with a
benchmark harness against SQUIC.

The problem (diagonal penalized, as in SQUIC):

    minimize  tr(SX) - logdet X + λ Σᵢⱼ |Xᵢⱼ|

## Two solvers

1. **Sojoudi** (`bench/run_ours.jl`, default): the method of Zhang,
   Fattahi and Sojoudi, "Large-Scale Sparse Inverse Covariance Estimation via
   Thresholding and Max-Det Matrix Completion", ICML 2018
   (https://proceedings.mlr.press/v80/zhang18c.html); theory in Fattahi and
   Sojoudi, "Graphical Lasso and Thresholding: Equivalence and Closed-form
   Solutions", JMLR 20 (2019) (https://jmlr.org/papers/v20/17-501.html).
   Soft-threshold the sample covariance, then solve one max-det matrix completion (MDMC) on
   the thresholded pattern by Newton-CG. Fast; equals the graphical lasso
   solution under the Fattahi–Sojoudi conditions (e.g. trees), otherwise an
   approximation (wrong signs on graphs with cycles).
2. **FAIRB** (`bench/boxsolve.jl`, `--box`): graphical lasso restricted to
   the chordal embedding G̃ of the thresholded pattern, as a box-constrained
   dual (|Wᵢⱼ − Sᵢⱼ| ≤ λ on G̃), solved by one projected Newton-CG with the
   same kernels. Exact iff the true support lies in G̃; contains Sojoudi as a
   special case. Certification (`--certify`) is optional and off by default.

`bench/glasso.jl` (`--polish`) is an earlier sign-correction loop solver, kept
as a reference.

## Setup

Everything lives in this directory, whose Julia environment develops the
enclosing CliqueTrees.jl checkout:

    git clone -b gpu-glasso git@github.com:AlgebraicJulia/CliqueTrees.jl.git
    cd CliqueTrees.jl/glasso
    julia --project=. -e 'using Pkg; Pkg.instantiate()'

Run the commands below from `glasso/`.

## Quick start

    # problem: 2D grid precision, n = 4900, N = 2000 samples, λ chosen to
    # match the true number of edges
    julia --project=. -t 8 bench/gen.jl /tmp/g70 grid2 70 --N 2000

    julia --project=. -t 8 bench/run_ours.jl /tmp/g70 /tmp/g70/sojoudi
    julia --project=. -t 8 bench/run_ours.jl /tmp/g70 /tmp/g70/fairb --box

    # objective and sampled KKT residual for each result (not timed)
    julia --project=. -t 8 bench/check.jl /tmp/g70 /tmp/g70/sojoudi /tmp/g70/fairb

Problem families in `bench/gen.jl`: `chain`, `grid2`, `grid3`, `cluster`,
`suitesparse <group> <name>` (patterns fetched from the UF CISE mirror; the
main SuiteSparse site was down).

## Layout

| path | what |
|---|---|
| `bench/Harness.jl` | generators, sampling, tiled thresholded covariance, I/O, objective / KKT checks |
| `bench/boxsolve.jl` | FAIRB (box-constrained dual, projected Newton-CG, optional certificate) |
| `bench/glasso.jl` | sign-correction loop, certificates, relaxed supernodes helper |
| `bench/run_ours.jl` | driver for our solvers; `bench/run_squic.py` for SQUIC |
| `bench/check.jl` | scores results (objective, sampled KKT, support F1) |
| `bench/h2h.sbatch` | current head-to-head job (HiPerGator, Slurm; expects this checkout at `/blue/fairbanksj/rsamuelson/lasso/CliqueTrees.jl`) |
| `gpu/` | GPU probe (CUDA.jl), start of the GPU work |
| `notes/findings.md` | all measurements and decisions so far (read this) |
| `notes/exact_solver_theory.md` | theory and prior art for the exact variants |

Most other `.sbatch` / `.jl` files in `bench/` are one-off experiments
recorded in `notes/findings.md`.

## Accuracy

Report the relative objective gap to a certified optimum (run FAIRB with
`--certify` to get one). The sampled KKT check in `check.jl` can miss the few
violations outside the pattern.

## Baseline

SQUIC (official libSQUIC, `https://www.gitlab.ci.inf.usi.ch/SQUIC/libSQUIC` —
the `www.` matters) via its Python package `squic`; set `SQUIC_LIB_PATH` to the
precompiled library. SQUIC is double precision only.

## Status (2026-12-03)

CPU: FAIRB beats default SQUIC on all 14 test problems (1.5–48×, n up to
10⁵, 16 threads, paired runs) and is more accurate on 13 of 14 (see Finding 12
in `notes/findings.md`). Next: GPU (covariance-and-threshold kernel, then the
multifrontal kernels) and a Float32 / mixed-precision study.
