# Empirical findings: thresholding + MDMC → exact graphical lasso

(Moved from the separate `lasso` repository into `CliqueTrees.jl/glasso` on
2026-12-03. Paths like `lasso/bench/` below now mean `glasso/bench/`.)

Status as of 2026-12-02. Code: `lasso/bench/` (harness, `glasso.jl` solver),
CliqueTrees.jl branch `gpu-glasso` (`complete!` with warm start).

## Problem

Graphical lasso with the diagonal penalized (SQUIC's convention):

    minimize  f(X) = tr(SX) - logdet X + λ Σᵢⱼ |Xᵢⱼ|

S = sample covariance (1/(N-1), centered). Equivalent to the off-diagonal-penalized
problem with S + λI.

## Setup

- Ground truth Θ: Zhang–Fattahi–Sojoudi (ICML 2018) recipe — off-diagonals
  uniform in [-1, 1] on a pattern, 30% zeroed, diagonal 1 + Σ|row|. N = 5000.
  λ chosen so #{|Sᵢⱼ| > λ, i > j} = #edges of Θ.
- Patterns: chain (n=10⁴), 2D grid 100², 3D grid 22³, clustered random
  (n=10⁴, 50 clusters, deg 5), SuiteSparse freeFlyingRobot_7 (n=3918),
  cryg10000, epb1 (n=14734).
- Baseline: SQUIC (official libSQUIC, Python API), tol 1e-3 (default) and 1e-7.
- All runs: 16 cores on HiPerGator. Every result is scored by the same
  solver-independent code: objective f(X), and the KKT residual
  max dist(0, ∂f(X)) / λ, sampled (32 columns) or dense/exact.

## Finding 1: plain thresholding + MDMC is not graphical lasso on cyclic graphs

MDMC with data Cλ = soft-thresholded S enforces Wᵢⱼ = Sᵢⱼ - λ sign(Sᵢⱼ) on
G = {|Sᵢⱼ| > λ}; GL optimality needs Wᵢⱼ = Sᵢⱼ + λ sign(Xᵢⱼ). These agree iff
sign(Xᵢⱼ) = -sign(Sᵢⱼ) on G (Fattahi–Sojoudi "sign-consistency").

| problem | wrong-sign entries of X on G | KKT/λ | objective gap vs SQUIC tight |
|---|---|---|---|
| chain (tree) | 0 | 7e-15 | ours better |
| 2D grid | 2177 / 13871 | 2.0 | +4.3e-3 |
| cryg10000 | 2219 / 13935 | 2.0 | +4.5e-3 |
| 3D grid | 2952 / 21311 | 2.0 | +1.1e-2 |
| clustered | 1447 / 17124 | 2.0 | +3.2e-3 |
| ffr7 | 517 / 10034 | 2.0 | +1.3e-2 |
| epb1 | 3898 / 35615 | 2.0 | +1.8e-1 |

(KKT/λ = 2 is exactly the wrong-sign signature.) On trees it is exact, as the
theory predicts. The JMLR/ICML conditions (sign-consistency, gap condition) are
sufficient, graph-dependent, and not checkable a priori; the ICML paper only
checked objective agreement (≤ 4e-4), not KKT.

## Finding 2: sign correction converges in ~3 rounds to the exact optimum

Observation: GL restricted to support G with fixed signs σ is an MDMC problem
with data C_σ = S + λσ on G (Sᵢᵢ + λ on the diagonal). Thresholding is the
guess σ = -sign(S). Loop:

1. solve MDMC(C_σ) → X (on G), W = X⁻¹
2. drop (i,j) ∈ G with Xᵢⱼσᵢⱼ < 0
3. add (i,j) ∉ G with |Sᵢⱼ - Wᵢⱼ| > λ, σᵢⱼ = sign(Wᵢⱼ - Sᵢⱼ)
4. stop when nothing changes (⇒ KKT holds exactly)

Dense diagnostic (prototype, exact W):

| problem | round 1 (drop/add) | round 2 | round 3 | round 4 | final KKT/λ |
|---|---|---|---|---|---|
| 2D grid | 2177 / 6 | 2 / 4 | 0 / 0 | | 2.3e-9 |
| cryg10000 | 2219 / 15 | 5 / 3 | 0 / 0 | | 1.9e-9 |
| 3D grid | 2952 / 20 | 19 / 8 | 0 / 0 | | 3.7e-9 |
| clustered | 1447 / 1 | 1 / 0 | 0 / 0 | | 5.1e-9 |
| ffr7 | 517 / 7 | 1 / 2 | 0 / 0 | | 1.7e-9 |
| epb1 | 3898 / 203 | 43 / 6 | 1 / 0 | 0 / 0 | 3.8e-9 |

- Final objective equals or beats SQUIC at tol 1e-7 in every case (SQUIC's own
  KKT/λ ≈ 4e-3 to 7e-3: it is not fully converged).
- Variant "flip σ instead of drop" oscillates (2-cycle) and never converges.
- Additions can make C_σ infeasible (no PD completion); drops never can.
  Backing off to the larger half of the additions fixes it (seen only on a
  pathological n=50, N=100 case; converged in 6–9 rounds).
- Round 1 removes ~10–25% of G; later rounds touch a handful of entries.

## Finding 3: where the violations are

Wrongly-zero entries (|Sᵢⱼ - Wᵢⱼ| > λ, Xᵢⱼ = 0):
- most lie outside the chordal embedding G̃ of G;
- in round 1 they have |Sᵢⱼ|/λ ∈ [0.88, 1.0) (just below threshold);
- in later rounds some are previously dropped entries returning with the
  opposite sign (|S|/λ up to ~2);
- **epb1 counterexample to band screening**: after convergence with screening
  restricted to G̃ ∪ {|S| > 0.75λ}, a dense audit found 8 violations with
  |Sᵢⱼ|/λ ∈ [0.45, 0.73] and |Wᵢⱼ|/λ ∈ [0.3, 0.7] (max residual 0.25λ),
  mostly at pairs adjacent in index (graph distance 2). Objective was 1.2e-6
  (relative) worse than SQUIC. Sampled KKT (32 columns) missed them.
  ⇒ screening by |Sᵢⱼ| alone is unsound; an exact certificate is needed.

## Finding 4: exact certificate is affordable

Checking all n² pairs: stream column blocks of S (GEMM, n²N flops total) and
W = X⁻¹ (multi-RHS solves with the chordal factor of the returned X,
n·nnz(L) flops total). Costs ≈ one more covariance step. Matches the dense
KKT audit to all digits. Runs once screening finds nothing; violations it finds
are added and the loop resumes.

## Finding 5: timings (16 cores, n ≈ 10⁴, before certification)

| problem | ours: thresh+MDMC | ours: polished | SQUIC 1e-3 | SQUIC 1e-7 |
|---|---|---|---|---|
| chain | 0.74 s | 1.5 s | 2.2 s | 2.7 s |
| 2D grid | 0.87 | 4.1 | 17.8 | 64 |
| cryg10000 | 0.87 | 3.3 | 9.0 | 47 |
| 3D grid | 3.8 | 16.2 | 373 | 481 |
| clustered | 6.2 | 18.2 | 208 | 313 |
| ffr7 | 1.2 | 4.4 | 109 | 155 |
| epb1 | 13.6 | 48.5 (not optimal, see F3) | 21.0 | 420 |

- Covariance step (dense GEMM over all pairs + threshold) ≈ 0.7 s at n=10⁴,
  ~0.7 TFLOP/s; SQUIC's is 1.1–2.1 s. It is O(n²N) and dominates at large n.
- In the polished solver, the per-round screening (band solves, ~n sparse
  solves per round) cost more than the MDMC solves on the easy problems.
- Warm starts (dual initialized from previous W via selected inversion) rarely
  fired, because round-1 additions fall outside G̃ and force a new symbolic
  factorization (cold start).
- Building G̃ from G ∪ band to keep all additions inside: MDMC 10–40× slower
  (fill). Rejected.
- Pending: certified runs with and without per-round band screening.

## Open questions

1. Why ~3 rounds? Is there a finite-termination / convergence argument for
   drop-then-add, or a safeguarded variant (OWL-QN-style projection, line
   search on f) that provably converges?
2. Is this a known method (active-set / orthant-based Newton for GL, e.g.
   Oztoprak et al. 2012 OBN; "sign pattern" or "support identification"
   methods; Mazumder–Hastie; QUIC active sets)? What is new?
3. Can the add step be made cheap and sound without the O(n²) certificate
   (e.g. which pairs can have large |W| outside G̃: graph distance-2 pairs)?
4. Can the round-1 guess be improved so fewer corrections are needed
   (e.g. Fattahi–Sojoudi closed-form/approximate formulas, sign rules on
   cycles)?

## Finding 6: certified runs (exact all-pairs certificate at the end)

16 cores, same problems. "cert" = per-round band screening + final certificate;
"nobs" = no band screening (certificate catches band violations, so it runs twice).

| problem | cert total | certificates | KKT/λ (exact) | time in certificate | SQUIC 1e-3 | SQUIC 1e-7 |
|---|---|---|---|---|---|---|
| chain | 6.9 s | 1 | 3.7e-15 | 3.9 s | 2.2 s | 2.7 s |
| 2D grid | 10.5 | 1 | 2.3e-9 | 5.4 | 17.8 | 64 |
| cryg10000 | 11.1 | 1 | 1.9e-9 | 2.8 | 9.0 | 47 |
| 3D grid | 47.2 | 1 | 3.7e-9 | 14.9 | 373 | 481 |
| clustered | 25.7 | 1 | 2.0e-9 | 7.7 | 208 | 313 |
| ffr7 | 5.4 | 1 | 1.7e-9 | 1.0 | 109 | 155 |
| epb1 | 99.5 (nobs: 79.0) | 2 | 3.7e-9 | 42 | 21.0 | 420 |

- All certified optimal; objective ≤ SQUIC tight everywhere. epb1 fixed: the
  first certificate found the screening misses; final objective 93.081484 vs
  SQUIC 93.081726.
- epb1 took 5 rounds (certificate-driven additions).
- The certificate implementation is naive (dense identity RHS, full-size
  allocations); measured cost is far above the n·nnz(L) + n²N estimate.

## Finding 7: optimized certificate (threaded multi-RHS solves)

The multi-RHS solve with the chordal factor was memory bound and effectively
serial (~1 GFLOP/s); distributing column chunks over threads with
single-threaded BLAS gave ~18×. Certificate ≈ 2–3 covariance passes.

| problem | total | cov | MDMC | screening | certificate | rounds | certs | SQUIC 1e-3 | SQUIC 1e-7 |
|---|---|---|---|---|---|---|---|---|---|
| chain | 4.0 s | 2.0 | 0.01 | 0.26 | 1.5 | 1 | 1 | 2.2 | 2.7 |
| 2D grid | 5.6 | 1.1 | 0.8 | 1.1 | 2.2 | 3 | 1 | 17.8 | 64 |
| cryg10000 | 4.3 | 0.7 | 0.3 | 0.8 | 2.3 | 3 | 1 | 9.0 | 47 |
| 3D grid | 11.7 | 0.7 | 6.7 | 1.7 | 2.2 | 3 | 1 | 373 | 481 |
| clustered | 14.8 | 0.6 | 10.3 | 1.9 | 1.5 | 3 | 1 | 208 | 313 |
| ffr7 | 4.1 | 0.1 | 2.7 | 0.5 | 0.4 | 3 | 1 | 109 | 155 |
| epb1 | 51.1 | 1.3 | 32.3 | 6.7 | 10.0 | 5 | 2 | 21.0 | 420 |

All certified (exact all-pairs KKT/λ ≤ 4e-9), objective ≤ SQUIC tight
everywhere. Remaining bottleneck: MDMC solves (cold starts after additions
outside the embedding; epb1 per-solve ~7 s).

## Finding 8: warm starts across embeddings, loose early rounds, safeguard statistics

- Warm start across a change of embedding: initialize the dual on the new
  embedding from the previous solution (selected inverse where the embeddings
  overlap, solves elsewhere). Reusing the previous elimination ordering for the
  new symbolic factorization makes the new embedding = old + fill of the
  additions (e.g. 3 new entries vs ~2600 with a fresh ordering), so the
  transfer is nearly free.
- Loose tolerance (1e-3) until the working set stops changing, then one warm
  tight (1e-7) solve, then certify. epb1: 51 s → 38 s (MDMC 32 → 19.6 s)
  before the ordering reuse.
- Hybrid acceptance test (P = X̂ with wrong-sign entries zeroed must be PD and
  not increase f): on a 30×30 grid (n=900), 39 instances with
  N ∈ {n/8, n/4, n, 5n} and λ giving 0.5×–16× the true edge count:
  2–5 rounds, 0 rejections, 0 cycles, all certified (KKT/λ ≤ 4e-8). The only
  rejection seen anywhere is the pathological n=50, N=100, λ=0.05 case
  (round-1 P not PD). Algorithm F (fallback) not yet implemented.

## Finding 9: robustness — stress suite, fallback, homotopy, solver accuracy

Stress suite (other agent's recipe): n = 30 random graphs (deg 4), near-singular
Θ (λmin = 0.01), N ∈ {20, 50, 100, 300, 600}, λ ∈ {1, .5, .25, .1, .05, .03} ×
rule, 25 seeds = 750 instances; dense KKT audit.

| version | fallback | failed | dense KKT/λ > 1e-6 | cycles |
|---|---|---|---|---|
| fallback (ratio-test Algorithm F) only | 524 | 20 | 244 | 0 |
| + homotopy start | 53 | 0 | 317 | 0 |
| + gradient tol, CG atol = 0, Eisenstat–Walker | 56 | 0 | **0** | **2** |

- Cold MDMC starts (zero fill) can be infeasible even when the restricted
  problem is feasible. Homotopy on D + τT (τ: 0 → 1, warm started) fixes this
  and distinguishes genuine infeasibility.
- Fallback solves must warm-start from an earlier feasible solve (subset of a
  feasible working set ⇒ earlier W is feasible); cold face solves fail.
- Rejection budget (≤ 3 rejected rounds) keeps finiteness and avoids falling
  back on transient rejections.
- **Solver accuracy bug**: Krylov.cg! default atol = √eps stopped CG at zero
  iterations once the gradient (fill entries of X) was ~1e-9, stalling Newton;
  with many fill entries the projection then perturbed W by ~1e-5 λ. Fixed by
  atol = 0, an Eisenstat–Walker forcing term η = min(1/2, √‖g‖), a gradient
  stopping test (fill entries ≤ gtol = 1e-10 λ / max dᵢ²) in the tight stage,
  and full Newton steps once δ < 1e-6 (Armijo cannot verify decreases below
  the rounding error of f; the dual is self-concordant).
- Result: certified KKT/λ ≈ 1e-14 (was ~1e-9) at the same or lower cost
  (g70: 1.56 s total, MDMC 0.38 s; loose rounds faster).
- The plain loop cycled on 2/750 instances (fallback recovered both), so the
  safeguard is necessary, not decorative.

## Finding 10: preliminary scaling (n ≈ 4×10⁴ – 10⁵; shared nodes, 16 threads)

Timings are noisy (non-exclusive nodes); certificates and objectives are not.
"now" = threaded certificate with preallocated buffers + target-driven
tight tolerance + structural embedding. All our results certified (KKT/λ ≈
1e-14) with objective ≤ SQUIC's; SQUIC default KKT/λ ≈ 1e-2 – 7e-2.

| problem | n | ours plain (wrong) | ours polished, first | ours polished, now | SQUIC 1e-3 |
|---|---|---|---|---|---|
| grid2-224 | 50,176 | 37 s | 142 s | 62–78 s | 195 s |
| grid2-316 | 99,856 | 54 s | 408 s | 182–207 s | 308 s |
| grid3-37 | 50,653 | 241 s | 985 s | **496 s** | 1272 s |
| cluster-50k | 50,000 | 399 s | 1046 s | (pending) | 900 s |
| juba40k | 40,337 | 11 s | 155 s | 80–91 s | 53 s |
| hcircuit | 105,676 | 99 s | 1265 s | (rerun pending) | 837 s |

- The certificate's real work at n = 5×10⁴ was GEMM 23 s + solves 15 s; it
  took 90 s because of per-chunk allocations (≈ 39 GB churn). Preallocated
  per-thread buffers + lower-half GEMM: 90 → 25 s.
- At scale the time is dominated by O(n²)-type passes (covariance, band
  screening ≈ n solves per round, certificate ≈ n solves + GEMM) on 2D and
  SuiteSparse patterns, and by the tight MDMC solve on fill-heavy patterns
  (3D grid: 227 s warm; CG iterations on a 14M-nonzero factor — the
  diagonal preconditioner does not give ZFS's O(1) CG iterations here).
- Adding entries outside the embedding under the old ordering can create
  millions of fill entries on 3D patterns (real fill, not a bug).
- Screening the band only in the tight stage: ~10% faster on 2D grids, adds a
  round; mixed on others.

## Finding 11: on fill-heavy patterns the bottleneck is kernel throughput, not iterations

Per-round Newton / CG iteration counts (shared node, 16 threads):

| problem | nnz(L) | round | Newton | CG | MDMC time |
|---|---|---|---|---|---|
| grid3-37 (n=50,653) | 13.9M | 1 cold loose | 5 | 6 | 54 s |
| | | 2, 3 transfer loose | 1, 1 | 1, 2 | 19, 26 s |
| | | 4 warm tight | 4 | 27 | 211 s |
| cluster-50k (n=50,000) | 19.3M | 1 cold loose | 4 | 5 | 231 s |
| | | 2 transfer loose | 1 | 2 | 74 s |
| | | 3 warm tight | 3 | 17 | 358 s |

Iteration counts are small (consistent with ZFS's O(1) CG claim); each
multifrontal pass (factorization, selected inverse, Hessian-vector product)
costs ~2.5–15 s. The CPU multifrontal kernels' throughput is the limit —
the GPU target (large dense fronts), and a CPU target (tree-level
parallelism; comparison with CHOLMOD-class supernodal throughput pending).

Updated: grid3-37 polished 457 s (SQUIC 1272 s); cluster-50k 833 s (SQUIC 900 s).

## Finding 12: two solvers, box-constrained dual, and the paired head-to-head (2026-12-03)

Decision: ship two solvers, certification off.
1. **Sojoudi (plain)**: thresholding + MDMC on the thresholded pattern G
   (signs pinned). Exact under the Fattahi–Sojoudi conditions (e.g. trees).
2. **Box**: graphical lasso restricted to the chordal embedding G̃ of G, as a
   box-constrained dual (|Wᵢⱼ − Sᵢⱼ| ≤ λ on G̃, Wᵢᵢ = Sᵢᵢ + λ), solved by one
   projected Newton-CG (`bench/boxsolve.jl`). Exact iff the true support lies
   in G̃; contains Sojoudi as a special case (nested exactness conditions).
   Start: thresholded point, else the box center S + λI (always feasible).
   Stress suite: 750/750 converge, 654/750 exactly optimal without extension.

Kernel/CPU work:
- CliqueTrees `Relaxed()` supernodes (user's branch, cherry-picked onto
  `gpu-glasso`): factorization within 1.34× of CHOLMOD on all large
  estimates (was up to 25× slower with maximal supernodes); faster than
  CHOLMOD on the low-fill ones. Used for the solves; the certificate's
  multi-RHS solves are faster on maximal supernodes.
- Per Newton step the box solve is ~70–88% Hessian products (`fisher`, 4.6×
  a Cholesky); inverse-fisher preconditioner (exact on the full pattern)
  halves CG iterations, breaks even; kept as an option (`precond`).
- Threshold scan 3.61 s → 0.56 s (typed per-thread buffers); box setup via
  one GEMM per front (10.7 s → 0.2 s at n = 22,500).

Head-to-head (16 threads, all solvers back to back on the same node; busy
nodes so absolute times are inflated; gap = relative objective gap to the
certified optimum):

| problem | n | box | SQUIC 1e-3 | speedup | box gap | SQUIC gap |
|---|---|---|---|---|---|---|
| chain | 10,000 | 1.3 s | 1.9 s | 1.5× | 0 | 1.6e-7 |
| grid2 | 10,000 | 3.3 s | 49.4 s | 15× | 1.0e-9 | 1.3e-5 |
| cryg10000 | 10,000 | 3.4 s | 53.7 s | 16× | 4.3e-9 | 1.2e-5 |
| ffr7 | 3,918 | 4.7 s | 101.6 s | 22× | 9.6e-8 | 4.5e-5 |
| epb1 | 14,734 | 12.3 s | 594.3 s | 48× | 2.0e-5 | 2.6e-6 |
| grid3 | 10,648 | 5.8 s | 170.3 s | 29× | 1.8e-8 | 1.1e-6 |
| cluster | 10,000 | 5.4 s | 203.4 s | 38× | 1.7e-8 | 3.4e-7 |
| grid2-224 | 50,176 | 18.7 s | 209.8 s | 11× | 2.8e-9 | 1.1e-5 |
| grid2-316 | 99,856 | 72.3 s | 804.1 s | 11× | 2.1e-9 | 1.0e-5 |
| juba40k | 40,337 | 25.3 s | 210.4 s | 8.3× | 2.6e-9 | 1.7e-5 |
| hcircuit | 105,676 | 286.0 s | 1410.5 s | 4.9× | 2.0e-9 | 8.3e-6 |
| cluster-50k | 50,000 | 346.0 s | 2021.7 s | 5.8× | 4.0e-9 | 2.1e-7 |
| grid3-37 | 50,653 | 407.5 s | 6020.5 s | 15× | 1.0e-8 | 8.8e-7 |
| bayer01 | 57,735 | 728.8 s | 3808.0 s | 5.2× | 1.5e-10 | 2.8e-7 |

- Box beats default SQUIC on all 14 (1.5–48×), more accurate on all checked
  except epb1 (most entries outside G̃: 79).
- Sampled KKT (32 columns) is NOT a reliable accuracy measure for uncertified
  box (misses the few off-pattern violations); use objective gaps.
- These runs predate the threshold-scan and setup speedups.
