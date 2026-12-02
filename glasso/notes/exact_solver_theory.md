# Thresholding + MDMC with sign correction: theory, prior art, and a provably convergent variant

Status: 2026-12-02. This report builds on `notes/findings.md`. Each claim is tagged:

- **[proved]**: there is a proof here (full or a careful sketch).
- **[cited]**: from the literature, verified against the paper or abstract unless marked *unverified*.
- **[empirical]**: from the small dense experiments described in §8.
- **[conjecture]**: not proved.

Notation:

- f(X) = tr(SX) − logdet X + λ Σᵢⱼ|Xᵢⱼ|, with the diagonal penalized. X* is the minimizer, W* = X*⁻¹, G* = supp_off(X*), σ* = sign(X*) on G*.
- A **working set** is (G, σ): an off-diagonal pattern G and signs σ ∈ {±1}^G.
- C_σ = S + λσ on G, with Sᵢᵢ + λ on the diagonal.
- MDMC(G, σ) means: minimize f_σ(X) := tr(C_σ X) − logdet X over X ∈ S_G := {X : Xᵢⱼ = 0 for off-diagonal (i, j) ∉ G}. Its solution is X̂, and Ŵ = X̂⁻¹.
- The orthant face is O(G, σ) = {X ∈ S_G : σᵢⱼXᵢⱼ ≥ 0}.
- A **violator** of a point X is a pair (i, j) with Xᵢⱼ = 0 and |Sᵢⱼ − (X⁻¹)ᵢⱼ| > λ. Its residual is r = |S − W|ᵢⱼ − λ.

---

## 0. Summary

1. **What the loop is.** It is a primal–dual active-set (PDAS) method on the dual problem
   max logdet W s.t. |W − S|∞ ≤ λ,
   and each equality-constrained subproblem is solved exactly; that subproblem is the MDMC.
   - The working set says which box constraints are active (G) and on which side (σ).
   - The primal X̂ supplies the Lagrange multipliers.
   - "Drop" is the textbook rule: release a constraint whose multiplier has the wrong sign.
   - "Add" is the textbook rule: activate a violated constraint.
   - "Flip" moves the constraint to the opposite bound, 2λ away. I prove below that this 2-cycles whenever the correct value is Xᵢⱼ = 0.
2. **Prior art.** Nothing I or a literature search found iterates thresholding + MDMC to the exact GL solution. The Fattahi–Sojoudi–Zhang papers, including the IEEE Access 2019 journal version, have no correction step. The *idea* of an exact sign- and support-correcting active-set method is old:
   - for the lasso: Osborne–Presnell–Turlach 2000; feature-sign search, Lee et al. 2006;
   - for ℓ1 in general: the block active-set and corrected BAS methods of Byrd–Chin–Nocedal–Oztoprak 2016, and OBN, Olsen et al. 2012.
   The new parts are listed in §2: the log-det/MDMC instance, the exact face solve on chordal embeddings, the completion-feasibility analysis, the certificate, and the local initial guess.
3. **Convergence.**
   - The plain loop (PDAS) has **no global guarantee**. PDAS / Newton-min can cycle without an M-matrix structure [cited: Ben Gharbia–Gilbert 2012; Byrd et al. 2016 observe cycling for BAS].
   - In about 4,300 small dense instances, drop-then-add **never cycled**. Its only failure was an infeasible round-1 MDMC in 25 extreme instances (N ≪ n) [empirical].
   - I give a monotone variant (Algorithm F, §3.4) that **provably terminates finitely at the exact optimum** (exact arithmetic, exact MDMC). It also never needs a feasible MDMC.
   - I give a hybrid (§3.5): plain PDAS plus a monotone acceptance test, with fallback to F. It is also provably finitely terminating. On the ZFS-type test problems the fallback never fired [empirical].
4. **Feasibility of additions.** I give a cheap **sufficient** condition, proved in §3.3. If Ŵ agrees with C_σ on G and Δ is the change that pins the added entries, then
   ‖Δ X̂‖∞ < 1 (induced ∞-norm) ⇒ the new C_σ has a PD completion, namely Ŵ + Δ.
   - It costs one sparse product.
   - On all ZFS-type instances it accepted every addition.
   - It is too conservative when N ≪ n.
   - Starting from the diagonal, it reduces to a scaled diagonal dominance of the soft-thresholded matrix (the Fattahi–Sojoudi Condition 1-i regime).
5. **Why about 3 rounds.** Two lemmas proved in §4:
   - **(Lemma S)** If G ⊇ G* with correct signs on G*, the MDMC solution gives the wrong sign to at least one spurious entry. More precisely, a gap-weighted sum over the spurious entries is negative.
   - **(Lemma M)** If G ⊆ G* with correct signs, at least one missing entry is a violator, and it gets the *correct* sign.
   Empirically, thresholding gets the signs on G* right and over-includes. Round 1 then drops 857 of 863 spurious entries and only 2 of 2,887 true ones [empirical].
6. **Screening.**
   - Any exact method must look at every Sᵢⱼ (adversary argument), so an O(n²) pass over S is unavoidable once.
   - A *second* pass, which is what the current certificate costs, is avoidable. A Demko–Moss–Smith decay bound |Wᵢⱼ| ≤ C q^{d_G(i,j)} makes it **sound** to check only the |S| band plus pairs within graph distance d₀ (§5).
   - Gap-safe screening does not cover log-det [cited].
7. **Better initial guess.**
   - The rule: for each thresholded edge, solve the tiny MDMC on {i, j} ∪ (common neighbours) and drop the edge if its local sign is wrong. This is the short-cycle correction to Fattahi–Sojoudi's acyclic sign-consistency.
   - It predicts the round-1 wrong signs with precision 857/860 and recall 857/859.
   - It reduces mean rounds from 2.22 to 1.31 on n = 64 ZFS instances [empirical, small scale].

---

## 1. Basic facts (all [proved])

**F1 (minorant).** On S_G, |x| ≥ σx gives f ≥ f_σ, with equality on O(G, σ). Hence:

- min_{S_G} f ≥ f_σ(X̂).
- If X̂ is weakly sign-consistent (σX̂ ≥ 0 on G, zeros allowed), then X̂ is the unique minimizer of f over S_G. This is the *restricted GL* (RGL) optimum on G, written X_G.

**F2 (fixed point ⇒ optimum).** Suppose X̂ is sign-consistent and has no violators. Then:

- KKT holds on G: Ŵ = C_σ there, and sign X̂ = σ wherever X̂ ≠ 0.
- KKT holds off G: |S − Ŵ| ≤ λ.
- The diagonal holds: Ŵᵢᵢ = Sᵢᵢ + λ.

So X̂ = X*. Conversely, (G*, σ*) is a fixed point.

**F3 (MDMC value).** tr(C_σX̂) = tr(ŴX̂) = n, so f_σ(X̂) = n + logdet Ŵ. MDMC is bounded below iff the partial matrix C_σ on G has a PD completion.

**F4 (dual view).**
- The GL dual is max_W logdet W + n s.t. |Wᵢⱼ − Sᵢⱼ| ≤ λ for all i, j.
- The diagonal upper bound is always active, because Xᵢᵢ > 0.
- MDMC(G, σ) is this dual with the constraints in G held *active at side σ* (equalities) and all others dropped.
- X̂ᵢⱼ is the multiplier of the active constraint (i, j); KKT requires sign X̂ᵢⱼ = σᵢⱼ.

So the loop is exactly the PDAS / Newton-min working-set update [cited: Hintermüller–Ito–Kunisch 2002]:

- active and multiplier of the wrong sign → inactive;
- inactive and violated → active at the violated side;

with the equality-constrained subproblem solved exactly rather than linearized. For a bilateral box with PDAS parameter c, an active index with multiplier μ moves to the *opposite* bound iff μ < −2cλ. "Drop" is the limit c → ∞; "flip" corresponds to small c.

**F5 (finite state space).** X̂ depends only on (G, σ). The plain loop is therefore a map on the finite set of working sets. It either reaches a fixed point (= X*, by F2), cycles, or hits an infeasible MDMC.

**F6 (drops preserve feasibility).** Removing constraints from a completable partial matrix keeps it completable. (G*, σ*) is feasible (W* is a completion), and so is every (G, σ) whose dual face {W ≻ 0 : W_G = C_σ, |W − S| ≤ λ elsewhere} is nonempty.

---

## 2. Prior art: what is known and what is new

Sources were checked by a literature sub-search; *unverified* marks anything not seen in the paper or abstract.

| Work | Relation to our loop |
|---|---|
| Fattahi & Sojoudi, JMLR 20 (2019); Sojoudi, JMLR 17 (2016) | Sufficient conditions (inverse- and sign-consistency, gap, Thm 12) under which thresholding + MDMC *is* GL. Closed form on acyclic graphs (Thm 18/19). Approximation error decays with girth (Thm 26). **No iterative correction.** |
| Zhang, Fattahi, Sojoudi, ICML 2018; Fattahi, Zhang, Sojoudi, IEEE Access 2019 (full text checked) | Newton-CG MDMC, O(n log 1/ε). Recovery is checked by objective agreement with QUIC only. **No sign/support correction and no fallback when sign-consistency fails.** |
| Fattahi, Zhang, Sojoudi, arXiv 1711.09131 (chordal) | Recursive closed form on chordal patterns. No correction. |
| Olsen, Oztoprak, Nocedal, Rennie, NIPS 2012 (OBN) | Face = signs of X, plus −sign(gradient) on violating zeros (the same free set as ours). Newton/CG step on the face, projection onto the orthant (= our "drop"), backtracking. **No convergence theorem** ("subject of a future study"). Our loop is OBN with the face problem solved exactly (MDMC) and a full step. |
| Byrd, Chin, Nocedal, Oztoprak, Math. Prog. 159 (2016) | Block active-set (BAS) = semismooth Newton = PDAS for ℓ1. They state BAS can cycle without an M-matrix and observe cycling in practice. **Corrected BAS** (reinsert wrong-sign variables, recompute) is a descent method that may still cycle. The noncycling variant (Júdice–Pires) changes one index per iteration after t_max non-improving iterations. Quadratic problems only. |
| Andrew & Gao, ICML 2007 (OWL-QN); Gong & Ye, ICML 2015 | Orthant projection plus line search. Gong & Ye show the original OWL-QN convergence proof is flawed and give a corrected variant. |
| Hsieh, Sustik, Dhillon, Ravikumar, JMLR 15 (2014) (QUIC) | Free set = {Xᵢⱼ ≠ 0} ∪ {\|∇g\| > λ}, the same as our G after "add". Lemma 5: under strict complementarity the zero pattern is eventually fixed (finite identification). Globally convergent via Armijo. |
| Lee, Battle, Raina, Ng, NIPS 2006 (feature-sign search) | Lasso: sign-fixed QP solved exactly, discrete line search over sign changes, drop zeros, add **one** most-violating variable. **Finite convergence** (Thm 3.3) by strict descent and no repeated (set, sign) pair. Algorithm F below is its log-det analogue, extended to multiple additions. |
| Osborne, Presnell, Turlach, IMA JNA 20 and JCGS 9 (2000) | Lasso active set / homotopy with a sign vector: step to the first zero crossing, then flip or delete, add the single most-violated index. Finite termination. |
| Hintermüller, Ito, Kunisch, SIOPT 13 (2002); Ben Gharbia & Gilbert, Math. Prog. 134 (2012) | PDAS = semismooth Newton: local superlinear convergence; global convergence for M-matrices (*the global part was verified via secondary slides only*). Newton-min can **cycle** for P-matrices of order ≥ 3. |
| Griesse & Lorenz 2008; Fan, Jiao, Lu 2014; Li, Sun, Toh 2018 (SSNAL); Wang, Sun, Toh 2010; Yang, Sun, Toh 2013 | Semismooth Newton / PDAS for ℓ1 and log-det (proximal point + SSN-CG for log-det). None uses an exact MDMC face solve on a chordal embedding. |
| Dahl, Vandenberghe, Roychowdhury 2008 | MDMC on non-chordal patterns via chordal embedding (our inner solver's ancestor). No pattern update. |
| Mazumder & Hastie JMLR 2012; Witten, Friedman, Simon 2011; Banerjee, El Ghaoui, d'Aspremont 2008 | Exact (safe) screening: the connected components of {\|S\| > λ} equal those of X*; isolated-node rule. Coarse. |
| Lauritzen, Uhler, Zwiernik, Ann. Stat. 2019 | Sign-constrained (M-matrix) max-det: the closest published "orthant MDMC". |
| Bollhöfer et al., SISC 41 (2019) (SQUIC) | Our baseline. |

**What appears new (to the best of this search):**

1. The observation that GL restricted to a signed pattern is exactly an MDMC with data S + λσ. Iterating it with drop/add turns the Fattahi–Sojoudi–Zhang heuristic into an exact solver, i.e. an active-set method whose face solves are MDMCs on chordal embeddings.
2. The completion-feasibility analysis of additions (§3.3), including the certified-add bound.
3. Lemmas S and M (§4), which tie FS sign-consistency to the active-set dynamics.
4. The monotone and hybrid variants with finite-termination proofs for the log-det case (§3.4–3.5). These are straightforward adaptations of feature-sign / Osborne et al. arguments, so the novelty claim should be "adapted and proved for log-det/MDMC", not "new technique".
5. The certificate and its single-pass version (§5).
6. The local short-cycle initial guess (§6).

Do not claim the active-set idea, PDAS, or the orthant projection as new.

---

## 3. Convergence theory

### 3.1 The plain loop

By F5, the plain loop is a finite discrete dynamical system whose only fixed point is X*. Finite termination is equivalent to the absence of cycles (and of infeasible states).

- I could not prove the absence of cycles. Because the loop is PDAS, and PDAS can cycle without M-matrix structure (Ben Gharbia–Gilbert), I do not expect a general proof. The relevant Hessian X̂ ⊗ X̂ of the dual is generally not an M-matrix.
- [conjecture] Under MTP2 / attractive models (X* an M-matrix), an HIK-style monotonicity argument may give global convergence. Not attempted.
- [empirical] No cycle was found in 3,000 random instances with n ≤ 9, 600 hard instances with n = 10–22 and N down to n/3, or about 200 ZFS-type instances with n = 49–64. Flip cycled or went infeasible in most hard instances.
- Plain-loop iterates do **not** decrease f monotonically. f(X̂_k) increased between rounds in 22 of 3,000 easy instances. On hard instances the projection P(X̂) (wrong signs zeroed) was not PD in 367 of 600 [empirical].

### 3.2 Why drop is right and flip cycles [proved]

Single entry e; all other constraints fixed and feasible. Let

ψ(v) = min_{X ∈ S_G} tr(C(v)X) − logdet X,

where C(v) is C_σ with entry e set to v.

- ψ is concave: it is a minimum of affine functions of v.
- Where finite, ψ is differentiable with ψ'(v) = 2X̂(v)_e (envelope theorem).
- ψ is strictly concave, because X̂ is unique and depends injectively on v.

So X̂_e(v) is strictly decreasing in v, and it vanishes exactly at v° = W°_e: the value of the max-det completion with e left free.

- Pin at the upper bound b₊ = S_e + λ (σ = +1). Correct sign requires X̂_e > 0, i.e. b₊ < v°, i.e. v° − S_e > λ.
- Pin at b₋ = S_e − λ. Correct sign requires v° − S_e < −λ.

If |v° − S_e| ≤ λ (KKT says Xₑ should be 0), both pins give the wrong sign. Flip then alternates b₊ ↔ b₋ forever: a 2-cycle, matching what we observe. Drop frees e, so Ŵ_e = v° lies inside the box and e is never re-added, since it is not a violator.

In dual language, a negative multiplier says the constraint is not binding. It says nothing about the *opposite* constraint, which is 2λ away. The same holds for the lasso: Osborne et al. flip only when the flipped sign still gives a compatible descent direction, and otherwise delete.

### 3.3 Feasibility of additions

**(a) The problem.** Adding pins Wₑ at bₑ = Sₑ + λσₑ, which lies strictly between Sₑ and the current Ŵₑ. The new partial matrix may have no PD completion.

- This happens only after additions (F6).
- It also happens in round 1 when the thresholded matrix itself is not completable. That is a failure of Fattahi–Sojoudi Condition 1-i, seen in 25 of 600 hard instances; halving cannot fix it, because there are no previous additions to back off.

**(b) Certified additions [proved].** Let Ŵ ≻ 0 agree with C_σ on G (true for any MDMC output, and after any drops). For a candidate set A of violators, let Δ be symmetric, supported on A, with Δₑ = bₑ − Ŵₑ, so |Δₑ| = rₑ. Then Ŵ + Δ agrees with the new data on (G \ drops) ∪ A, and

Ŵ + Δ ≻ 0 ⇔ I + X̂^{1/2} Δ X̂^{1/2} ≻ 0 ⇐ ρ(ΔX̂) < 1 ⇐ ‖ΔX̂‖∞ = maxᵢ Σₖ |(ΔX̂)ᵢₖ| < 1.

So the new MDMC is feasible, and Ŵ + Δ (restricted to the new chordal embedding) is a valid warm start.

- **Cost:** a sparse product of Δ (on A) with X̂ (on G).
- **Single entry:** since X̂ₑ = 0, the exact condition is rₑ √(X̂ᵢᵢX̂ⱼⱼ) < 1.
- **Greedy selection:** add violators in decreasing r while the bound holds. This replaces "halving" with a certified rule.
- **Round 1 from the diagonal start** X₀ = diag(1/(Sᵢᵢ + λ)). The violators of X₀ are exactly the thresholded pairs. The certificate becomes maxᵢ Σⱼ |Rᵢⱼ| / (Sⱼⱼ + λ) < 1, where R is the soft-thresholded off-diagonal part. This is a scaled diagonal dominance of soft-thresholded S + λI, the same regime in which FS Condition 1-i holds automatically.
- A single thresholded pair always passes, since |Sᵢⱼ| − λ < √((Sᵢᵢ+λ)(Sⱼⱼ+λ)).
- [empirical] On all ZFS-type instances (N = 80…5000) the certificate accepted *every* addition, including round 1, and the rounds were identical to the plain loop. On extreme instances (N ≤ n/2, small λ) it often certified nothing, even for the top violator. It is sufficient, not necessary, because the MDMC may also move the other free entries of W.

**(c) Removing the feasibility issue entirely [proved].** Infeasibility is an artifact of asking for the *unconstrained* face minimizer of the minorant f_σ.

- If f_σ is unbounded below on S_G, the face problem's iterates (e.g. damped Newton from a PD start) have f_σ → −∞.
- They must leave the closed orthant O(G, σ), because f = f_σ there and f is bounded below (coercive, since the diagonal is penalized).
- Any PD point X̃ ∈ S_G with f_σ(X̃) < f_σ(X₀) gives a strict decrease of f at the first orthant crossing of the segment [X₀, X̃], by convexity of f_σ (§3.4).

So a solver that, on divergence, returns its last iterate outside the orthant needs no halving at all. This needs an interface change in `complete!`: return the last iterate instead of throwing `PosDefException`.

**(d) Principled alternative to halving, without solver changes:** certified greedy subset (b); if it is empty, add the top violator alone; if that is infeasible, use (c) or fall back to Algorithm F.

### 3.4 A monotone, finitely terminating variant (Algorithm F) [proved]

This is the log-det analogue of feature-sign search, extended to multiple additions.

```
input: X ≻ 0 in an orthant face (e.g. X₀ = diag(1/(Sᵢᵢ+λ)))
loop
  # Step A (drop phase): reach the RGL optimum on the current support
  repeat
     Z = supp(X), σ = sign(X) on Z
     X̃ = MDMC(Z, σ)   (or an improving point outside the orthant if MDMC is unbounded, §3.3c)
     t_c = sup{t ≤ 1 : X + t(X̃ − X) ∈ O(Z, σ)}             # first sign crossing
     X ← X + t_c(X̃ − X), with crossing entries set exactly to 0
  until t_c = 1 and X̃ is sign-consistent          # now X = X_Z, the RGL optimum on Z
  # Step B (add phase)
  V = violators of X;  if V = ∅: return X (optimal by F2)
  A ⊆ V (certified, §3.3b; ≥ 1 element), σₑ = sign(Wₑ − Sₑ)
  X̃ = MDMC(Z ∪ A, σ)  (or an improving point, §3.3c)
  D = X̃ − X;  set Dₑ = 0 for e ∈ A with σₑDₑ < 0          # wrong-direction additions
  t_c = first crossing of X + tD (on Z);  t* ∈ (0, t_c] by backtracking on f
  X ← X + t*D   (zero any entry that hits 0 when t* = t_c)
end
```

**Theorem F.** In exact arithmetic with exact MDMC (or improving-point) oracles, Algorithm F strictly decreases f at every step and terminates after finitely many steps at X*.

*Proof.*

1. **Step A decreases f.** X lies in the closed orthant; X̃ ≠ X unless X is already the face optimum. φ(t) = f_σ(X + t(X̃ − X)) is strictly convex with φ(1) < φ(0) (in the improving-point case φ(1) < φ(0) by construction). So φ(t) < φ(0) for t ∈ (0, 1]. On [0, t_c] the path stays in the orthant, where f = f_σ, so f(X⁺) < f(X). t_c > 0 because every entry of Z is nonzero.
2. **Step A terminates.** Each iteration with t_c < 1 zeroes at least one entry and adds none, so there are at most |Z| iterations. In the unbounded case the improving points eventually leave the orthant (§3.3c), so t_c < 1 there. Step A ends at a weakly sign-consistent face minimizer, which by F1 is X_Z, the RGL optimum on Z.
3. **Step B is a descent direction.** X = X_Z is stationary for f_σ on Z, so ∇f_σ(X) vanishes on Z and ⟨∇f_σ(X), D⟩ = Σ_{e∈A} ∇f_σ,e Dₑ. For e ∈ A, ∇f_σ,e = (S − W)ₑ + λσₑ = −σₑrₑ.
   - Convexity gives ⟨∇f_σ(X), X̃ − X⟩ ≤ f_σ(X̃) − f_σ(X) < 0.
   - Wrong-direction entries contribute +rₑ|Dₑ| > 0, so zeroing them keeps ⟨∇f_σ, D⟩ < 0 and leaves at least one right-direction entry with Dₑ ≠ 0.
   - For small t, X + tD stays in the orthant (right-direction additions, and no crossing on Z), so f = f_σ there and the directional derivative of f is negative.
   - Backtracking gives t* > 0 with f decreased.
4. **Finiteness.** Every completed Step A ends at a point of the finite set Ω = {X_Z : Z ⊆ pairs}. f strictly decreases throughout, so each point of Ω is visited at most once. There are finitely many Step A iterations between visits.
5. **Feasibility.** Every Step-A MDMC after Step B uses a subset of Step B's working set, so it is feasible by F6. Infeasibility is in any case handled by the improving-point oracle. ∎

**Remarks.**

- The bound on the number of steps is exponential, like the simplex method and every finite active-set method. No polynomial bound is claimed.
- F drops only the *first-crossing* entries per MDMC. On n ≈ 10⁴ problems with about 2,000 round-1 drops, it could need far more MDMC solves than the plain loop. So F is a **fallback**, not the main iteration.
- [empirical] From the diagonal start on n = 49 ZFS instances, F needed 3–6 MDMC solves. On hard instances it needed 36–251.
- In floating point, "exactly zero" and "sign-consistent" need tolerances. The theorem is about exact arithmetic; in practice tiny entries should be treated as crossings (an ε-active set, as in Bertsekas' projected Newton). A naive projected-backtracking variant without this stalled frequently in my tests ("jamming").

### 3.5 Hybrid: plain PDAS with a monotone acceptance test [proved]

```
X_b = diag(1/(Sᵢᵢ+λ));  (G, σ) = thresholding guess (or §6 guess)
loop
   X̂ = MDMC(G, σ); if infeasible → goto FALLBACK
   P = X̂ with wrong-sign entries zeroed (= projection onto O(G \ drops, σ))
   if P not PD or f(P) ≥ f(X_b) → goto FALLBACK
   X_b = P
   if no wrong signs and no violators: return X̂          # = X* by F2
   (G, σ) ← drop wrong signs, add (certified) violators   # the plain PDAS update
FALLBACK: return Algorithm F started at X_b
```

**Theorem H.** The hybrid terminates finitely at X*.

*Proof.* P depends only on (G, σ). Accepted rounds have strictly decreasing f(P), so no working set repeats among them, and there are finitely many accepted rounds. Either the loop exits at a fixed point (= X*) or it falls back to F from an orthant point, and F terminates by Theorem F. ∎

**Costs and observations.**

- The test costs one numeric Cholesky of P on the existing symbolic factorization, plus logdet: small next to an MDMC.
- [empirical] On the ZFS-type instances, f(P) was monotone and P was PD in every round, so the hybrid equals the plain loop.
- On the hard instances the fallback fired often (mostly P not PD) and F always finished.
- If P not being PD is common at scale, a softer test is to accept when f at the *first-crossing point* of [X_b, X̂] decreases (always true). This loses the "P ∈ finite set" argument unless one then enters F's Step A.

### 3.6 Can intermediate iterates be guaranteed to decrease f?

- **Plain loop:** no. Counterexamples are observed (§3.1), and P(X̂) need not be PD.
- **Algorithm F:** yes, strictly, at every step (Theorem F).
- **Hybrid:** yes for accepted iterates, by construction.
- f_σ(X̂) = n + logdet Ŵ is *not* a lower bound on f* in general. It is a lower bound on the RGL value on G only (F1). A valid global lower bound needs a box-feasible W, which is dense; see §5 on gaps.

---

## 4. Why about 3 rounds

**Lemma S (spurious entries are detected) [proved].** Assume:

- G ⊇ G*, σ = σ* on G*, and E = G \ G* ≠ ∅;
- C_σ has a PD completion;
- strict complementarity (SC): gₑ := λ − σₑ(W*ₑ − Sₑ) > 0 for e ∈ E. Under SC, gₑ ∈ (0, 2λ).

Then Σ_{e∈E} σₑ gₑ X̂ₑ < 0. In particular, at least one spurious entry has the wrong sign and is dropped.

*Proof.* Let ψ(v) = min_{X∈S_G} tr(C(v)X) − logdet X, where C(v) equals C_σ on G* ∪ diag and v on E.

- ψ is concave, and ∇ψ(v) = 2X̂(v)_E where finite.
- At v* = W*_E the minimizer is X*: X* ∈ S_{G*} ⊆ S_G, the gradient vanishes on G* by KKT and on E by construction. So ∇ψ(v*) = 0.
- At b = C_σ|_E, the domain segment [v*, b] is finite by convexity of the completable set.
- Monotonicity of the gradient of a concave function gives ⟨X̂_E, b − v*⟩ ≤ 0, and bₑ − W*ₑ = σₑgₑ.
- Equality would force X̂(b) = X*, hence Ŵ_E = W*_E ≠ b. That contradicts SC. ∎

**Lemma M (missing entries are detected with the right sign) [proved].** Assume G ⊆ G*, σ = σ* on G, M = G* \ G ≠ ∅, and X̂ ≠ X*. Then Σ_{e∈M} |X*ₑ| (λ − σ*ₑ(Ŵₑ − Sₑ)) < 0. So some e ∈ M is a violator, and its add-sign sign(Ŵₑ − Sₑ) equals σ*ₑ.

*Proof.* f_{σ*} is strictly convex on S_{G*} and minimized at X*, so ⟨∇f_{σ*}(X̂), X* − X̂⟩ < 0.

- On G the gradient is C_σ − Ŵ = 0.
- On M it is Sₑ − Ŵₑ + λσ*ₑ, and (X* − X̂)ₑ = X*ₑ = σ*ₑ|X*ₑ|.
- Rearranging gives the claim. ∎

**Local identification [proved, essentially QUIC Lemma 5 / PDAS theory].** Under SC, if an MDMC output satisfies ‖X̂ − X*‖_max < min_{G*}|X*| and ‖Ŵ − W*‖_max < min_e gₑ, then (G, σ) = (G*, σ*). The loop is then already at the optimum and the next round only confirms.

Lemmas S and M are the global, non-asymptotic content: in the two "nested" regimes the update always moves toward G* (at least one correct change per round).

**The empirical regime is the nested one [empirical].** On 32 ZFS instances (n = 64, grid and random patterns, N = 1000 and 5000):

- the thresholding signs on G₀ ∩ G* were **always** correct (0 wrong-sign true entries);
- G₀ ⊇ G* up to 3 missing entries in total;
- round 1 dropped 857 of 863 spurious entries and 2 of 2,887 true entries.

So round 1 almost lands on G*, round 2 fixes the handful left (Lemma M or S again), and round 3 is the confirming solve. This matches the 2 / 4, 5 / 3, 19 / 8 patterns in findings.md.

**Connection to Fattahi–Sojoudi.**
- Lemma 16 (acyclic ⇒ sign-consistent) is the special case E = ∅ on trees.
- Theorem 26 (error ∝ ‖Σ̃_res‖^{c(G)}, where c(G) is the girth) explains *where* sign errors arise: on short cycles of G₀. These are typically triangles formed by a spurious distance-2 pair and two true edges (§6).
- Their sufficient conditions say when round 1 is already exact. Lemmas S and M say what happens when it is not.

**[conjecture]** If the thresholding guess satisfies G₀ ⊇ G* with correct signs, the plain loop reaches G* in at most a few rounds, and drops only spurious entries, whenever all spurious entries are "explained" by short paths (FS-type smallness of ‖Σ̃_res‖). Lemma S gives at least one per round. A proof that *all* are dropped at once needs a perturbation bound on the multipliers X̂_E: they are roughly −H_EE⁻¹ σ∘g, where H is the dual Hessian on E. Its off-diagonal coupling must be dominated by its diagonal, an M-matrix-like condition. Not proved.

---

## 5. A sound and cheap add-step / certificate

**Lower bound [proved].** Any algorithm that outputs X* exactly must inspect every off-support Sᵢⱼ (or all the data that determine it). Otherwise an adversary changes an uninspected Sᵢⱼ to W*ᵢⱼ ± 2λ, which makes (i, j) a violator. So one Θ(n²)-entry pass over S (O(n²N) from data) is unavoidable. Our covariance pass already pays it. The question is only whether the *second* pass (the certificate) can be avoided.

**Why |S| alone is unsound.** A violation requires |Sᵢⱼ − Wᵢⱼ| > λ, so it can occur at small |Sᵢⱼ| when |Wᵢⱼ| is large. [empirical] At graph distance 2 in G*, max|Wᵢⱼ|/λ reached 1.5–1.7 on the N = 5000 ZFS instances; |W|/λ ≈ 0.3–0.7 as in epb1 is therefore unsurprising.

**Decay bound [cited idea: Demko–Moss–Smith, Math. Comp. 1984; Benzi's localization surveys; constants as commonly quoted, re-derived below; check before publication].** Let A = X̂ ≻ 0 with spectrum in [a, b], κ = b/a, q = (√κ − 1)/(√κ + 1).

- Polynomials of degree < d(i, j), the geodesic distance in G = supp(X̂), vanish at (i, j). So |(A⁻¹)ᵢⱼ| ≤ min_{deg p < d} ‖A⁻¹ − p(A)‖₂.
- The Chebyshev error for 1/x on [a, b] gives |Wᵢⱼ| ≤ C q^{d(i,j)}, with C = max{1/a, (1+√κ)²/(2b)}.
- Rigorous a and b: take b from Gershgorin. Take a as any shift for which Cholesky of X̂ − aI succeeds; that costs one extra numeric factorization.

**Sound single-pass certificate [proved, given the bound].**

1. Precompute once the band B_δ = {|Sᵢⱼ| > (1 − δ)λ}. We already do this.
2. Choose d₀ with C q^{d₀} ≤ δλ.
3. A pair outside B_δ with d_G(i, j) ≥ d₀ satisfies |S − W| ≤ (1 − δ)λ + δλ = λ, so it is safe.
4. Only two sets need checking:
   - B_δ, at any distance;
   - pairs within distance < d₀, enumerated by BFS: n · (ball size) pairs. Their Sᵢⱼ costs one dot product each, O(N); no GEMM pass.
5. W for these pairs needs solves for the columns involved. That is still up to n solves (n · nnz(L)), the same as the W-part of the current certificate. **The saving is the second O(n²N) GEMM pass.**

[empirical] On n = 64 ZFS instances, κ(X*) ≈ 3–5 and q ≈ 0.28–0.36. The bound held in every case and was 3–7× loose. It falls below 0.25λ at d₀ ≈ 4–6 hops. For ill-conditioned X̂ (q → 1), d₀ grows and the method degrades to the full pass; detect this and fall back.

**Other options.**

- **Neumann/H-matrix bound.** If ρ(|B|) < 1 with B = I − D^{-1/2}X̂D^{-1/2}, then |W| ≤ D^{-1/2}(I − |B|)⁻¹D^{-1/2} entrywise, with tail ≤ (DᵢDⱼ)^{-1/2}‖|B|‖^d/(1 − ‖|B|‖). It was looser in my tests (‖|B|‖∞ ≈ 0.4–0.8).
- **FS Condition 1-iii is the same kind of statement.** β(G, α) bounds exactly the off-pattern completion entries. For acyclic G, β = α² (Lemma 15), a distance-2 product bound. Theorem 26's path-product bounds are the "approximate" analogue. A DMS bound is a rigorous, computable surrogate for β on graphs with cycles.
- **Gap-safe rules** (Ndiaye, Fercoq, Gramfort, Salmon, JMLR 2017) cover lasso, group, multitask and logistic, but not log-det [cited]. They need a box-feasible dual point, which is dense here. Fattahi–Sojoudi also note that safe rules rely on Lipschitz assumptions that log-det violates.
- **Strong rules** (Tibshirani et al. 2012) are unsafe and need KKT checks.
- The **component and isolated-node rules** (Mazumder–Hastie, Witten et al., Banerjee et al.) are safe and cheap, and should be applied first, but they say nothing within a component.

**Recommendation.** Per round, screen cheaply and unsoundly (G̃ plus band). Certify once at the end soundly, either with the current full pass or with the DMS single-pass certificate when d₀ is small. Report both costs.

---

## 6. A better initial guess

**Mechanism.** Spurious thresholded edges are mostly distance-2 pairs (i, j) with a common true neighbour k (a triangle in G₀). On a triangle, MDMC is a full 3 × 3 inverse:

X̂ᵢⱼ ∝ −(Cᵢⱼ − CᵢₖCⱼₖ/Cₖₖ).

The sign is wrong exactly when the *local partial residue* Cᵢⱼ − CᵢₖCⱼₖ/Cₖₖ has the opposite sign to Cᵢⱼ, i.e. the edge is "explained away" by k. This is the short-cycle (girth 3) failure of FS Lemma 16. FS Theorem 26 says the errors concentrate on the shortest cycles.

**Local rule.** For each (i, j) ∈ G₀:

1. Let K = {i, j} ∪ (N(i) ∩ N(j)) in G₀.
2. Solve the tiny MDMC on C_σ[K, K] with pattern G₀[K]; it is a dense inverse when G₀[K] is complete.
3. Predict "wrong sign" if the local X̂ᵢⱼ σᵢⱼ < 0, and drop such edges before round 1.

Each local solve is cheap. The predictions are made from round-0 data, so they are parallel and independent.

[empirical, n = 64, 32 instances]:

- precision 857/860, recall 857/859 for the actual round-1 wrong signs;
- rounds 2.22 → 1.31 on average, with most instances solved by a single MDMC.

This is a heuristic: correctness is still guaranteed by the loop and the certificate. It must be tested at scale (n ≈ 10⁴, 3D grid, epb1), where the clique structure is richer. An obvious extension is to use 4-cycles, i.e. common neighbours at distance 2.

---

## 7. Recommendation

### Algorithm to implement

```
Input S (streamed from Y), λ
0. Covariance pass: band B = {|Sᵢⱼ| > (1−δ)λ}; components (Mazumder–Hastie) → solve each separately.
1. Initial working set: G₀ = {|Sᵢⱼ| > λ}, σ = −sign S; apply the local triangle rule (§6) to remove
   predicted wrong-sign edges. If the diagonal-start certificate (§3.3b) fails for G₀, keep the
   certified greedy subset; the rest will be re-added as violators.
2. Hybrid PDAS loop (§3.5):
     X̂ = MDMC(G, σ) (warm-started from the certified completion Ŵ + Δ restricted to G̃ when possible)
     P = projection; accept iff P ≻ 0 and f(P) < f(X_b)   [one Cholesky]
     drops = wrong signs; adds = violators on G̃ ∪ band (cheap screen),
       pinned via certified greedy subset (§3.3b), else top violator
     if no drops and no adds: run certificate (full pass, or DMS single pass §5);
       if it finds violators: add them and continue; else return
   on rejection, infeasibility, or a repeated (G, σ) hash: FALLBACK
3. FALLBACK: Algorithm F (§3.4) from X_b (monotone, finite).
Output: X, certified KKT residual (max over all pairs) / λ.
```

### What can be claimed in a SISC paper

**Can claim:**

- **(Theorem)** The hybrid algorithm terminates after finitely many MDMC solves at the exact GL minimizer, in exact arithmetic with exact MDMC solves. Every accepted iterate strictly decreases f. The output is certified by an exact KKT check over all n² pairs. (Theorems F and H, F1–F6.)
- **(Proposition)** Characterization of the loop as PDAS on the box-constrained dual; why drop is correct and flip 2-cycles (§3.2).
- **(Lemma)** The certified-add condition ‖ΔX̂‖∞ < 1 and its round-1 diagonal-dominance form.
- **(Lemmas S, M)** Guaranteed progress in the nested regimes, plus local identification under strict complementarity.
- **(Proposition)** The Ω(n²) lower bound for any exact method, and the single-pass sound certificate via a decay bound.
- **(Empirical)** Rounds, fallback frequency, comparison with SQUIC at matched certified KKT tolerance.

**Do not claim:**

- global convergence of the *plain* loop;
- any polynomial bound on the number of rounds;
- that the triangle rule is always right;
- novelty of the active-set, orthant or PDAS ideas.

Cite OBN, BAS/corrected BAS, feature-sign and Osborne et al. as the lineage, and Fattahi–Sojoudi–Zhang for the MDMC reduction.

### Experiments that would best support these claims

1. **Rounds and correction counts** on the full suite, with and without the §6 initial guess. Report drops and adds per round and the spurious/true classification of round-1 drops (supports Lemma S and the 3-round story).
2. **Fallback statistics:** how often the acceptance test rejects, f(P) monotonicity, and P PD, across a λ sweep from very sparse to dense and across N ∈ {n/4, n, 5n}. The small-N regime is where infeasibility and fallback occur.
3. **Cycle search for the plain loop** at moderate n (e.g. 10⁴ random instances, n ≤ 200), to document that cycling is rare, or to exhibit a cycle. An explicit cycle would be a nice, honest result showing that the safeguard is needed.
4. **Certificate soundness and cost:**
   - the full pass vs the DMS single pass (time, and d₀ vs κ);
   - an audit showing the per-round cheap screen misses violators (epb1) that the certificate catches.
5. **Head-to-head with SQUIC and QUIC** at matched *certified* KKT/λ (1e-6, 1e-9), with time breakdown (covariance, MDMC, checks, certificate). Include epb1 and 3D grid as the hard cases.
6. **Infeasibility handling:** certified greedy vs halving vs truncated face solve, on the pathological small-N cases.
7. Optionally, a **warm-start study:** the certified completion Ŵ + Δ as dual initialization when the chordal embedding changes.

---

## 8. Experimental notes (for reproducibility)

The dense prototypes are in the session scratchpad, not the repository:
`/private/tmp/claude-501/-Users-richardsamuelson-Source-git-lasso/5b4d2f36-927e-4561-b4a3-c852c70ff2b2/scratchpad/exp/`

| File | Contents |
|---|---|
| `pdas.jl` | Dense Newton MDMC, plain / flip / halving loop |
| `variants.jl` | Certified adds |
| `hybrid.jl` | Algorithms F and H |
| `zfs.jl` | ZFS-type generator |
| `run1.jl`–`run6.jl`, `decay.jl`, `predict.jl`, `spur.jl` | Experiment drivers |

**Instance families.**
- n ≤ 9 random (3,000 instances).
- n = 10–22 with N ∈ {n/3, n/2, n+1, 2n} and λ at the 30–85% quantile of |S| (600 instances, "hard").
- ZFS-type: 7×7 and 8×8 grids and random degree-4 patterns, N ∈ {80, 200, 1000, 5000}, λ chosen so that #{|S| > λ} = #edges.

**Caveats.**
- All sizes are tiny compared with the target problems.
- Converged KKT/λ was ≈ 1e-6–1e-5 on hard instances because of the dense Newton tolerance, not the method.
- Counts for the larger-scale claims must be redone with the real solver.
