import Mathlib.LinearAlgebra.Lagrange
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.LocalExtr.Rolle

/-!
# T3 (non-identifiability of scale laws) and T3b (minimax extrapolation bound)

* `scale_law_nonidentifiable` (T3): for any finitely many observations at distinct scales,
  any unseen scale `x⋆` and any value `z`, a polynomial of degree at most the number of
  observations fits every observation and predicts `z` at `x⋆`.
* `low_degree_identifiable` (premise necessity): if the law is known to lie in a class with
  fewer parameters than observations (degree `< #s`), the prediction is determined.
* `extrapolation_minimax` (T3b): over the class `|f''| ≤ M`, every predictor that sees the
  values at two scales `a`, `b` errs by at least `(M/4)|(x⋆-a)(x⋆-b)|` on some member.
  Error bars therefore require a curvature prior and grow quadratically with extrapolation
  distance; `extrapolation_unbounded_without_prior` shows they are unbounded without one.
* `extrapolation_minimax_sharp`, `linear_extrapolation_error`, `extrapolation_minimax_exact`:
  the sharp constant is `M/2`, and for `a < b < x⋆` linear extrapolation attains it, so the
  two-point minimax error over `|f''| ≤ M` is exactly `(M/2)(x⋆-a)(x⋆-b)`.
-/

open Polynomial

namespace CognitiveCore

theorem scale_law_nonidentifiable {ι : Type*} [DecidableEq ι] (s : Finset ι) (x y : ι → ℝ)
    (hx : Set.InjOn x s) (xstar : ℝ) (hstar : ∀ i ∈ s, xstar ≠ x i) (z : ℝ) :
    ∃ p : ℝ[X], p.degree ≤ s.card ∧ (∀ i ∈ s, p.eval (x i) = y i) ∧ p.eval xstar = z := by
  set p0 := Lagrange.interpolate s x y
  set N := Lagrange.nodal s x
  have hN : N.eval xstar ≠ 0 := by
    rw [Lagrange.eval_nodal]
    exact Finset.prod_ne_zero_iff.2 fun i hi => sub_ne_zero.2 (hstar i hi)
  set c := (z - p0.eval xstar) / N.eval xstar
  refine ⟨p0 + c • N, ?_, ?_, ?_⟩
  · calc (p0 + c • N).degree ≤ max p0.degree (c • N).degree := degree_add_le _ _
      _ ≤ s.card := by
        refine max_le ?_ ?_
        · exact (Lagrange.degree_interpolate_lt y hx).le
        · exact (degree_smul_le c N).trans (Lagrange.degree_nodal).le
  · intro i hi
    rw [eval_add, eval_smul, Lagrange.eval_interpolate_at_node y hx hi,
      Lagrange.eval_nodal_at_node hi, smul_zero, add_zero]
  · rw [eval_add, eval_smul, smul_eq_mul]
    show eval xstar p0 + (z - eval xstar p0) / eval xstar N * eval xstar N = z
    rw [div_mul_cancel₀ _ hN]
    ring

/-- Premise necessity for T3: a function class with fewer free parameters than observations
(degree `< #s`) makes the extrapolation unique. -/
theorem low_degree_identifiable {ι : Type*} [DecidableEq ι] (s : Finset ι) (x : ι → ℝ)
    (hx : Set.InjOn x s) (p q : ℝ[X]) (hp : p.degree < s.card) (hq : q.degree < s.card)
    (hfit : ∀ i ∈ s, p.eval (x i) = q.eval (x i)) (xstar : ℝ) :
    p.eval xstar = q.eval xstar := by
  rw [Polynomial.eq_of_degrees_lt_of_eval_index_eq s hx hp hq hfit]

/-- Twice-differentiable functions with `|f''| ≤ M` everywhere. -/
def CurvBounded (M : ℝ) (f : ℝ → ℝ) : Prop :=
  ∃ f' f'' : ℝ → ℝ, ∀ x, HasDerivAt f (f' x) x ∧ HasDerivAt f' (f'' x) x ∧ |f'' x| ≤ M

theorem curvBounded_zero {M : ℝ} (hM : 0 ≤ M) : CurvBounded M fun _ => 0 :=
  ⟨fun _ => 0, fun _ => 0, fun x =>
    ⟨hasDerivAt_const x 0, hasDerivAt_const x 0, by simpa using hM⟩⟩

theorem curvBounded_bump {M : ℝ} (hM : 0 ≤ M) (a b : ℝ) :
    CurvBounded M fun x => M / 2 * (x - a) * (x - b) := by
  refine ⟨fun x => M / 2 * (x - b) + M / 2 * (x - a), fun _ => M, fun x => ⟨?_, ?_, ?_⟩⟩
  · have h1 : HasDerivAt (fun x => M / 2 * (x - a)) (M / 2) x := by
      simpa using ((hasDerivAt_id x).sub_const a).const_mul (M / 2)
    have h2 : HasDerivAt (fun x => x - b) 1 x := (hasDerivAt_id x).sub_const b
    convert h1.mul h2 using 1
    ring
  · have h : HasDerivAt (fun y => M / 2 * (y - b) + M / 2 * (y - a)) (M / 2 * 1 + M / 2 * 1) x :=
      (((hasDerivAt_id' x).sub_const b).const_mul (M / 2)).add
        (((hasDerivAt_id' x).sub_const a).const_mul (M / 2))
    have hM2 : M / 2 * 1 + M / 2 * 1 = M := by ring
    rw [hM2] at h
    exact h
  · simp [abs_of_nonneg hM]

theorem extrapolation_minimax (M a b xs : ℝ) (hM : 0 ≤ M) (P : ℝ → ℝ → ℝ) :
    ∃ f : ℝ → ℝ, CurvBounded M f ∧ M / 4 * |(xs - a) * (xs - b)| ≤ |P (f a) (f b) - f xs| := by
  set g : ℝ → ℝ := fun x => M / 2 * (x - a) * (x - b) with hg
  have hga : g a = 0 := by simp [g]
  have hgb : g b = 0 := by simp [g]
  have hgx : |g xs| = M / 2 * |(xs - a) * (xs - b)| := by
    simp only [g]
    rw [mul_assoc, abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ M / 2)]
  have tri : |g xs| ≤ |P 0 0 - 0| + |P 0 0 - g xs| := by
    have := abs_sub_le (0 : ℝ) (P 0 0) (g xs)
    rw [zero_sub, abs_neg, abs_sub_comm 0] at this
    exact this
  by_cases h : M / 4 * |(xs - a) * (xs - b)| ≤ |P 0 0 - 0|
  · exact ⟨fun _ => 0, curvBounded_zero hM, by simpa using h⟩
  · refine ⟨g, curvBounded_bump hM a b, ?_⟩
    rw [hga, hgb]
    rw [not_le] at h
    linarith

/-- Premise necessity for T3b: without a curvature prior, no finite error bar holds. -/
theorem extrapolation_unbounded_without_prior (a b xs : ℝ) (hq : (xs - a) * (xs - b) ≠ 0)
    (P : ℝ → ℝ → ℝ) (B : ℝ) :
    ∃ f : ℝ → ℝ, (∃ M, CurvBounded M f) ∧ B ≤ |P (f a) (f b) - f xs| := by
  have hqpos : 0 < |(xs - a) * (xs - b)| := abs_pos.2 hq
  set M := 4 * |B| / |(xs - a) * (xs - b)|
  have hM : 0 ≤ M := by positivity
  obtain ⟨f, hf, hbound⟩ := extrapolation_minimax M a b xs hM P
  refine ⟨f, ⟨M, hf⟩, ?_⟩
  have : M / 4 * |(xs - a) * (xs - b)| = |B| := by
    simp only [M]
    field_simp
  linarith [le_abs_self B]

theorem curvBounded_neg {M : ℝ} {f : ℝ → ℝ} (hf : CurvBounded M f) : CurvBounded M fun x => -f x := by
  obtain ⟨f', f'', h⟩ := hf
  exact ⟨fun x => -f' x, fun x => -f'' x, fun x =>
    ⟨(h x).1.neg, (h x).2.1.neg, by simpa [abs_neg] using (h x).2.2⟩⟩

/-- Sharp T3b lower bound: `±g` agree at `a` and `b`, so every two-point predictor misses one of
them by `|g x⋆| = (M/2)|(x⋆-a)(x⋆-b)|` (twice the constant of `extrapolation_minimax`). -/
theorem extrapolation_minimax_sharp (M a b xs : ℝ) (hM : 0 ≤ M) (P : ℝ → ℝ → ℝ) :
    ∃ f : ℝ → ℝ, CurvBounded M f ∧ M / 2 * |(xs - a) * (xs - b)| ≤ |P (f a) (f b) - f xs| := by
  set g : ℝ → ℝ := fun x => M / 2 * (x - a) * (x - b) with hg
  have hga : g a = 0 := by simp [g]
  have hgb : g b = 0 := by simp [g]
  have hgx : |g xs| = M / 2 * |(xs - a) * (xs - b)| := by
    simp only [g]
    rw [mul_assoc, abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ M / 2)]
  have tri : 2 * |g xs| ≤ |P 0 0 - g xs| + |P 0 0 - -g xs| := by
    rw [sub_neg_eq_add]
    rcases abs_cases (g xs) with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rw [h1] <;>
      linarith [le_abs_self (P 0 0 - g xs), neg_abs_le (P 0 0 - g xs),
        le_abs_self (P 0 0 + g xs), neg_abs_le (P 0 0 + g xs)]
  by_cases h : M / 2 * |(xs - a) * (xs - b)| ≤ |P 0 0 - g xs|
  · refine ⟨g, curvBounded_bump hM a b, ?_⟩
    rwa [hga, hgb]
  · refine ⟨fun x => -g x, curvBounded_neg (curvBounded_bump hM a b), ?_⟩
    simp only [hga, hgb, neg_zero]
    rw [not_le] at h
    linarith

/-- T3b upper bound (interpolation error via Rolle twice): linear extrapolation from `a < b` to
`x⋆ > b` errs by at most `(M/2)(x⋆-a)(x⋆-b)` on every `f` with `|f''| ≤ M`. -/
theorem linear_extrapolation_error (M a b xs : ℝ) (hab : a < b) (hbx : b < xs) (f : ℝ → ℝ)
    (hf : CurvBounded M f) :
    |f a + (f b - f a) / (b - a) * (xs - a) - f xs| ≤ M / 2 * |(xs - a) * (xs - b)| := by
  obtain ⟨f', f'', hd⟩ := hf
  have hba : b - a ≠ 0 := sub_ne_zero.2 hab.ne'
  have hq : 0 < (xs - a) * (xs - b) := mul_pos (by linarith) (by linarith)
  set s := (f b - f a) / (b - a) with hs
  set K := (f xs - (f a + s * (xs - a))) / ((xs - a) * (xs - b)) with hK
  set φ : ℝ → ℝ := fun t => f t - (f a + s * (t - a)) - K * ((t - a) * (t - b)) with hφdef
  set φ' : ℝ → ℝ := fun t => f' t - s - K * ((t - b) + (t - a)) with hφ'def
  have hφ : ∀ t, HasDerivAt φ (φ' t) t := by
    intro t
    have hL : HasDerivAt (fun y => f a + s * (y - a)) s t := by
      simpa using (((hasDerivAt_id' t).sub_const a).const_mul s).const_add (f a)
    have hQ : HasDerivAt (fun y => (y - a) * (y - b)) ((t - b) + (t - a)) t := by
      convert ((hasDerivAt_id' t).sub_const a).mul ((hasDerivAt_id' t).sub_const b) using 1
      ring
    exact ((hd t).1.sub hL).sub (hQ.const_mul K)
  have hφ' : ∀ t, HasDerivAt φ' (f'' t - 2 * K) t := by
    intro t
    have hQ' : HasDerivAt (fun y => (y - b) + (y - a)) 2 t := by
      convert ((hasDerivAt_id' t).sub_const b).add ((hasDerivAt_id' t).sub_const a) using 1
      norm_num
    convert ((hd t).2.1.sub_const s).sub (hQ'.const_mul K) using 1
    ring
  have hφa : φ a = 0 := by simp [φ]
  have hφb : φ b = 0 := by
    simp only [φ, hs, sub_self, mul_zero, sub_zero]
    field_simp
    ring
  have hφx : φ xs = 0 := by
    simp only [φ]
    rw [hK, div_mul_cancel₀ _ hq.ne']
    ring
  have cont : ∀ {g g' : ℝ → ℝ}, (∀ t, HasDerivAt g (g' t) t) → ∀ u v, ContinuousOn g (Set.Icc u v) :=
    fun hg _ _ => fun t _ => (hg t).continuousAt.continuousWithinAt
  obtain ⟨c₁, hc₁, h₁⟩ := exists_hasDerivAt_eq_zero hab (cont hφ a b) (hφa.trans hφb.symm)
    fun t _ => hφ t
  obtain ⟨c₂, hc₂, h₂⟩ := exists_hasDerivAt_eq_zero hbx (cont hφ b xs) (hφb.trans hφx.symm)
    fun t _ => hφ t
  have hc : c₁ < c₂ := hc₁.2.trans hc₂.1
  obtain ⟨ξ, -, hξ⟩ := exists_hasDerivAt_eq_zero hc (cont hφ' c₁ c₂) (h₁.trans h₂.symm)
    fun t _ => hφ' t
  have hKξ : K = f'' ξ / 2 := by linarith
  have herr : f xs - (f a + s * (xs - a)) = K * ((xs - a) * (xs - b)) := by
    rw [hK, div_mul_cancel₀ _ hq.ne']
  rw [abs_sub_comm, herr, abs_mul, abs_of_pos hq, hKξ, abs_div, abs_two]
  have := (hd ξ).2.2
  have hq0 : 0 ≤ (xs - a) * (xs - b) := hq.le
  nlinarith

/-- T3b is exact: for `a < b < x⋆` the minimax two-point extrapolation error over `|f''| ≤ M` is
`(M/2)(x⋆-a)(x⋆-b)`, attained by linear extrapolation. -/
theorem extrapolation_minimax_exact (M a b xs : ℝ) (hM : 0 ≤ M) (hab : a < b) (hbx : b < xs) :
    (∀ P : ℝ → ℝ → ℝ, ∃ f, CurvBounded M f ∧
        M / 2 * |(xs - a) * (xs - b)| ≤ |P (f a) (f b) - f xs|) ∧
      ∀ f, CurvBounded M f →
        |f a + (f b - f a) / (b - a) * (xs - a) - f xs| ≤ M / 2 * |(xs - a) * (xs - b)| :=
  ⟨fun P => extrapolation_minimax_sharp M a b xs hM P,
    fun f hf => linear_extrapolation_error M a b xs hab hbx f hf⟩

end CognitiveCore
