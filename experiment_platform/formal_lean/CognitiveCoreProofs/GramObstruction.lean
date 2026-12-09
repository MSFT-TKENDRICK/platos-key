import Mathlib.Analysis.Matrix.Normed
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# T1, T1r, T9: Gram obstruction, linear rank ceiling, rotation invariance

Rows of `X : Matrix m d ℝ` are anchor representations of one model, rows of `Y` the same
anchors in another model. "Orthogonal" is encoded as `Q * Qᵀ = 1`.

* `gram_obstruction` (T1): for every orthogonal `Q`,
  `‖X Xᵀ - Y Yᵀ‖ ≤ ‖X Q - Y‖ (‖X‖ + ‖Y‖)` in the Frobenius norm. A positive Gram gap is a
  computable certificate that no rotation aligns the two anchor sets.
* `linear_write_rank_le` (T1r): a linear write cannot raise rank.
* `cross_gram_rotation_invariant` (T9): Gram-only statistics cannot distinguish rotated copies.
  `gram_pair_statistic_rotation_invariant` covers any statistic of the two SELF-Gram matrices
  (CKA, RSA); `cross_gram_detects_rotation` shows a cross-Gram against a fixed reference is NOT
  invariant, so T9 is scoped to self-Gram statistics and shared rotations.

Premise-necessity counterexamples show each conclusion fails when its premise is dropped.
`gram_obstruction_needs_orthogonality` (and its scale-free variant, which survives trace or
Frobenius normalisation) exhibit an exact non-orthogonal map despite a Gram gap, while no
orthogonal map exists. `gram_obstruction_needs_orthogonality_centred` does the same with
three column-centred anchors, since any two-anchor cloud centres to a multiple of `[1, -1]`.
`gram_agreement_not_identity_centred` shows equal Grams of column-centred clouds do not make the
representations equal: they can differ by a reflection. All witnesses are tiny and exact; they
show a premise is needed, not how often it fails.
-/

open Matrix
open scoped Matrix.Norms.Frobenius

namespace CognitiveCore

variable {m n d k : Type*} [Fintype m] [Fintype n] [Fintype d] [Fintype k]

theorem gram_rotation_invariant [DecidableEq d] (X : Matrix m d ℝ) (Q : Matrix d d ℝ)
    (hQ : Q * Qᵀ = 1) : (X * Q) * (X * Q)ᵀ = X * Xᵀ := by
  rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Q, hQ, Matrix.one_mul]

/-- T9: cross-Gram matrices (hence any statistic computed only from them) are invariant
under a shared orthogonal change of basis. -/
theorem cross_gram_rotation_invariant [DecidableEq d] (X : Matrix m d ℝ) (Y : Matrix n d ℝ)
    (Q : Matrix d d ℝ) (hQ : Q * Qᵀ = 1) : (X * Q) * (Y * Q)ᵀ = X * Yᵀ := by
  rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Q, hQ, Matrix.one_mul]

theorem gram_statistic_rotation_invariant [DecidableEq d] {β : Type*}
    (F : Matrix m m ℝ → β) (X : Matrix m d ℝ) (Q : Matrix d d ℝ) (hQ : Q * Qᵀ = 1) :
    F ((X * Q) * (X * Q)ᵀ) = F (X * Xᵀ) := by
  rw [gram_rotation_invariant X Q hQ]

/-- T9, two-model form (panel 2): any statistic of the two SELF-Gram matrices (linear CKA, RSA,
Procrustes-free similarity at different widths) is unchanged by rotating one model. -/
theorem gram_pair_statistic_rotation_invariant [DecidableEq d] {β : Type*}
    (F : Matrix m m ℝ → Matrix n n ℝ → β) (X : Matrix m d ℝ) (Y : Matrix n k ℝ)
    (Q : Matrix d d ℝ) (hQ : Q * Qᵀ = 1) :
    F ((X * Q) * (X * Q)ᵀ) (Y * Yᵀ) = F (X * Xᵀ) (Y * Yᵀ) := by
  rw [gram_rotation_invariant X Q hQ]

/-- Scope of T9 (panel 2): a cross-Gram against a FIXED reference `R` (rotate `X` only) does
detect the rotation, so the invariance covers self-Grams and shared rotations only. -/
theorem cross_gram_detects_rotation :
    ∃ X R Q : Matrix (Fin 1) (Fin 1) ℝ, Q * Qᵀ = 1 ∧ (X * Q) * Rᵀ ≠ X * Rᵀ := by
  refine ⟨1, 1, -1, by simp, ?_⟩
  intro h
  have h00 := congrFun (congrFun h 0) 0
  norm_num at h00

theorem frobenius_sq (A : Matrix m d ℝ) : ‖A‖ ^ 2 = ∑ i, ∑ j, A i j ^ 2 := by
  have h : ∀ i j, ‖A i j‖ ^ (2 : ℝ) = A i j ^ 2 := by
    intro i j
    rw [Real.rpow_two, Real.norm_eq_abs, sq_abs]
  rw [frobenius_norm_def]
  simp_rw [h]
  have hS : 0 ≤ ∑ i, ∑ j, A i j ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (A i j)
  rw [← Real.sqrt_eq_rpow, Real.sq_sqrt hS]

theorem frobenius_sq_eq_trace (A : Matrix m d ℝ) : ‖A‖ ^ 2 = Matrix.trace (A * Aᵀ) := by
  rw [frobenius_sq]
  simp [Matrix.trace, Matrix.mul_apply, sq]

theorem frobenius_mul_orthogonal [DecidableEq d] (X : Matrix m d ℝ) (Q : Matrix d d ℝ)
    (hQ : Q * Qᵀ = 1) : ‖X * Q‖ = ‖X‖ := by
  have h2 : ‖X * Q‖ ^ 2 = ‖X‖ ^ 2 := by
    rw [frobenius_sq_eq_trace, frobenius_sq_eq_trace, gram_rotation_invariant X Q hQ]
  rw [← Real.sqrt_sq (norm_nonneg (X * Q)), h2, Real.sqrt_sq (norm_nonneg X)]

/-- T1: Gram obstruction to rotational alignment. -/
theorem gram_obstruction [DecidableEq d] (X Y : Matrix m d ℝ) (Q : Matrix d d ℝ)
    (hQ : Q * Qᵀ = 1) : ‖X * Xᵀ - Y * Yᵀ‖ ≤ ‖X * Q - Y‖ * (‖X‖ + ‖Y‖) := by
  have key : X * Xᵀ - Y * Yᵀ = (X * Q - Y) * (X * Q)ᵀ + Y * (X * Q - Y)ᵀ := by
    rw [← gram_rotation_invariant X Q hQ]
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.transpose_sub]
    abel
  rw [key]
  calc ‖(X * Q - Y) * (X * Q)ᵀ + Y * (X * Q - Y)ᵀ‖
      ≤ ‖(X * Q - Y) * (X * Q)ᵀ‖ + ‖Y * (X * Q - Y)ᵀ‖ := norm_add_le _ _
    _ ≤ ‖X * Q - Y‖ * ‖(X * Q)ᵀ‖ + ‖Y‖ * ‖(X * Q - Y)ᵀ‖ :=
        add_le_add (Matrix.frobenius_norm_mul _ _) (Matrix.frobenius_norm_mul _ _)
    _ = ‖X * Q - Y‖ * (‖X‖ + ‖Y‖) := by
        rw [Matrix.frobenius_norm_transpose, Matrix.frobenius_norm_transpose,
          frobenius_mul_orthogonal X Q hQ]
        ring

/-- Certificate form: the Gram gap divided by the total norm lower-bounds the residual of
every orthogonal alignment. -/
theorem gram_certificate [DecidableEq d] (X Y : Matrix m d ℝ) (Q : Matrix d d ℝ)
    (hQ : Q * Qᵀ = 1) (hpos : 0 < ‖X‖ + ‖Y‖) :
    ‖X * Xᵀ - Y * Yᵀ‖ / (‖X‖ + ‖Y‖) ≤ ‖X * Q - Y‖ := by
  rw [div_le_iff₀ hpos]
  exact gram_obstruction X Y Q hQ

/-- Kill form: a nonzero Gram gap rules out exact rotational alignment. -/
theorem no_rotation_of_gram_gap [DecidableEq d] (X Y : Matrix m d ℝ)
    (hgap : X * Xᵀ ≠ Y * Yᵀ) (Q : Matrix d d ℝ) (hQ : Q * Qᵀ = 1) : X * Q ≠ Y := by
  intro h
  apply hgap
  rw [← h, gram_rotation_invariant X Q hQ]

/-- Premise necessity for T1: without orthogonality, an exact map can exist despite a Gram
gap (here `Q = 2`), while no orthogonal map aligns the pair. Revival condition: non-orthogonal
(e.g. scaling or general linear) maps. -/
theorem gram_obstruction_needs_orthogonality :
    ∃ X Y Q : Matrix (Fin 1) (Fin 1) ℝ, X * Q = Y ∧ X * Xᵀ ≠ Y * Yᵀ ∧
      ∀ R : Matrix (Fin 1) (Fin 1) ℝ, R * Rᵀ = 1 → X * R ≠ Y := by
  have hgap : (1 : Matrix (Fin 1) (Fin 1) ℝ) * 1ᵀ ≠ (2 : Matrix (Fin 1) (Fin 1) ℝ) * 2ᵀ := by
    intro h
    have h00 := congrFun (congrFun h 0) 0
    simp [Matrix.mul_apply, Matrix.ofNat_apply] at h00
    norm_num at h00
  exact ⟨1, 2, 2, by simp, hgap, fun R hR => no_rotation_of_gram_gap 1 2 hgap R hR⟩

/-- Scale-free form: the gap survives any normalisation of the Gram matrices (trace or Frobenius,
as in CKA), since `Y Yᵀ` is not a scalar multiple of `X Xᵀ`; yet `X Q = Y` with a non-orthogonal
`Q = diag(2, 1)` and no orthogonal map aligns them. -/
theorem gram_obstruction_needs_orthogonality_scale_free :
    ∃ X Y Q : Matrix (Fin 2) (Fin 2) ℝ, X * Q = Y ∧ (∀ c : ℝ, Y * Yᵀ ≠ c • (X * Xᵀ)) ∧
      ∀ R : Matrix (Fin 2) (Fin 2) ℝ, R * Rᵀ = 1 → X * R ≠ Y := by
  have hscale : ∀ c : ℝ, (!![2, 0; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ) * (!![2, 0; 0, 1])ᵀ ≠
      c • ((1 : Matrix (Fin 2) (Fin 2) ℝ) * 1ᵀ) := by
    intro c h
    have h00 := congrFun (congrFun h 0) 0
    have h11 := congrFun (congrFun h 1) 1
    simp [Matrix.mul_apply, Fin.sum_univ_two] at h00 h11
    linarith
  refine ⟨1, !![2, 0; 0, 1], !![2, 0; 0, 1], by simp, hscale,
    fun R hR => no_rotation_of_gram_gap 1 _ ?_ R hR⟩
  intro h
  apply hscale 1
  rw [one_smul]
  exact h.symm

/-- Centred form: any two-row cloud centres to a multiple of `[1, -1]`, so the 2 × 2 witnesses
above lose their gap once the anchors are column-centred as the test does. Three column-centred
anchors keep it: `X Q = Y` for the non-orthogonal `Q = diag(2, 1)`, the Gram matrices are not
scalar multiples (so trace scaling cannot close the gap), and no orthogonal map aligns them. -/
theorem gram_obstruction_needs_orthogonality_centred :
    ∃ (X Y : Matrix (Fin 3) (Fin 2) ℝ) (Q : Matrix (Fin 2) (Fin 2) ℝ),
      (∀ j, ∑ i, X i j = 0) ∧ (∀ j, ∑ i, Y i j = 0) ∧ X * Q = Y ∧
      (∀ c : ℝ, Y * Yᵀ ≠ c • (X * Xᵀ)) ∧
      ∀ R : Matrix (Fin 2) (Fin 2) ℝ, R * Rᵀ = 1 → X * R ≠ Y := by
  have hscale : ∀ c : ℝ, (!![2, 1; -2, 1; 0, -2] : Matrix (Fin 3) (Fin 2) ℝ) *
      (!![2, 1; -2, 1; 0, -2] : Matrix (Fin 3) (Fin 2) ℝ)ᵀ ≠
      c • ((!![1, 1; -1, 1; 0, -2] : Matrix (Fin 3) (Fin 2) ℝ) *
        (!![1, 1; -1, 1; 0, -2] : Matrix (Fin 3) (Fin 2) ℝ)ᵀ) := by
    intro c h
    have h01 := congrFun (congrFun h 0) 1
    rw [Matrix.smul_apply, Matrix.mul_apply, Matrix.mul_apply] at h01
    simp only [Fin.sum_univ_two, Matrix.transpose_apply] at h01
    norm_num at h01
  refine ⟨!![1, 1; -1, 1; 0, -2], !![2, 1; -2, 1; 0, -2], !![2, 0; 0, 1], ?_, ?_, ?_, hscale,
    fun R hR => no_rotation_of_gram_gap _ _ ?_ R hR⟩
  · intro j
    fin_cases j <;> simp [Fin.sum_univ_three] <;> norm_num
  · intro j
    fin_cases j <;> simp [Fin.sum_univ_three] <;> norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  · intro h
    apply hscale 1
    rw [one_smul]
    exact h.symm

/-- Non-vacuity: a concrete instance where the Gram gap is positive. -/
example : (1 : Matrix (Fin 1) (Fin 1) ℝ) * (1 : Matrix (Fin 1) (Fin 1) ℝ)ᵀ ≠
    (2 : Matrix (Fin 1) (Fin 1) ℝ) * (2 : Matrix (Fin 1) (Fin 1) ℝ)ᵀ := by
  intro h
  have h00 := congrFun (congrFun h 0) 0
  simp [Matrix.mul_apply, Matrix.ofNat_apply] at h00
  norm_num at h00

/-- T1r: a linear write `X ↦ X W` cannot raise rank. -/
theorem linear_write_rank_le (X : Matrix m d ℝ) (W : Matrix d k ℝ) :
    (X * W).rank ≤ X.rank :=
  Matrix.rank_mul_le_left X W

/-- Premise necessity for T1r: a nonlinear feature map (x ↦ (x, x²)) applied to a rank-one
donor matrix produces a rank-two matrix. Revival condition: nonlinear writers. -/
theorem nonlinear_write_can_raise_rank :
    ∃ (X : Matrix (Fin 2) (Fin 1) ℝ) (Z : Matrix (Fin 2) (Fin 2) ℝ),
      (∀ i, Z i 0 = X i 0 ∧ Z i 1 = X i 0 ^ 2) ∧ X.rank < Z.rank := by
  refine ⟨!![1; 2], !![1, 1; 2, 4], ?_, ?_⟩
  · intro i
    fin_cases i <;> norm_num
  · have hX : (!![1; 2] : Matrix (Fin 2) (Fin 1) ℝ).rank ≤ 1 := by
      simpa using Matrix.rank_le_card_width (!![1; 2] : Matrix (Fin 2) (Fin 1) ℝ)
    have hdet : (!![1, 1; 2, 4] : Matrix (Fin 2) (Fin 2) ℝ).det = 2 := by
      rw [Matrix.det_fin_two_of]
      norm_num
    have hunit : IsUnit (!![1, 1; 2, 4] : Matrix (Fin 2) (Fin 2) ℝ) := by
      rw [Matrix.isUnit_iff_isUnit_det, hdet]
      exact isUnit_iff_ne_zero.mpr (by norm_num)
    have hZ : (!![1, 1; 2, 4] : Matrix (Fin 2) (Fin 2) ℝ).rank = 2 := by
      simpa using Matrix.rank_of_isUnit _ hunit
    omega

/-- Scope of T1r (K3-affine): an affine write `X W + C` with a constant offset `C` can raise rank
(here from 0 to 1), so `linear_write_rank_le` covers homogeneous linear writes only. -/
theorem affine_write_can_raise_rank :
    ∃ (X W C : Matrix (Fin 1) (Fin 1) ℝ), X.rank < (X * W + C).rank := by
  refine ⟨0, 0, 1, ?_⟩
  simp [Matrix.rank_zero, Matrix.rank_one]

/-- The affine witness with "not linear" as a conjunct: the write `x ↦ x W + C` raises rank and
does not fix `0`, so it is not a linear map. -/
theorem affine_write_can_raise_rank_not_linear :
    ∃ (X W C : Matrix (Fin 1) (Fin 1) ℝ),
      X.rank < (X * W + C).rank ∧ (0 : Matrix (Fin 1) (Fin 1) ℝ) * W + C ≠ 0 := by
  refine ⟨0, 0, 1, by simp [Matrix.rank_zero, Matrix.rank_one], by simp⟩

/-- T9 kill: Gram-based agreement cannot establish identity, since a distinct (sign-flipped)
copy has the same Gram matrix. -/
theorem gram_agreement_not_identity :
    ∃ X Y : Matrix (Fin 1) (Fin 1) ℝ, X ≠ Y ∧ X * Xᵀ = Y * Yᵀ := by
  refine ⟨1, -1, ?_, by simp⟩
  intro h
  have h00 := congrFun (congrFun h 0) 0
  norm_num at h00

/-- Centred form of T9: `X = [1, -1]ᵀ` and `Y = -X` are column-centred, distinct, have equal Gram
matrices, and the orthogonal `Q = [-1]` maps one exactly onto the other. Gram agreement fixes a
cloud up to an orthogonal map at most, never as an identical map. -/
theorem gram_agreement_not_identity_centred :
    ∃ X Y : Matrix (Fin 2) (Fin 1) ℝ, (∀ j, ∑ i, X i j = 0) ∧ (∀ j, ∑ i, Y i j = 0) ∧ X ≠ Y ∧
      X * Xᵀ = Y * Yᵀ ∧ ∃ Q : Matrix (Fin 1) (Fin 1) ℝ, Q * Qᵀ = 1 ∧ X * Q = Y := by
  set X : Matrix (Fin 2) (Fin 1) ℝ := !![1; -1] with hXdef
  have hX : ∀ j, ∑ i, X i j = 0 := by
    intro j
    fin_cases j
    simp [X, Fin.sum_univ_two]
  refine ⟨X, -X, hX, ?_, ?_, ?_, -1, by simp, by simp⟩
  · intro j
    simp [Matrix.neg_apply, Finset.sum_neg_distrib, hX j]
  · intro h
    have h00 := congrFun (congrFun h 0) 0
    simp [X] at h00
    norm_num at h00
  · rw [Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg, neg_neg]

end CognitiveCore
