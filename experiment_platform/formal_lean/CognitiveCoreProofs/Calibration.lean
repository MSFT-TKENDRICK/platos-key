import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# T6: probe calibration recovers a linear recipient map without any size law

If the recipient's relevant map is linear on the probed region (`A ↦ A M`) and the probe matrix
`A` has `Aᵀ A` invertible, least squares recovers `M` exactly. Writing into an unseen recipient
is therefore not "random guessing" in that regime, even with no cross-size rule.

Premise necessity: `calibration_needs_enough_probes` shows that with fewer probes than
dimensions `Aᵀ A` is never invertible, and `calibration_nonidentifiable` exhibits two distinct
maps agreeing on every probe. `calibration_needs_enough_probes_centered` sharpens the count for
mean-centred probes: `#probes ≤ #dims` already makes `Aᵀ A` singular, so at least `#dims + 1`
centred probes are needed.
-/

open Matrix

namespace CognitiveCore

variable {p d k : Type*} [Fintype p] [Fintype d] [Fintype k] [DecidableEq d]

theorem probe_calibration (A : Matrix p d ℝ) (M : Matrix d k ℝ) (h : IsUnit (Aᵀ * A).det) :
    (Aᵀ * A)⁻¹ * Aᵀ * (A * M) = M := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Aᵀ, ← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ h,
    Matrix.one_mul]

/-- Noisy calibration (K11): with responses `A M + E` the least-squares estimate errs by exactly
`(Aᵀ A)⁻¹ Aᵀ E`; noise is propagated through the pseudo-inverse, not removed, so identification
is only as good as the conditioning of `A` and the noise level. -/
theorem probe_calibration_noisy (A : Matrix p d ℝ) (M : Matrix d k ℝ) (E : Matrix p k ℝ)
    (h : IsUnit (Aᵀ * A).det) :
    (Aᵀ * A)⁻¹ * Aᵀ * (A * M + E) - M = (Aᵀ * A)⁻¹ * Aᵀ * E := by
  rw [Matrix.mul_add, probe_calibration A M h, add_sub_cancel_left]

theorem calibration_needs_enough_probes (A : Matrix p d ℝ)
    (hfew : Fintype.card p < Fintype.card d) : ¬ IsUnit (Aᵀ * A).det := by
  intro h
  have hunit : IsUnit (Aᵀ * A) := (Matrix.isUnit_iff_isUnit_det _).2 h
  have hrank : (Aᵀ * A).rank = Fintype.card d := Matrix.rank_of_isUnit _ hunit
  have hle : (Aᵀ * A).rank ≤ Fintype.card p :=
    (Matrix.rank_mul_le_left Aᵀ A).trans (Matrix.rank_le_card_width Aᵀ)
  omega

/-- Centred probes (panel 2, K11): if the probe rows are mean-centred (every column sums to zero)
then `Aᵀ` kills the all-ones vector, so even `#probes = #dims` is not enough; at least
`#dims + 1` centred probes are needed. -/
theorem calibration_needs_enough_probes_centered [Nonempty p] (A : Matrix p d ℝ)
    (hc : ∀ j, ∑ i, A i j = 0) (hle : Fintype.card p ≤ Fintype.card d) :
    ¬ IsUnit (Aᵀ * A).det := by
  intro h
  have hunit : IsUnit (Aᵀ * A) := (Matrix.isUnit_iff_isUnit_det _).2 h
  have hrank : (Aᵀ * A).rank = Fintype.card d := Matrix.rank_of_isUnit _ hunit
  have hker : (fun _ : p => (1 : ℝ)) ∈ LinearMap.ker Aᵀ.mulVecLin := by
    rw [LinearMap.mem_ker, Matrix.mulVecLin_apply]
    ext j
    simp [Matrix.mulVec, dotProduct, Matrix.transpose_apply, hc j]
  have hkpos : 0 < Module.finrank ℝ (LinearMap.ker Aᵀ.mulVecLin) := by
    rw [Nat.pos_iff_ne_zero]
    intro h0
    rw [Submodule.finrank_eq_zero] at h0
    rw [h0, Submodule.mem_bot] at hker
    have := congrFun hker (Classical.arbitrary p)
    simp at this
  have hrn := LinearMap.finrank_range_add_finrank_ker Aᵀ.mulVecLin
  rw [Module.finrank_fintype_fun_eq_card] at hrn
  have hAt : Aᵀ.rank < Fintype.card p := by
    show Module.finrank ℝ (LinearMap.range Aᵀ.mulVecLin) < _
    omega
  have hle2 : (Aᵀ * A).rank ≤ Aᵀ.rank := Matrix.rank_mul_le_left Aᵀ A
  omega

theorem calibration_nonidentifiable :
    ∃ (A : Matrix (Fin 1) (Fin 2) ℝ) (M M' : Matrix (Fin 2) (Fin 1) ℝ), A * M = A * M' ∧ M ≠ M' := by
  refine ⟨!![1, 0], !![0; 0], !![0; 1], ?_, ?_⟩
  · ext i j
    fin_cases i
    fin_cases j
    simp [Matrix.mul_apply, Fin.sum_univ_two]
  · intro h
    have h10 := congrFun (congrFun h 1) 0
    simp at h10

end CognitiveCore
