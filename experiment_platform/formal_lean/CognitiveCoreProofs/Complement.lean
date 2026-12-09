import Mathlib.Analysis.InnerProductSpace.Projection.Basic

/-!
# T8: span-only writes discard the out-of-span complement

For an orthogonal projection `P` onto the anchor span `U`, every write `w ∈ U` satisfies
`‖h - w‖ ≥ ‖h - P h‖`. If `h ∉ U` the loss is strictly positive, so chart coordinates (which only
see `P h`) are not a lossless representation of the recipient state.

`chart_write_lossy_of_lt` is the universal form: in finite dimension, a chart subspace of lower
dimension than the state space leaves some target state at positive distance from EVERY chart
write, so "a lower-dimensional span chart is lossless for all targets" is refuted outright.
-/

namespace CognitiveCore

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem span_write_loses_complement (U : Submodule ℝ E) [U.HasOrthogonalProjection]
    (h w : E) (hw : w ∈ U) : ‖h - U.starProjection h‖ ≤ ‖h - w‖ := by
  rw [Submodule.starProjection_minimal]
  have hbdd : BddBelow (Set.range fun x : U => ‖h - (x : E)‖) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact norm_nonneg _⟩
  exact ciInf_le hbdd ⟨w, hw⟩

theorem complement_loss_pos (U : Submodule ℝ E) [U.HasOrthogonalProjection]
    (h : E) (hh : h ∉ U) : 0 < ‖h - U.starProjection h‖ := by
  rw [norm_pos_iff]
  intro h0
  apply hh
  have : h = U.starProjection h := sub_eq_zero.mp h0
  rw [this]
  exact Submodule.starProjection_apply_mem U h

theorem span_write_loss_pos (U : Submodule ℝ E) [U.HasOrthogonalProjection]
    (h w : E) (hh : h ∉ U) (hw : w ∈ U) : 0 < ‖h - w‖ :=
  (complement_loss_pos U h hh).trans_le (span_write_loses_complement U h w hw)

/-- Any decoder that sees only projected coordinates fails on one of two states with equal
projection. -/
theorem projection_decoder_not_lossless (U : Submodule ℝ E) [U.HasOrthogonalProjection]
    (dec : E → E) (h₁ h₂ : E) (hP : U.starProjection h₁ = U.starProjection h₂)
    (hne : h₁ ≠ h₂) :
    dec (U.starProjection h₁) ≠ h₁ ∨ dec (U.starProjection h₂) ≠ h₂ := by
  by_contra hcon
  rw [not_or, not_not, not_not] at hcon
  apply hne
  rw [← hcon.1, ← hcon.2, hP]

/-- Premise necessity: when `h ∈ U` a span write is exact (no loss). -/
theorem span_write_exact_of_mem (U : Submodule ℝ E) (h : E) (hh : h ∈ U) :
    ∃ w ∈ U, ‖h - w‖ = 0 :=
  ⟨h, hh, by simp⟩

/-- Universal form of T8 (panel 2): a chart of lower dimension than the state space cannot be
lossless for every target; some target state is at positive distance from every chart write. -/
theorem chart_write_lossy_of_lt [FiniteDimensional ℝ E] (U : Submodule ℝ E)
    (hU : Module.finrank ℝ U < Module.finrank ℝ E) : ∃ h : E, ∀ w ∈ U, 0 < ‖h - w‖ := by
  have hne : U ≠ ⊤ := by
    intro htop
    rw [htop, finrank_top] at hU
    exact lt_irrefl _ hU
  obtain ⟨h, hh⟩ : ∃ h : E, h ∉ U := by
    by_contra hcon
    simp only [not_exists, not_not] at hcon
    exact hne (eq_top_iff.2 fun x _ => hcon x)
  refine ⟨h, fun w hw => ?_⟩
  rw [norm_pos_iff, sub_ne_zero]
  rintro rfl
  exact hh hw

end CognitiveCore
