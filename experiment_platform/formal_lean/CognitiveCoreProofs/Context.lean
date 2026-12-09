import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic

/-!
# T7: context-dependent writing

The donor sends the same message to two recipient contexts requiring opposite output signs.

* `donor_only_pair_fails` (T7a): if the answer depends only on the message, the two required
  signs cannot both hold. This explains the measured 0% donor-only pair success structurally,
  independent of width. The premise is that the post-write output is context-blind;
  `donor_only_write_context_reading_readout` shows a donor-only write alone is not enough.
* `additive_displacement_context_free` (T7b): under an additive model `T(k,u) = A k + B u`, the
  displacement caused by a key change does not depend on context, so an additive map and an
  exact neutral-context translation make the same context-free move.
* `context_free_gap` (T7c): any context-free displacement is at distance at least
  `‖d₁ - d₂‖ / 2` from one of two contextual displacements.

Premise-necessity counterexamples show a context-dependent answer and a bilinear interaction
escape T7a and T7b. T7b is a statement about the displacement AT THE WRITE SITE:
`downstream_nonlinear_context_dependent` shows a context-free displacement passed through a
nonlinear downstream map has a context-dependent effect. The ~50% success level is not derived
here.
-/

namespace CognitiveCore

theorem donor_only_pair_fails {Msg Ctx : Type*} (out : Msg → Ctx → ℝ)
    (hdonor : ∀ m c c', out m c = out m c') (m : Msg) (c₁ c₂ : Ctx) :
    ¬ (0 < out m c₁ ∧ out m c₂ < 0) := by
  rintro ⟨h1, h2⟩
  rw [hdonor m c₂ c₁] at h2
  linarith

theorem context_dependent_pair_can_succeed :
    ∃ out : Unit → Bool → ℝ, 0 < out () true ∧ out () false < 0 :=
  ⟨fun _ c => if c then 1 else -1, by norm_num, by norm_num⟩

/-- Scope of T7a (K12-a): a donor-only write (the written state `w m` ignores the recipient) into
a recipient whose readout still sees its context can satisfy both opposite-sign targets. T7a
therefore needs the post-write output itself to be context-blind, not just the write. -/
theorem donor_only_write_context_reading_readout :
    ∃ (w : Unit → ℝ) (read : ℝ → Bool → ℝ), 0 < read (w ()) true ∧ read (w ()) false < 0 :=
  ⟨fun _ => 1, fun s c => if c then s else -s, by norm_num, by norm_num⟩

theorem additive_displacement_context_free {K U V : Type*} [AddCommGroup V]
    (A : K → V) (B : U → V) (k k' : K) (u u' : U) :
    (A k' + B u) - (A k + B u) = (A k' + B u') - (A k + B u') := by
  abel

/-- Premise necessity for T7b: a key × context interaction makes the displacement depend on
context. -/
theorem interaction_displacement_depends_on_context :
    ∃ T : ℝ → ℝ → ℝ, (T 1 1 - T 0 1) ≠ (T 1 (-1) - T 0 (-1)) :=
  ⟨fun k u => k * u, by norm_num⟩

/-- The interaction witness with "not additive" as a conjunct: `T k u = k * u` has a
context-dependent displacement and is not of the form `A k + B u`. -/
theorem interaction_displacement_not_additive :
    ∃ T : ℝ → ℝ → ℝ, (T 1 1 - T 0 1) ≠ (T 1 (-1) - T 0 (-1)) ∧
      ¬ ∃ (A B : ℝ → ℝ), ∀ k u, T k u = A k + B u := by
  refine ⟨fun k u => k * u, by norm_num, ?_⟩
  rintro ⟨A, B, h⟩
  have h1 := h 1 1
  have h2 := h 0 1
  have h3 := h 1 (-1)
  have h4 := h 0 (-1)
  norm_num at h1 h2 h3 h4
  linarith

/-- Scope of T7b (panel 2): additivity holds at the write site only. A context-free displacement
`δ` passed through a nonlinear downstream map (`x ↦ x²`) has a context-dependent effect. -/
theorem downstream_nonlinear_context_dependent :
    ∃ f : ℝ → ℝ, ∃ δ h₁ h₂ : ℝ, f (h₁ + δ) - f h₁ ≠ f (h₂ + δ) - f h₂ :=
  ⟨fun x => x ^ 2, 1, 0, 1, by norm_num⟩

theorem context_free_gap {V : Type*} [SeminormedAddCommGroup V] (δ d₁ d₂ : V) :
    ‖d₁ - d₂‖ / 2 ≤ max ‖δ - d₁‖ ‖δ - d₂‖ := by
  have h : ‖d₁ - d₂‖ ≤ ‖δ - d₁‖ + ‖δ - d₂‖ := by
    calc ‖d₁ - d₂‖ = ‖(δ - d₂) - (δ - d₁)‖ := by congr 1; abel
      _ ≤ ‖δ - d₂‖ + ‖δ - d₁‖ := norm_sub_le _ _
      _ = ‖δ - d₁‖ + ‖δ - d₂‖ := add_comm _ _
  have h1 := le_max_left ‖δ - d₁‖ ‖δ - d₂‖
  have h2 := le_max_right ‖δ - d₁‖ ‖δ - d₂‖
  linarith

end CognitiveCore
