import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Prod
import Mathlib.Logic.Function.Basic
import Mathlib.SetTheory.Cardinal.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Data.Real.Basic

/-!
# T2 (counting) and T5 (address lemma)

* `donor_only_distinct_writes` (T2): a deterministic donor-only rule produces at most as many
  distinct writes as there are donor states. Extra recipient-side distinctions require extra
  information (recipient state, data, or rule bits): `recipient_state_adds_writes`.
* `address_readout_exists` (T5): any injective encoding of a key set admits a readout that
  realizes ANY target labelling, so readout accuracy on an injective code is not evidence of
  semantic content. `address_readout_needs_injective` is the premise-necessity counterexample.
* `linear_probe_realises_every_labelling` (T5, linear form): with linearly independent code
  vectors a LINEAR probe also fits every labelling in-sample; `linear_probe_needs_independent_rows`
  shows dependence blocks this. Held-out linear-probe accuracy is outside these theorems.
* `donor_only_distinct_writes_card`: the T2 bound for arbitrary (possibly infinite) donor sets.
-/

namespace CognitiveCore

open Matrix

theorem donor_only_distinct_writes {D W : Type*} [DecidableEq W] (S : Finset D) (w : D → W) :
    (S.image w).card ≤ S.card :=
  Finset.card_image_le

universe u in
/-- Cardinal form (panel 2, K5): no finiteness premise is needed; for ANY donor state set the
number of distinct donor-only writes is at most the number of donor states. -/
theorem donor_only_distinct_writes_card {D W : Type u} (S : Set D) (w : D → W) :
    Cardinal.mk (w '' S) ≤ Cardinal.mk S :=
  Cardinal.mk_image_le

/-- Premise necessity for T2: a writer that also reads recipient state can exceed the donor
count. Revival condition: writes that depend on recipient state or other side information. -/
theorem recipient_state_adds_writes :
    ∃ (S : Finset Unit) (R : Finset Bool) (w : Unit × Bool → Bool),
      S.card < ((S ×ˢ R).image w).card := by
  refine ⟨Finset.univ, Finset.univ, Prod.snd, ?_⟩
  decide

/-- The same witness with "not donor-only" as a conjunct: the writer (a function, so deterministic)
does not factor through the donor state, so it reads the recipient state. -/
theorem recipient_state_adds_writes_not_donor_only :
    ∃ (S : Finset Unit) (R : Finset Bool) (w : Unit × Bool → Bool),
      S.card < ((S ×ˢ R).image w).card ∧ ¬ ∃ g : Unit → Bool, ∀ s r, w (s, r) = g s := by
  refine ⟨Finset.univ, Finset.univ, Prod.snd, by decide, ?_⟩
  rintro ⟨g, hg⟩
  have h1 : true = g () := hg () true
  have h2 : false = g () := hg () false
  exact absurd (h1.trans h2.symm) (by decide)

theorem address_readout_exists {K S T : Type*} [Nonempty T] (φ : K → S)
    (hφ : Function.Injective φ) (t : K → T) : ∃ g : S → T, ∀ k, g (φ k) = t k := by
  classical
  obtain ⟨e⟩ := ‹Nonempty T›
  exact ⟨Function.extend φ t (fun _ => e), fun k => hφ.extend_apply t _ k⟩

/-- The same encoding supports readouts for two different target labellings of every key, so
the existence of an accurate readout cannot discriminate between them. -/
theorem address_readout_target_agnostic {K S T : Type*} [Nonempty T] (φ : K → S)
    (hφ : Function.Injective φ) (t₁ t₂ : K → T) :
    (∃ g : S → T, ∀ k, g (φ k) = t₁ k) ∧ (∃ g : S → T, ∀ k, g (φ k) = t₂ k) :=
  ⟨address_readout_exists φ hφ t₁, address_readout_exists φ hφ t₂⟩

/-- Premise necessity for T5: a non-injective code cannot support a readout separating the
collided keys, while a constant labelling of the same code is still read out exactly, so the
achievable fit differs between labellings. -/
theorem address_readout_needs_injective :
    ∃ (φ : Bool → Unit) (t : Bool → Bool), (¬ ∃ g : Unit → Bool, ∀ k, g (φ k) = t k) ∧
      ∃ g : Unit → Bool, ∀ k, g (φ k) = false := by
  refine ⟨fun _ => (), id, ?_, fun _ => false, fun _ => rfl⟩
  rintro ⟨g, hg⟩
  have h1 := hg true
  have h2 := hg false
  simp only [id] at h1 h2
  rw [h1] at h2
  exact Bool.noConfusion h2

/-- Linear-probe form of T5 (panel 2): if the code vectors of the probed points are linearly
independent (rank = number of points, so at most `d` points), a LINEAR readout fits every real
labelling in-sample. In-sample linear-probe fit therefore cannot discriminate semantics either. -/
theorem linear_probe_realises_every_labelling {p d : Type*} [Fintype p] [Fintype d]
    (X : Matrix p d ℝ) (hX : X.rank = Fintype.card p) (y : p → ℝ) :
    ∃ w : d → ℝ, X *ᵥ w = y := by
  have hr : LinearMap.range X.mulVecLin = ⊤ := by
    apply Submodule.eq_top_of_finrank_eq
    rw [Module.finrank_fintype_fun_eq_card]
    exact hX
  have hy : y ∈ LinearMap.range X.mulVecLin := hr ▸ Submodule.mem_top
  obtain ⟨w, hw⟩ := hy
  exact ⟨w, by simpa using hw⟩

/-- Premise necessity: with linearly dependent codes (two equal rows) some labelling is not
linearly realisable, while the zero labelling is, so the achievable fit differs between
labellings. -/
theorem linear_probe_needs_independent_rows :
    ∃ (X : Matrix (Fin 2) (Fin 1) ℝ) (y : Fin 2 → ℝ), (¬ ∃ w, X *ᵥ w = y) ∧ ∃ w, X *ᵥ w = 0 := by
  refine ⟨!![1; 1], ![1, -1], ?_, 0, Matrix.mulVec_zero _⟩
  rintro ⟨w, hw⟩
  have h0 := congrFun hw 0
  have h1 := congrFun hw 1
  simp [Matrix.mulVec, dotProduct] at h0 h1
  linarith

end CognitiveCore
