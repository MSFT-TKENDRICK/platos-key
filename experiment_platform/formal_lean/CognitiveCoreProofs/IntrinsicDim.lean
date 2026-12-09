import Mathlib.Topology.MetricSpace.HausdorffDimension
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.SetTheory.Cardinal.Continuum
import Mathlib.Analysis.Real.Cardinality
import Mathlib.Analysis.Calculus.FDeriv.Pow

/-!
# T-dim: a differentiable donor-only writer cannot add intrinsic dimensions

* `writer_image_dimH_le`: for any differentiable writer `w` and any donor state set `S`,
  `dimH (w '' S) ≤ dimH S`.
* `writer_range_dimH_le`: a differentiable map from `ℝᵏ` has range of Hausdorff dimension at most
  `k`, and (`writer_misses_dense`) if `k < N` it misses a dense subset of `ℝᴺ`, equivalently
  (`writer_range_interior_empty`) its range contains no nonempty open set. This does NOT make the
  range non-dense; `writer_compact_image_not_dense` gets non-density for a compact donor set.
* `writer_range_dimH_le_of_locallyLipschitz` / `writer_misses_dense_of_locallyLipschitz`: the
  same conclusions for locally Lipschitz writers (ReLU networks; `relu_lipschitz`).

These bound intrinsic (Hausdorff) dimension, NOT linear span or PCA rank:
`moment_curve_span_top` shows a differentiable curve whose image spans the whole plane.
`dimH_bound_needs_regularity` shows that without regularity a map from `ℝ` can have range of
Hausdorff dimension `2`.
-/

open Set Module

namespace CognitiveCore

theorem writer_image_dimH_le {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ E]
    (w : E → F) (S : Set E) (hw : DifferentiableOn ℝ w S) :
    dimH (w '' S) ≤ dimH S :=
  hw.dimH_image_le

theorem writer_range_dimH_le {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N)) (hw : Differentiable ℝ w) :
    dimH (range w) ≤ k := by
  simpa [finrank_euclideanSpace_fin] using hw.dimH_range_le

theorem writer_misses_dense {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N)) (hw : Differentiable ℝ w)
    (hkN : k < N) : Dense (range w)ᶜ :=
  hw.dense_compl_range_of_finrank_lt_finrank (by simpa [finrank_euclideanSpace_fin] using hkN)

/-- Composition form: states produced from `k`-dimensional inputs by a differentiable encoder
followed by a differentiable writer have intrinsic dimension at most `k`, at any width `N`. -/
theorem written_states_dimH_le {k n N : ℕ}
    (enc : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin n))
    (w : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin N))
    (henc : Differentiable ℝ enc) (hw : Differentiable ℝ w) :
    dimH (range (w ∘ enc)) ≤ k :=
  writer_range_dimH_le (w ∘ enc) (hw.comp henc)

/-- Lipschitz form. ReLU, leaky-ReLU and max-pool networks are locally Lipschitz but not
differentiable everywhere, so the differentiable form alone would not cover them. -/
theorem writer_range_dimH_le_of_locallyLipschitz {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N))
    (hw : ∀ x, ∃ C : NNReal, ∃ s ∈ nhds x, LipschitzOnWith C w s) :
    dimH (range w) ≤ k := by
  have h := dimH_range_le_of_locally_lipschitzOn hw
  rwa [Real.dimH_univ_eq_finrank, finrank_euclideanSpace_fin] at h

theorem writer_misses_dense_of_locallyLipschitz {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N))
    (hw : ∀ x, ∃ C : NNReal, ∃ s ∈ nhds x, LipschitzOnWith C w s) (hkN : k < N) :
    Dense (range w)ᶜ := by
  apply dense_compl_of_dimH_lt_finrank
  rw [finrank_euclideanSpace_fin]
  calc dimH (range w) ≤ k := writer_range_dimH_le_of_locallyLipschitz w hw
    _ < N := by exact_mod_cast hkN

/-- The premise is realizable by the activations real writers use: ReLU is 1-Lipschitz. -/
theorem relu_lipschitz : LipschitzWith 1 fun x : ℝ => max x 0 :=
  LipschitzWith.of_dist_le_mul fun x y => by
    simpa [Real.dist_eq] using abs_max_sub_max_le_abs x y 0

/-- Span is not bounded by intrinsic dimension: the moment curve `t ↦ (t, t²)` is a
differentiable image of `ℝ` whose linear span is all of `ℝ²`. So "uses the new dimensions" must
be stated intrinsically, not via span/PCA rank. -/
theorem moment_curve_span_top :
    Submodule.span ℝ (range fun t : ℝ => (t, t ^ 2)) = ⊤ := by
  rw [eq_top_iff]
  rintro ⟨a, b⟩ -
  have h1 : ((1 : ℝ), (1 : ℝ) ^ 2) ∈ Submodule.span ℝ (range fun t : ℝ => (t, t ^ 2)) :=
    Submodule.subset_span ⟨1, rfl⟩
  have h2 : ((-1 : ℝ), (-1 : ℝ) ^ 2) ∈ Submodule.span ℝ (range fun t : ℝ => (t, t ^ 2)) :=
    Submodule.subset_span ⟨-1, rfl⟩
  have h3 := Submodule.add_mem _ (Submodule.smul_mem _ ((a + b) / 2) h1)
    (Submodule.smul_mem _ ((b - a) / 2) h2)
  convert h3 using 1
  ext <;> simp <;> ring

theorem moment_curve_differentiable : Differentiable ℝ fun t : ℝ => (t, t ^ 2) :=
  differentiable_id.prodMk (differentiable_pow 2)

/-- Both halves of "span rank ≠ intrinsic dimension" for the moment curve: its range has Hausdorff
dimension at most `1` (a differentiable image of `ℝ`), while its linear span is the whole plane,
whose dimension is `2`. -/
theorem moment_curve_span_exceeds_dimH :
    dimH (range fun t : ℝ => (t, t ^ 2)) ≤ 1 ∧
      Submodule.span ℝ (range fun t : ℝ => (t, t ^ 2)) = ⊤ ∧ finrank ℝ (ℝ × ℝ) = 2 := by
  refine ⟨?_, moment_curve_span_top, by simp [Module.finrank_prod]⟩
  simpa using moment_curve_differentiable.dimH_range_le

/-- Premise necessity: without a regularity premise, a map `ℝ → ℝ × ℝ` (a set-theoretic
bijection) has range of Hausdorff dimension `2 > 1`; its range is the whole plane (so it is dense
and contains a nonempty open set), and it is provably neither differentiable nor locally
Lipschitz (otherwise `Differentiable.dimH_range_le` / `dimH_range_le_of_locally_lipschitzOn`
would cap the dimension at `1`). Revival condition: non-differentiable, non-Lipschitz writers
(not realizable by standard networks, but the theorem does not cover them). -/
theorem dimH_bound_needs_regularity :
    ∃ f : ℝ → ℝ × ℝ, dimH (range f) = 2 ∧ range f = univ ∧ (interior (range f)).Nonempty ∧
      ¬ Differentiable ℝ f ∧ ¬ (∀ x, ∃ C : NNReal, ∃ s ∈ nhds x, LipschitzOnWith C f s) ∧
      (finrank ℝ ℝ : ENNReal) < 2 ∧ ¬ IsCompact (univ : Set ℝ) := by
  have hcard : Cardinal.mk ℝ = Cardinal.mk (ℝ × ℝ) := by
    rw [Cardinal.mk_prod, Cardinal.lift_id, Cardinal.mk_real, Cardinal.continuum_mul_self]
  obtain ⟨e⟩ := Cardinal.eq.1 hcard
  have hrange : range e = univ := Equiv.range_eq_univ e
  have hdim : dimH (range e) = 2 := by
    rw [hrange, Real.dimH_univ_eq_finrank]
    simp [Module.finrank_prod]
  refine ⟨e, hdim, hrange, by rw [hrange, interior_univ]; exact univ_nonempty, ?_, ?_, by simp,
    noncompact_univ ℝ⟩
  · intro hd
    have h1 := hd.dimH_range_le
    rw [hdim] at h1
    norm_num at h1
  · intro hL
    have h1 := dimH_range_le_of_locally_lipschitzOn hL
    rw [hdim, Real.dimH_univ_eq_finrank] at h1
    norm_num at h1

/-- "Missing a dense set" is weak: it is equivalent to the range having empty interior, i.e. the
written states contain no nonempty open set. This is the exact content of `writer_misses_dense`
(panel 2: it does NOT say the range is non-dense). -/
theorem writer_range_interior_empty {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N)) (hw : Differentiable ℝ w)
    (hkN : k < N) : interior (range w) = ∅ :=
  interior_eq_empty_iff_dense_compl.2 (writer_misses_dense w hw hkN)

theorem writer_range_interior_empty_of_locallyLipschitz {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N))
    (hw : ∀ x, ∃ C : NNReal, ∃ s ∈ nhds x, LipschitzOnWith C w s) (hkN : k < N) :
    interior (range w) = ∅ :=
  interior_eq_empty_iff_dense_compl.2 (writer_misses_dense_of_locallyLipschitz w hw hkN)

theorem closed_subset_of_empty_interior_not_dense {X : Type*} [TopologicalSpace X] [Nonempty X]
    {A R : Set X} (hA : IsClosed A) (hAR : A ⊆ R) (hR : interior R = ∅) : ¬ Dense A := by
  intro hd
  have hu : A = univ := by rw [← hA.closure_eq]; exact hd.closure_eq
  have hRu : R = univ := eq_univ_of_univ_subset (hu ▸ hAR)
  rw [hRu, interior_univ] at hR
  exact univ_nonempty.ne_empty hR

/-- Non-density needs a bounded donor: the image of a COMPACT donor set under a differentiable
writer with `k < N` is not dense. (For an unbounded donor domain a smooth curve can be dense, so
this premise is necessary; that case is left open.) -/
theorem writer_compact_image_not_dense {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N)) (hw : Differentiable ℝ w)
    (hkN : k < N) {K : Set (EuclideanSpace ℝ (Fin k))} (hK : IsCompact K) : ¬ Dense (w '' K) :=
  closed_subset_of_empty_interior_not_dense (hK.image hw.continuous).isClosed
    (image_subset_range w K) (writer_range_interior_empty w hw hkN)

theorem locallyLipschitz_continuous {X Y : Type*} [PseudoEMetricSpace X] [PseudoEMetricSpace Y]
    (f : X → Y) (hf : ∀ x, ∃ C : NNReal, ∃ s ∈ nhds x, LipschitzOnWith C f s) : Continuous f :=
  continuous_iff_continuousAt.2 fun x => by
    obtain ⟨C, s, hs, hL⟩ := hf x
    exact hL.continuousOn.continuousAt hs

theorem writer_compact_image_not_dense_of_locallyLipschitz {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N))
    (hw : ∀ x, ∃ C : NNReal, ∃ s ∈ nhds x, LipschitzOnWith C w s) (hkN : k < N)
    {K : Set (EuclideanSpace ℝ (Fin k))} (hK : IsCompact K) : ¬ Dense (w '' K) :=
  closed_subset_of_empty_interior_not_dense
    (hK.image (locallyLipschitz_continuous w hw)).isClosed
    (image_subset_range w K) (writer_range_interior_empty_of_locallyLipschitz w hw hkN)

/-- Image form of the Lipschitz bound for an arbitrary donor state set `S`. -/
theorem writer_image_dimH_le_of_locallyLipschitz {k N : ℕ}
    (w : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin N)) (S : Set (EuclideanSpace ℝ (Fin k)))
    (hw : ∀ x ∈ S, ∃ C : NNReal, ∃ t ∈ nhdsWithin x S, LipschitzOnWith C w t) :
    dimH (w '' S) ≤ dimH S :=
  dimH_image_le_of_locally_lipschitzOn hw

end CognitiveCore
