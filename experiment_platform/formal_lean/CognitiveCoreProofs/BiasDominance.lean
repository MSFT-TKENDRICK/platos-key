import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# T4: bias dominance (idealized mechanism for the μP chart-separation decay)

Idealized model of one matched-budget update at width `n`:

* logit change per unit step `L(n) = b + n⁻¹ • v`: `b` is the width-independent readout-bias
  contribution, `n⁻¹ • v` the μP readout-weight contribution;
* matched-budget calibration gives step size `κ / ‖L(n)‖`;
* encoder chart movement per unit step is `c ‖v‖ / n` (premise checked empirically by the
  bias-zeroed arm being flat).

`sep_from_mechanism` derives the separation `e(n) = κ c ‖v‖ / ‖n • b + v‖` from these premises.
Consequences:

* `sep_const_of_no_bias`: `b = 0` gives a width-independent separation. `b = 0` means the
  readout bias contributes no logit change (e.g. the bias is frozen or zeroed); a class-balanced
  batch does not by itself make the mean bias gradient zero.
* `sep_lower`, `sep_upper`: for `b ≠ 0` the separation is squeezed between
  `κc‖v‖/(n‖b‖ ± ‖v‖)`.
* `sep_mul_n_tendsto`: `n · e(n) → κ c ‖v‖ / ‖b‖`; `sep_mul_n_tendsto_pos` adds that the limit
  is positive when `κ c > 0` and `v ≠ 0`, i.e. `e(n) ~ L / n` with `L > 0`. (No derivative of the
  log-log curve is proved; "slope -1" means this asymptotic equivalence only.)
* `sep_const_of_scaled_bias` (premise necessity / revival): if the bias step is scaled like the
  weights (`n⁻¹ • b`, the μP-SGD arm), the separation is constant again.
* `sep_not_power_law`: with `b ≠ 0`, `v ≠ 0` and no exact cancellation, the separation is not
  `C · n^(-α)` for any `C`, `α`, because every pure power law satisfies
  `f n · f (4n) = f (2n)²` (`power_law_geometric`) and the mechanism does not. The norm must come
  from an inner product (positive definite). `sep_not_power_law_nat` needs the power law only at
  natural widths.

The model is idealized: `b`, `v`, `c`, `κ` are treated as width-independent. Those premises are
empirical and are checked separately.
-/

open Filter Topology

namespace CognitiveCore

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Separation at width `n`. -/
noncomputable def sep (κ c : ℝ) (b v : V) (n : ℝ) : ℝ := κ * c * ‖v‖ / ‖n • b + v‖

theorem norm_smul_add_eq (b v : V) {n : ℝ} (hn : 0 < n) :
    ‖n • b + v‖ = n * ‖b + n⁻¹ • v‖ := by
  have h : n • b + v = n • (b + n⁻¹ • v) := by
    rw [smul_add, smul_smul, mul_inv_cancel₀ hn.ne', one_smul]
  rw [h, norm_smul, Real.norm_eq_abs, abs_of_pos hn]

theorem sep_from_mechanism (κ c : ℝ) (b v : V) {n : ℝ} (hn : 0 < n) :
    (κ / ‖b + n⁻¹ • v‖) * (c * ‖v‖ / n) = sep κ c b v n := by
  unfold sep
  rw [norm_smul_add_eq b v hn]
  ring

theorem sep_const_of_no_bias (κ c : ℝ) (v : V) (hv : v ≠ 0) (n : ℝ) :
    sep κ c 0 v n = κ * c := by
  unfold sep
  rw [smul_zero, zero_add]
  have : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv
  field_simp

theorem sep_lower (κ c : ℝ) (hκc : 0 ≤ κ * c) (b v : V) {n : ℝ} (hn : 0 ≤ n)
    (hden : 0 < ‖n • b + v‖) :
    κ * c * ‖v‖ / (n * ‖b‖ + ‖v‖) ≤ sep κ c b v n := by
  unfold sep
  have hle : ‖n • b + v‖ ≤ n * ‖b‖ + ‖v‖ := by
    calc ‖n • b + v‖ ≤ ‖n • b‖ + ‖v‖ := norm_add_le _ _
      _ = n * ‖b‖ + ‖v‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hn]
  exact div_le_div_of_nonneg_left (mul_nonneg hκc (norm_nonneg v)) hden hle

theorem sep_upper (κ c : ℝ) (hκc : 0 ≤ κ * c) (b v : V) {n : ℝ} (hn : 0 ≤ n)
    (hdom : ‖v‖ < n * ‖b‖) :
    sep κ c b v n ≤ κ * c * ‖v‖ / (n * ‖b‖ - ‖v‖) := by
  unfold sep
  have hge : n * ‖b‖ - ‖v‖ ≤ ‖n • b + v‖ := by
    have h1 : ‖n • b‖ ≤ ‖n • b + v‖ + ‖v‖ := by
      calc ‖n • b‖ = ‖(n • b + v) - v‖ := by rw [add_sub_cancel_right]
        _ ≤ ‖n • b + v‖ + ‖v‖ := norm_sub_le _ _
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hn] at h1
    linarith
  exact div_le_div_of_nonneg_left (mul_nonneg hκc (norm_nonneg v)) (by linarith) hge

theorem sep_mul_n_tendsto (κ c : ℝ) (b v : V) (hb : b ≠ 0) :
    Tendsto (fun n : ℝ => n * sep κ c b v n) atTop (𝓝 (κ * c * ‖v‖ / ‖b‖)) := by
  have hlim : Tendsto (fun n : ℝ => ‖b + n⁻¹ • v‖) atTop (𝓝 ‖b‖) := by
    have h0 : Tendsto (fun n : ℝ => n⁻¹ • v) atTop (𝓝 (0 : V)) := by
      have hinv : Tendsto (fun n : ℝ => n⁻¹) atTop (𝓝 (0 : ℝ)) := tendsto_inv_atTop_zero
      simpa using hinv.smul_const v
    simpa using (tendsto_const_nhds.add h0).norm
  have hb' : ‖b‖ ≠ 0 := norm_ne_zero_iff.mpr hb
  have hmain : Tendsto (fun n : ℝ => κ * c * ‖v‖ / ‖b + n⁻¹ • v‖) atTop
      (𝓝 (κ * c * ‖v‖ / ‖b‖)) := tendsto_const_nhds.div hlim hb'
  refine hmain.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with n hn
  unfold sep
  rw [norm_smul_add_eq b v hn]
  have hn' : n ≠ 0 := hn.ne'
  by_cases hz : ‖b + n⁻¹ • v‖ = 0
  · simp [hz]
  · field_simp

/-- Positive-limit form (panel 2): with `κ c > 0`, `b ≠ 0` and `v ≠ 0` the limit of `n · sep(n)`
is a strictly positive constant `L`, i.e. `sep(n) ~ L / n`. Without `v ≠ 0` (or with `κ c ≤ 0`)
the limit is `0` or negative and the `1/n` reading fails. -/
theorem sep_mul_n_tendsto_pos (κ c : ℝ) (hκc : 0 < κ * c) (b v : V) (hb : b ≠ 0) (hv : v ≠ 0) :
    Tendsto (fun n : ℝ => n * sep κ c b v n) atTop (𝓝 (κ * c * ‖v‖ / ‖b‖)) ∧
      0 < κ * c * ‖v‖ / ‖b‖ :=
  ⟨sep_mul_n_tendsto κ c b v hb,
    div_pos (mul_pos hκc (norm_pos_iff.2 hv)) (norm_pos_iff.2 hb)⟩

/-- Premise necessity / revival: a bias step scaled like the weights restores constancy. -/
theorem sep_const_of_scaled_bias (κ c : ℝ) (b v : V) (hbv : b + v ≠ 0) {n : ℝ} (hn : 0 < n) :
    (κ / ‖n⁻¹ • b + n⁻¹ • v‖) * (c * ‖v‖ / n) = κ * c * ‖v‖ / ‖b + v‖ := by
  rw [← smul_add, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.2 hn)]
  have h1 : ‖b + v‖ ≠ 0 := norm_ne_zero_iff.mpr hbv
  have h2 : n ≠ 0 := hn.ne'
  field_simp

/-- Non-vacuity: with `b = v = 1` in `ℝ` the separation genuinely decays (1/2 at `n = 1`,
1/4 at `n = 3`). -/
example : sep (1 : ℝ) 1 (1 : ℝ) 1 1 = 1 / 2 ∧ sep (1 : ℝ) 1 (1 : ℝ) 1 3 = 1 / 4 := by
  constructor <;> norm_num [sep]

/-- Every pure power law `C · n^(-α)` is geometric along doublings: `f n · f (4n) = f (2n)²`. -/
theorem power_law_geometric (C α n : ℝ) (hn : 0 < n) :
    (C * n ^ (-α)) * (C * (4 * n) ^ (-α)) = (C * (2 * n) ^ (-α)) ^ 2 := by
  have h2 : (2 * n) ^ (-α) = (2 : ℝ) ^ (-α) * n ^ (-α) := Real.mul_rpow (by norm_num) hn.le
  have h4 : (4 * n) ^ (-α) = (2 : ℝ) ^ (-α) * (2 * n) ^ (-α) := by
    rw [show (4 : ℝ) * n = 2 * (2 * n) by ring]
    exact Real.mul_rpow (by norm_num) (by positivity)
  rw [h4, h2]
  ring

theorem norm_smul_add_sq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (n : ℝ) (b v : E) :
    ‖n • b + v‖ ^ 2 = n ^ 2 * ‖b‖ ^ 2 + 2 * n * inner ℝ b v + ‖v‖ ^ 2 := by
  rw [norm_add_sq_real, norm_smul, real_inner_smul_left, mul_pow, Real.norm_eq_abs, sq_abs]
  ring

/-- T4 kill: under the mechanism, with a fixed bias component `b ≠ 0`, a variable component
`v ≠ 0` that the bias never cancels, and `κ c ≠ 0`, the separation is NOT a pure power law in
width at ANY exponent and prefactor. So a power law fitted at a few widths cannot be the scale
rule. Revival: remove the fixed bias (`sep_const_of_no_bias`) or scale it with width
(`sep_const_of_scaled_bias`); both make the separation constant (a power law with `α = 0`). -/
theorem sep_not_power_law {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (κ c : ℝ) (hκc : κ * c ≠ 0) (b v : E) (hb : b ≠ 0) (hv : v ≠ 0)
    (hfree : ∀ n : ℝ, 0 < n → n • b + v ≠ 0) :
    ¬ ∃ C α : ℝ, ∀ n : ℝ, 0 < n → sep κ c b v n = C * n ^ (-α) := by
  rintro ⟨C, α, h⟩
  have hB : 0 < ‖b‖ := norm_pos_iff.2 hb
  have hW : 0 < ‖v‖ := norm_pos_iff.2 hv
  have hK2 : (κ * c * ‖v‖) ^ 2 ≠ 0 := pow_ne_zero 2 (mul_ne_zero hκc hW.ne')
  have key : ∀ n : ℝ, 0 < n →
      ‖n • b + v‖ * ‖(4 * n) • b + v‖ = ‖(2 * n) • b + v‖ ^ 2 := by
    intro n hn
    have g := power_law_geometric C α n hn
    rw [← h n hn, ← h (4 * n) (by positivity), ← h (2 * n) (by positivity)] at g
    unfold sep at g
    have d1 := norm_pos_iff.2 (hfree n hn)
    have d4 := norm_pos_iff.2 (hfree (4 * n) (by positivity))
    have d2 := norm_pos_iff.2 (hfree (2 * n) (by positivity))
    rw [div_mul_div_comm, div_pow, div_eq_div_iff (by positivity) (by positivity)] at g
    apply mul_left_cancel₀ hK2
    linear_combination -g
  have poly : ∀ n : ℝ, 0 < n →
      (n ^ 2 * ‖b‖ ^ 2 + 2 * n * inner ℝ b v + ‖v‖ ^ 2) *
          ((4 * n) ^ 2 * ‖b‖ ^ 2 + 2 * (4 * n) * inner ℝ b v + ‖v‖ ^ 2) =
        ((2 * n) ^ 2 * ‖b‖ ^ 2 + 2 * (2 * n) * inner ℝ b v + ‖v‖ ^ 2) ^ 2 := by
    intro n hn
    have k2 : (‖n • b + v‖ * ‖(4 * n) • b + v‖) ^ 2 = (‖(2 * n) • b + v‖ ^ 2) ^ 2 := by
      rw [key n hn]
    rw [mul_pow, norm_smul_add_sq, norm_smul_add_sq, norm_smul_add_sq] at k2
    exact k2
  have p1 := poly 1 (by norm_num)
  have p2 := poly 2 (by norm_num)
  have p3 := poly 3 (by norm_num)
  have hBW : ‖b‖ ^ 2 * ‖v‖ ^ 2 = 0 := by
    linear_combination (4 * p2 - 5 * p1 - p3) / 18
  have : 0 < ‖b‖ ^ 2 * ‖v‖ ^ 2 := by positivity
  linarith

/-- Natural-width form (panel 2): widths are positive integers, so the kill must not rely on
the power law holding at every positive real. Requiring it only at natural widths (and the
no-cancellation premise only there) still refutes it; the proof uses widths
`1, 2, 3, 4, 6, 8, 12` only. -/
theorem sep_not_power_law_nat {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (κ c : ℝ) (hκc : κ * c ≠ 0) (b v : E) (hb : b ≠ 0) (hv : v ≠ 0)
    (hfree : ∀ m : ℕ, 0 < m → (m : ℝ) • b + v ≠ 0) :
    ¬ ∃ C α : ℝ, ∀ m : ℕ, 0 < m → sep κ c b v m = C * (m : ℝ) ^ (-α) := by
  rintro ⟨C, α, h⟩
  have hB : 0 < ‖b‖ := norm_pos_iff.2 hb
  have hW : 0 < ‖v‖ := norm_pos_iff.2 hv
  have hK2 : (κ * c * ‖v‖) ^ 2 ≠ 0 := pow_ne_zero 2 (mul_ne_zero hκc hW.ne')
  have key : ∀ m : ℕ, 0 < m →
      ‖(m : ℝ) • b + v‖ * ‖(4 * (m : ℝ)) • b + v‖ = ‖(2 * (m : ℝ)) • b + v‖ ^ 2 := by
    intro m hm
    have hn : (0 : ℝ) < m := by exact_mod_cast hm
    have g := power_law_geometric C α m hn
    have e1 := h m hm
    have e4 := h (4 * m) (by omega)
    have e2 := h (2 * m) (by omega)
    push_cast at e4 e2
    rw [← e1, ← e4, ← e2] at g
    unfold sep at g
    have d1 := norm_pos_iff.2 (hfree m hm)
    have d4 := norm_pos_iff.2 (hfree (4 * m) (by omega))
    have d2 := norm_pos_iff.2 (hfree (2 * m) (by omega))
    push_cast at d4 d2
    rw [div_mul_div_comm, div_pow, div_eq_div_iff (by positivity) (by positivity)] at g
    apply mul_left_cancel₀ hK2
    linear_combination -g
  have poly : ∀ m : ℕ, 0 < m →
      ((m : ℝ) ^ 2 * ‖b‖ ^ 2 + 2 * (m : ℝ) * inner ℝ b v + ‖v‖ ^ 2) *
          ((4 * (m : ℝ)) ^ 2 * ‖b‖ ^ 2 + 2 * (4 * (m : ℝ)) * inner ℝ b v + ‖v‖ ^ 2) =
        ((2 * (m : ℝ)) ^ 2 * ‖b‖ ^ 2 + 2 * (2 * (m : ℝ)) * inner ℝ b v + ‖v‖ ^ 2) ^ 2 := by
    intro m hm
    have k2 : (‖(m : ℝ) • b + v‖ * ‖(4 * (m : ℝ)) • b + v‖) ^ 2 =
        (‖(2 * (m : ℝ)) • b + v‖ ^ 2) ^ 2 := by rw [key m hm]
    rw [mul_pow, norm_smul_add_sq, norm_smul_add_sq, norm_smul_add_sq] at k2
    exact k2
  have p1 := poly 1 (by norm_num)
  have p2 := poly 2 (by norm_num)
  have p3 := poly 3 (by norm_num)
  simp only [Nat.cast_one, Nat.cast_ofNat] at p1 p2 p3
  have hBW : ‖b‖ ^ 2 * ‖v‖ ^ 2 = 0 := by
    linear_combination (4 * p2 - 5 * p1 - p3) / 18
  have : 0 < ‖b‖ ^ 2 * ‖v‖ ^ 2 := by positivity
  linarith

/-- Non-vacuity of `sep_not_power_law`: its premises hold for `b = v = 1` in `ℝ`. -/
example : (1 : ℝ) * 1 ≠ 0 ∧ (1 : ℝ) ≠ 0 ∧ ∀ n : ℝ, 0 < n → n • (1 : ℝ) + 1 ≠ 0 := by
  refine ⟨by norm_num, by norm_num, fun n hn => ?_⟩
  simp only [smul_eq_mul, mul_one]
  exact (by linarith : (0 : ℝ) < n + 1).ne'

end CognitiveCore
