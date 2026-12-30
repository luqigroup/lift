import UpdateCovariance

/-! Steps multiplied by a preconditioner `p` that depends on the mini-batches of earlier steps
(Proposition 2, Appendix A.4). -/

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

namespace IcnnLift

section Conditional

variable {Ω : Type*} {𝓖 mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsProbabilityMeasure P]

/-- The mean and the variance of a step, given the mini-batches of earlier steps (`𝓖`). -/
theorem condExp_condVar_step (h𝓖 : 𝓖 ≤ mΩ) {p G : Ω → ℝ}
    (hp : StronglyMeasurable[𝓖] p) (hp2 : MemLp p 2 P) (hG : Measurable G) (hG2 : MemLp G 2 P)
    (hi : Indep (MeasurableSpace.comap G inferInstance) 𝓖 P) (η : ℝ) :
    P[fun ω => -(η * p ω * G ω) | 𝓖] =ᵐ[P] (fun ω => -(η * p ω * ∫ ω, G ω ∂P)) ∧
      Var[fun ω => -(η * p ω * G ω); P | 𝓖] =ᵐ[P] fun ω => η ^ 2 * p ω ^ 2 * Var[G; P] := by
  have hGle : MeasurableSpace.comap G inferInstance ≤ mΩ := hG.comap_le
  have hind : p ⟂ᵢ[P] G :=
    (indep_of_indep_of_le_right hi hp.measurable.comap_le).symm
  have hconst {q : ℝ → ℝ} (hq : Measurable q) {r : Ω → ℝ} (hr : StronglyMeasurable[𝓖] r)
      (hqG : Integrable (fun ω => q (G ω)) P) (hrq : Integrable (fun ω => r ω * q (G ω)) P) :
      P[fun ω => r ω * q (G ω) | 𝓖] =ᵐ[P] fun ω => r ω * ∫ ω, q (G ω) ∂P := by
    have h1 := condExp_mul_of_stronglyMeasurable_left hr hrq hqG
    have h2 : P[fun ω => q (G ω) | 𝓖] =ᵐ[P] _ := condExp_indep_eq hGle h𝓖
      (hq.comp (comap_measurable G)).stronglyMeasurable hi
    filter_upwards [h1, h2] with ω h1 h2
    rw [← h2]
    exact h1
  have hmean : P[fun ω => -(η * p ω * G ω) | 𝓖] =ᵐ[P] fun ω => -(η * p ω * ∫ ω, G ω ∂P) := by
    have := hconst measurable_id (r := fun ω => -(η * p ω)) (hp.const_mul η).neg
      (hG2.integrable one_le_two) ((hp2.const_mul η).neg.integrable_mul hG2)
    simpa only [id, neg_mul] using this
  refine ⟨hmean, ?_⟩
  set m := ∫ ω, G ω ∂P
  have hsq : (fun ω => (-(η * p ω * G ω)) - P[fun ω => -(η * p ω * G ω) | 𝓖] ω) ^ 2
      =ᵐ[P] fun ω => η ^ 2 * p ω ^ 2 * (G ω - m) ^ 2 := by
    filter_upwards [hmean] with ω h
    simp only [Pi.pow_apply, h]
    ring
  have hq : Measurable fun x : ℝ => (x - m) ^ 2 := by fun_prop
  have hint : Integrable (fun ω => (G ω - m) ^ 2) P := (hG2.sub (memLp_const m)).integrable_sq
  have hr : StronglyMeasurable[𝓖] fun ω => η ^ 2 * p ω ^ 2 := (hp.pow 2).const_mul _
  have hrq : Integrable (fun ω => η ^ 2 * p ω ^ 2 * (G ω - m) ^ 2) P := by
    have := (hind.comp (measurable_id.pow_const 2) hq).integrable_mul hp2.integrable_sq hint
    exact (this.const_mul (η ^ 2)).congr (.of_forall fun ω => (mul_assoc _ _ _).symm)
  rw [variance_eq_integral hG.aemeasurable]
  exact (condExp_congr_ae hsq).trans (hconst hq hr hint hrq)

/-- **Proposition 2**, the variance of Theorem 1 for preconditioned steps. -/
theorem variance_update_precond {𝓧 ι : Type*} [DecidableEq ι] [Fintype ι] {S : Iteration Ω 𝓧 ι}
    [IsProbabilityMeasure S.P] (h𝓖 : 𝓖 ≤ mΩ) {p : Ω → ℝ}
    (hp : StronglyMeasurable[𝓖] p) (hp2 : MemLp p 2 S.P)
    (hδ : ∀ j, MemLp (fun ω => S.δ ω j) 2 S.P) (h₀ : ∀ j, MemLp (fun ω => S.g₀ ω j) 2 S.P)
    (hr : ∀ j, MemLp (fun ω => S.r ω j) 2 S.P) {j : ι} (hm : Measurable fun ω => S.g ω j)
    (hi : Indep (MeasurableSpace.comap (fun ω => S.g ω j) inferInstance) 𝓖 S.P) (η : ℝ) :
    Var[fun ω => -(η * p ω * S.g ω j); S.P | 𝓖] =ᵐ[S.P] fun ω => η ^ 2 * p ω ^ 2 *
      (Var[fun ω => S.g₀ ω j; S.P] + S.c j
        + Var[fun ω => (S.H.mulVec (S.δ ω)) j; S.P] + S.ϱ j) := by
  obtain ⟨h1, h2⟩ := Iteration.variance_update hδ h₀ hr j
  rw [← h2]
  exact (condExp_condVar_step h𝓖 hp hp2 hm h1 hi η).2

end Conditional

section Adam

/-- The exponent `2 α / (η p v)` at the variance `v` for `p = (√(γ² + v) + ε)⁻¹`. -/
noncomputable def adamExponent (α η γ ε v : ℝ) : ℝ := 2 * α / (η * (√(γ ^ 2 + v) + ε)⁻¹ * v)

/-- The derivative of `v (γ² + v)^(-1/2)`. -/
theorem hasDerivAt_normalized_variance {γ v : ℝ} (hv : 0 < v) :
    HasDerivAt (fun v => v * (√(γ ^ 2 + v))⁻¹)
      ((2 * γ ^ 2 + v) / (2 * (γ ^ 2 + v) ^ (3 / 2 : ℝ))) v := by
  have h : 0 < γ ^ 2 + v := by positivity
  have hs : 0 < √(γ ^ 2 + v) := Real.sqrt_pos.2 h
  refine ((hasDerivAt_id v).mul ((((hasDerivAt_id v).const_add (γ ^ 2)).sqrt h.ne').inv
    hs.ne')).congr_deriv ?_
  rw [show (3 / 2 : ℝ) = 1 + 1 / 2 by norm_num, Real.rpow_add h, Real.rpow_one, ← Real.sqrt_eq_rpow]
  simp only [id, Pi.inv_apply]
  have h2 := Real.sq_sqrt h.le
  field_simp
  rw [h2]
  ring

/-- The ratio of the two exponents is between `√κ` and `κ` for the ratio `κ` of the variances. -/
theorem adamExponent_ratio {α η γ ε v₀ v : ℝ} (hα : 0 < α) (hη : 0 < η) (hε : 0 ≤ ε) (h₀ : 0 < v₀)
    (h : v₀ ≤ v) :
    adamExponent α η γ ε v₀ / adamExponent α η γ ε v
        = v / v₀ * ((√(γ ^ 2 + v₀) + ε) / (√(γ ^ 2 + v) + ε)) ∧
      √(v / v₀) ≤ adamExponent α η γ ε v₀ / adamExponent α η γ ε v ∧
      adamExponent α η γ ε v₀ / adamExponent α η γ ε v ≤ v / v₀ := by
  have hv : 0 < v := h₀.trans_le h
  have hs₀ : 0 < √(γ ^ 2 + v₀) + ε := by positivity
  have hs : 0 < √(γ ^ 2 + v) + ε := by positivity
  have he : adamExponent α η γ ε v₀ / adamExponent α η γ ε v
      = v / v₀ * ((√(γ ^ 2 + v₀) + ε) / (√(γ ^ 2 + v) + ε)) := by
    unfold adamExponent
    field_simp
  have hκ : 1 ≤ v / v₀ := (one_le_div h₀).2 h
  have hκ' : 1 ≤ √(v / v₀) := Real.one_le_sqrt.2 hκ
  refine ⟨he, ?_, ?_⟩ <;> rw [he]
  · have h1 : √(γ ^ 2 + v) + ε ≤ √(v / v₀) * (√(γ ^ 2 + v₀) + ε) := by
      rw [mul_add, ← Real.sqrt_mul (by positivity)]
      refine add_le_add (Real.sqrt_le_sqrt ?_) (le_mul_of_one_le_left hε hκ')
      rw [mul_add, div_mul_cancel₀ _ h₀.ne']
      nlinarith [sq_nonneg γ]
    rw [← mul_div_assoc, le_div_iff₀ hs]
    calc √(v / v₀) * (√(γ ^ 2 + v) + ε)
        ≤ √(v / v₀) * (√(v / v₀) * (√(γ ^ 2 + v₀) + ε)) := by gcongr
      _ = v / v₀ * (√(γ ^ 2 + v₀) + ε) := by
          rw [← mul_assoc, Real.mul_self_sqrt (by positivity)]
  · exact mul_le_of_le_one_right (by positivity)
      ((div_le_one hs).2 (add_le_add_left (Real.sqrt_le_sqrt (by linarith)) ε))

/-- The method with the larger variance keeps the smaller exponent. -/
theorem adamExponent_lt {α η γ ε v₀ v : ℝ} (hα : 0 < α) (hη : 0 < η) (hε : 0 ≤ ε) (h₀ : 0 < v₀)
    (h : v₀ < v) : adamExponent α η γ ε v < adamExponent α η γ ε v₀ := by
  have hv : 0 < v := h₀.trans h
  have h1 := (adamExponent_ratio (γ := γ) hα hη hε h₀ h.le).2.1
  have h2 : 1 < √(v / v₀) := Real.lt_sqrt_of_sq_lt (by rw [one_pow]; exact (one_lt_div h₀).2 h)
  have hpos : 0 < adamExponent α η γ ε v := by unfold adamExponent; positivity
  exact (one_lt_div hpos).1 (h2.trans_le h1)

end Adam

end IcnnLift
