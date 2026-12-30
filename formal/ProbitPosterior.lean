import InputConvex
import ProjectedGradient

/-! The posterior of the source inversion is log-concave (Section 6.2). -/

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

namespace IcnnLift

theorem Φ_eq_integral (x : ℝ) : Φ x = ∫ t in Iic x, gaussianPDFReal 0 1 t := by
  rw [Φ, cdf_eq_real, measureReal_def, gaussianReal_apply_eq_integral 0 one_ne_zero,
    ENNReal.toReal_ofReal (integral_nonneg fun t => gaussianPDFReal_nonneg 0 1 t)]

theorem hasDerivAt_pdf (x : ℝ) :
    HasDerivAt (gaussianPDFReal 0 1) (-x * gaussianPDFReal 0 1 x) x := by
  have h : HasDerivAt (fun x : ℝ => -(x - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ))) (-x) x := by
    refine (((((hasDerivAt_id x).sub_const 0).pow 2).neg).div_const _).congr_deriv ?_
    simp only [id, NNReal.coe_one]
    ring
  rw [gaussianPDFReal_def]
  exact (h.exp.const_mul _).congr_deriv (by ring)

theorem continuous_pdf : Continuous (gaussianPDFReal 0 1) :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_pdf x).continuousAt

theorem hasDerivAt_Φ (x : ℝ) : HasDerivAt Φ (gaussianPDFReal 0 1 x) x := by
  have hi := integrable_gaussianPDFReal 0 1
  have h : Φ = fun x => Φ 0 + ∫ t in (0 : ℝ)..x, gaussianPDFReal 0 1 t := by
    funext x
    rw [Φ_eq_integral, Φ_eq_integral, ← intervalIntegral.integral_Iic_sub_Iic hi.integrableOn
      hi.integrableOn]
    ring
  rw [h]
  exact (continuous_pdf.integral_hasStrictDerivAt 0 x).hasDerivAt.const_add _

theorem mul_Φ_add_pdf_nonneg (x : ℝ) : 0 ≤ x * Φ x + gaussianPDFReal 0 1 x := by
  have hint : Integrable fun t => -t * gaussianPDFReal 0 1 t := by
    have := (memLp_id_gaussianReal (μ := 0) (v := 1) 1).integrable le_rfl
    rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, integrable_withDensity_iff_integrable_smul₀'
      (measurable_gaussianPDF 0 1).aemeasurable (.of_forall fun _ => gaussianPDF_lt_top)] at this
    refine this.neg.congr (.of_forall fun t => ?_)
    simp [toReal_gaussianPDF, mul_comm]
  have hlim : Tendsto (gaussianPDFReal 0 1) atBot (𝓝 0) :=
    tendsto_zero_of_hasDerivAt_of_integrableOn_Iic (a := x) (fun t _ => hasDerivAt_pdf t)
      hint.integrableOn (integrable_gaussianPDFReal 0 1).integrableOn
  have h1 : ∫ t in Iic x, -t * gaussianPDFReal 0 1 t = gaussianPDFReal 0 1 x := by
    rw [integral_Iic_of_hasDerivAt_of_tendsto continuous_pdf.continuousWithinAt
      (fun t _ => hasDerivAt_pdf t) hint.integrableOn hlim, sub_zero]
  have h2 : ∫ t in Iic x, -x * gaussianPDFReal 0 1 t ≤ ∫ t in Iic x, -t * gaussianPDFReal 0 1 t :=
    setIntegral_mono_on ((integrable_gaussianPDFReal 0 1).const_mul _).integrableOn
      hint.integrableOn measurableSet_Iic fun t ht =>
        mul_le_mul_of_nonneg_right (neg_le_neg ht) (gaussianPDFReal_nonneg 0 1 t)
  rw [integral_const_mul, ← Φ_eq_integral, h1] at h2
  linarith

theorem convexOn_neg_log_Φ : ConvexOn ℝ univ fun x => -Real.log (Φ x) := by
  have h1 (x : ℝ) : HasDerivAt (fun x => -Real.log (Φ x)) (-(gaussianPDFReal 0 1 x / Φ x)) x :=
    ((hasDerivAt_Φ x).log (Φ_pos x).ne').neg
  have h2 : deriv (fun x => -Real.log (Φ x)) = fun x => -(gaussianPDFReal 0 1 x / Φ x) :=
    funext fun x => (h1 x).deriv
  refine Monotone.convexOn_univ_of_deriv (fun x => (h1 x).differentiableAt) ?_
  have h3 (x : ℝ) := ((hasDerivAt_pdf x).div (hasDerivAt_Φ x) (Φ_pos x).ne').neg
  rw [h2]
  refine monotone_of_deriv_nonneg (fun x => (h3 x).differentiableAt) fun x => ?_
  refine le_of_le_of_eq ?_ (h3 x).deriv.symm
  rw [neg_nonneg]
  refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)
  nlinarith [mul_nonneg (gaussianPDFReal_nonneg 0 1 x) (mul_Φ_add_pdf_nonneg x)]

/-- The negative logarithm of the posterior density is convex. -/
theorem posterior_logConcave {ι κ : Type*} [Fintype ι] [Fintype κ] (p : κ → (ι → ℝ) →ₗ[ℝ] ℝ)
    (y : κ → ℝ) (ν : ℝ) :
    ConvexOn ℝ univ fun x : ι → ℝ =>
      1 / 2 * ∑ i, x i ^ 2 - ∑ k, Real.log (Φ (y k * p k x / ν)) := by
  have h1 := convexOn_sum Finset.univ fun i : ι =>
    (even_two.convexOn_pow (𝕜 := ℝ)).comp_linearMap (LinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i)
  have h2 := convexOn_sum Finset.univ fun k => convexOn_neg_log_Φ.comp_linearMap ((y k / ν) • p k)
  refine ((h1.smul (c := 1 / 2) (by norm_num)).add h2).congr fun x _ => ?_
  simp [sub_eq_add_neg, div_mul_eq_mul_div]

end IcnnLift
