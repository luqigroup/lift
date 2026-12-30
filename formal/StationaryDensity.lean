import KramersExitTime

/-! A variance `D = σ²` of the update that changes across the barrier (Proposition 4). -/

open MeasureTheory Set
open scoped Topology

namespace IcnnLift

variable {L D : ℝ → ℝ} {w₀ wmin wmax w₁ η : ℝ}

/-- The exponent of the stationary density from `wmin` to `w`. -/
noncomputable def densityExponent (η : ℝ) (L D : ℝ → ℝ) (wmin w : ℝ) : ℝ :=
  2 / η * ∫ u in wmin..w, deriv L u / D u

/-- The stationary densities without a net flow of probability. -/
theorem stationary_density (hη : 0 < η) (hm : wmin ∈ Ioo w₀ w₁)
    (hL : ContinuousOn (deriv L) (Ioo w₀ w₁)) (hD : ContinuousOn D (Ioo w₀ w₁))
    (hD₀ : ∀ w ∈ Ioo w₀ w₁, 0 < D w) (π : ℝ → ℝ) :
    (∀ w ∈ Ioo w₀ w₁, HasDerivAt (fun w => η / 2 * (D w * π w)) (-(deriv L w * π w)) w) ↔
      ∃ C, ∀ w ∈ Ioo w₀ w₁, π w = C * (1 / D w * Real.exp (-densityExponent η L D wmin w)) := by
  have hE (w : ℝ) (hw : w ∈ Ioo w₀ w₁) :
      HasDerivAt (densityExponent η L D wmin) (2 / η * (deriv L w / D w)) w := by
    have hq : ContinuousOn (fun u => deriv L u / D u) (Ioo w₀ w₁) :=
      hL.div hD fun u hu => (hD₀ u hu).ne'
    exact (intervalIntegral.integral_hasDerivAt_right
      (hq.mono (ordConnected_Ioo.uIcc_subset hm hw)).intervalIntegrable
      (hq.stronglyMeasurableAtFilter isOpen_Ioo w hw)
      (hq.continuousAt (isOpen_Ioo.mem_nhds hw))).const_mul (2 / η)
  constructor
  · intro h
    let F : ℝ → ℝ := fun w => η / 2 * (D w * π w) * Real.exp (densityExponent η L D wmin w)
    have hF (w : ℝ) (hw : w ∈ Ioo w₀ w₁) : HasDerivAt F 0 w := by
      refine ((h w hw).mul (hE w hw).exp).congr_deriv ?_
      have := (hD₀ w hw).ne'
      field_simp
      ring
    refine ⟨2 / η * F wmin, fun w hw => ?_⟩
    have : F w = F wmin := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
      (fun y hy => (hF y hy).differentiableAt.differentiableWithinAt) (fun y hy => (hF y hy).deriv)
      hw hm
    have hD' := (hD₀ w hw).ne'
    rw [← this, Real.exp_neg]
    simp only [F]
    field_simp
  · rintro ⟨C, hC⟩ w hw
    refine (((hE w hw).neg.exp.const_mul (η / 2 * C)).congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [isOpen_Ioo.mem_nhds hw] with y hy
      have := (hD₀ y hy).ne'
      rw [hC y hy, Pi.neg_apply]
      field_simp
    · have := (hD₀ w hw).ne'
      rw [hC w hw, Pi.neg_apply]
      field_simp

/-- The exponent as a logarithm of the ratio of `σ² π` at the minimum and at the top. -/
theorem densityExponent_eq_log {C : ℝ} (hC : 0 < C) (hD₁ : 0 < D wmin) (hD₂ : 0 < D wmax) :
    let π := fun w => C * (1 / D w * Real.exp (-densityExponent η L D wmin w))
    densityExponent η L D wmin wmax = Real.log (D wmin * π wmin / (D wmax * π wmax)) := by
  have h : D wmin * (C * (1 / D wmin * Real.exp (-densityExponent η L D wmin wmin)))
      / (D wmax * (C * (1 / D wmax * Real.exp (-densityExponent η L D wmin wmax))))
      = Real.exp (densityExponent η L D wmin wmax) := by
    have h0 : densityExponent η L D wmin wmin = 0 := by simp [densityExponent]
    rw [h0, neg_zero, Real.exp_zero, Real.exp_neg]
    field_simp
  simp only [h, Real.log_exp]

/-- The exponent for a constant variance `v`. -/
theorem densityExponent_const {w : ℝ} (hd : ∀ u ∈ uIcc wmin w, DifferentiableAt ℝ L u)
    (hL : ContinuousOn (deriv L) (uIcc wmin w)) (v : ℝ) :
    densityExponent η L (fun _ => v) wmin w = 2 * (L w - L wmin) / (η * v) := by
  rw [densityExponent, intervalIntegral.integral_div,
    intervalIntegral.integral_deriv_eq_sub hd hL.intervalIntegrable]
  ring

/-- **Proposition 4**, variance that changes across the barrier. -/
theorem varying_variance (hη : 0 < η) (hB : Barrier L w₀ wmin wmax w₁)
    (hL : ContinuousOn (deriv L) (Icc wmin wmax)) (hD : ContinuousOn D (Icc wmin wmax)) {lo hi : ℝ}
    (hlo : 0 < lo) (h : ∀ w ∈ Icc wmin wmax, lo ≤ D w ∧ D w ≤ hi) :
    2 * (L wmax - L wmin) / (η * hi) ≤ densityExponent η L D wmin wmax ∧
      densityExponent η L D wmin wmax ≤ 2 * (L wmax - L wmin) / (η * lo) := by
  have hle := hB.wmin_lt.le
  have hd' (u : ℝ) (hu : u ∈ Icc wmin wmax) : DifferentiableAt ℝ L u :=
    hB.differentiableAt u ⟨hB.lt_wmin.trans_le hu.1, hu.2.trans_lt hB.wmax_lt⟩
  have hd (u : ℝ) (hu : u ∈ Icc wmin wmax) : 0 ≤ deriv L u := by
    rw [← (hd' u hu).derivWithin (uniqueDiffOn_Icc hB.wmin_lt u hu)]
    exact hB.monotoneOn.derivWithin_nonneg
  have hc (v : ℝ) := densityExponent_const (η := η) (by rwa [uIcc_of_le hle])
    (by rwa [uIcc_of_le hle]) v
  have hi' {f : ℝ → ℝ} (hf : ContinuousOn f (Icc wmin wmax)) :
      IntervalIntegrable f volume wmin wmax :=
    (hf.mono (uIcc_of_le hle).subset).intervalIntegrable
  have hq := hi' (hL.div hD fun u hu => (hlo.trans_le (h u hu).1).ne')
  rw [← hc, ← hc]
  constructor <;> refine mul_le_mul_of_nonneg_left (intervalIntegral.integral_mono_on hle ?_ ?_
    fun u hu => ?_) (by positivity)
  · exact hi' (hL.div_const hi)
  · exact hq
  · exact div_le_div_of_nonneg_left (hd u hu) (hlo.trans_le (h u hu).1) (h u hu).2
  · exact hq
  · exact hi' (hL.div_const lo)
  · exact div_le_div_of_nonneg_left (hd u hu) hlo (h u hu).1

/-- The exponent is smaller when the least variance is above the largest one of the other method. -/
theorem densityExponent_lt (hη : 0 < η) (hB : Barrier L w₀ wmin wmax w₁)
    (hL : ContinuousOn (deriv L) (Icc wmin wmax)) {D₀ : ℝ → ℝ}
    (hD : ContinuousOn D (Icc wmin wmax)) (hD₀ : ContinuousOn D₀ (Icc wmin wmax)) {lo hi : ℝ}
    (h₀ : ∀ w ∈ Icc wmin wmax, 0 < D₀ w ∧ D₀ w ≤ hi) (hlt : hi < lo)
    (h : ∀ w ∈ Icc wmin wmax, lo ≤ D w) :
    densityExponent η L D wmin wmax < densityExponent η L D₀ wmin wmax := by
  have hm : wmin ∈ Icc wmin wmax := left_mem_Icc.2 hB.wmin_lt.le
  have hhi : 0 < hi := (h₀ _ hm).1.trans_le (h₀ _ hm).2
  obtain ⟨l₀, hl₀, hl⟩ : ∃ l > 0, ∀ w ∈ Icc wmin wmax, l ≤ D₀ w := by
    obtain ⟨u, hu, hmin⟩ := isCompact_Icc.exists_isMinOn ⟨_, hm⟩ hD₀
    exact ⟨D₀ u, (h₀ u hu).1, fun w hw => hmin hw⟩
  obtain ⟨u, hu, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨_, hm⟩ hD
  have h1 := (varying_variance hη hB hL hD (hhi.trans hlt) fun w hw => ⟨h w hw, hmax hw⟩).2
  have h2 := (varying_variance hη hB hL hD₀ hl₀ fun w hw => ⟨hl w hw, (h₀ w hw).2⟩).1
  have hα : 0 < 2 * (L wmax - L wmin) := by linarith [hB.lt]
  exact h1.trans_lt ((div_lt_div_of_pos_left hα (by positivity) (by gcongr)).trans_le h2)

end IcnnLift
