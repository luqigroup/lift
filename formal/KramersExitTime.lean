import Mathlib

/-! The time to cross a barrier of the loss (Theorem 2, Proposition 2). Dynkin's formula is the
hypothesis `DynkinFormula`, as in Assumption 3. -/

open MeasureTheory Set Filter
open scoped Topology

namespace IcnnLift

/-- **Assumption 2**, barrier. -/
structure Barrier (L : ℝ → ℝ) (w₀ wmin wmax w₁ : ℝ) : Prop where
  continuousOn : ContinuousOn L (Icc w₀ w₁)
  differentiableAt : ∀ w ∈ Ioo w₀ w₁, DifferentiableAt ℝ L w
  lt_wmin : w₀ < wmin
  wmin_lt : wmin < wmax
  wmax_lt : wmax < w₁
  min_le : ∀ w ∈ Icc w₀ w₁, L wmin ≤ L w
  le_max : ∀ w ∈ Icc w₀ w₁, L w ≤ L wmax
  lt : L wmin < L wmax
  monotoneOn : MonotoneOn L (Icc wmin wmax)

/-- **Assumption 3**, for the time `T` of the diffusion `dw = -m(w) dt + √v dB`. -/
structure DynkinFormula (v : ℝ) (m : ℝ → ℝ) (w₀ w₁ : ℝ) (T : ℝ → ℝ) : Prop where
  continuousOn : ContinuousOn T (Icc w₀ w₁)
  differentiableAt : ∀ x ∈ Ioo w₀ w₁, DifferentiableAt ℝ T x
  differentiableAt_deriv : ∀ x ∈ Ioo w₀ w₁, DifferentiableAt ℝ (deriv T) x
  equation : ∀ x ∈ Ioo w₀ w₁, 1 / 2 * v * deriv (deriv T) x - m x * deriv T x = -1
  stopped : T w₁ = 0
  reflected : Tendsto (deriv T) (𝓝[>] w₀) (𝓝 0)

noncomputable def speedIntegral (v : ℝ) (L : ℝ → ℝ) (w₀ y : ℝ) : ℝ :=
  ∫ z in w₀..y, Real.exp (-(2 * L z / v))

/-- The time to cross the barrier as a double integral. -/
noncomputable def meanExitTime (v : ℝ) (L : ℝ → ℝ) (w₀ w₁ x : ℝ) : ℝ :=
  2 / v * ∫ y in x..w₁, Real.exp (2 * L y / v) * speedIntegral v L w₀ y

section Integral

variable {v w₀ w₁ x : ℝ} {L : ℝ → ℝ}

theorem continuousOn_speedIntegral (h : w₀ ≤ w₁) (hL : ContinuousOn L (Icc w₀ w₁)) :
    ContinuousOn (speedIntegral v L w₀) (Icc w₀ w₁) := by
  have hc : ContinuousOn (fun z => Real.exp (-(2 * L z / v))) (Icc w₀ w₁) := by fun_prop
  have := intervalIntegral.continuousOn_primitive_interval (μ := volume) (a := w₀) (b := w₁)
    (by rw [uIcc_of_le h]; exact hc.integrableOn_Icc)
  rwa [uIcc_of_le h] at this

theorem continuousOn_integrand (h : w₀ ≤ w₁) (hL : ContinuousOn L (Icc w₀ w₁)) :
    ContinuousOn (fun y => Real.exp (2 * L y / v) * speedIntegral v L w₀ y) (Icc w₀ w₁) :=
  (by fun_prop : ContinuousOn (fun y => Real.exp (2 * L y / v)) _).mul
    (continuousOn_speedIntegral h hL)

theorem speedIntegral_nonneg {y : ℝ} (h : w₀ ≤ y) : 0 ≤ speedIntegral v L w₀ y :=
  intervalIntegral.integral_nonneg h fun _ _ => (Real.exp_pos _).le

theorem continuousOn_meanExitTime (h : w₀ ≤ w₁) (hL : ContinuousOn L (Icc w₀ w₁)) :
    ContinuousOn (meanExitTime v L w₀ w₁) (Icc w₀ w₁) := by
  have := intervalIntegral.continuousOn_primitive_interval_left (μ := volume) (a := w₀) (b := w₁)
    (by rw [uIcc_of_le h]; exact (continuousOn_integrand (v := v) h hL).integrableOn_Icc)
  rw [uIcc_of_le h] at this
  exact continuousOn_const.mul this

theorem hasDerivAt_primitive {f : ℝ → ℝ} (hf : ContinuousOn f (Icc w₀ w₁)) (hx : x ∈ Ioo w₀ w₁) :
    HasDerivAt (fun u => ∫ y in w₀..u, f y) (f x) x ∧
      HasDerivAt (fun u => ∫ y in u..w₁, f y) (-f x) x := by
  have hm := (hf.mono Ioo_subset_Icc_self).stronglyMeasurableAtFilter isOpen_Ioo (μ := volume) x hx
  have hc := (hf.mono Ioo_subset_Icc_self).continuousAt (isOpen_Ioo.mem_nhds hx)
  constructor
  · refine intervalIntegral.integral_hasDerivAt_right (hf.mono ?_).intervalIntegrable hm hc
    rw [uIcc_of_le hx.1.le]
    exact Icc_subset_Icc le_rfl hx.2.le
  · refine intervalIntegral.integral_hasDerivAt_left (hf.mono ?_).intervalIntegrable hm hc
    rw [uIcc_of_le hx.2.le]
    exact Icc_subset_Icc hx.1.le le_rfl

theorem hasDerivAt_meanExitTime (hL : ContinuousOn L (Icc w₀ w₁)) (hx : x ∈ Ioo w₀ w₁) :
    HasDerivAt (meanExitTime v L w₀ w₁)
      (-(2 / v) * (Real.exp (2 * L x / v) * speedIntegral v L w₀ x)) x := by
  have h := (hasDerivAt_primitive (continuousOn_integrand (v := v) (hx.1.trans hx.2).le hL) hx).2
  exact (h.const_mul (2 / v)).congr_deriv (by ring)

theorem hasDerivAt_deriv_meanExitTime (hL : ContinuousOn L (Icc w₀ w₁))
    (hd : DifferentiableAt ℝ L x) (hx : x ∈ Ioo w₀ w₁) :
    HasDerivAt (deriv (meanExitTime v L w₀ w₁))
      (2 * deriv L x / v * deriv (meanExitTime v L w₀ w₁) x - 2 / v) x := by
  have hc : ContinuousOn (fun z => Real.exp (-(2 * L z / v))) (Icc w₀ w₁) := by fun_prop
  have h1 : HasDerivAt (speedIntegral v L w₀) _ x := (hasDerivAt_primitive hc hx).1
  have h2 := (((hd.hasDerivAt.const_mul 2).div_const v).exp.mul h1).const_mul (-(2 / v))
  have he : deriv (meanExitTime v L w₀ w₁) =ᶠ[𝓝 x] fun y =>
      -(2 / v) * (Real.exp (2 * L y / v) * speedIntegral v L w₀ y) := by
    filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy using (hasDerivAt_meanExitTime hL hy).deriv
  refine (h2.congr_of_eventuallyEq he).congr_deriv ?_
  rw [(hasDerivAt_meanExitTime hL hx).deriv, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
  ring

theorem Icc_mem_nhdsGT_left (h : w₀ < w₁) : Icc w₀ w₁ ∈ 𝓝[>] w₀ :=
  mem_of_superset (Ioo_mem_nhdsGT h) Ioo_subset_Icc_self

/-- The double integral solves the boundary-value problem. -/
theorem dynkinFormula_meanExitTime (hv : 0 < v) (h : w₀ < w₁) (hL : ContinuousOn L (Icc w₀ w₁))
    (hd : ∀ w ∈ Ioo w₀ w₁, DifferentiableAt ℝ L w) :
    DynkinFormula v (deriv L) w₀ w₁ (meanExitTime v L w₀ w₁) where
  continuousOn := continuousOn_meanExitTime h.le hL
  differentiableAt x hx := (hasDerivAt_meanExitTime hL hx).differentiableAt
  differentiableAt_deriv x hx := (hasDerivAt_deriv_meanExitTime hL (hd x hx) hx).differentiableAt
  equation x hx := by
    rw [(hasDerivAt_deriv_meanExitTime hL (hd x hx) hx).deriv]
    field_simp
    ring
  stopped := by simp [meanExitTime]
  reflected := by
    have hc : ContinuousOn (fun y => -(2 / v) * (Real.exp (2 * L y / v) * speedIntegral v L w₀ y))
      (Icc w₀ w₁) := continuousOn_const.mul (continuousOn_integrand h.le hL)
    have := (hc w₀ (left_mem_Icc.2 h.le)).tendsto.mono_left
      (nhdsWithin_le_iff.2 (Icc_mem_nhdsGT_left h))
    rw [show speedIntegral v L w₀ w₀ = 0 from intervalIntegral.integral_same, mul_zero,
      mul_zero] at this
    refine this.congr' ?_
    filter_upwards [Ioo_mem_nhdsGT h] with y hy using (hasDerivAt_meanExitTime hL hy).deriv.symm

/-- The boundary-value problem has the double integral as its unique solution. -/
theorem eq_meanExitTime (hv : 0 < v) (h : w₀ < w₁) (hL : ContinuousOn L (Icc w₀ w₁))
    (hd : ∀ w ∈ Ioo w₀ w₁, DifferentiableAt ℝ L w) {T : ℝ → ℝ}
    (hT : DynkinFormula v (deriv L) w₀ w₁ T) (hx : x ∈ Icc w₀ w₁) :
    T x = meanExitTime v L w₀ w₁ x := by
  have hS := dynkinFormula_meanExitTime hv h hL hd
  set S := meanExitTime v L w₀ w₁
  let f : ℝ → ℝ := fun y => (deriv T y - deriv S y) * Real.exp (-(2 * L y / v))
  have hf (y : ℝ) (hy : y ∈ Ioo w₀ w₁) : HasDerivAt f 0 y := by
    have h1 := (hT.differentiableAt_deriv y hy).hasDerivAt.sub
      (hS.differentiableAt_deriv y hy).hasDerivAt
    refine (h1.mul (((hd y hy).hasDerivAt.const_mul 2).div_const v).neg.exp).congr_deriv ?_
    have e1 := hT.equation y hy
    have e2 := hS.equation y hy
    have e3 : deriv (deriv T) y - deriv (deriv S) y
        = 2 * deriv L y / v * (deriv T y - deriv S y) := by
      field_simp
      linear_combination 2 * e1 - 2 * e2
    rw [e3]
    simp only [Pi.sub_apply]
    ring
  have hc {F : ℝ → ℝ} (hF : ∀ y ∈ Ioo w₀ w₁, HasDerivAt F 0 y) {a b : ℝ} (ha : a ∈ Ioo w₀ w₁)
      (hb : b ∈ Ioo w₀ w₁) : F a = F b :=
    isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
      (fun y hy => (hF y hy).differentiableAt.differentiableWithinAt) (fun y hy => (hF y hy).deriv)
      ha hb
  have hlim {F : ℝ → ℝ} {l a : ℝ} (hF : ∀ y ∈ Ioo w₀ w₁, HasDerivAt F 0 y)
      (hl : Tendsto F (𝓝[>] w₀) (𝓝 l)) (ha : a ∈ Ioo w₀ w₁) : F a = l := by
    refine tendsto_nhds_unique (tendsto_const_nhds.congr' ?_) hl
    filter_upwards [Ioo_mem_nhdsGT h] with y hy using hc hF ha hy
  have hf0 (y : ℝ) (hy : y ∈ Ioo w₀ w₁) : deriv T y - deriv S y = 0 := by
    have hE : ContinuousOn (fun y => Real.exp (-(2 * L y / v))) (Icc w₀ w₁) := by fun_prop
    have := (hT.reflected.sub hS.reflected).mul ((hE w₀ (left_mem_Icc.2 h.le)).tendsto.mono_left
      (nhdsWithin_le_iff.2 (Icc_mem_nhdsGT_left h)))
    have h0 : f y = 0 := hlim hf (by simpa using this) hy
    exact (mul_eq_zero.1 h0).resolve_right (Real.exp_ne_zero _)
  have hg (y : ℝ) (hy : y ∈ Ioo w₀ w₁) : HasDerivAt (fun y => T y - S y) 0 y := by
    have := (hT.differentiableAt y hy).hasDerivAt.sub (hS.differentiableAt y hy).hasDerivAt
    rwa [hf0 y hy] at this
  have hcont := hT.continuousOn.sub hS.continuousOn
  have := constant_of_has_deriv_right_zero hcont (fun y hy => by
    rcases hy.1.eq_or_lt with rfl | hy'
    · refine hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioo w₀ w₁) ?_ ?_ ?_ ?_
      · exact fun y hy => (hg y hy).differentiableAt.differentiableWithinAt
      · exact (hcont w₀ (left_mem_Icc.2 h.le)).mono Ioo_subset_Icc_self
      · exact Ioo_mem_nhdsGT h
      · refine tendsto_const_nhds.congr' ?_
        filter_upwards [Ioo_mem_nhdsGT h] with y hy using (hg y hy).deriv.symm
    · exact (hg y ⟨hy', hy.2⟩).hasDerivWithinAt)
  have h1 := this x hx
  have h2 := this w₁ (right_mem_Icc.2 h.le)
  simp only [hT.stopped, hS.stopped] at h1 h2
  linarith

theorem mul_le_integral {f : ℝ → ℝ} {a b p q c : ℝ} (hf : ContinuousOn f (Icc a b))
    (h₀ : ∀ y ∈ Icc a b, 0 ≤ f y) (hap : a ≤ p) (hpq : p ≤ q) (hqb : q ≤ b)
    (h : ∀ y ∈ Icc p q, c ≤ f y) : (q - p) * c ≤ ∫ y in a..b, f y := by
  have hab := hap.trans (hpq.trans hqb)
  have hi {u w : ℝ} (hau : a ≤ u) (huw : u ≤ w) (hwb : w ≤ b) : IntervalIntegrable f volume u w :=
    (hf.mono (by rw [uIcc_of_le huw]; exact Icc_subset_Icc hau hwb)).intervalIntegrable
  have h1 := intervalIntegral.integral_mono_on (μ := volume) (f := fun _ => c) hpq
    intervalIntegral.intervalIntegrable_const (hi hap hpq hqb) h
  have h2 := intervalIntegral.integral_mono_interval (μ := volume) hap hpq hqb
    ((ae_restrict_mem measurableSet_Ioc).mono fun y hy => h₀ y (Ioc_subset_Icc_self hy))
    (hi le_rfl hab le_rfl)
  simp only [intervalIntegral.integral_const, smul_eq_mul] at h1
  exact h1.trans h2

theorem integral_le_mul {f : ℝ → ℝ} {a b c : ℝ} (hf : ContinuousOn f (Icc a b)) (hab : a ≤ b)
    (h : ∀ y ∈ Icc a b, f y ≤ c) : ∫ y in a..b, f y ≤ (b - a) * c := by
  have := intervalIntegral.integral_mono_on (μ := volume) hab
    (hf.mono (uIcc_of_le hab).subset).intervalIntegrable intervalIntegral.intervalIntegrable_const h
  simpa using this

variable {wmin wmax : ℝ}

/-- The bounds on this time in terms of the height of the barrier. -/
theorem meanExitTime_bounds (hB : Barrier L w₀ wmin wmax w₁) (hx : x ∈ Ico w₀ wmax) {h : ℝ}
    (hh : 0 < h) :
    ∃ β > 0, ∀ v > 0,
      8 * β ^ 2 / v * Real.exp (2 * (L wmax - L wmin - h) / v) ≤ meanExitTime v L w₀ w₁ x ∧
      meanExitTime v L w₀ w₁ x
        ≤ 2 * (w₁ - x) * (w₁ - w₀) / v * Real.exp (2 * (L wmax - L wmin) / v) := by
  obtain ⟨hL, hd, h1, h2, h3, hmin, hmax, -, -⟩ := hB
  obtain ⟨β₁, hβ₁, hw₁⟩ := Metric.continuousAt_iff.1
    (hd wmax ⟨h1.trans h2, h3⟩).continuousAt (h / 2) (half_pos hh)
  obtain ⟨β₂, hβ₂, hw₂⟩ := Metric.continuousAt_iff.1
    (hd wmin ⟨h1, h2.trans h3⟩).continuousAt (h / 2) (half_pos hh)
  obtain ⟨β, hβ, b1, b2, b3, b4, b5, b6⟩ : ∃ β > 0, β ≤ β₁ / 2 ∧ β ≤ β₂ / 2 ∧ β ≤ wmax - x ∧
      β ≤ w₁ - wmax ∧ β ≤ wmin - w₀ ∧ β ≤ (wmax - wmin) / 2 := by
    refine ⟨min (min (β₁ / 2) (β₂ / 2)) (min (min (wmax - x) (w₁ - wmax))
      (min (wmin - w₀) ((wmax - wmin) / 2))), ?_, ?_⟩
    · have := hx.2
      simp only [gt_iff_lt, lt_min_iff]
      refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith
    · simp only [min_le_iff, le_refl, true_or, or_true, and_self]
  have hx' : x ≤ w₁ := (hx.2.trans h3).le
  have h0 : w₀ ≤ w₁ := hx.1.trans hx'
  refine ⟨β, hβ, fun v hv => ?_⟩
  have hv2 : 0 < 2 / v := by positivity
  have hE : ContinuousOn (fun z => Real.exp (-(2 * L z / v))) (Icc w₀ w₁) := by fun_prop
  have hF := (continuousOn_integrand (v := v) h0 hL).mono (Icc_subset_Icc hx.1 le_rfl)
  have hexp (a b : ℝ) : Real.exp (2 * a / v) * Real.exp (-(2 * b / v))
      = Real.exp (2 * (a - b) / v) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hdiv {a b : ℝ} (hab : a ≤ b) : 2 * a / v ≤ 2 * b / v := by gcongr
  constructor
  · have hs (y : ℝ) (hy : y ∈ Icc (wmax - β) (wmax + β)) :
        Real.exp (2 * (L wmax - h / 2) / v)
          * ((wmin + β - (wmin - β)) * Real.exp (-(2 * (L wmin + h / 2) / v)))
          ≤ Real.exp (2 * L y / v) * speedIntegral v L w₀ y := by
      refine mul_le_mul (Real.exp_le_exp.2 (hdiv ?_)) ?_
        (mul_nonneg (by linarith) (Real.exp_pos _).le) (Real.exp_pos _).le
      · have := hw₁ (x := y) (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hy.1, hy.2])
        rw [Real.dist_eq, abs_lt] at this
        linarith
      · refine mul_le_integral (hE.mono (Icc_subset_Icc le_rfl (by linarith [hy.2])))
          (fun _ _ => (Real.exp_pos _).le) (by linarith) (by linarith) (by linarith [hy.1])
          fun z hz => Real.exp_le_exp.2 (neg_le_neg (hdiv ?_))
        have := hw₂ (x := z) (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hz.1, hz.2])
        rw [Real.dist_eq, abs_lt] at this
        linarith
    have := mul_le_mul_of_nonneg_left (mul_le_integral hF (fun y hy =>
      mul_nonneg (Real.exp_pos _).le (speedIntegral_nonneg (hx.1.trans hy.1))) (by linarith)
      (by linarith) (by linarith) hs) hv2.le
    refine le_trans (le_of_eq ?_) this
    rw [show 2 * (L wmax - L wmin - h) / v = 2 * (L wmax - h / 2 - (L wmin + h / 2)) / v by ring,
      ← hexp]
    ring
  · have hs (y : ℝ) (hy : y ∈ Icc x w₁) : Real.exp (2 * L y / v) * speedIntegral v L w₀ y
        ≤ Real.exp (2 * L wmax / v) * ((w₁ - w₀) * Real.exp (-(2 * L wmin / v))) := by
      have hy0 := hx.1.trans hy.1
      refine mul_le_mul (Real.exp_le_exp.2 (hdiv (hmax y ⟨hy0, hy.2⟩))) ?_
        (speedIntegral_nonneg hy0) (Real.exp_pos _).le
      refine (integral_le_mul (hE.mono (Icc_subset_Icc le_rfl hy.2)) hy0 fun z hz =>
        Real.exp_le_exp.2 (neg_le_neg (hdiv (hmin z ⟨hz.1, hz.2.trans hy.2⟩)))).trans ?_
      gcongr
      exact hy.2
    refine (mul_le_mul_of_nonneg_left (integral_le_mul hF hx' hs) hv2.le).trans (le_of_eq ?_)
    rw [← hexp]
    ring

theorem tendsto_mul_log_div {C : ℝ} (hC : 0 < C) :
    Tendsto (fun u => u * Real.log (C / u)) (𝓝[>] 0) (𝓝 0) := by
  have h : Tendsto (fun u : ℝ => u * Real.log C - u * Real.log u) (𝓝[>] 0) (𝓝 0) := by
    have := (continuous_id.mul_const (Real.log C)).sub Real.continuous_mul_log
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  refine h.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with u hu
  rw [Real.log_div hC.ne' (ne_of_gt hu)]
  ring

theorem tendsto_mul_log_meanExitTime (hB : Barrier L w₀ wmin wmax w₁) (hx : x ∈ Ico w₀ wmax) :
    Tendsto (fun v => v * Real.log (meanExitTime v L w₀ w₁ x)) (𝓝[>] 0)
      (𝓝 (2 * (L wmax - L wmin))) := by
  have hx1 : 0 < w₁ - x := by linarith [hx.2, hB.wmax_lt]
  have hx0 : 0 < w₁ - w₀ := by linarith [hx.1]
  have hlog {C a v : ℝ} (hC : 0 < C) (hv : 0 < v) :
      v * Real.log (C / v * Real.exp (2 * a / v)) = v * Real.log (C / v) + 2 * a := by
    rw [Real.log_mul (div_pos hC hv).ne' (Real.exp_ne_zero _), Real.log_exp]
    field_simp
  have hbound {h : ℝ} (hh : 0 < h) : ∃ β > 0, ∀ v > 0,
      v * Real.log (8 * β ^ 2 / v) + 2 * (L wmax - L wmin - h)
        ≤ v * Real.log (meanExitTime v L w₀ w₁ x) ∧
      v * Real.log (meanExitTime v L w₀ w₁ x)
        ≤ v * Real.log (2 * (w₁ - x) * (w₁ - w₀) / v) + 2 * (L wmax - L wmin) := by
    obtain ⟨β, hβ, hb⟩ := meanExitTime_bounds hB hx hh
    refine ⟨β, hβ, fun v hv => ?_⟩
    obtain ⟨hl, hu⟩ := hb v hv
    have hpos : 0 < 8 * β ^ 2 / v * Real.exp (2 * (L wmax - L wmin - h) / v) := by positivity
    rw [← hlog (by positivity) hv, ← hlog (by positivity) hv]
    exact ⟨mul_le_mul_of_nonneg_left (Real.log_le_log hpos hl) hv.le,
      mul_le_mul_of_nonneg_left (Real.log_le_log (hpos.trans_le hl) hu) hv.le⟩
  rw [tendsto_order]
  constructor <;> intro a ha
  · obtain ⟨β, hβ, hb⟩ := hbound (h := (2 * (L wmax - L wmin) - a) / 4) (by linarith)
    filter_upwards [self_mem_nhdsWithin, (tendsto_mul_log_div
      (C := 8 * β ^ 2) (by positivity)).eventually
      (lt_mem_nhds (show -((2 * (L wmax - L wmin) - a) / 2) < 0 by linarith))] with v hv hv'
    linarith [(hb v hv).1]
  · obtain ⟨β, hβ, hb⟩ := hbound one_pos
    filter_upwards [self_mem_nhdsWithin, (tendsto_mul_log_div
      (C := 2 * (w₁ - x) * (w₁ - w₀)) (by positivity)).eventually
      (gt_mem_nhds (show 0 < a - 2 * (L wmax - L wmin) by linarith))] with v hv hv'
    linarith [(hb v hv).2]

end Integral

section Theorems

variable {L : ℝ → ℝ} {w₀ wmin wmax w₁ x : ℝ}

/-- **Theorem 2**, time to cross a barrier, in the limit `η σ² → 0⁺`. -/
theorem time_to_cross (hB : Barrier L w₀ wmin wmax w₁) {T : ℝ → ℝ → ℝ → ℝ}
    (hT : ∀ η σ, 0 < η * σ ^ 2 → DynkinFormula (η * σ ^ 2) (deriv L) w₀ w₁ (T η σ))
    (hx : x ∈ Ico w₀ wmax) :
    Tendsto (fun p : ℝ × ℝ => p.1 * p.2 ^ 2 * Real.log (T p.1 p.2 x))
      (comap (fun p => p.1 * p.2 ^ 2) (𝓝[>] 0)) (𝓝 (2 * (L wmax - L wmin))) := by
  refine ((tendsto_mul_log_meanExitTime hB hx).comp tendsto_comap).congr' ?_
  filter_upwards [preimage_mem_comap self_mem_nhdsWithin] with p hp
  have hx' : x ≤ w₁ := (hx.2.trans hB.wmax_lt).le
  have h : w₀ < w₁ := hx.1.trans_lt (hx.2.trans hB.wmax_lt)
  simp only [Function.comp_apply]
  rw [eq_meanExitTime hp h hB.continuousOn hB.differentiableAt (hT _ _ hp) ⟨hx.1, hx'⟩]

theorem time_to_cross_step (hB : Barrier L w₀ wmin wmax w₁) {T : ℝ → ℝ → ℝ → ℝ}
    (hT : ∀ η σ, 0 < η * σ ^ 2 → DynkinFormula (η * σ ^ 2) (deriv L) w₀ w₁ (T η σ))
    (hx : x ∈ Ico w₀ wmax) {σ : ℝ} (hσ : σ ≠ 0) :
    Tendsto (fun η => η * Real.log (T η σ x)) (𝓝[>] 0) (𝓝 (2 * (L wmax - L wmin) / σ ^ 2)) := by
  have hσ2 : 0 < σ ^ 2 := by positivity
  have h : Tendsto (fun η : ℝ => (η, σ)) (𝓝[>] 0)
      (comap (fun p : ℝ × ℝ => p.1 * p.2 ^ 2) (𝓝[>] 0)) := by
    refine tendsto_comap_iff.2 (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
    · have := (continuous_id.mul_const (σ ^ 2)).tendsto (0 : ℝ)
      simpa [Function.comp_def] using this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with η hη using mul_pos hη hσ2
  refine (((time_to_cross hB hT hx).comp h).div_const (σ ^ 2)).congr fun η => ?_
  simp only [Function.comp_apply]
  field_simp

/-- A variance or a step size that is larger by a factor `c` divides the exponent by `c`. -/
theorem exponent_div (α η v c : ℝ) : 2 * α / (η * (c * v)) = 2 * α / (η * v) / c ∧
    2 * α / (η * c * v) = 2 * α / (η * v) / c := by
  constructor <;> rw [div_div] <;> congr 1 <;> ring

/-- For every sufficiently small step size, the larger variance crosses the barrier sooner. -/
theorem crosses_sooner (hB : Barrier L w₀ wmin wmax w₁) {T : ℝ → ℝ → ℝ → ℝ}
    (hT : ∀ η σ, 0 < η * σ ^ 2 → DynkinFormula (η * σ ^ 2) (deriv L) w₀ w₁ (T η σ))
    (hx : x ∈ Ico w₀ wmax) {σ₀ σ : ℝ} (hσ₀ : σ₀ ≠ 0) (hσ : σ₀ ^ 2 < σ ^ 2) :
    ∀ᶠ η in 𝓝[>] 0, T η σ x < T η σ₀ x := by
  have h₀ : 0 < σ₀ ^ 2 := by positivity
  have hσ' : σ ≠ 0 := by rintro rfl; simp at hσ; linarith
  have hα : 0 < 2 * (L wmax - L wmin) := by linarith [hB.lt]
  have hlt := (time_to_cross_step hB hT hx hσ').eventually_lt (time_to_cross_step hB hT hx hσ₀)
    (div_lt_div_of_pos_left hα h₀ hσ)
  have hx' : x ∈ Icc w₀ w₁ := ⟨hx.1, (hx.2.trans hB.wmax_lt).le⟩
  have hpos {s : ℝ} (hs : s ≠ 0) {η : ℝ} (hη : 0 < η) : 0 < T η s x := by
    have hv : 0 < η * s ^ 2 := by positivity
    rw [eq_meanExitTime hv (hx.1.trans_lt (hx.2.trans hB.wmax_lt)) hB.continuousOn
      hB.differentiableAt (hT _ _ hv) hx']
    obtain ⟨β, hβ, hb⟩ := meanExitTime_bounds hB hx one_pos
    exact lt_of_lt_of_le (by positivity) (hb _ hv).1
  filter_upwards [hlt, self_mem_nhdsWithin] with η h hη
  exact (Real.log_lt_log_iff (hpos hσ' hη) (hpos hσ₀ hη)).1 (lt_of_mul_lt_mul_left h (le_of_lt hη))

/-- With preconditioned steps, `p T` is the time at the step size `η p` without a preconditioner. -/
theorem dynkinFormula_precond {p v : ℝ} {T : ℝ → ℝ}
    (h : DynkinFormula (p ^ 2 * v) (fun w => p * deriv L w) w₀ w₁ T) :
    DynkinFormula (p * v) (deriv L) w₀ w₁ (fun x => p * T x) := by
  have hd : deriv (fun x => p * T x) = fun x => p * deriv T x := by
    funext x
    exact deriv_const_mul_field p
  have hd' : deriv (deriv fun x => p * T x) = fun x => p * deriv (deriv T) x := by
    rw [hd]
    funext x
    exact deriv_const_mul_field p
  refine ⟨continuousOn_const.mul h.continuousOn, fun x hx => (h.differentiableAt x hx).const_mul p,
    fun x hx => ?_, fun x hx => ?_, by rw [h.stopped, mul_zero], ?_⟩
  · rw [hd]
    exact (h.differentiableAt_deriv x hx).const_mul p
  · rw [hd', hd]
    linear_combination h.equation x hx
  · rw [hd]
    simpa using h.reflected.const_mul p

/-- **Proposition 2**, time to cross the barrier for preconditioned steps. -/
theorem time_to_cross_precond (hB : Barrier L w₀ wmin wmax w₁) {p : ℝ} (hp : 0 < p)
    {T : ℝ → ℝ → ℝ → ℝ}
    (hT : ∀ η σ, 0 < η * σ ^ 2 →
      DynkinFormula (p ^ 2 * (η * σ ^ 2)) (fun w => p * deriv L w) w₀ w₁ (T η σ))
    (hx : x ∈ Ico w₀ wmax) :
    Tendsto (fun q : ℝ × ℝ => q.1 * p * q.2 ^ 2 * Real.log (T q.1 q.2 x))
      (comap (fun q => q.1 * p * q.2 ^ 2) (𝓝[>] 0)) (𝓝 (2 * (L wmax - L wmin))) := by
  have hx' : x ∈ Icc w₀ w₁ := ⟨hx.1, (hx.2.trans hB.wmax_lt).le⟩
  have h : w₀ < w₁ := hx.1.trans_lt (hx.2.trans hB.wmax_lt)
  have h0 : Tendsto (fun v : ℝ => v * Real.log p) (𝓝[>] 0) (𝓝 0) := by
    have := (continuous_id.mul_const (Real.log p)).tendsto (0 : ℝ)
    simpa using this.mono_left nhdsWithin_le_nhds
  have := ((tendsto_mul_log_meanExitTime hB hx).sub h0).comp
    (tendsto_comap (f := fun q : ℝ × ℝ => q.1 * p * q.2 ^ 2))
  rw [sub_zero] at this
  refine this.congr' ?_
  filter_upwards [preimage_mem_comap self_mem_nhdsWithin] with q hq
  have hq : 0 < q.1 * p * q.2 ^ 2 := hq
  have hv : 0 < q.1 * q.2 ^ 2 := by
    refine pos_of_mul_pos_right (a := p) ?_ hp.le
    linarith
  have he := eq_meanExitTime (by positivity) h hB.continuousOn hB.differentiableAt
    (dynkinFormula_precond (hT _ _ hv)) hx'
  obtain ⟨β, hβ, hb⟩ := meanExitTime_bounds hB hx one_pos
  have hpos : 0 < p * T q.1 q.2 x := by
    rw [he]
    exact lt_of_lt_of_le (by positivity) (hb _ (by positivity)).1
  have hT0 : T q.1 q.2 x ≠ 0 := (pos_of_mul_pos_right hpos hp.le).ne'
  simp only [Function.comp_apply]
  rw [show q.1 * p * q.2 ^ 2 = p * (q.1 * q.2 ^ 2) by ring, ← he, Real.log_mul hp.ne' hT0]
  ring

end Theorems

end IcnnLift
