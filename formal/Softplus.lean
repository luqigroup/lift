import UpdateCovariance

/-! The derivative of softplus (Section 3.2) and its power in the variance of the update (Appendix
A.3). -/

open MeasureTheory ProbabilityTheory Matrix Finset Filter
open scoped Topology

set_option linter.unusedSectionVars false

namespace IcnnLift

noncomputable def softplus (u : ℝ) : ℝ := Real.log (1 + Real.exp u)

/-- The derivative of softplus in terms of its value, `ψ'(u) = 1 - exp(-ψ(u))`. -/
theorem hasDerivAt_softplus (u : ℝ) :
    HasDerivAt softplus (1 - Real.exp (-softplus u)) u := by
  have h : 0 < 1 + Real.exp u := by positivity
  refine (((Real.hasDerivAt_exp u).const_add 1).log h.ne').congr_deriv ?_
  rw [softplus, Real.exp_neg, Real.exp_log h]
  field_simp
  ring

theorem deriv_softplus : deriv softplus = fun u => 1 - Real.exp (-softplus u) :=
  funext fun u => (hasDerivAt_softplus u).deriv

/-- The second derivative of softplus, `ψ'' = ψ' (1 - ψ')`. -/
theorem hasDerivAt_deriv_softplus (u : ℝ) :
    HasDerivAt (deriv softplus) (deriv softplus u * (1 - deriv softplus u)) u := by
  rw [deriv_softplus]
  refine ((hasDerivAt_softplus u).neg.exp.const_sub 1).congr_deriv ?_
  simp only [Pi.neg_apply]
  ring

/-- The two conditions for a weight near zero are the same. -/
theorem deriv_softplus_le_iff {u s : ℝ} (hs : s < 1) :
    deriv softplus u ≤ s ↔ softplus u ≤ -Real.log (1 - s) := by
  rw [deriv_softplus, ← neg_le_neg_iff (b := softplus u), neg_neg,
    Real.log_le_iff_le_exp (sub_pos.2 hs)]
  constructor <;> intro h <;> linarith

/-- For a small weight, the derivative of softplus is close to the weight. -/
theorem tendsto_deriv_softplus_div :
    Tendsto (fun θ : ℝ => (1 - Real.exp (-θ)) / θ) (𝓝[≠] 0) (𝓝 1) := by
  have h : HasDerivAt (fun θ : ℝ => 1 - Real.exp (-θ)) 1 0 := by
    simpa using (hasDerivAt_neg (0 : ℝ)).exp.const_sub 1
  refine (hasDerivAt_iff_tendsto_slope.1 h).congr fun θ => ?_
  simp [slope_def_field]

variable {ι : Type*} [DecidableEq ι] [Fintype ι]

theorem hasDerivAt_softplus_add (u : ι → ℝ) (k : ι) :
    HasDerivAt (fun t : ℝ => fun j => softplus ((u + t • (Pi.single k 1 : ι → ℝ)) j))
      (deriv softplus (u k) • Pi.single k 1) 0 := by
  refine hasDerivAt_pi.2 fun j => ?_
  have h : HasDerivAt (fun t : ℝ => (u + t • (Pi.single k 1 : ι → ℝ)) j)
      ((Pi.single k 1 : ι → ℝ) j) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const ((Pi.single k 1 : ι → ℝ) j)).const_add (u j)
  have := (hasDerivAt_softplus ((u + (0 : ℝ) • (Pi.single k 1 : ι → ℝ)) j)).comp 0 h
  refine this.congr_deriv ?_
  by_cases hj : j = k
  · subst hj
    simp [deriv_softplus]
  · simp [hj]

/-- The gradient with respect to the stored weights. -/
theorem grad_softplus {f : (ι → ℝ) → ℝ} {u : ι → ℝ}
    (hf : DifferentiableAt ℝ f fun j => softplus (u j)) (k : ι) :
    grad (fun u => f fun j => softplus (u j)) u k
      = deriv softplus (u k) * grad f (fun j => softplus (u j)) k := by
  have h := hasDerivAt_comp_grad (f := f) (by simpa using hf) (hasDerivAt_softplus_add u k)
  rw [grad, lineDeriv, h.deriv]
  simp [mul_comm]

/-- The Hessian with respect to the stored weights. -/
theorem hessian_softplus {f : (ι → ℝ) → ℝ} {u : ι → ℝ}
    (hf : ∀ᶠ v in 𝓝 fun j => softplus (u j), DifferentiableAt ℝ f v)
    (hf' : DifferentiableAt ℝ (grad f) fun j => softplus (u j)) (i k : ι) :
    jacobian (grad fun u => f fun j => softplus (u j)) u i k
      = deriv softplus (u i) * jacobian (grad f) (fun j => softplus (u j)) i k
          * deriv softplus (u k)
        + deriv softplus (u i) * (1 - deriv softplus (u i)) * grad f (fun j => softplus (u j)) i
          * if i = k then 1 else 0 := by
  have hc := hasDerivAt_softplus_add u k
  have h0 : (fun j => softplus ((u + (0 : ℝ) • (Pi.single k 1 : ι → ℝ)) j))
      = fun j => softplus (u j) := by simp
  have he : (fun t : ℝ => grad (fun u => f fun j => softplus (u j))
        (u + t • (Pi.single k 1 : ι → ℝ)) i)
      =ᶠ[𝓝 0] fun t => deriv softplus ((u + t • (Pi.single k 1 : ι → ℝ)) i)
        * grad f (fun j => softplus ((u + t • (Pi.single k 1 : ι → ℝ)) j)) i := by
    have hf0 : ∀ᶠ v in 𝓝 fun j => softplus ((u + (0 : ℝ) • (Pi.single k 1 : ι → ℝ)) j),
        DifferentiableAt ℝ f v := by rwa [h0]
    filter_upwards [hc.continuousAt.eventually hf0] with t ht using grad_softplus ht i
  have h1 : HasDerivAt (fun t : ℝ => (u + t • (Pi.single k 1 : ι → ℝ)) i)
      ((Pi.single k 1 : ι → ℝ) i) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const ((Pi.single k 1 : ι → ℝ) i)).const_add (u i)
  have h2 := (hasDerivAt_deriv_softplus ((u + (0 : ℝ) • (Pi.single k 1 : ι → ℝ)) i)).comp 0 h1
  have h3 := hasDerivAt_pi.1 (hasDerivAt_comp_jacobian (f := grad f) (by rwa [h0]) hc) i
  have h := ((h2.mul h3).congr_of_eventuallyEq he).deriv
  simp only [jacobian, of_apply]
  rw [grad, lineDeriv, h]
  have hs : (u + (0 : ℝ) • (Pi.single k 1 : ι → ℝ)) i = u i := by simp
  simp only [Function.comp_apply, h0, hs, mulVec_smul, Pi.smul_apply, mulVec_single_one,
    smul_eq_mul, Pi.single_apply, col_apply, jacobian, of_apply]
  ring

section Variance

variable {Ω 𝓧 : Type*} [MeasurableSpace Ω]

theorem cov_add_left {P : Measure Ω} [IsProbabilityMeasure P] {A B C : Ω → ℝ} (hA : MemLp A 2 P)
    (hB : MemLp B 2 P) (hC : MemLp C 2 P) :
    cov[fun ω => A ω + B ω, C; P] = cov[A, C; P] + cov[B, C; P] := covariance_add_left hA hB hC

theorem cov_add_right {P : Measure Ω} [IsProbabilityMeasure P] {A B C : Ω → ℝ} (hA : MemLp A 2 P)
    (hB : MemLp B 2 P) (hC : MemLp C 2 P) :
    cov[A, fun ω => B ω + C ω; P] = cov[A, B; P] + cov[A, C; P] := covariance_add_right hA hB hC

/-- The terms of Theorem 1 when the derivative of softplus is `s` at each of the mean weights. -/
theorem variance_terms {S : Iteration Ω 𝓧 ι} [IsProbabilityMeasure S.P] {f : 𝓧 → (ι → ℝ) → ℝ}
    (hf : ∀ x, S.loss x = fun u => f x fun j => softplus (u j)) {s : ℝ}
    (hs : ∀ j, deriv softplus (S.mean j) = s)
    (hd : ∀ ω, ∀ᶠ v in 𝓝 fun j => softplus (S.mean j), DifferentiableAt ℝ (f (S.batch ω)) v)
    (hd' : ∀ ω, DifferentiableAt ℝ (grad (f (S.batch ω))) fun j => softplus (S.mean j))
    (hδ : ∀ j, MemLp (fun ω => S.δ ω j) 2 S.P)
    (hg : ∀ j, MemLp (fun ω => grad (f (S.batch ω)) (fun j => softplus (S.mean j)) j) 2 S.P)
    (hH : ∀ i k, Integrable
      (fun ω => jacobian (grad (f (S.batch ω))) (fun j => softplus (S.mean j)) i k) S.P) (j : ι) :
    let G := fun ω => grad (f (S.batch ω)) fun j => softplus (S.mean j)
    let gθ := fun i => ∫ ω, G ω i ∂S.P
    let Hθ : Matrix ι ι ℝ := .of fun i k =>
      ∫ ω, jacobian (grad (f (S.batch ω))) (fun j => softplus (S.mean j)) i k ∂S.P
    let ζ := fun ω i => G ω i - gθ i
    Var[fun ω => S.g₀ ω j; S.P] = s ^ 2 * Var[fun ω => ζ ω j; S.P] ∧
      S.c j = 2 * s ^ 2 * (1 - s) * gθ j * ∫ ω, S.δ ω j * ζ ω j ∂S.P
        + 2 * s ^ 3 * ∫ ω, (Hθ *ᵥ S.δ ω) j * ζ ω j ∂S.P ∧
      Var[fun ω => (S.H *ᵥ S.δ ω) j; S.P]
        = s ^ 2 * Var[fun ω => (1 - s) * gθ j * S.δ ω j + s * (Hθ *ᵥ S.δ ω) j; S.P] := by
  intro G gθ Hθ ζ
  have h1 (ω : Ω) (i : ι) : S.g₀ ω i = s * G ω i := by
    rw [Iteration.g₀, hf, grad_softplus (hd ω).self_of_nhds, hs]
  have h2 : S.H = s ^ 2 • Hθ + (s * (1 - s)) • diagonal gθ := by
    ext i k
    have (ω : Ω) : S.hess ω i k = s ^ 2 * jacobian (grad (f (S.batch ω)))
        (fun j => softplus (S.mean j)) i k + s * (1 - s) * G ω i * if i = k then 1 else 0 := by
      rw [Iteration.hess, hf, hessian_softplus (hd ω) (hd' ω), hs, hs]
      ring
    simp only [Iteration.H, of_apply, this]
    rw [integral_add ((hH i k).const_mul _)
      ((((hg i).integrable one_le_two).const_mul _).mul_const _), integral_const_mul,
      integral_mul_const, integral_const_mul]
    by_cases hik : i = k <;> simp [hik, Hθ, gθ, G]
  have h3 (ω : Ω) : (S.H *ᵥ S.δ ω) j = s * ((1 - s) * gθ j * S.δ ω j + s * (Hθ *ᵥ S.δ ω) j) := by
    simp only [h2, add_mulVec, smul_mulVec, Pi.add_apply, Pi.smul_apply, mulVec_diagonal,
      smul_eq_mul]
    ring
  have hHδ := Iteration.memLp_mulVec hδ Hθ j
  have hG : (fun ω => S.g₀ ω j) = fun ω => s * G ω j := funext fun ω => h1 ω j
  have hint {A : Ω → ℝ} (hA : ∫ ω, A ω ∂S.P = 0) :
      cov[A, fun ω => G ω j; S.P] = ∫ ω, A ω * ζ ω j ∂S.P := by simp [covariance, hA, ζ, gθ]
  have hHδ₀ : ∫ ω, (Hθ *ᵥ S.δ ω) j ∂S.P = 0 := by
    simp only [mulVec, dotProduct]
    rw [integral_finsetSum _ fun k _ => ((hδ k).integrable one_le_two).const_mul _]
    simp [integral_const_mul, Iteration.integral_δ hδ]
  have h₀ (j : ι) : MemLp (fun ω => S.g₀ ω j) 2 S.P := by
    simpa only [h1] using (hg j).const_mul s
  refine ⟨?_, ?_, ?_⟩
  · rw [hG, variance_const_mul, variance_sub_const (hg j).1]
  · rw [Iteration.c, ← Iteration.covariance_mulVec hδ h₀, hG]
    simp only [h3]
    rw [covariance_const_mul_left, covariance_const_mul_right,
      cov_add_left ((hδ j).const_mul _) (hHδ.const_mul _) (hg j),
      covariance_const_mul_left, covariance_const_mul_left, hint (Iteration.integral_δ hδ j),
      hint hHδ₀]
    ring
  · simp only [h3]
    exact variance_const_mul _ _ _

/-- The ratio of the two variances stays between two positive constants as `s → 0`. -/
theorem variance_ratio_bounds {P : Measure Ω} [IsProbabilityMeasure P] {δ ζ : Ω → ι → ℝ}
    (hδ : ∀ k, MemLp (fun ω => δ ω k) 2 P) {j : ι} (hζ : MemLp (fun ω => ζ ω j) 2 P)
    (hδ₀ : ∀ k, ∫ ω, δ ω k ∂P = 0) (hζ₀ : ∫ ω, ζ ω j ∂P = 0) (gθ : ι → ℝ) (Hθ : Matrix ι ι ℝ)
    (hV : 0 < Var[fun ω => ζ ω j; P]) {ϱ v : ℝ → ℝ} {ν : ℝ}
    (hϱ : ∀ᶠ s in 𝓝[>] 0, |ϱ s| ≤ ν * s ^ 2)
    (hν : ν < Var[fun ω => ζ ω j + gθ j * δ ω j; P])
    (hv : ∀ s ∈ Set.Ioo (0 : ℝ) 1, v s = s ^ 2 * Var[fun ω => ζ ω j; P]
      + (2 * s ^ 2 * (1 - s) * gθ j * ∫ ω, δ ω j * ζ ω j ∂P
        + 2 * s ^ 3 * ∫ ω, (Hθ *ᵥ δ ω) j * ζ ω j ∂P)
      + s ^ 2 * Var[fun ω => (1 - s) * gθ j * δ ω j + s * (Hθ *ᵥ δ ω) j; P] + ϱ s) :
    let a := Var[fun ω => ζ ω j + gθ j * δ ω j; P]
    let V := Var[fun ω => ζ ω j; P]
    ∃ M ≥ 0, (∀ s ∈ Set.Ioo (0 : ℝ) 1, |v s - ϱ s - s ^ 2 * a| ≤ M * s ^ 3) ∧
      ∀ᶠ s in 𝓝[>] 0, 0 < (a - ν) / (2 * V) ∧ (a - ν) / (2 * V) ≤ v s / (s ^ 2 * V) ∧
        v s / (s ^ 2 * V) ≤ (a + ν + M) / V := by
  intro a V
  let Y : Ω → ℝ := fun ω => ζ ω j + gθ j * δ ω j
  let Z : Ω → ℝ := fun ω => (Hθ *ᵥ δ ω) j - gθ j * δ ω j
  have hHδ : MemLp (fun ω => (Hθ *ᵥ δ ω) j) 2 P :=
    memLp_finsetSum univ fun k _ => (hδ k).const_mul (Hθ j k)
  have hHδ₀ : ∫ ω, (Hθ *ᵥ δ ω) j ∂P = 0 := by
    simp only [mulVec, dotProduct]
    rw [integral_finsetSum _ fun k _ => ((hδ k).integrable one_le_two).const_mul _]
    simp [integral_const_mul, hδ₀]
  have hY : MemLp Y 2 P := hζ.add ((hδ j).const_mul _)
  have hZ : MemLp Z 2 P := hHδ.sub ((hδ j).const_mul _)
  have hterm (s : ℝ) (hs : s ∈ Set.Ioo (0 : ℝ) 1) :
      v s - ϱ s = s ^ 2 * (a + 2 * s * cov[Y, Z; P] + s ^ 2 * Var[Z; P]) := by
    have hA : MemLp (fun ω => (1 - s) * gθ j * δ ω j + s * (Hθ *ᵥ δ ω) j) 2 P :=
      ((hδ j).const_mul _).add (hHδ.const_mul _)
    have e1 := variance_add hζ hA
    have e2 := variance_add hY (hZ.const_mul s)
    have e3 : (fun ω => ζ ω j) + (fun ω => (1 - s) * gθ j * δ ω j + s * (Hθ *ᵥ δ ω) j)
        = Y + fun ω => s * Z ω := by
      funext ω
      simp only [Pi.add_apply, Y, Z]
      ring
    have hint {A : Ω → ℝ} : cov[fun ω => ζ ω j, A; P] = ∫ ω, ζ ω j * (A ω - ∫ ω, A ω ∂P) ∂P := by
      simp [covariance, hζ₀]
    rw [cov_add_right hζ ((hδ j).const_mul _) (hHδ.const_mul _),
      covariance_const_mul_right, covariance_const_mul_right, hint, hint, hδ₀, hHδ₀] at e1
    rw [variance_const_mul, covariance_const_mul_right, ← e3, e1] at e2
    simp only [sub_zero, mul_comm (ζ _ j)] at e2
    rw [hv s hs]
    linear_combination s ^ 2 * e2
  set c := cov[Y, Z; P]
  set W := Var[Z; P]
  have hW : 0 ≤ W := variance_nonneg Z P
  have hM : 0 ≤ 2 * |c| + W := by positivity
  have hbound (s : ℝ) (hs : s ∈ Set.Ioo (0 : ℝ) 1) :
      |v s - ϱ s - s ^ 2 * a| ≤ (2 * |c| + W) * s ^ 3 := by
    have h3 : 0 ≤ s ^ 3 := pow_nonneg hs.1.le 3
    rw [hterm s hs, show s ^ 2 * (a + 2 * s * c + s ^ 2 * W) - s ^ 2 * a
      = (2 * c + s * W) * s ^ 3 by ring, abs_mul, abs_of_nonneg h3]
    refine mul_le_mul_of_nonneg_right ((abs_add_le _ _).trans (add_le_add ?_ ?_)) h3
    · rw [abs_mul, abs_two]
    · rw [abs_of_nonneg (mul_nonneg hs.1.le hW)]
      exact mul_le_of_le_one_left hW hs.2.le
  refine ⟨2 * |c| + W, hM, hbound, ?_⟩
  set M := 2 * |c| + W
  have hν' : 0 < a - ν := sub_pos.2 hν
  have hsmall : ∀ᶠ s : ℝ in 𝓝[>] 0, M * s ≤ (a - ν) / 2 := by
    have := ((continuous_const_mul M).tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    rw [mul_zero] at this
    exact (this.eventually (gt_mem_nhds (half_pos hν'))).mono fun _ h => h.le
  filter_upwards [hϱ, hsmall, Ioo_mem_nhdsGT one_pos] with s h1 h2 hs
  have hs2 : 0 < s ^ 2 := pow_pos hs.1 2
  have h3 := abs_le.1 (hbound s hs)
  have h4 := abs_le.1 h1
  have h5 : M * s ^ 3 = M * s * s ^ 2 := by ring
  rw [h5] at h3
  have h6 : M * s * s ^ 2 ≤ (a - ν) / 2 * s ^ 2 := mul_le_mul_of_nonneg_right h2 hs2.le
  have h7 : M * s * s ^ 2 ≤ M * s ^ 2 :=
    mul_le_mul_of_nonneg_right (mul_le_of_le_one_right hM hs.2.le) hs2.le
  refine ⟨by positivity, ?_, ?_⟩
  · rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_right (show (a - ν) / 2 * s ^ 2 ≤ v s by linarith) hV.le]
  · rw [div_le_div_iff₀ (by positivity) hV]
    nlinarith [mul_le_mul_of_nonneg_right (show v s ≤ (a + ν + M) * s ^ 2 by linarith) hV.le]

end Variance

end IcnnLift
