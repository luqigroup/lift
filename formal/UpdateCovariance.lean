import UpdateFactor

/-! The variance of the update of a weight and its covariance term (Theorem 1, Proposition 3), under
the lift, under noise added to the weights, and under projected gradient descent. -/

open MeasureTheory ProbabilityTheory Matrix Finset Filter Asymptotics
open scoped Topology

set_option linter.unusedSectionVars false

namespace IcnnLift

/-- A random mini-batch, its loss, and the weights at which the gradient of this loss is taken. -/
structure Iteration (Ω 𝓧 ι : Type*) [MeasurableSpace Ω] where
  P : Measure Ω
  batch : Ω → 𝓧
  loss : 𝓧 → (ι → ℝ) → ℝ
  weights : Ω → ι → ℝ

namespace Iteration

variable {Ω 𝓧 ι : Type*} [MeasurableSpace Ω] [DecidableEq ι] (S : Iteration Ω 𝓧 ι)

/-- The mean weights `μ`. -/
noncomputable def mean : ι → ℝ := fun j => ∫ ω, S.weights ω j ∂S.P

/-- The deviation `δ` of the weights from their mean. -/
noncomputable def δ (ω : Ω) : ι → ℝ := S.weights ω - S.mean

/-- The gradient `g` of a mini-batch. -/
noncomputable def g (ω : Ω) : ι → ℝ := grad (S.loss (S.batch ω)) (S.weights ω)

/-- The gradient `g₀` of a mini-batch at the mean weights. -/
noncomputable def g₀ (ω : Ω) : ι → ℝ := grad (S.loss (S.batch ω)) S.mean

/-- The noise `ξ` of the gradient at the mean weights. -/
noncomputable def ξ (ω : Ω) : ι → ℝ := fun j => S.g₀ ω j - ∫ ω, S.g₀ ω j ∂S.P

/-- The Hessian of the loss of a mini-batch at the mean weights. -/
noncomputable def hess (ω : Ω) : Matrix ι ι ℝ := jacobian (grad (S.loss (S.batch ω))) S.mean

/-- The mean Hessian `H`. -/
noncomputable def H : Matrix ι ι ℝ := .of fun i k => ∫ ω, S.hess ω i k ∂S.P

/-- **Definition 2**, the covariance `Σ = E[δ ξᵀ]`. -/
noncomputable def cov : Matrix ι ι ℝ := .of fun k j => ∫ ω, S.δ ω k * S.ξ ω j ∂S.P

variable [Fintype ι]

/-- **Definition 2**, the covariance term `c = 2 (H Σ)ⱼⱼ`. -/
noncomputable def c (j : ι) : ℝ := 2 * (S.H * S.cov) j j

/-- The remainder `r = g - g₀ - H δ`. -/
noncomputable def r (ω : Ω) : ι → ℝ := S.g ω - S.g₀ ω - S.H *ᵥ S.δ ω

/-- The contribution `ϱ` of the remainder. -/
noncomputable def ϱ (j : ι) : ℝ :=
  Var[fun ω => S.g ω j; S.P] - Var[fun ω => S.g₀ ω j + (S.H *ᵥ S.δ ω) j; S.P]

/-- The covariance matrix of a random vector. -/
noncomputable def covMatrix (f : Ω → ι → ℝ) : Matrix ι ι ℝ :=
  .of fun i j => cov[fun ω => f ω i, fun ω => f ω j; S.P]

variable {S} [IsProbabilityMeasure S.P]

section

variable (hδ : ∀ j, MemLp (fun ω => S.δ ω j) 2 S.P) (h₀ : ∀ j, MemLp (fun ω => S.g₀ ω j) 2 S.P)
include hδ

theorem memLp_mulVec (M : Matrix ι ι ℝ) (j : ι) : MemLp (fun ω => (M *ᵥ S.δ ω) j) 2 S.P :=
  memLp_finsetSum univ fun k _ => (hδ k).const_mul (M j k)

theorem integral_δ (k : ι) : ∫ ω, S.δ ω k ∂S.P = 0 := by
  have h : Integrable (fun ω => S.weights ω k) S.P := by
    have := ((hδ k).integrable one_le_two).add (integrable_const (S.mean k))
    refine this.congr (.of_forall fun ω => ?_)
    simp [δ]
  simp only [δ, Pi.sub_apply]
  rw [integral_sub h (integrable_const _)]
  simp [mean]

theorem cov_eq (j k : ι) : S.cov k j = cov[fun ω => S.δ ω k, fun ω => S.g₀ ω j; S.P] := by
  simp only [cov, covariance, integral_δ hδ, sub_zero, ξ, of_apply]

include h₀

theorem covariance_mulVec (M : Matrix ι ι ℝ) (i j : ι) :
    cov[fun ω => (M *ᵥ S.δ ω) i, fun ω => S.g₀ ω j; S.P] = (M * S.cov) i j := by
  simp only [mulVec, dotProduct, Matrix.mul_apply]
  rw [covariance_fun_sum_left (fun k => (hδ k).const_mul (M i k)) (h₀ j)]
  exact sum_congr rfl fun k _ => by rw [covariance_const_mul_left, cov_eq hδ]

/-- **Theorem 1**, variance of the update. -/
theorem variance_update (hr : ∀ j, MemLp (fun ω => S.r ω j) 2 S.P) (j : ι) :
    MemLp (fun ω => S.g ω j) 2 S.P ∧
      Var[fun ω => S.g ω j; S.P] = Var[fun ω => S.g₀ ω j; S.P] + S.c j
        + Var[fun ω => (S.H *ᵥ S.δ ω) j; S.P] + S.ϱ j := by
  refine ⟨(((h₀ j).add (memLp_mulVec hδ S.H j)).add (hr j)).ae_eq (.of_forall fun ω => ?_), ?_⟩
  · simp [r]
  · have h := variance_add (h₀ j) (memLp_mulVec hδ S.H j)
    rw [covariance_comm, covariance_mulVec hδ h₀] at h
    change Var[fun ω => S.g₀ ω j + (S.H *ᵥ S.δ ω) j; S.P] = _ at h
    rw [ϱ, h, c]
    ring

/-- The variance under the lift exceeds that under direct softplus when `c + ϱ > 0`. -/
theorem variance_lt (hr : ∀ j, MemLp (fun ω => S.r ω j) 2 S.P) {j : ι} (h : 0 < S.c j + S.ϱ j) :
    Var[fun ω => S.g₀ ω j; S.P] < Var[fun ω => S.g ω j; S.P] := by
  have := variance_nonneg (fun ω => (S.H *ᵥ S.δ ω) j) S.P
  linarith [(variance_update hδ h₀ hr j).2]

/-- The two matrices that `H δ` adds to the covariance matrix of `g₀`, and their diagonals. -/
theorem covMatrix_add (hH : S.Hᵀ = S.H) :
    S.covMatrix (fun ω => S.g₀ ω + S.H *ᵥ S.δ ω) = S.covMatrix S.g₀
        + (S.H * S.cov + S.covᵀ * S.H) + S.H * S.covMatrix S.δ * S.H ∧
      ∀ j, S.c j = (S.H * S.cov + S.covᵀ * S.H) j j ∧
        Var[fun ω => (S.H *ᵥ S.δ ω) j; S.P] = (S.H * S.covMatrix S.δ * S.H) j j := by
  have h1 : S.covᵀ * S.H = (S.H * S.cov)ᵀ := by rw [transpose_mul, hH]
  have hs (i j : ι) : S.H i j = S.H j i := congrFun (congrFun hH j) i
  have h2 (i j : ι) : cov[fun ω => (S.H *ᵥ S.δ ω) i, fun ω => (S.H *ᵥ S.δ ω) j; S.P]
      = (S.H * S.covMatrix S.δ * S.H) i j := by
    rw [Matrix.mul_assoc]
    simp only [mulVec, dotProduct, Matrix.mul_apply, covMatrix, of_apply]
    rw [covariance_fun_sum_fun_sum (fun k => (hδ k).const_mul _) fun k => (hδ k).const_mul _]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun l _ => ?_
    rw [covariance_const_mul_left, covariance_const_mul_right, hs l j]
    ring
  refine ⟨?_, fun j => ⟨?_, ?_⟩⟩
  · ext i j
    have hi := memLp_mulVec hδ S.H i
    have hj := memLp_mulVec hδ S.H j
    have := covariance_add_left (h₀ i) hi ((h₀ j).add hj)
    rw [covariance_add_right (h₀ i) (h₀ j) hj, covariance_add_right hi (h₀ j) hj] at this
    rw [h1, Matrix.add_apply, Matrix.add_apply, Matrix.add_apply, transpose_apply, ← h2,
      ← covariance_mulVec hδ h₀, ← covariance_mulVec hδ h₀, covariance_comm _ fun ω => S.g₀ ω i]
    refine Eq.trans this ?_
    simp only [covMatrix, of_apply]
    ring
  · rw [h1, Matrix.add_apply, transpose_apply, c, two_mul]
  · rw [← h2, covariance_self (memLp_mulVec hδ S.H j).aemeasurable]

end

/-- For weights that do not vary, as those of PGD, the last three terms of Theorem 1 are zero. -/
theorem covariance_term_of_constant (h : ∀ ω ω', S.weights ω = S.weights ω') :
    S.cov = 0 ∧ ∀ j, S.c j = 0 ∧ Var[fun ω => (S.H *ᵥ S.δ ω) j; S.P] = 0 ∧ S.ϱ j = 0 := by
  have hm (ω : Ω) : S.mean = S.weights ω := by
    funext j
    simp [mean, h _ ω]
  have hd (ω : Ω) : S.δ ω = 0 := by rw [δ, hm ω, sub_self]
  have hc : S.cov = 0 := by
    ext k j
    simp [cov, hd]
  refine ⟨hc, fun j => ⟨by simp [c, hc], ?_, ?_⟩⟩
  · simp only [hd, mulVec_zero, Pi.zero_apply]
    exact variance_zero _
  · have hg (ω : Ω) : S.g ω = S.g₀ ω := by rw [g, g₀, hm ω]
    simp [ϱ, hd, hg]

/-- For weights that are independent of the mini-batch, the covariance `Σ` is zero. -/
theorem cov_eq_zero_of_indepFun [MeasurableSpace 𝓧]
    (hw : ∀ j, MemLp (fun ω => S.weights ω j) 2 S.P)
    (h₀ : ∀ j, MemLp (fun ω => S.g₀ ω j) 2 S.P)
    (hm : Measurable fun x => grad (S.loss x) S.mean) (h : S.weights ⟂ᵢ[S.P] S.batch) :
    S.cov = 0 := by
  have hδ (j : ι) : MemLp (fun ω => S.δ ω j) 2 S.P := (hw j).sub (memLp_const _)
  ext k j
  rw [cov_eq hδ]
  have hφ : Measurable fun w : ι → ℝ => w k - S.mean k := by fun_prop
  exact (h.comp hφ ((measurable_pi_apply j).comp hm)).covariance_eq_zero (hδ k) (h₀ j)

/-- **Proposition 3**, requirements of the covariance term, for the weights `w b` at an offset. -/
theorem requirements [MeasurableSpace 𝓧] (w : (ι → ℝ) → Ω → ι → ℝ) (b : ι → ℝ)
    (hb : S.weights = w b) (hw : ∀ j, MemLp (fun ω => S.weights ω j) 2 S.P)
    (h₀ : ∀ j, MemLp (fun ω => S.g₀ ω j) 2 S.P)
    (hm : Measurable fun x => grad (S.loss x) S.mean)
    (h : (∀ b b', w b = w b') ∨ (∀ ω ω', w b ω = w b ω') ∨ w b ⟂ᵢ[S.P] S.batch) (ω : Ω) :
    (jacobian (fun b => w b ω) b)ᵀ * S.cov = 0 := by
  rcases h with h | h | h
  · have : jacobian (fun b => w b ω) b = 0 := by
      ext i k
      simp [jacobian, grad, lineDeriv, h _ b]
    rw [this, transpose_zero, Matrix.zero_mul]
  · rw [(covariance_term_of_constant (hb ▸ h)).1, Matrix.mul_zero]
  · rw [cov_eq_zero_of_indepFun hw h₀ hm (hb ▸ h), Matrix.mul_zero]

omit [Fintype ι] in
/-- For the lift, the derivative with respect to the offset is the identity. -/
theorem jacobian_offset (a b : ι → ℝ) : jacobian (fun b => b + a) b = (1 : Matrix ι ι ℝ) := by
  ext i k
  have h : (fun t : ℝ => (b + t • (Pi.single k 1 : ι → ℝ) + a) i)
      = fun t => t * (Pi.single k 1 : ι → ℝ) i + (b i + a i) := by
    funext t
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  simp only [jacobian, of_apply, grad, lineDeriv]
  rw [h, deriv_add_const, deriv_mul_const_field, deriv_id'', one_mul, Pi.single_apply, one_apply]

/-- The covariance term is of first order in the size of the deviation. -/
theorem covariance_term_smul (hδ : ∀ j, MemLp (fun ω => S.δ ω j) 2 S.P) (lam : ℝ) (j : ι) :
    ({ S with weights := fun ω => S.mean + lam • S.δ ω } : Iteration Ω 𝓧 ι).c j = lam * S.c j := by
  set S' : Iteration Ω 𝓧 ι := { S with weights := fun ω => S.mean + lam • S.δ ω }
  have hm : S'.mean = S.mean := by
    funext k
    change ∫ ω, (S.mean k + lam * S.δ ω k) ∂S.P = _
    rw [integral_add (integrable_const _) (((hδ k).integrable one_le_two).const_mul _),
      integral_const_mul, integral_δ hδ]
    simp
  have hd (ω : Ω) : S'.δ ω = lam • S.δ ω := by
    change S.mean + lam • S.δ ω - S'.mean = _
    rw [hm, add_sub_cancel_left]
  have h1 : S'.H = S.H := by simp only [H, hess, hm, S']
  have h2 : S'.cov = lam • S.cov := by
    ext k j
    simp only [cov, ξ, g₀, hm, hd, S', of_apply, Matrix.smul_apply, Pi.smul_apply, smul_eq_mul,
      mul_assoc, integral_const_mul]
  rw [c, h1, h2, Matrix.mul_smul, Matrix.smul_apply, c, smul_eq_mul]
  ring

section Noise

variable [MeasurableSpace 𝓧] {e : Ω → ι → ℝ} (he : ∀ j, MemLp (fun ω => e ω j) 2 S.P)
  (he₀ : ∀ j, ∫ ω, e ω j ∂S.P = 0) (hi : S.batch ⟂ᵢ[S.P] e)
  (h₀ : ∀ j, MemLp (fun ω => S.g₀ ω j) 2 S.P)
  (hH : ∀ i k, MemLp (fun ω => S.hess ω i k) 2 S.P)
  (hm : Measurable fun x => grad (S.loss x) S.mean)
  (hm' : ∀ i k, Measurable fun x => jacobian (grad (S.loss x)) S.mean i k)

/-- The terms `q` of higher order in the noise `lam ε`. -/
noncomputable def q (S : Iteration Ω 𝓧 ι) (e : Ω → ι → ℝ) (lam : ℝ) (ω : Ω) : ι → ℝ :=
  (lam ^ 2)⁻¹ • (grad (S.loss (S.batch ω)) (S.mean + lam • e ω) - S.g₀ ω - lam • S.hess ω *ᵥ e ω)

include he hi hH hm'

theorem memLp_hess_mul (j k : ι) : MemLp (fun ω => S.hess ω j k * e ω k) 2 S.P := by
  refine (memLp_two_iff_integrable_sq ((hH j k).1.mul (he k).1)).2 ?_
  have := (hi.comp ((hm' j k).pow_const 2) ((measurable_pi_apply k).pow_const 2)).integrable_mul
    (hH j k).integrable_sq (he k).integrable_sq
  exact this.congr (.of_forall fun ω => (mul_pow _ _ 2).symm)

theorem memLp_hess_mulVec (j : ι) : MemLp (fun ω => (S.hess ω *ᵥ e ω) j) 2 S.P :=
  memLp_finsetSum univ fun k _ => memLp_hess_mul he hi hH hm' j k

include he₀ h₀ hm

/-- The term of first order in the noise has zero covariance with the gradient `g₀`. -/
theorem covariance_noise (j : ι) :
    cov[fun ω => S.g₀ ω j, fun ω => (S.hess ω *ᵥ e ω) j; S.P] = 0 := by
  simp only [mulVec, dotProduct]
  rw [covariance_fun_sum_right (memLp_hess_mul he hi hH hm' j) (h₀ j)]
  refine sum_eq_zero fun k _ => ?_
  have hgj : Measurable fun x => grad (S.loss x) S.mean j := (measurable_pi_apply j).comp hm
  have h1 : ∫ ω, S.hess ω j k * e ω k ∂S.P = 0 := by
    have := (hi.comp (hm' j k) (measurable_pi_apply k)).integral_fun_mul_eq_mul_integral
      (hH j k).1 (he k).1
    exact this.trans (by simp [he₀ k])
  have h2 : ∫ ω, S.g₀ ω j * (S.hess ω j k * e ω k) ∂S.P = 0 := by
    have := (hi.comp (hgj.mul (hm' j k)) (measurable_pi_apply k)).integral_fun_mul_eq_mul_integral
      ((h₀ j).1.mul (hH j k).1) (he k).1
    simp only [← mul_assoc]
    exact this.trans (by simp [he₀ k])
  rw [covariance_eq_sub (h₀ j) (memLp_hess_mul he hi hH hm' j k), h1, mul_zero, sub_zero]
  exact h2

/-- The variance of the update under the noise `lam ε`. -/
theorem variance_noise {lam : ℝ} (hq : ∀ j, MemLp (fun ω => S.q e lam ω j) 2 S.P) (j : ι) :
    Var[fun ω => grad (S.loss (S.batch ω)) (S.mean + lam • e ω) j; S.P]
      = Var[fun ω => S.g₀ ω j; S.P]
        + lam ^ 2 * (Var[fun ω => (S.hess ω *ᵥ e ω) j; S.P]
          + 2 * cov[fun ω => S.g₀ ω j, fun ω => S.q e lam ω j; S.P])
        + 2 * lam ^ 3 * cov[fun ω => (S.hess ω *ᵥ e ω) j, fun ω => S.q e lam ω j; S.P]
        + lam ^ 4 * Var[fun ω => S.q e lam ω j; S.P] := by
  have hB := memLp_hess_mulVec he hi hH hm' j
  have h1 := variance_add (h₀ j) (hB.const_mul lam)
  have h2 := variance_add ((h₀ j).add (hB.const_mul lam)) ((hq j).const_mul (lam ^ 2))
  have h3 := covariance_add_left (h₀ j) (hB.const_mul lam) ((hq j).const_mul (lam ^ 2))
  rw [variance_const_mul, covariance_const_mul_right, covariance_noise he he₀ hi h₀ hH hm hm'] at h1
  rw [variance_const_mul, h3, h1, covariance_const_mul_right, covariance_const_mul_right,
    covariance_const_mul_left] at h2
  refine Eq.trans (congrArg (Var[·; S.P]) (funext fun ω => ?_)) (h2.trans (by ring))
  rcases eq_or_ne lam 0 with rfl | hl
  · simp [g₀]
  · simp only [Pi.add_apply, q, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    field_simp
    ring

/-- The noise changes the variance only at second order in its size. -/
theorem variance_noise_isBigO {C : ℝ}
    (hq : ∀ᶠ lam in 𝓝 (0 : ℝ), ∀ j, MemLp (fun ω => S.q e lam ω j) 2 S.P ∧
      ∫ ω, S.q e lam ω j ^ 2 ∂S.P ≤ C)
    (j : ι) :
    (fun lam : ℝ => Var[fun ω => grad (S.loss (S.batch ω)) (S.mean + lam • e ω) j; S.P]
      - Var[fun ω => S.g₀ ω j; S.P]) =O[𝓝 0] fun lam => lam ^ 2 := by
  set V := Var[fun ω => (S.hess ω *ᵥ e ω) j; S.P]
  set V₀ := Var[fun ω => S.g₀ ω j; S.P]
  have hB := memLp_hess_mulVec he hi hH hm' j
  have hcov {A B : Ω → ℝ} (hA : MemLp A 2 S.P) (hB : MemLp B 2 S.P) :
      |2 * cov[A, B; S.P]| ≤ Var[A; S.P] + Var[B; S.P] := by
    have h1 := variance_add hA hB
    have h2 := variance_sub hA hB
    rw [abs_le]
    constructor <;> linarith [variance_nonneg (A + B) S.P, variance_nonneg (A - B) S.P]
  refine IsBigO.of_bound (2 * V + V₀ + 3 * C) ?_
  filter_upwards [hq, Metric.ball_mem_nhds (0 : ℝ) one_pos] with lam hq hl
  have hl : |lam| ≤ 1 := by simpa using (mem_ball_zero_iff.1 hl).le
  have hW : Var[fun ω => S.q e lam ω j; S.P] ≤ C :=
    (variance_le_expectation_sq (hq j).1.1).trans (hq j).2
  have hW₀ := variance_nonneg (fun ω => S.q e lam ω j) S.P
  have h1 := hcov (h₀ j) (hq j).1
  have h2 := hcov hB (hq j).1
  rw [variance_noise he he₀ hi h₀ hH hm hm' (fun j => (hq j).1)]
  set W := Var[fun ω => S.q e lam ω j; S.P]
  set c₁ := cov[fun ω => S.g₀ ω j, fun ω => S.q e lam ω j; S.P]
  set c₂ := cov[fun ω => (S.hess ω *ᵥ e ω) j, fun ω => S.q e lam ω j; S.P]
  have hV : 0 ≤ V := variance_nonneg _ _
  have e1 : V₀ + lam ^ 2 * (V + 2 * c₁) + 2 * lam ^ 3 * c₂ + lam ^ 4 * W - V₀
      = (V + 2 * c₁ + lam * (2 * c₂) + lam ^ 2 * W) * lam ^ 2 := by ring
  rw [e1, norm_mul]
  refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
  have h3 : |lam * (2 * c₂)| ≤ V + W := by
    rw [abs_mul]
    exact (mul_le_of_le_one_left (abs_nonneg _) hl).trans h2
  have h4 : lam ^ 2 * W ≤ W := mul_le_of_le_one_left hW₀ (by
    rw [← sq_abs]; exact pow_le_one₀ (abs_nonneg _) hl)
  rw [Real.norm_eq_abs, abs_le]
  have := abs_le.1 h1
  have := abs_le.1 h3
  constructor <;> nlinarith [mul_nonneg (sq_nonneg lam) hW₀]

end Noise

end Iteration

end IcnnLift
