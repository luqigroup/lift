import Mathlib

/-! The update of the weights that the lift outputs (Proposition 1, Corollaries 1 and 2). The
parameters `(b, A)` and `(b, A, φ)` are each one vector. -/

open Filter Asymptotics Matrix Finset
open scoped Topology

namespace IcnnLift

variable {α ι κ ν : Type*}

section Gradient

variable [DecidableEq α]

/-- The gradient, as the vector of the partial derivatives. -/
noncomputable def grad (f : (α → ℝ) → ℝ) (x : α → ℝ) : α → ℝ :=
  fun a => lineDeriv ℝ f x (Pi.single a 1)

/-- The matrix of the partial derivatives. -/
noncomputable def jacobian (f : (α → ℝ) → κ → ℝ) (x : α → ℝ) : Matrix κ α ℝ :=
  .of fun k => grad (fun y => f y k) x

variable [Fintype α] {f : (α → ℝ) → ℝ} {x : α → ℝ}

theorem fderiv_eq_grad (h : DifferentiableAt ℝ f x) (v : α → ℝ) :
    fderiv ℝ f x v = grad f x ⬝ᵥ v := by
  rw [← ContinuousLinearMap.coe_coe, LinearMap.pi_apply_eq_sum_univ, dotProduct]
  refine sum_congr rfl fun a _ => ?_
  rw [grad, h.lineDeriv_eq_fderiv, smul_eq_mul, mul_comm, ContinuousLinearMap.coe_coe]
  congr 2
  ext i
  simp [Pi.single_apply, eq_comm]

theorem hasDerivAt_comp_grad {c : ℝ → α → ℝ} {v : α → ℝ} {t : ℝ} (h : DifferentiableAt ℝ f (c t))
    (hc : HasDerivAt c v t) : HasDerivAt (fun s => f (c s)) (grad f (c t) ⬝ᵥ v) t := by
  rw [← fderiv_eq_grad h]
  exact h.hasFDerivAt.comp_hasDerivAt t hc

theorem hasDerivAt_comp_jacobian [Fintype κ] {f : (α → ℝ) → κ → ℝ} {c : ℝ → α → ℝ} {v : α → ℝ}
    {t : ℝ} (h : DifferentiableAt ℝ f (c t)) (hc : HasDerivAt c v t) :
    HasDerivAt (fun s => f (c s)) (jacobian f (c t) *ᵥ v) t :=
  hasDerivAt_pi.2 fun k => hasDerivAt_comp_grad (differentiableAt_pi.1 h k) hc

end Gradient

section Training

variable [DecidableEq α]

/-- One step of stochastic gradient descent on the loss `L` of a mini-batch. -/
noncomputable def sgdStep (η : ℝ) (L : (α → ℝ) → ℝ) (x : α → ℝ) : α → ℝ := x - η • grad L x

/-- Stochastic gradient descent on the losses `L t` of the mini-batches. -/
noncomputable def sgd (η : ℝ) (L : ℕ → (α → ℝ) → ℝ) (x₀ : α → ℝ) : ℕ → α → ℝ
  | 0 => x₀
  | t + 1 => sgdStep η (L t) (sgd η L x₀ t)

/-- Adam, with its two running averages, where `F` multiplies the step of each parameter. -/
noncomputable def adam (η β₁ β₂ ε : ℝ) (F : α → ℝ → ℝ) (L : ℕ → (α → ℝ) → ℝ) (x₀ : α → ℝ) :
    ℕ → (α → ℝ) × (α → ℝ) × (α → ℝ)
  | 0 => (x₀, 0, 0)
  | t + 1 =>
    let s := adam η β₁ β₂ ε F L x₀ t
    let m := β₁ • s.2.1 + (1 - β₁) • grad (L t) s.1
    let v := β₂ • s.2.2 + (1 - β₂) • grad (L t) s.1 ^ 2
    (fun a => s.1 a - η * F a (v a / (1 - β₂ ^ (t + 1))) *
      (m a / (1 - β₁ ^ (t + 1)) / (√(v a / (1 - β₂ ^ (t + 1))) + ε)), m, v)

end Training

theorem dot_self_nonneg [Fintype α] (x : α → ℝ) : 0 ≤ x ⬝ᵥ x :=
  sum_nonneg fun a _ => mul_self_nonneg (x a)

/-- The contribution of the layers that compute the summary is positive semi-definite. -/
theorem posSemidef_layers [Fintype ι] [Fintype κ] [Fintype ν] (A : Matrix ι κ ℝ)
    (J : Matrix κ ν ℝ) :
    (A * (J * Jᵀ) * Aᵀ).PosSemidef := by
  have := posSemidef_self_mul_conjTranspose (A * J)
  rwa [conjTranspose_eq_transpose_of_trivial, transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc J,
    ← Matrix.mul_assoc A] at this

section Lift

/-- The summary does not depend on the order of the samples. -/
theorem summary_perm {𝓧 : Type*} {n : ℕ} (f : 𝓧 → κ → ℝ) (x : Fin n → 𝓧) (e : Equiv.Perm (Fin n)) :
    (n : ℝ)⁻¹ • ∑ i, f (x (e i)) = (n : ℝ)⁻¹ • ∑ i, f (x i) := by
  rw [Equiv.sum_comp e fun i => f (x i)]

variable [Fintype κ]

/-- The offset `b`. -/
def offset (q : ι ⊕ ι × κ → ℝ) : ι → ℝ := fun j => q (.inl j)

/-- The last layer `A`. -/
def lastLayer (q : ι ⊕ ι × κ → ℝ) : Matrix ι κ ℝ := .of fun j k => q (.inr (j, k))

/-- The unconstrained weights `b + A z` that the lift outputs at the summary `z`. -/
def weights (q : ι ⊕ ι × κ → ℝ) (z : κ → ℝ) : ι → ℝ := offset q + lastLayer q *ᵥ z

/-- The weights that the lift outputs for a mini-batch with the summary `ζ φ`. -/
def weightsAll (ζ : (ν → ℝ) → κ → ℝ) (p : (ι ⊕ ι × κ) ⊕ ν → ℝ) : ι → ℝ :=
  weights (fun i => p (.inl i)) (ζ fun n => p (.inr n))

theorem weights_apply (q : ι ⊕ ι × κ → ℝ) (z : κ → ℝ) (j : ι) :
    weights q z j = q (.inl j) + ∑ k, q (.inr (j, k)) * z k := rfl

/-- The lift trains `K + 1` parameters for each weight. -/
theorem card_parameters [Fintype ι] :
    Fintype.card (ι ⊕ ι × κ) = Fintype.card ι * (Fintype.card κ + 1) := by
  rw [Fintype.card_sum, Fintype.card_prod]
  ring

/-- With `A = 0`, the lift is direct softplus with the offset as its stored weights. -/
theorem weights_of_lastLayer_eq_zero {q : ι ⊕ ι × κ → ℝ} (h : lastLayer q = 0) (z : κ → ℝ) :
    weights q z = offset q := by simp [weights, h]

variable [DecidableEq ι] [DecidableEq κ]

theorem weights_add_offset (q : ι ⊕ ι × κ → ℝ) (z : κ → ℝ) (j : ι) (t : ℝ) :
    weights (q + t • Pi.single (.inl j) 1) z = weights q z + t • Pi.single j 1 := by
  ext i
  simp [weights_apply, Pi.single_apply]
  ring

theorem weights_add_lastLayer (q : ι ⊕ ι × κ → ℝ) (z : κ → ℝ) (j : ι) (k : κ) (t : ℝ) :
    weights (q + t • Pi.single (.inr (j, k)) 1) z = weights q z + (z k * t) • Pi.single j 1 := by
  ext i
  by_cases h : i = j
  · subst h
    simp only [weights_apply, Pi.add_apply, Pi.smul_apply, Pi.single_apply, smul_eq_mul, add_mul]
    simp [sum_add_distrib, add_assoc, mul_comm]
  · simp [weights_apply, h]

theorem grad_offset (ℓ : (ι → ℝ) → ℝ) (q : ι ⊕ ι × κ → ℝ) (z : κ → ℝ) (j : ι) :
    grad (fun q => ℓ (weights q z)) q (.inl j) = grad ℓ (weights q z) j := by
  simp only [grad, lineDeriv, weights_add_offset]

theorem grad_lastLayer (ℓ : (ι → ℝ) → ℝ) (q : ι ⊕ ι × κ → ℝ) (z : κ → ℝ) (j : ι) (k : κ) :
    grad (fun q => ℓ (weights q z)) q (.inr (j, k)) = grad ℓ (weights q z) j * z k := by
  simp only [grad, lineDeriv, weights_add_lastLayer]
  exact (deriv_comp_mul_left (z k) (fun s => ℓ (weights q z + s • Pi.single j 1)) 0).trans
    (by rw [mul_zero, smul_eq_mul, mul_comm])

theorem weights_sgdStep (η : ℝ) (ℓ : (ι → ℝ) → ℝ) (q : ι ⊕ ι × κ → ℝ) (z z' : κ → ℝ) :
    weights (sgdStep η (fun q => ℓ (weights q z)) q) z'
      = weights q z' - (η * (1 + z ⬝ᵥ z')) • grad ℓ (weights q z) := by
  ext j
  simp only [weights_apply, sgdStep, Pi.sub_apply, Pi.smul_apply, grad_offset, grad_lastLayer,
    smul_eq_mul, sub_mul, sum_sub_distrib, dotProduct]
  have : ∑ k, η * (grad ℓ (weights q z) j * z k) * z' k
      = η * grad ℓ (weights q z) j * ∑ k, z k * z' k := by
    rw [mul_sum]
    exact sum_congr rfl fun k _ => by ring
  rw [this]
  ring

/-- **Corollary 1**, constant summary. -/
theorem constant_summary (η : ℝ) (ℓ : ℕ → (ι → ℝ) → ℝ) (z : κ → ℝ) (q₀ : ι ⊕ ι × κ → ℝ) (t : ℕ) :
    weights (sgd η (fun t q => ℓ t (weights q z)) q₀ t) z
      = sgd (η * (1 + z ⬝ᵥ z)) ℓ (weights q₀ z) t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [sgd, weights_sgdStep, ih, sgd, sgdStep]

variable [DecidableEq ν]

theorem grad_weightsAll_inl (ℓ : (ι → ℝ) → ℝ) (ζ : (ν → ℝ) → κ → ℝ) (p : (ι ⊕ ι × κ) ⊕ ν → ℝ)
    (i : ι ⊕ ι × κ) :
    grad (fun p => ℓ (weightsAll ζ p)) p (.inl i)
      = grad (fun q => ℓ (weights q (ζ fun n => p (.inr n)))) (fun i => p (.inl i)) i := by
  simp only [grad, lineDeriv, weightsAll]
  congr 1
  funext t
  congr 2
  · funext i'
    simp [Pi.single_apply]
  · congr 1
    funext n
    simp

variable [Fintype ι] [Fintype ν]

theorem hasDerivAt_mulVec {m n : Type*} [Fintype n] [Fintype m] (M : Matrix m n ℝ) {c : ℝ → n → ℝ}
    {v : n → ℝ} {t : ℝ} (hc : HasDerivAt c v t) : HasDerivAt (fun s => M *ᵥ c s) (M *ᵥ v) t :=
  (LinearMap.toContinuousLinearMap (Matrix.mulVecLin M)).hasFDerivAt.comp_hasDerivAt t hc

theorem grad_layers {ℓ : (ι → ℝ) → ℝ} {ζ : (ν → ℝ) → κ → ℝ} {p : (ι ⊕ ι × κ) ⊕ ν → ℝ}
    (hℓ : DifferentiableAt ℝ ℓ (weightsAll ζ p)) (hζ : DifferentiableAt ℝ ζ fun n => p (.inr n))
    (n : ν) :
    grad (fun p => ℓ (weightsAll ζ p)) p (.inr n)
      = ((jacobian ζ fun n => p (.inr n))ᵀ *ᵥ (lastLayer fun i => p (.inl i))ᵀ *ᵥ
          grad ℓ (weightsAll ζ p)) n := by
  set φ : ν → ℝ := fun n => p (.inr n)
  set q : ι ⊕ ι × κ → ℝ := fun i => p (.inl i)
  let e : ν → ℝ := Pi.single n 1
  have hc : HasDerivAt (fun t : ℝ => φ + t • e) e 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const e).const_add φ
  have h0 : φ + (0 : ℝ) • e = φ := by simp
  have hz : HasDerivAt (fun t : ℝ => weights q (ζ (φ + t • e)))
      (lastLayer q *ᵥ jacobian ζ φ *ᵥ e) 0 := by
    have := hasDerivAt_comp_jacobian (f := ζ) (c := fun t : ℝ => φ + t • e) (by rwa [h0]) hc
    rw [h0] at this
    exact (hasDerivAt_mulVec (lastLayer q) this).const_add (offset q)
  have h : HasDerivAt (fun t : ℝ => ℓ (weights q (ζ (φ + t • e))))
      (grad ℓ (weightsAll ζ p) ⬝ᵥ lastLayer q *ᵥ jacobian ζ φ *ᵥ e) 0 := by
    have := hasDerivAt_comp_grad (f := ℓ) (c := fun t : ℝ => weights q (ζ (φ + t • e)))
      (by rw [h0]; exact hℓ) hz
    rwa [h0] at this
  have he : (fun t : ℝ => ℓ (weightsAll ζ (p + t • Pi.single (.inr n) 1)))
      = fun t => ℓ (weights q (ζ (φ + t • e))) := by
    funext t
    simp only [weightsAll]
    congr 2
    · funext i'
      simp [q]
    · congr 1
      funext n
      simp [φ, e, Pi.single_apply]
  rw [grad, lineDeriv, he, h.deriv, dotProduct_mulVec, dotProduct_mulVec, dotProduct_single,
    mul_one, mulVec_transpose, mulVec_transpose]

/-- The change of the weights for another mini-batch, with the summary `ζ'`, at any step size. -/
theorem weightsAll_sgdStep {ℓ : (ι → ℝ) → ℝ} {ζ : (ν → ℝ) → κ → ℝ} {p : (ι ⊕ ι × κ) ⊕ ν → ℝ}
    (hℓ : DifferentiableAt ℝ ℓ (weightsAll ζ p)) (hζ : DifferentiableAt ℝ ζ fun n => p (.inr n))
    (ζ' : (ν → ℝ) → κ → ℝ) (η : ℝ) :
    let φ : ν → ℝ := fun n => p (.inr n)
    let A := lastLayer fun i => p (.inl i)
    let g := grad ℓ (weightsAll ζ p)
    let z' := ζ' (φ - η • (jacobian ζ φ)ᵀ *ᵥ Aᵀ *ᵥ g)
    weightsAll ζ' (sgdStep η (fun p => ℓ (weightsAll ζ p)) p) - weightsAll ζ' p
      = -(η * (1 + ζ φ ⬝ᵥ z')) • g + A *ᵥ (z' - ζ' φ) := by
  intro φ A g z'
  have h1 : (fun i => sgdStep η (fun p => ℓ (weightsAll ζ p)) p (.inl i))
      = sgdStep η (fun q => ℓ (weights q (ζ φ))) (fun i => p (.inl i)) := by
    funext i
    simp [sgdStep, grad_weightsAll_inl, φ]
  have h2 : (fun n => sgdStep η (fun p => ℓ (weightsAll ζ p)) p (.inr n))
      = φ - η • (jacobian ζ φ)ᵀ *ᵥ Aᵀ *ᵥ g := by
    funext n
    simp [sgdStep, grad_layers hℓ hζ, φ, A, g]
  rw [weightsAll, h1, h2, weights_sgdStep, mulVec_sub]
  change _ - _ • g - (_ + A *ᵥ ζ' φ) = _
  rw [show weights (fun i => p (.inl i)) z' = offset (fun i => p (.inl i)) + A *ᵥ z' from rfl]
  module

theorem hasDerivAt_weightsAll_sgdStep {ℓ : (ι → ℝ) → ℝ} {ζ ζ' : (ν → ℝ) → κ → ℝ}
    {p : (ι ⊕ ι × κ) ⊕ ν → ℝ} (hℓ : DifferentiableAt ℝ ℓ (weightsAll ζ p))
    (hζ : DifferentiableAt ℝ ζ fun n => p (.inr n))
    (hζ' : DifferentiableAt ℝ ζ' fun n => p (.inr n)) :
    let φ : ν → ℝ := fun n => p (.inr n)
    let A := lastLayer fun i => p (.inl i)
    HasDerivAt (fun η => weightsAll ζ' (sgdStep η (fun p => ℓ (weightsAll ζ p)) p))
      (-(((1 + ζ φ ⬝ᵥ ζ' φ) • (1 : Matrix ι ι ℝ) + A * jacobian ζ' φ * (jacobian ζ φ)ᵀ * Aᵀ) *ᵥ
        grad ℓ (weightsAll ζ p))) 0 := by
  intro φ A
  set g := grad ℓ (weightsAll ζ p)
  set d := (jacobian ζ φ)ᵀ *ᵥ Aᵀ *ᵥ g
  have h0 : φ - (0 : ℝ) • d = φ := by simp
  have hz : HasDerivAt (fun η : ℝ => ζ' (φ - η • d)) (jacobian ζ' φ *ᵥ (-d)) 0 := by
    have hc : HasDerivAt (fun η : ℝ => φ - η • d) (-d) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const d).const_sub φ
    have := hasDerivAt_comp_jacobian (f := ζ') (c := fun η : ℝ => φ - η • d) (by rwa [h0]) hc
    rwa [h0] at this
  have hs : HasDerivAt (fun η : ℝ => η * (1 + ζ φ ⬝ᵥ ζ' (φ - η • d))) (1 + ζ φ ⬝ᵥ ζ' φ) 0 := by
    have hd : HasDerivAt (fun η : ℝ => ζ φ ⬝ᵥ ζ' (φ - η • d))
        (ζ φ ⬝ᵥ jacobian ζ' φ *ᵥ (-d)) 0 :=
      HasDerivAt.fun_sum fun k _ => (hasDerivAt_pi.1 hz k).const_mul (ζ φ k)
    simpa using (hasDerivAt_id (0 : ℝ)).fun_mul (hd.const_add 1)
  have h := ((hs.smul_const g).neg.add (hasDerivAt_mulVec A (hz.sub_const (ζ' φ)))).add_const
    (weightsAll ζ' p)
  refine (h.congr_deriv ?_).congr_of_eventuallyEq (.of_forall fun η => ?_)
  · rw [add_mulVec, smul_mulVec, one_mulVec, ← mulVec_mulVec, ← mulVec_mulVec, ← mulVec_mulVec,
      mulVec_neg, mulVec_neg, neg_add]
  · have := weightsAll_sgdStep hℓ hζ ζ' η
    simp only [Pi.add_apply, Pi.neg_apply]
    rw [← neg_smul]
    exact sub_eq_iff_eq_add.1 this

/-- The same change to first order in the step size. -/
theorem update_weights_other {ℓ : (ι → ℝ) → ℝ} {ζ ζ' : (ν → ℝ) → κ → ℝ}
    {p : (ι ⊕ ι × κ) ⊕ ν → ℝ} (hℓ : DifferentiableAt ℝ ℓ (weightsAll ζ p))
    (hζ : DifferentiableAt ℝ ζ fun n => p (.inr n))
    (hζ' : DifferentiableAt ℝ ζ' fun n => p (.inr n)) :
    let φ : ν → ℝ := fun n => p (.inr n)
    let A := lastLayer fun i => p (.inl i)
    (fun η => weightsAll ζ' (sgdStep η (fun p => ℓ (weightsAll ζ p)) p) - weightsAll ζ' p
      - (-η) • ((1 + ζ φ ⬝ᵥ ζ' φ) • (1 : Matrix ι ι ℝ)
          + A * jacobian ζ' φ * (jacobian ζ φ)ᵀ * Aᵀ) *ᵥ grad ℓ (weightsAll ζ p))
      =o[𝓝 0] fun η => η := by
  intro φ A
  have h := hasDerivAt_iff_isLittleO.1 (hasDerivAt_weightsAll_sgdStep hℓ hζ hζ')
  simpa [sgdStep] using h

/-- **Proposition 1**, update of the weights. -/
theorem update_weights {ℓ : (ι → ℝ) → ℝ} {ζ : (ν → ℝ) → κ → ℝ} {p : (ι ⊕ ι × κ) ⊕ ν → ℝ}
    (hℓ : DifferentiableAt ℝ ℓ (weightsAll ζ p)) (hζ : DifferentiableAt ℝ ζ fun n => p (.inr n)) :
    let z := ζ fun n => p (.inr n)
    let J := jacobian ζ fun n => p (.inr n)
    let A := lastLayer fun i => p (.inl i)
    (fun η => weightsAll ζ (sgdStep η (fun p => ℓ (weightsAll ζ p)) p) - weightsAll ζ p
      - (-η) • ((1 + z ⬝ᵥ z) • (1 : Matrix ι ι ℝ) + A * (J * Jᵀ) * Aᵀ) *ᵥ grad ℓ (weightsAll ζ p))
      =o[𝓝 0] fun η => η := by
  intro z J A
  simpa only [Matrix.mul_assoc] using update_weights_other hℓ hζ hζ

/-- To first order, the loss decreases at least `1 + ‖z‖²` times as fast. -/
theorem loss_decrease {ℓ : (ι → ℝ) → ℝ} {ζ : (ν → ℝ) → κ → ℝ} {p : (ι ⊕ ι × κ) ⊕ ν → ℝ}
    (hℓ : DifferentiableAt ℝ ℓ (weightsAll ζ p)) (hζ : DifferentiableAt ℝ ζ fun n => p (.inr n)) :
    let z := ζ fun n => p (.inr n)
    ∃ r r₀ : ℝ, HasDerivAt
        (fun η => ℓ (weightsAll ζ (sgdStep η (fun p => ℓ (weightsAll ζ p)) p))) (-r) 0 ∧
      HasDerivAt (fun η => ℓ (sgdStep η ℓ (weightsAll ζ p))) (-r₀) 0 ∧
      0 ≤ r₀ ∧ (1 + z ⬝ᵥ z) * r₀ ≤ r := by
  intro z
  set g := grad ℓ (weightsAll ζ p)
  set A := lastLayer fun i => p (.inl i)
  set J := jacobian ζ fun n => p (.inr n)
  have h0 (L : ((ι ⊕ ι × κ) ⊕ ν → ℝ) → ℝ) : sgdStep 0 L p = p := by simp [sgdStep]
  have h0' : sgdStep 0 ℓ (weightsAll ζ p) = weightsAll ζ p := by simp [sgdStep]
  have hd : HasDerivAt (fun η => sgdStep η ℓ (weightsAll ζ p)) (-g) 0 := by
    simpa [sgdStep] using ((hasDerivAt_id (0 : ℝ)).smul_const g).const_sub (weightsAll ζ p)
  have h1 := hasDerivAt_comp_grad (f := ℓ) (by rwa [h0])
    (hasDerivAt_weightsAll_sgdStep hℓ hζ hζ)
  have h2 := hasDerivAt_comp_grad (f := ℓ) (by rwa [h0']) hd
  rw [h0, dotProduct_neg] at h1
  rw [h0', dotProduct_neg] at h2
  refine ⟨_, _, h1, h2, dot_self_nonneg g, ?_⟩
  have hsq : g ⬝ᵥ (A * J * Jᵀ * Aᵀ) *ᵥ g = (Jᵀ *ᵥ Aᵀ *ᵥ g) ⬝ᵥ (Jᵀ *ᵥ Aᵀ *ᵥ g) := by
    simp only [← mulVec_mulVec]
    rw [dotProduct_mulVec, dotProduct_mulVec, ← mulVec_transpose, ← mulVec_transpose]
  rw [add_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul, hsq]
  exact le_add_of_nonneg_right (dot_self_nonneg _)

end Lift

section Adam

variable [Fintype κ]

/-- The factor `F` of Corollary 2, at the corrected average `v` of the squared gradient. -/
noncomputable def adamFactor (ε : ℝ) (z : κ → ℝ) (v : ℝ) : ℝ :=
  1 + ∑ k, ((1 - ε / (|z k| * √v + ε)) * |z k| + ε / (|z k| * √v + ε) * z k ^ 2)

theorem adam_step_entry {ε : ℝ} (hε : 0 < ε) (z m v : ℝ) :
    z * m / (√(z ^ 2 * v) + ε) * z
      = ((1 - ε / (|z| * √v + ε)) * |z| + ε / (|z| * √v + ε) * z ^ 2) * (m / (√v + ε)) := by
  have h1 : 0 < |z| * √v + ε := by positivity
  have h2 : 0 < √v + ε := by positivity
  rw [Real.sqrt_mul (sq_nonneg z), Real.sqrt_sq_eq_abs]
  field_simp
  rw [← sq_abs z]
  ring

theorem adam_step_sum {ε : ℝ} (hε : 0 < ε) (η b m v : ℝ) (a z : κ → ℝ) :
    b - η * (m / (√v + ε)) + ∑ k, (a k - η * (z k * m / (√(z k ^ 2 * v) + ε))) * z k
      = b + ∑ k, a k * z k - η * adamFactor ε z v * (m / (√v + ε)) := by
  have h : ∑ k, η * (z k * m / (√(z k ^ 2 * v) + ε)) * z k
      = η * (m / (√v + ε)) * (adamFactor ε z v - 1) := by
    rw [adamFactor, add_sub_cancel_left, mul_sum]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_assoc, adam_step_entry hε]
    ring
  simp only [sub_mul, sum_sub_distrib, h]
  ring

/-- The bounds on the factor of Corollary 2. -/
theorem adamFactor_bounds {ε : ℝ} (hε : 0 < ε) (z : κ → ℝ) (v : ℝ) :
    1 + ∑ k, min |z k| (z k ^ 2) ≤ adamFactor ε z v ∧
      adamFactor ε z v ≤ 1 + ∑ k, max |z k| (z k ^ 2) := by
  have h (k : κ) : 0 < ε / (|z k| * √v + ε) ∧ ε / (|z k| * √v + ε) ≤ 1 := by
    have : 0 < |z k| * √v + ε := by positivity
    exact ⟨by positivity, (div_le_one this).2 (by linarith [show 0 ≤ |z k| * √v by positivity])⟩
  refine ⟨add_le_add_right (sum_le_sum fun k _ => ?_) 1,
    add_le_add_right (sum_le_sum fun k _ => ?_) 1⟩
  · nlinarith [h k, min_le_left |z k| (z k ^ 2), min_le_right |z k| (z k ^ 2)]
  · nlinarith [h k, le_max_left |z k| (z k ^ 2), le_max_right |z k| (z k ^ 2)]

/-- For a summary of norm `ρ ≤ 1`, this factor is at most `1 + ρ √K`. -/
theorem adamFactor_le {ε ρ : ℝ} (hε : 0 < ε) {z : κ → ℝ} (hρ : 0 ≤ ρ) (hρ' : ρ ≤ 1)
    (hz : ∑ k, z k ^ 2 = ρ ^ 2) (v : ℝ) : adamFactor ε z v ≤ 1 + ρ * √(Fintype.card κ) := by
  have h1 (k : κ) : |z k| ≤ 1 := by
    refine (sq_le_one_iff₀ (abs_nonneg _)).1 ?_
    rw [sq_abs]
    exact (single_le_sum (fun k _ => sq_nonneg (z k)) (mem_univ k)).trans
      (hz.le.trans (pow_le_one₀ hρ hρ'))
  have h2 (k : κ) : max |z k| (z k ^ 2) = |z k| := max_eq_left (by
    rw [← sq_abs]
    nlinarith [h1 k, abs_nonneg (z k)])
  refine (adamFactor_bounds hε z v).2.trans ((add_le_add_iff_left 1).2 ?_)
  simp only [h2]
  refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), ← hz, mul_comm]
  simpa using sq_sum_le_card_mul_sum_sq (s := univ) (f := fun k => |z k|)

/-- As `ε → 0`, this factor tends to `1 + ‖z‖₁`. -/
theorem tendsto_adamFactor_eps (z : κ → ℝ) {v : ℝ} (hv : 0 < v) :
    Tendsto (fun ε => adamFactor ε z v) (𝓝[>] 0) (𝓝 (1 + ∑ k, |z k|)) := by
  refine (tendsto_finsetSum _ fun k _ => ?_).const_add 1
  rcases eq_or_ne (z k) 0 with h | h
  · simp [h]
  have hc : 0 < |z k| * √v := by positivity
  have hw : Tendsto (fun ε => ε / (|z k| * √v + ε)) (𝓝[>] 0) (𝓝 0) := by
    have : ContinuousAt (fun ε : ℝ => ε / (|z k| * √v + ε)) 0 :=
      continuousAt_id.div (by fun_prop) (by simpa using hc.ne')
    simpa using this.tendsto.mono_left nhdsWithin_le_nhds
  simpa using ((hw.const_sub 1).mul_const |z k|).add (hw.mul_const (z k ^ 2))

/-- As the average of the squared gradient tends to zero, this factor tends to `1 + ‖z‖₂²`. -/
theorem tendsto_adamFactor_average {ε : ℝ} (hε : 0 < ε) (z : κ → ℝ) :
    Tendsto (adamFactor ε z) (𝓝 0) (𝓝 (1 + z ⬝ᵥ z)) := by
  refine (tendsto_finsetSum _ fun k _ => ?_).const_add 1
  have hw : Tendsto (fun v => ε / (|z k| * √v + ε)) (𝓝 0) (𝓝 1) := by
    have : ContinuousAt (fun v : ℝ => ε / (|z k| * √v + ε)) 0 :=
      continuousAt_const.div (by fun_prop) (by simpa using hε.ne')
    simpa [hε.ne'] using this.tendsto
  simpa [← sq] using ((hw.const_sub 1).mul_const |z k|).add (hw.mul_const (z k ^ 2))

/-- For a gradient `c` that is the same in all iterations, the averages of Adam are `c` and `c²`. -/
theorem adam_averages_of_constant_gradient [DecidableEq α] {η β₁ β₂ ε c : ℝ} (hβ₁ : |β₁| < 1)
    (hβ₂ : |β₂| < 1) {F : α → ℝ → ℝ} {L : ℕ → (α → ℝ) → ℝ} {x₀ : α → ℝ} {a : α}
    (h : ∀ t, grad (L t) (adam η β₁ β₂ ε F L x₀ t).1 a = c) {t : ℕ} (ht : t ≠ 0) :
    (adam η β₁ β₂ ε F L x₀ t).2.1 a / (1 - β₁ ^ t) = c ∧
      (adam η β₁ β₂ ε F L x₀ t).2.2 a / (1 - β₂ ^ t) = c ^ 2 := by
  have key : (adam η β₁ β₂ ε F L x₀ t).2.1 a = (1 - β₁ ^ t) * c ∧
      (adam η β₁ β₂ ε F L x₀ t).2.2 a = (1 - β₂ ^ t) * c ^ 2 := by
    clear ht
    induction t with
    | zero => simp [adam]
    | succ t ih =>
      simp only [adam, Pi.add_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul, h, ih.1, ih.2]
      constructor <;> ring
  have hne {β : ℝ} (hβ : |β| < 1) : 1 - β ^ t ≠ 0 := by
    have := pow_lt_one₀ (abs_nonneg β) hβ ht
    rw [← abs_pow] at this
    linarith [le_abs_self (β ^ t)]
  rw [key.1, key.2, mul_div_cancel_left₀ _ (hne hβ₁), mul_div_cancel_left₀ _ (hne hβ₂)]
  exact ⟨rfl, rfl⟩

variable [DecidableEq ι] [DecidableEq κ]

theorem adam_succ_fst (η β₁ β₂ ε : ℝ) (F : ι → ℝ → ℝ) (L : ℕ → (ι → ℝ) → ℝ) (x₀ : ι → ℝ) (t : ℕ)
    (a : ι) :
    (adam η β₁ β₂ ε F L x₀ (t + 1)).1 a = (adam η β₁ β₂ ε F L x₀ t).1 a
      - η * F a ((adam η β₁ β₂ ε F L x₀ (t + 1)).2.2 a / (1 - β₂ ^ (t + 1))) *
        ((adam η β₁ β₂ ε F L x₀ (t + 1)).2.1 a / (1 - β₁ ^ (t + 1)) /
          (√((adam η β₁ β₂ ε F L x₀ (t + 1)).2.2 a / (1 - β₂ ^ (t + 1))) + ε)) := rfl

theorem constant_summary_adam_aux {η β₁ β₂ ε : ℝ} (hε : 0 < ε) (ℓ : ℕ → (ι → ℝ) → ℝ) (z : κ → ℝ)
    (q₀ : ι ⊕ ι × κ → ℝ) (t : ℕ) :
    let s := adam η β₁ β₂ ε (fun _ _ => 1) (fun t q => ℓ t (weights q z)) q₀ t
    let r := adam η β₁ β₂ ε (fun _ => adamFactor ε z) ℓ (weights q₀ z) t
    weights s.1 z = r.1 ∧ (∀ j, s.2.1 (.inl j) = r.2.1 j) ∧ (∀ j, s.2.2 (.inl j) = r.2.2 j) ∧
      (∀ j k, s.2.1 (.inr (j, k)) = z k * r.2.1 j) ∧
      ∀ j k, s.2.2 (.inr (j, k)) = z k ^ 2 * r.2.2 j := by
  induction t with
  | zero => simp [adam]
  | succ t ih =>
    intro s r
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih
    have m1 (j) : s.2.1 (.inl j) = r.2.1 j := by simp [s, r, adam, grad_offset, h1, h2]
    have v1 (j) : s.2.2 (.inl j) = r.2.2 j := by simp [s, r, adam, grad_offset, h1, h3]
    have m2 (j k) : s.2.1 (.inr (j, k)) = z k * r.2.1 j := by
      simp [s, r, adam, grad_lastLayer, h1, h4]
      ring
    have v2 (j k) : s.2.2 (.inr (j, k)) = z k ^ 2 * r.2.2 j := by
      simp [s, r, adam, grad_lastLayer, h1, h5]
      ring
    refine ⟨funext fun j => ?_, m1, v1, m2, v2⟩
    have h := adam_step_sum hε η
      ((adam η β₁ β₂ ε (fun _ _ => 1) (fun t q => ℓ t (weights q z)) q₀ t).1 (.inl j))
      (r.2.1 j / (1 - β₁ ^ (t + 1))) (r.2.2 j / (1 - β₂ ^ (t + 1)))
      (fun k => (adam η β₁ β₂ ε (fun _ _ => 1) (fun t q => ℓ t (weights q z)) q₀ t).1
        (.inr (j, k))) z
    rw [← weights_apply, h1] at h
    refine Eq.trans ?_ h
    rw [weights_apply, adam_succ_fst, mul_one, m1, v1]
    congr 1
    refine sum_congr rfl fun k _ => ?_
    rw [adam_succ_fst, mul_one, m2, v2]
    simp only [← mul_div_assoc]

/-- **Corollary 2**, constant summary under Adam. -/
theorem constant_summary_adam {η β₁ β₂ ε : ℝ} (hε : 0 < ε) (ℓ : ℕ → (ι → ℝ) → ℝ) (z : κ → ℝ)
    (q₀ : ι ⊕ ι × κ → ℝ) (t : ℕ) :
    weights (adam η β₁ β₂ ε (fun _ _ => 1) (fun t q => ℓ t (weights q z)) q₀ t).1 z
      = (adam η β₁ β₂ ε (fun _ => adamFactor ε z) ℓ (weights q₀ z) t).1 :=
  (constant_summary_adam_aux hε ℓ z q₀ t).1

end Adam

end IcnnLift
