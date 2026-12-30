import Mathlib

/-! The number of consecutive steps for which a weight remains at zero under projected gradient
descent (Proposition 5). -/

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology NNReal ENNReal

namespace IcnnLift

/-- The distribution function of the standard normal distribution. -/
noncomputable def Φ (x : ℝ) : ℝ := cdf (gaussianReal 0 1) x

/-- One weight under projected gradient descent from zero, with the gradients `g`. -/
noncomputable def pgd (η : ℝ) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => max (pgd η g k - η * g k) 0

/-- The number of steps from iteration `k` before the first negative gradient. -/
noncomputable def stepsAtZero (g : ℕ → ℝ) (k : ℕ) : ℕ∞ := sInf ((↑) '' {m : ℕ | g (k + m) < 0})

section Path

variable {η : ℝ} {g : ℕ → ℝ} {k : ℕ}

theorem pgd_nonneg (η : ℝ) (g : ℕ → ℝ) : ∀ k, 0 ≤ pgd η g k
  | 0 => le_rfl
  | _ + 1 => le_max_right _ _

theorem le_stepsAtZero {m : ℕ} : (m : ℕ∞) ≤ stepsAtZero g k ↔ ∀ i < m, 0 ≤ g (k + i) := by
  rw [stepsAtZero, le_sInf_iff, forall_mem_image]
  refine forall_congr' fun i => ?_
  rw [mem_setOf_eq, Nat.cast_le]
  exact ⟨fun h hi => not_lt.1 fun h' => (h h').not_gt hi,
    fun h h' => not_lt.1 fun hi => (h hi).not_gt h'⟩

theorem stepsAtZero_eq {m : ℕ} :
    stepsAtZero g k = m ↔ (∀ i < m, 0 ≤ g (k + i)) ∧ g (k + m) < 0 := by
  rw [← le_stepsAtZero, ← not_le (a := (0 : ℝ))]
  have h : (((m + 1 : ℕ) : ℕ∞) ≤ stepsAtZero g k) ↔ (m : ℕ∞) ≤ stepsAtZero g k ∧ 0 ≤ g (k + m) := by
    rw [le_stepsAtZero, le_stepsAtZero, Nat.forall_lt_succ_right]
  constructor
  · intro he
    refine ⟨he.ge, fun h0 => ?_⟩
    have := h.2 ⟨he.ge, h0⟩
    rw [he, Nat.cast_le] at this
    omega
  · rintro ⟨h1, h2⟩
    refine le_antisymm ?_ h1
    by_contra hlt
    exact h2 (h.1 (by push_cast; exact Order.add_one_le_of_lt (not_le.1 hlt))).2

theorem stepsAtZero_eq_top : stepsAtZero g k = ⊤ ↔ ∀ i, 0 ≤ g (k + i) := by
  rw [ENat.eq_top_iff_forall_ge]
  simp only [le_stepsAtZero]
  exact ⟨fun h i => h (i + 1) i i.lt_succ_self, fun h m i _ => h i⟩

/-- A weight at zero at iteration `k` remains there for `N` steps and is positive after the next. -/
theorem stepsAtZero_eq_iff_pgd (hη : 0 < η) (h₀ : pgd η g k = 0) {m : ℕ} :
    stepsAtZero g k = m ↔ (∀ i ≤ m, pgd η g (k + i) = 0) ∧ 0 < pgd η g (k + m + 1) := by
  have hs (i : ℕ) (hi : pgd η g (k + i) = 0) :
      pgd η g (k + (i + 1)) = max (-(η * g (k + i))) 0 := by
    rw [← add_assoc, pgd, hi, zero_sub]
  have hz (m : ℕ) : (∀ i < m, 0 ≤ g (k + i)) ↔ ∀ i ≤ m, pgd η g (k + i) = 0 := by
    induction m with
    | zero => simpa using h₀
    | succ m ih =>
      rw [Nat.forall_lt_succ_right, ih]
      simp only [Nat.le_add_one_iff, or_imp, forall_and, forall_eq]
      refine and_congr_right fun h => ?_
      rw [hs m (h m le_rfl), max_eq_right_iff, neg_nonpos, mul_nonneg_iff_of_pos_left hη]
  rw [stepsAtZero_eq, hz]
  refine and_congr_right fun h => ?_
  rw [add_assoc, hs m (h m le_rfl), lt_max_iff, neg_pos]
  exact ⟨fun h => .inl (mul_neg_of_pos_of_neg hη h), fun h => h.elim
    (fun h => not_le.1 fun h' => h.not_ge (mul_nonneg hη.le h')) fun h => (lt_irrefl _ h).elim⟩

end Path

section Gaussian

theorem gaussian_Iio {γ : ℝ} {σ : ℝ≥0} (hσ : σ ≠ 0) :
    (gaussianReal γ (σ ^ 2)).real (Iio 0) = Φ (-(γ / σ)) := by
  have hσ' : (0 : ℝ) < σ := by positivity
  have h1 : gaussianReal γ (σ ^ 2) = (gaussianReal 0 1).map fun x => σ * x + γ := by
    have e : (fun x : ℝ => σ * x + γ) = (· + γ) ∘ (σ * ·) := rfl
    rw [e, ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul,
      gaussianReal_map_add_const]
    congr 1
    · simp
    · ext
      simp
  have h2 : (fun x : ℝ => σ * x + γ) ⁻¹' Iio 0 = Iio (-(γ / σ)) := by
    ext x
    rw [mem_preimage, mem_Iio, mem_Iio, ← neg_div, lt_div_iff₀ hσ']
    constructor <;> intro h <;> linarith
  have := noAtoms_gaussianReal (μ := 0) one_ne_zero
  rw [h1, map_measureReal_apply (by fun_prop) measurableSet_Iio, h2, Φ, cdf_eq_real,
    measureReal_congr Iio_ae_eq_Iic]

theorem Φ_neg (x : ℝ) : Φ (-x) = 1 - Φ x := by
  have := noAtoms_gaussianReal (μ := 0) one_ne_zero
  have h : (gaussianReal 0 1).map (fun x => -x) = gaussianReal 0 1 := by
    rw [gaussianReal_map_neg, neg_zero]
  rw [Φ, Φ, cdf_eq_real, cdf_eq_real]
  nth_rewrite 1 [← h]
  rw [map_measureReal_apply (by fun_prop) measurableSet_Iic,
    show (fun x : ℝ => -x) ⁻¹' Iic (-x) = Ici x by ext y; simp, ← compl_Iio,
    probReal_compl_eq_one_sub measurableSet_Iio, measureReal_congr Iio_ae_eq_Iic]

theorem Φ_strictMono : StrictMono Φ := by
  intro a b hab
  have h : Iic b = Iic a ∪ Ioc a b := (Iic_union_Ioc_eq_Iic hab.le).symm
  have hd : Disjoint (Iic a) (Ioc a b) := disjoint_left.2 fun x hx hx' => not_lt.2 hx hx'.1
  have hpos : 0 < (gaussianReal 0 1).real (Ioc a b) := by
    refine ENNReal.toReal_pos (fun h0 => ?_) (measure_ne_top _ _)
    have := gaussianReal_absolutelyContinuous' 0 one_ne_zero h0
    rw [Real.volume_Ioc, ENNReal.ofReal_eq_zero] at this
    linarith
  rw [Φ, Φ, cdf_eq_real, cdf_eq_real, h, measureReal_union hd measurableSet_Ioc]
  linarith

theorem Φ_pos (x : ℝ) : 0 < Φ x := (cdf_nonneg _ _).trans_lt (Φ_strictMono (sub_one_lt x))

theorem Φ_lt_one (x : ℝ) : Φ x < 1 := by linarith [Φ_neg x, Φ_pos (-x)]

/-- The mean of `N` increases with the ratio `γ/σ`. -/
theorem strictMono_mean : StrictMono fun x => Φ x / Φ (-x) := fun _ _ h =>
  div_lt_div₀ (Φ_strictMono h) (Φ_strictMono (neg_lt_neg h)).le (Φ_pos _).le (Φ_pos _)

end Gaussian

section Probability

variable {Ω : Type*} {g : ℕ → Ω → ℝ}

theorem measurable_pgd (η : ℝ) (k : ℕ) :
    Measurable[⨆ i ∈ Iio k, MeasurableSpace.comap (g i) inferInstance]
      fun ω => pgd η (fun i => g i ω) k := by
  induction k with
  | zero => exact measurable_const
  | succ k ih =>
    have h1 := ih.mono (biSup_mono fun i (hi : i < k) => hi.trans k.lt_succ_self) le_rfl
    have h2 : Measurable[⨆ i ∈ Iio (k + 1), MeasurableSpace.comap (g i) inferInstance] (g k) :=
      (comap_measurable (g k)).mono
        (le_biSup (fun i => MeasurableSpace.comap (g i) inferInstance) k.lt_succ_self) le_rfl
    exact (h1.sub (h2.const_mul η)).max measurable_const

theorem measurable_stepsAtZero (k : ℕ) :
    Measurable[⨆ i ∈ Ici k, MeasurableSpace.comap (g i) inferInstance]
      fun ω => stepsAtZero (fun i => g i ω) k := by
  let F : MeasurableSpace Ω := ⨆ i ∈ Ici k, MeasurableSpace.comap (g i) inferInstance
  have h0 (i : ℕ) : MeasurableSet[F] {ω | 0 ≤ g (k + i) ω} :=
    (le_biSup (fun i => MeasurableSpace.comap (g i) inferInstance)
      (show k + i ∈ Ici k from Nat.le_add_right k i)) _ ⟨Ici 0, measurableSet_Ici, rfl⟩
  have h1 (m : ℕ) : MeasurableSet[F] {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k} := by
    have : {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k}
        = ⋂ i, ⋂ _ : i < m, {ω | 0 ≤ g (k + i) ω} := by
      ext ω
      simp [le_stepsAtZero]
    rw [this]
    exact .iInter fun i => .iInter fun _ => h0 i
  refine @measurable_to_countable' _ _ _ _ F _ fun x => ?_
  induction x with
  | top =>
    have : (fun ω => stepsAtZero (fun i => g i ω) k) ⁻¹' {⊤} = ⋂ i, {ω | 0 ≤ g (k + i) ω} := by
      ext ω
      simp [stepsAtZero_eq_top]
    rw [this]
    exact .iInter h0
  | coe m =>
    have : (fun ω => stepsAtZero (fun i => g i ω) k) ⁻¹' {(m : ℕ∞)}
        = {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k} \ {ω | 0 ≤ g (k + m) ω} := by
      ext ω
      simp [stepsAtZero_eq, le_stepsAtZero]
    rw [this]
    exact (h1 m).diff (h0 m)

variable [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {γ : ℝ} {σ : ℝ≥0}
  (hσ : σ ≠ 0) (hg : ∀ k, Measurable (g k)) (hi : iIndepFun g P)
  (hl : ∀ k, HasLaw (g k) (gaussianReal γ (σ ^ 2)) P)

omit [IsProbabilityMeasure P] in
include hi hg in
theorem indepFun_stepsAtZero (η : ℝ) (k : ℕ) :
    (fun ω => stepsAtZero (fun i => g i ω) k) ⟂ᵢ[P]
      fun ω (j : Fin (k + 1)) => pgd η (fun i => g i ω) j := by
  have h := indep_iSup_of_disjoint (fun i => (hg i).comap_le) hi.iIndep
    (show Disjoint (Ici k) (Iio k) from
      disjoint_left.2 fun _ h h' => not_lt.2 (mem_Ici.1 h) (mem_Iio.1 h'))
  rw [IndepFun_iff_Indep]
  refine indep_of_indep_of_le_left (indep_of_indep_of_le_right h ?_)
    (measurable_stepsAtZero k).comap_le
  refine Measurable.comap_le (@measurable_pi_lambda _ _ _ (_) _ _ fun j => ?_)
  exact (measurable_pgd η j).mono
    (biSup_mono fun i (hi : i < j) => hi.trans_le (Nat.lt_succ_iff.1 j.2)) le_rfl

omit [IsProbabilityMeasure P] in
include hσ hl in
theorem prob_neg (k : ℕ) : P.real {ω | g k ω < 0} = Φ (-(γ / σ)) := by
  rw [← gaussian_Iio hσ, ← (hl k).map_eq, map_measureReal_apply_of_aemeasurable
    (hl k).aemeasurable measurableSet_Iio]
  rfl

include hσ hg hi hl

theorem prob_le_stepsAtZero (k m : ℕ) :
    P.real {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k} = Φ (γ / σ) ^ m := by
  have h1 (i : ℕ) : P.real {ω | 0 ≤ g i ω} = Φ (γ / σ) := by
    have : {ω | 0 ≤ g i ω} = {ω | g i ω < 0}ᶜ := by ext ω; simp
    rw [this, probReal_compl_eq_one_sub (measurableSet_lt (hg i) measurable_const),
      prob_neg hσ hl, Φ_neg, sub_sub_cancel]
  have h2 : {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k}
      = ⋂ i ∈ Finset.range m, g (k + i) ⁻¹' Ici 0 := by
    ext ω
    simp [le_stepsAtZero]
  rw [h2, measureReal_def, (hi.precomp (add_right_injective k)).measure_inter_preimage_eq_mul _
    fun _ _ => measurableSet_Ici, ENNReal.toReal_prod]
  exact (Finset.prod_congr rfl fun i _ => h1 (k + i)).trans (by simp)

/-- **Proposition 5**, steps at zero. -/
theorem steps_at_zero (η : ℝ) (k : ℕ) :
    ((fun ω => stepsAtZero (fun i => g i ω) k) ⟂ᵢ[P]
      fun ω (j : Fin (k + 1)) => pgd η (fun i => g i ω) j) ∧
    ∀ m : ℕ, P.real {ω | stepsAtZero (fun i => g i ω) k = m} = Φ (γ / σ) ^ m * Φ (-(γ / σ)) := by
  refine ⟨indepFun_stepsAtZero hg hi η k, fun m => ?_⟩
  have h : {ω | stepsAtZero (fun i => g i ω) k = m}
      = {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k}
      \ {ω | ((m + 1 : ℕ) : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k} := by
    ext ω
    simp only [mem_setOf_eq, Set.mem_sdiff, stepsAtZero_eq, le_stepsAtZero,
      Nat.forall_lt_succ_right, ← not_le (a := (0 : ℝ))]
    tauto
  have hsub : {ω | ((m + 1 : ℕ) : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k}
      ⊆ {ω | (m : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k} := fun ω h =>
    le_trans (α := ℕ∞) (Nat.cast_le.2 m.le_succ) h
  have hm : MeasurableSet {ω | ((m + 1 : ℕ) : ℕ∞) ≤ stepsAtZero (fun i => g i ω) k} :=
    ((measurable_stepsAtZero k).mono (iSup₂_le fun i _ => (hg i).comap_le) le_rfl)
      (.of_discrete (s := Ici ((m + 1 : ℕ) : ℕ∞)))
  rw [h, measureReal_sdiff hsub hm, prob_le_stepsAtZero hσ hg hi hl,
    prob_le_stepsAtZero hσ hg hi hl, Φ_neg]
  ring

/-- The same distribution given that the weight is at zero at iteration `k`. -/
theorem steps_at_zero_cond {η : ℝ} (hη : 0 ≤ η) (k m : ℕ) :
    P[|{ω | pgd η (fun i => g i ω) k = 0}].real {ω | stepsAtZero (fun i => g i ω) k = m}
      = Φ (γ / σ) ^ m * Φ (-(γ / σ)) := by
  obtain ⟨h1, h2⟩ := steps_at_zero hσ hg hi hl η k
  set A := {ω | pgd η (fun i => g i ω) k = 0}
  have hA : MeasurableSet A := ((measurable_pgd η k).mono
    (iSup₂_le fun i _ => (hg i).comap_le) le_rfl) (measurableSet_singleton 0)
  have hpos : 0 < P.real A := by
    refine (pow_pos (Φ_pos (γ / σ)) k).trans_le ?_
    rw [← prob_le_stepsAtZero hσ hg hi hl 0 k]
    refine measureReal_mono fun ω hω => ?_
    have hz (j : ℕ) (hj : j ≤ k) : pgd η (fun i => g i ω) j = 0 := by
      induction j with
      | zero => rfl
      | succ j ih =>
        have := le_stepsAtZero.1 hω j hj
        rw [zero_add] at this
        rw [pgd, ih (j.le_succ.trans hj), zero_sub, max_eq_right]
        exact neg_nonpos.2 (mul_nonneg hη this)
    exact hz k le_rfl
  have h3 : P.real ({ω | stepsAtZero (fun i => g i ω) k = m} ∩ A)
      = P.real {ω | stepsAtZero (fun i => g i ω) k = m} * P.real A := by
    have := h1.meas_inter (s := {ω | stepsAtZero (fun i => g i ω) k = m}) (t := A)
      ⟨{(m : ℕ∞)}, measurableSet_singleton _, rfl⟩
      ⟨{x | x (Fin.last k) = 0}, measurable_pi_apply _ (measurableSet_singleton 0), rfl⟩
    rw [measureReal_def, this, ENNReal.toReal_mul]
    rfl
  rw [measureReal_def, cond_apply hA, inter_comm, ENNReal.toReal_mul, ENNReal.toReal_inv, ← h2 m]
  change (P.real A)⁻¹ * P.real ({ω | stepsAtZero (fun i => g i ω) k = m} ∩ A) = _
  rw [h3]
  field_simp

/-- The probabilities sum to one, and the mean of `N` is `Φ(γ/σ) / Φ(-γ/σ)`. -/
theorem mean_steps_at_zero (k : ℕ) :
    ∑' m : ℕ, P.real {ω | stepsAtZero (fun i => g i ω) k = m} = 1 ∧
      ∑' m : ℕ, m * P.real {ω | stepsAtZero (fun i => g i ω) k = m} = Φ (γ / σ) / Φ (-(γ / σ)) := by
  have h0 := Φ_pos (γ / σ)
  have h1 := Φ_lt_one (γ / σ)
  have h2 : 1 - Φ (γ / σ) ≠ 0 := by linarith
  simp only [(steps_at_zero hσ hg hi hl 0 k).2, ← mul_assoc]
  rw [tsum_mul_right, tsum_mul_right, tsum_geometric_of_lt_one h0.le h1,
    tsum_coe_mul_geometric_of_norm_lt_one (by rwa [Real.norm_of_nonneg h0.le]), Φ_neg]
  constructor <;> field_simp

/-- With probability one, a weight at zero becomes positive after a finite number of steps. -/
theorem ae_stepsAtZero_lt_top : ∀ᵐ ω ∂P, ∀ k, stepsAtZero (fun i => g i ω) k < ⊤ := by
  refine ae_all_iff.2 fun k => ?_
  have h (m : ℕ) : P.real {ω | ¬ stepsAtZero (fun i => g i ω) k < ⊤} ≤ Φ (γ / σ) ^ m := by
    rw [← prob_le_stepsAtZero hσ hg hi hl k m]
    refine measureReal_mono fun ω hω => ?_
    rw [mem_setOf_eq, not_lt_top_iff.1 hω]
    exact le_top
  have h0 := ge_of_tendsto'
    (tendsto_pow_atTop_nhds_zero_of_lt_one (Φ_pos (γ / σ)).le (Φ_lt_one _)) h
  rw [ae_iff, ← measureReal_eq_zero_iff]
  exact le_antisymm h0 measureReal_nonneg

/-- With probability one, a weight keeps leaving zero and returning to it. -/
theorem ae_leaves_and_returns {η : ℝ} (hη : 0 < η) (hγ : 0 < γ) :
    ∀ᵐ ω ∂P, ∀ k, (∃ j ≥ k, 0 < pgd η (fun i => g i ω) j) ∧
      ∃ j ≥ k, pgd η (fun i => g i ω) j = 0 := by
  have hint : Integrable (g 0) P := by
    have := (memLp_id_gaussianReal (μ := γ) (v := σ ^ 2) 1).integrable le_rfl
    rw [← (hl 0).map_eq] at this
    exact this.comp_aemeasurable (hl 0).aemeasurable
  have hident (i : ℕ) : IdentDistrib (g i) (g 0) P P := (hl i).identDistrib (hl 0)
  have hmean : ∫ ω, g 0 ω ∂P = γ := by rw [(hl 0).integral_eq, integral_id_gaussianReal]
  filter_upwards [ae_stepsAtZero_lt_top hσ hg hi hl,
    strong_law_ae_real g hint (fun i j hij => hi.indepFun hij) hident] with ω h1 h2 k
  rw [hmean] at h2
  constructor
  · obtain ⟨m, hm⟩ := ENat.ne_top_iff_exists.1 (h1 k).ne
    refine ⟨k + m + 1, by omega, ?_⟩
    have := (stepsAtZero_eq.1 hm.symm).2
    rw [pgd, lt_max_iff]
    exact .inl (by nlinarith [pgd_nonneg η (fun i => g i ω) (k + m)])
  · by_contra! hne
    have hp (j : ℕ) (hj : k ≤ j) : 0 < pgd η (fun i => g i ω) j :=
      (pgd_nonneg _ _ _).lt_of_ne' (hne j hj)
    have hs (n : ℕ) : pgd η (fun i => g i ω) (k + n) = pgd η (fun i => g i ω) k
        - η * (∑ i ∈ Finset.range (k + n), g i ω - ∑ i ∈ Finset.range k, g i ω) := by
      induction n with
      | zero => simp
      | succ n ih =>
        have h3 := hp (k + n + 1) (by omega)
        rw [pgd, lt_max_iff, or_iff_left (lt_irrefl _)] at h3
        rw [← add_assoc, pgd, max_eq_left h3.le, ih, Finset.sum_range_succ]
        ring
    set C := ∑ i ∈ Finset.range k, g i ω + pgd η (fun i => g i ω) k / η
    have hC (n : ℕ) (hn : k ≤ n) : (∑ i ∈ Finset.range n, g i ω) / n ≤ C / n := by
      have h3 := hs (n - k)
      rw [Nat.add_sub_cancel' hn] at h3
      have h4 := pgd_nonneg η (fun i => g i ω) n
      rw [h3, sub_nonneg, ← le_div_iff₀' hη] at h4
      exact div_le_div_of_nonneg_right (by linarith) n.cast_nonneg
    exact hγ.not_ge (le_of_tendsto_of_tendsto h2 (tendsto_const_div_atTop_nhds_zero_nat C)
      ((eventually_ge_atTop k).mono hC))

end Probability

end IcnnLift
