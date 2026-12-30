import Mathlib

/-! Input-convex neural networks (Section 3.1). -/

open Matrix Set

namespace IcnnLift

variable {D : ℕ} {n : ℕ → ℕ} (W : ∀ l, Matrix (Fin (n (l + 1))) (Fin (n l)) ℝ)
  (U : ∀ l, Matrix (Fin (n (l + 1))) (Fin D) ℝ) (c : ∀ l, Fin (n (l + 1)) → ℝ) (a : ℕ → ℝ → ℝ)

/-- The layers of the network. The first has no term `W h`, since it starts at `h = 0`. -/
def layer (x : Fin D → ℝ) : ∀ l, Fin (n l) → ℝ
  | 0 => 0
  | l + 1 => fun i => a l ((W l *ᵥ layer x l) i + (U l *ᵥ x) i + c l i)

theorem convexOn_comp {E : Type*} [AddCommGroup E] [Module ℝ E] {f : E → ℝ} {g : ℝ → ℝ}
    (hg : ConvexOn ℝ univ g) (hm : Monotone g) (hf : ConvexOn ℝ univ f) :
    ConvexOn ℝ univ fun x => g (f x) :=
  ⟨convex_univ, fun x _ y _ _ _ hp hq hpq => (hm (hf.2 (mem_univ x) (mem_univ y) hp hq hpq)).trans
    (hg.2 (mem_univ (f x)) (mem_univ (f y)) hp hq hpq)⟩

theorem convexOn_sum {E κ : Type*} [AddCommGroup E] [Module ℝ E] (s : Finset κ) {f : κ → E → ℝ}
    (h : ∀ k, ConvexOn ℝ univ (f k)) : ConvexOn ℝ univ fun x => ∑ k ∈ s, f k x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using convexOn_const (0 : ℝ) convex_univ
  | insert k s hk ih =>
    simp only [Finset.sum_insert hk]
    exact (h k).add ih

/-- Every entry of every layer is convex in the input. -/
theorem convexOn_layer (ha : ∀ l, ConvexOn ℝ univ (a l)) (hm : ∀ l, Monotone (a l))
    (hW : ∀ l, 1 ≤ l → ∀ i j, 0 ≤ W l i j) (l : ℕ) (i : Fin (n l)) :
    ConvexOn ℝ univ fun x => layer W U c a x l i := by
  induction l with
  | zero => exact convexOn_const 0 convex_univ
  | succ l ih =>
    have h1 : ConvexOn ℝ univ fun x => (W l *ᵥ layer W U c a x l) i := by
      rcases l with - | l
      · simpa [layer] using convexOn_const (0 : ℝ) (convex_univ (E := Fin D → ℝ))
      · simp only [mulVec, dotProduct]
        exact convexOn_sum _ fun j => (ih j).smul (hW (l + 1) (by omega) i j)
    have h2 : ConvexOn ℝ univ fun x : Fin D → ℝ => (U l *ᵥ x) i :=
      ((LinearMap.proj i).comp (mulVecLin (U l))).convexOn convex_univ
    exact convexOn_comp (ha l) (hm l) ((h1.add h2).add_const (c l i))

end IcnnLift
