import Mathlib
import CarSos.Check

/-!
Symbolic normal ordering for fermionic operators, proved correct in every representation of the
canonical anticommutation relations (CAR).
-/

namespace CarSos

open scoped InnerProductSpace

theorem dag_dag {n : ℕ} (x : Op n) : dag (dag x) = x := by simp [dag]

theorem dag_ne {n : ℕ} (x : Op n) : x ≠ dag x := by
  intro h
  have := congrArg Prod.fst h
  simp [dag] at this

/-- Operators on `V` that satisfy the CAR and are adjoint to each other. -/
structure CarRep (n : ℕ) (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℂ V] where
  op : Op n → Module.End ℂ V
  car : ∀ x y, op x * op y + op y * op x = if y = dag x then 1 else 0
  adj : ∀ x φ ψ, ⟪op x φ, ψ⟫_ℂ = ⟪φ, op (dag x) ψ⟫_ℂ

/-! ### Meaning -/

namespace CarRep

variable {n : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V] (R : CarRep n V)

noncomputable def word (w : Word n) : Module.End ℂ V := (w.map R.op).prod
noncomputable def poly (p : Poly n) : Module.End ℂ V :=
  (p.map fun t => (t.1 : ℂ) • R.word t.2).sum

@[simp] theorem word_nil : R.word [] = 1 := rfl
@[simp] theorem word_cons (x : Op n) (w : Word n) : R.word (x :: w) = R.op x * R.word w := by
  simp [word]
theorem word_append (v w : Word n) : R.word (v ++ w) = R.word v * R.word w := by simp [word]
@[simp] theorem poly_nil : R.poly [] = 0 := rfl
@[simp] theorem poly_cons (t : ℤ × Word n) (p : Poly n) :
    R.poly (t :: p) = (t.1 : ℂ) • R.word t.2 + R.poly p := by simp [poly]
@[simp] theorem poly_append (p q : Poly n) : R.poly (p ++ q) = R.poly p + R.poly q := by
  simp [poly]

theorem poly_perm {p q : Poly n} (h : p.Perm q) : R.poly p = R.poly q :=
  (h.map _).sum_eq

@[simp] theorem poly_neg (p : Poly n) : R.poly (neg p) = -R.poly p := by
  induction p with
  | nil => simp [neg]
  | cons t p ih =>
    have : neg (t :: p) = (-t.1, t.2) :: neg p := rfl
    rw [this, poly_cons, poly_cons, ih]; push_cast; rw [neg_smul]; abel

@[simp] theorem poly_smul (c : ℤ) (p : Poly n) : R.poly (smul c p) = (c : ℂ) • R.poly p := by
  induction p with
  | nil => simp [smul]
  | cons t p ih =>
    have : smul c (t :: p) = (c * t.1, t.2) :: smul c p := rfl
    rw [this, poly_cons, poly_cons, ih]; push_cast; rw [smul_add, smul_smul]

theorem op_sq (x : Op n) : R.op x * R.op x = 0 := by
  have h := R.car x x
  rw [ite_eq_right (dag_ne x), ← two_smul ℂ] at h
  exact (smul_eq_zero.mp h).resolve_left two_ne_zero

theorem swap (x y : Op n) :
    R.op x * R.op y = -(R.op y * R.op x) + if y = dag x then 1 else 0 := by
  rw [← R.car x y]; abel

theorem poly_ins (x : Op n) (w : Word n) : R.poly (ins x w) = R.op x * R.word w := by
  induction w with
  | nil => simp [ins]
  | cons y w ih =>
    unfold ins
    split_ifs with h1 h2 h3
    · simp
    · subst h2
      rw [word_cons, ← mul_assoc, op_sq]; simp
    all_goals
      have hm : ∀ p : Poly n, R.poly (p.map fun t => (-t.1, y :: t.2)) = -(R.op y * R.poly p) := by
        intro p
        induction p with
        | nil => simp
        | cons t p ihp =>
          rw [List.map_cons, poly_cons, poly_cons, ihp, word_cons]
          push_cast
          rw [mul_add, mul_smul_comm, neg_smul]; abel
      rw [poly_append, hm, ih, word_cons, ← mul_assoc, ← mul_assoc, R.swap x y]
      simp [h3, add_mul]

theorem poly_flatMap {α : Type} (f : α → Poly n) (l : List α) :
    R.poly (l.flatMap f) = (l.map fun a => R.poly (f a)).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

theorem poly_insPoly (x : Op n) (p : Poly n) : R.poly (insPoly x p) = R.op x * R.poly p := by
  rw [insPoly, poly_flatMap]
  induction p with
  | nil => simp
  | cons t p ih =>
    rw [List.map_cons, List.sum_cons, ih, poly_smul, poly_ins, poly_cons, mul_add, mul_smul_comm]

theorem poly_normal (w : Word n) : R.poly (normal w) = R.word w := by
  induction w with
  | nil => simp [normal]
  | cons x w ih => rw [normal, poly_insPoly, ih, word_cons]

theorem poly_merge (p : Poly n) : ∀ (acc : Poly n) (c : ℤ) (w : Word n),
    R.poly (merge acc c w p) = R.poly acc + (c : ℂ) • R.word w + R.poly p := by
  induction p with
  | nil =>
    intro acc c w
    unfold merge
    split_ifs with h
    · simp [h]
    · simp; abel
  | cons t p ih =>
    intro acc c w
    obtain ⟨d, v⟩ := t
    unfold merge
    split_ifs with h1 h2
    · subst h1; rw [ih, poly_cons]; push_cast; rw [add_smul]; abel
    · rw [ih, poly_cons]; simp [h2]; abel
    · rw [ih, poly_cons, poly_cons]; abel

theorem poly_compact (p : Poly n) : R.poly (compact p) = R.poly p := by
  have hp := R.poly_perm (List.mergeSort_perm p fun s t => leWord s.2 t.2)
  unfold compact
  split
  · rename_i h; rw [h] at hp; exact hp
  · rename_i c w q h
    rw [h] at hp
    rw [poly_merge, ← hp, poly_cons]; simp

theorem poly_mul (p q : Poly n) : R.poly (mul p q) = R.poly p * R.poly q := by
  rw [mul, poly_flatMap]
  induction p with
  | nil => simp
  | cons s p ih =>
    rw [List.map_cons, List.sum_cons, ih, poly_cons, add_mul]
    congr 1
    rw [poly_flatMap]
    clear ih
    induction q with
    | nil => simp
    | cons t q ih =>
      rw [List.map_cons, List.sum_cons, ih, poly_smul, poly_normal, word_append, poly_cons, mul_add]
      push_cast
      rw [smul_mul_smul_comm]

theorem poly_sumMap {α : Type} (f : α → Poly n) (k : ℕ) : ∀ l : List α,
    R.poly (sumMap f k l) = (l.map fun a => R.poly (f a)).sum := by
  induction k with
  | zero => intro l; rw [sumMap, poly_flatMap]
  | succ k ih =>
    intro l
    match l with
    | [] => simp [sumMap]
    | [a] => simp [sumMap, poly_compact]
    | a :: b :: l =>
      rw [sumMap]
      simp only [poly_compact, poly_append, ih]
      rw [← List.sum_append, ← List.map_append, List.take_append_drop]

/-! ### Adjoints and norms -/

theorem word_adj (w : Word n) : ∀ φ ψ : V,
    ⟪R.word (w.map dag).reverse φ, ψ⟫_ℂ = ⟪φ, R.word w ψ⟫_ℂ := by
  induction w with
  | nil => intro φ ψ; simp
  | cons x w ih =>
    intro φ ψ
    rw [List.map_cons, List.reverse_cons, word_append, word_cons, word_cons, word_nil, mul_one,
      mul_apply_eq_comp, mul_apply_eq_comp, ih, R.adj, dag_dag]

theorem poly_adj (p : Poly n) (φ ψ : V) :
    ⟪R.poly (dagP p) φ, ψ⟫_ℂ = ⟪φ, R.poly p ψ⟫_ℂ := by
  induction p with
  | nil => simp [dagP]
  | cons t p ih =>
    have : dagP (t :: p) = (t.1, (t.2.map dag).reverse) :: dagP p := rfl
    rw [this, poly_cons, poly_cons, LinearMap.add_apply, LinearMap.add_apply, inner_add_left,
      inner_add_right, ih, LinearMap.smul_apply, LinearMap.smul_apply, inner_smul_left,
      inner_smul_right, word_adj]
    simp

theorem norm_op_le (x : Op n) (ψ : V) : ‖R.op x ψ‖ ≤ ‖ψ‖ := by
  have h : ⟪ψ, (R.op (dag x) * R.op x + R.op x * R.op (dag x)) ψ⟫_ℂ = ⟪ψ, ψ⟫_ℂ := by
    rw [R.car, ite_eq_left (dag_dag x).symm]; rfl
  rw [LinearMap.add_apply, inner_add_right, mul_apply_eq_comp, mul_apply_eq_comp,
    ← R.adj x] at h
  have h2 := R.adj (dag x) ψ (R.op (dag x) ψ)
  rw [dag_dag] at h2
  rw [← h2, inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K,
    inner_self_eq_norm_sq_to_K] at h
  have h3 : ‖R.op x ψ‖ ^ 2 + ‖R.op (dag x) ψ‖ ^ 2 = ‖ψ‖ ^ 2 := by exact_mod_cast h
  exact le_of_sq_le_sq (by nlinarith [sq_nonneg ‖R.op (dag x) ψ‖]) (norm_nonneg ψ)

theorem norm_word_le (w : Word n) (ψ : V) : ‖R.word w ψ‖ ≤ ‖ψ‖ := by
  induction w with
  | nil => simp
  | cons x w ih => rw [word_cons, mul_apply_eq_comp]; exact (R.norm_op_le x _).trans ih

theorem norm1_cons (t : ℤ × Word n) (p : Poly n) : norm1 (t :: p) = t.1.natAbs + norm1 p := by
  have h : ∀ (p : Poly n) (a : ℕ), p.foldl (fun s t => s + t.1.natAbs) a = a + norm1 p := by
    intro p
    induction p with
    | nil => intro a; simp [norm1]
    | cons t p ih => intro a; rw [norm1, List.foldl_cons, List.foldl_cons, ih, ih (0 + _)]; omega
  rw [norm1, List.foldl_cons, h]; omega

theorem norm_poly_le (p : Poly n) (ψ : V) : ‖R.poly p ψ‖ ≤ norm1 p * ‖ψ‖ := by
  induction p with
  | nil => simp [norm1]
  | cons t p ih =>
    rw [poly_cons, LinearMap.add_apply, LinearMap.smul_apply, norm1_cons]
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, Nat.cast_add, add_mul]
    refine add_le_add ?_ ih
    have : ‖(t.1 : ℂ)‖ = (t.1.natAbs : ℝ) := by
      rw [Complex.norm_intCast, Nat.cast_natAbs, Int.cast_abs]
    rw [this]
    exact mul_le_mul_of_nonneg_left (R.norm_word_le _ _) (Nat.cast_nonneg _)

end CarRep
end CarSos
