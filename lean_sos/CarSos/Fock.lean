import CarSos.Bound

/-!
The concrete Fock space: a complex amplitude for every set of occupied modes, with the usual
Jordan-Wigner signs. It satisfies the CAR, so the soundness theorem is not vacuous.
-/

namespace CarSos

open Finset
open scoped InnerProductSpace

abbrev Fock (n : ℕ) := EuclideanSpace ℂ (Finset (Fin n))

variable {n : ℕ}

/-- `-1` to the number of occupied modes before `i`. -/
def sgn (i : Fin n) (S : Finset (Fin n)) : ℂ := (-1) ^ #(S.filter (· < i))

noncomputable def ann (i : Fin n) : Module.End ℂ (Fock n) where
  toFun ψ := WithLp.toLp 2 fun S => if i ∈ S then 0 else sgn i S * ψ (insert i S)
  map_add' φ ψ := by ext S; by_cases h : i ∈ S <;> simp [h, mul_add]
  map_smul' c ψ := by ext S; by_cases h : i ∈ S <;> simp [h, mul_left_comm]

noncomputable def cre (i : Fin n) : Module.End ℂ (Fock n) where
  toFun ψ := WithLp.toLp 2 fun S => if i ∈ S then sgn i S * ψ (S.erase i) else 0
  map_add' φ ψ := by ext S; by_cases h : i ∈ S <;> simp [h, mul_add]
  map_smul' c ψ := by ext S; by_cases h : i ∈ S <;> simp [h, mul_left_comm]

@[simp] theorem ann_apply (i : Fin n) (ψ : Fock n) (S : Finset (Fin n)) :
    ann i ψ S = if i ∈ S then 0 else sgn i S * ψ (insert i S) := rfl
@[simp] theorem cre_apply (i : Fin n) (ψ : Fock n) (S : Finset (Fin n)) :
    cre i ψ S = if i ∈ S then sgn i S * ψ (S.erase i) else 0 := rfl

theorem sgn_mul_self (i : Fin n) (S : Finset (Fin n)) : sgn i S * sgn i S = 1 := by
  rw [sgn, ← mul_pow]; simp

theorem sgn_insert (i j : Fin n) (S : Finset (Fin n)) (h : j ∉ S) :
    sgn i (insert j S) = (if j < i then -1 else 1) * sgn i S := by
  unfold sgn
  rw [filter_insert]
  split_ifs with hji
  · rw [card_insert_of_notMem (by simp [h]), pow_succ]; ring
  · simp

theorem sgn_erase (i j : Fin n) (S : Finset (Fin n)) (h : j ∈ S) :
    sgn i (S.erase j) = (if j < i then -1 else 1) * sgn i S := by
  have := sgn_insert i j (S.erase j) (notMem_erase j S)
  rw [insert_erase h] at this
  rw [this]
  split_ifs <;> ring

theorem ann_ann (i j : Fin n) : ann i * ann j + ann j * ann i = (0 : Module.End ℂ (Fock n)) := by
  ext ψ S
  simp only [LinearMap.add_apply, mul_apply_eq_comp, PiLp.add_apply, ann_apply, mem_insert,
    LinearMap.zero_apply, PiLp.zero_apply]
  by_cases hij : i = j
  · subst hij; simp
  by_cases hi : i ∈ S <;> by_cases hj : j ∈ S <;> simp [hi, hj, hij, Ne.symm hij]
  rw [sgn_insert j i S hi, sgn_insert i j S hj, Finset.insert_comm]
  rcases lt_or_gt_of_ne hij with h | h <;> simp [h, not_lt.mpr h.le] <;> ring

theorem cre_cre (i j : Fin n) : cre i * cre j + cre j * cre i = (0 : Module.End ℂ (Fock n)) := by
  ext ψ S
  simp only [LinearMap.add_apply, mul_apply_eq_comp, PiLp.add_apply, cre_apply, mem_erase,
    LinearMap.zero_apply, PiLp.zero_apply]
  by_cases hij : i = j
  · subst hij; simp
  by_cases hi : i ∈ S <;> by_cases hj : j ∈ S <;> simp [hi, hj, hij, Ne.symm hij]
  rw [sgn_erase j i S hi, sgn_erase i j S hj, Finset.erase_right_comm]
  rcases lt_or_gt_of_ne hij with h | h <;> simp [h, not_lt.mpr h.le] <;> ring

theorem ann_cre (i j : Fin n) :
    ann i * cre j + cre j * ann i = if j = i then (1 : Module.End ℂ (Fock n)) else 0 := by
  ext ψ S
  by_cases hij : j = i
  · subst hij
    by_cases hj : j ∈ S
    · simp [hj, sgn_erase, ← mul_assoc, sgn_mul_self]
    · simp [hj, sgn_insert, ← mul_assoc, sgn_mul_self]
  · simp only [LinearMap.add_apply, mul_apply_eq_comp, PiLp.add_apply, cre_apply, ann_apply,
      mem_erase, mem_insert, ite_eq_right hij, LinearMap.zero_apply, PiLp.zero_apply]
    by_cases hi : i ∈ S <;> by_cases hj : j ∈ S <;> simp [hi, hj, hij, Ne.symm hij]
    rw [sgn_insert j i S hi, sgn_erase i j S hj, Finset.erase_insert_of_ne (Ne.symm hij)]
    rcases lt_or_gt_of_ne hij with h | h <;> simp [h, not_lt.mpr h.le] <;> ring

theorem ann_adj (i : Fin n) (φ ψ : Fock n) : ⟪ann i φ, ψ⟫_ℂ = ⟪φ, cre i ψ⟫_ℂ := by
  simp only [PiLp.inner_apply, ann_apply, cre_apply, RCLike.inner_apply]
  rw [← sum_filter_add_sum_filter_not univ (fun S : Finset (Fin n) => i ∈ S),
    ← sum_filter_add_sum_filter_not univ (fun S : Finset (Fin n) => i ∈ S)
      (fun S => (if i ∈ S then sgn i S * ψ (S.erase i) else 0) * _)]
  rw [sum_eq_zero (s := univ.filter (fun S : Finset (Fin n) => i ∈ S))
      (by intro S hS; simp [(mem_filter.mp hS).2]),
    sum_eq_zero (s := univ.filter (fun S : Finset (Fin n) => ¬ i ∈ S))
      (f := fun S => (if i ∈ S then sgn i S * ψ (S.erase i) else 0) * _)
      (by intro S hS; simp [(mem_filter.mp hS).2]), zero_add, add_zero]
  refine sum_nbij' (insert i) (fun S => S.erase i) ?_ ?_ ?_ ?_ ?_
  · intro S _; simp
  · intro S _; simp
  · intro S hS; exact erase_insert (mem_filter.mp hS).2
  · intro S hS; exact insert_erase (mem_filter.mp hS).2
  · intro S hS
    have h := (mem_filter.mp hS).2
    have hc : (starRingEnd ℂ) (sgn i S) = sgn i S := by simp [sgn]
    simp [h, sgn_insert, hc]; ring

/-- Fock space is a representation of the CAR. -/
noncomputable def fock (n : ℕ) : CarRep n (Fock n) where
  op x := if x.1 then cre x.2 else ann x.2
  car := by
    rintro ⟨a, i⟩ ⟨b, j⟩
    cases a <;> cases b <;> simp only [dag, Prod.mk.injEq, Bool.not_true, Bool.not_false,
      ite_true, ite_false, Bool.false_eq_true, true_and, false_and, reduceCtorEq]
    · exact ann_ann i j
    · exact ann_cre i j
    · rw [add_comm, ann_cre]; simp only [eq_comm]
    · exact cre_cre i j
  adj := by
    rintro ⟨a, i⟩ φ ψ
    cases a
    · exact ann_adj i φ ψ
    · have h := ann_adj i ψ φ
      simp only [dag, ite_true, Bool.not_true, Bool.false_eq_true, ite_false]
      rw [← inner_conj_symm, ← h, inner_conj_symm]

/-- Soundness on the concrete Fock space. -/
theorem lowerBound_le_energy (H : Poly n) (N : ℕ) (C : Cert n) (ψ : Fock n)
    (hN : (fock n).poly (number n) ψ = (N : ℂ) • ψ) :
    (lowerBound H N C : ℝ) * ‖ψ‖ ^ 2 ≤ (⟪ψ, (fock n).poly H ψ⟫_ℂ).re :=
  (fock n).lowerBound_sound H N C ψ hN

end CarSos

#print axioms CarSos.lowerBound_le_energy
