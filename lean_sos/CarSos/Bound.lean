import CarSos.Algebra

/-!
The soundness theorem. `lowerBound` accepts any certificate at all. A wrong
certificate leaves a large remainder, which is subtracted, so it can only make the bound weaker.
-/

namespace CarSos

open scoped InnerProductSpace

namespace CarRep

variable {n : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V] (R : CarRep n V)

theorem poly_normalAll (p : Poly n) :
    (p.map fun t => (t.1 : ℂ) • R.poly (normal t.2)).sum = R.poly p := by
  simp only [poly_normal]; rfl

theorem re_intCast_mul (z : ℤ) (w : ℂ) : ((z : ℂ) * w).re = z * w.re := by simp

theorem square_nonneg (s : ℕ × Poly n) (ψ : V) : 0 ≤ (⟪ψ, R.poly (square s) ψ⟫_ℂ).re := by
  have h := R.poly_adj (dagP s.2) ψ (R.poly s.2 ψ)
  have hd : dagP (dagP s.2) = s.2 := by
    simp [dagP, List.map_reverse, Function.comp_def, dag_dag]
  rw [hd] at h
  rw [square, poly_smul, poly_compact, poly_mul, LinearMap.smul_apply, inner_smul_right,
    mul_apply_eq_comp, ← h, inner_self_eq_norm_sq_to_K]
  have : ((s.1 : ℤ) : ℂ) * ((‖R.poly s.2 ψ‖ : ℂ)) ^ 2 = ((s.1 * ‖R.poly s.2 ψ‖ ^ 2 : ℝ) : ℂ) := by
    push_cast; ring
  simp only [Complex.coe_algebraMap] at *
  rw [this, Complex.ofReal_re]
  positivity

theorem squares_nonneg (l : List (ℕ × Poly n)) (ψ : V) :
    0 ≤ (⟪ψ, (l.map fun s => R.poly (square s)).sum ψ⟫_ℂ).re := by
  induction l with
  | nil => simp
  | cons s l ih =>
    rw [List.map_cons, List.sum_cons, LinearMap.add_apply, inner_add_right, Complex.add_re]
    exact add_nonneg (R.square_nonneg s ψ) ih

theorem dag_number : dagP (number n) = number n := by
  simp [dagP, number, dag, Function.comp_def]

/-- **Soundness.** For every Hamiltonian, every particle number, every certificate (right or wrong),
every representation of the CAR and every state with `N` particles, `lowerBound` is at most the energy. -/
theorem lowerBound_sound (H : Poly n) (N : ℕ) (C : Cert n) (ψ : V)
    (hN : R.poly (number n) ψ = (N : ℂ) • ψ) :
    (lowerBound H N C : ℝ) * ‖ψ‖ ^ 2 ≤ (⟪ψ, R.poly H ψ⟫_ℂ).re := by
  set r := remainder H N C with hr
  have key : ((C.d + 1 : ℤ) : ℂ) • R.poly H = (C.e : ℂ) • (1 : Module.End ℂ V)
      + (C.squares.map fun s => R.poly (square s)).sum
      + R.poly (number n ++ [(-(N : ℤ), [])]) * R.poly C.mult + R.poly r := by
    rw [hr, remainder]
    simp only [poly_compact, poly_append, poly_neg, poly_smul, poly_sumMap, poly_mul,
      poly_normalAll, poly_cons, poly_nil, word_nil]
    push_cast
    simp only [neg_smul, add_zero]
    abel
  have hmult : ⟪ψ, (R.poly (number n ++ [(-(N : ℤ), [])]) * R.poly C.mult) ψ⟫_ℂ = 0 := by
    have hs := R.poly_adj (number n) ψ (R.poly C.mult ψ)
    rw [dag_number, hN] at hs
    rw [mul_apply_eq_comp, poly_append, LinearMap.add_apply, inner_add_right, ← hs]
    simp [inner_smul_left, inner_smul_right]
  have hrem : -(norm1 r * ‖ψ‖ ^ 2) ≤ (⟪ψ, R.poly r ψ⟫_ℂ).re := by
    have h1 := (Complex.abs_re_le_norm _).trans (norm_inner_le_norm (𝕜 := ℂ) ψ (R.poly r ψ))
    have h2 := mul_le_mul_of_nonneg_left (R.norm_poly_le r ψ) (norm_nonneg ψ)
    have h3 := neg_abs_le (⟪ψ, R.poly r ψ⟫_ℂ).re
    nlinarith
  have hsq := R.squares_nonneg C.squares ψ
  have hself : (⟪ψ, ψ⟫_ℂ).re = ‖ψ‖ ^ 2 := by
    rw [inner_self_eq_norm_sq_to_K]; norm_cast
  have total := congrArg (fun A : Module.End ℂ V => (⟪ψ, A ψ⟫_ℂ).re) key
  simp only [LinearMap.add_apply, LinearMap.smul_apply, inner_add_right, inner_smul_right,
    Complex.add_re, hmult, Complex.zero_re, one_apply_eq_self, re_intCast_mul,
    hself] at total
  have hd : (0 : ℝ) < C.d + 1 := by positivity
  rw [lowerBound, ← hr]
  push_cast at total ⊢
  rw [div_mul_eq_mul_div, div_le_iff₀ hd]
  nlinarith

end CarRep
end CarSos
