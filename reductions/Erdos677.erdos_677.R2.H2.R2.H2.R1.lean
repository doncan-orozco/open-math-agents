import OMAReductions.R_Erdos677_erdos_677_R2_H2_R2

-- Reduction Erdos677.erdos_677.R2.H2.R2.H2.R1 of step Erdos677.erdos_677.R2.H2.R2.H2
-- Credit: @doncan-orozco
-- Farhi (2007): k * C(m+k, k) divides lcm(m+1, ..., m+k). With lcm(n+1..n+k) <= (n+k)^k,
-- equal lcms force (m+1)^k <= (k-1)! * (n+k)^k: m is confined to a window of size O(n+k).

namespace OMA.R_Erdos677_erdos_677_R2_H2_R2_H2_R1

lemma lcm_le_pow (n k : ℕ) : Finset.lcmInterval n k ≤ (n + k) ^ k := by
  unfold Finset.lcmInterval
  have hdvd : (Finset.Ioc n (n + k)).lcm id ∣ ∏ j ∈ Finset.Ioc n (n + k), j :=
    Finset.lcm_dvd (fun j hj => Finset.dvd_prod_of_mem (fun x : ℕ => x) hj)
  have hpos : 0 < ∏ j ∈ Finset.Ioc n (n + k), j :=
    Finset.prod_pos (fun j hj => by
      rw [Finset.mem_Ioc] at hj
      omega)
  have h2 : ∏ j ∈ Finset.Ioc n (n + k), j ≤ (n + k) ^ (Finset.Ioc n (n + k)).card :=
    Finset.prod_le_pow_card _ _ _ (fun j hj => (Finset.mem_Ioc.mp hj).2)
  rw [Nat.card_Ioc] at h2
  have h3 : n + k - n = k := by omega
  rw [h3] at h2
  exact le_trans (Nat.le_of_dvd hpos hdvd) h2

lemma pow_le_choose (m k : ℕ) (hk : 1 ≤ k) : (m + 1) ^ k ≤ (k - 1).factorial * (k * Nat.choose (m + k) k) := by
  have h1 : (k - 1).factorial * k = k.factorial := by rw [mul_comm]; exact Nat.mul_factorial_pred (by omega)
  have h2 : (m + k).descFactorial k = k.factorial * Nat.choose (m + k) k :=
    Nat.descFactorial_eq_factorial_mul_choose (m + k) k
  have h3 : (m + k + 1 - k) ^ k ≤ (m + k).descFactorial k := Nat.pow_sub_le_descFactorial (m + k) k
  have h4 : m + k + 1 - k = m + 1 := by omega
  rw [h4] at h3
  calc (m + 1) ^ k ≤ _ := h3
    _ = k.factorial * Nat.choose (m + k) k := h2
    _ = _ := by rw [← h1]; ring

lemma farhi_F_fact (m j : ℕ) :
    (j + 1) * Nat.choose (m + (j + 1)) (j + 1) * (m.factorial * j.factorial) = (m + j + 1).factorial := by
  have h := Nat.add_choose_mul_factorial_mul_factorial m (j + 1)
  rw [Nat.factorial_succ] at h
  rw [show m + j + 1 = m + (j + 1) by ring, ← h]
  ring

lemma farhi_aux (j : ℕ) : ∀ m N : ℕ, (∀ i, m < i → i ≤ m + (j + 1) → i ∣ N) →
    (j + 1) * Nat.choose (m + (j + 1)) (j + 1) ∣ N := by
  induction j with
  | zero =>
    intro m N h
    simpa using h (m + 1) (by omega) (by omega)
  | succ j ih =>
    intro m N h
    have h1 := ih m N (fun i hi1 hi2 => h i hi1 (by omega))
    have h2 := ih (m + 1) N (fun i hi1 hi2 => h i (by omega) (by omega))
    obtain ⟨a, ha⟩ := h1
    obtain ⟨b, hb⟩ := h2
    have e1 := farhi_F_fact m j
    have e2 := farhi_F_fact (m + 1) j
    have e3 := farhi_F_fact m (j + 1)
    have f2 : (m + 1 + j + 1).factorial = (m + j + 2) * (m + j + 1).factorial := by
      rw [show m + 1 + j + 1 = (m + j + 1) + 1 by ring, Nat.factorial_succ]
    have f3 : (m + (j + 1) + 1).factorial = (m + j + 2) * (m + j + 1).factorial := by
      rw [show m + (j + 1) + 1 = (m + j + 1) + 1 by ring, Nat.factorial_succ]
    have f4 : (m + 1).factorial = (m + 1) * m.factorial := Nat.factorial_succ m
    have f5 : (j + 1).factorial = (j + 1) * j.factorial := Nat.factorial_succ j
    rw [f2, f4] at e2
    rw [f3, f5] at e3
    rw [← Int.natCast_dvd_natCast]
    refine ⟨(a : ℤ) - b, ?_⟩
    apply Int.cast_injective (α := ℚ)
    push_cast
    have q1 : (((j:ℚ) + 1) * (Nat.choose (m + (j + 1)) (j + 1) : ℚ)) * ((m.factorial : ℚ) * j.factorial)
        = (m + j + 1).factorial := by exact_mod_cast e1
    have q2 : (((j:ℚ) + 1) * (Nat.choose (m + 1 + (j + 1)) (j + 1) : ℚ)) * (((m:ℚ) + 1) * (m.factorial : ℚ) * j.factorial)
        = ((m:ℚ) + j + 2) * (m + j + 1).factorial := by exact_mod_cast e2
    have q3 : (((j:ℚ) + 1 + 1) * (Nat.choose (m + (j + 1 + 1)) (j + 1 + 1) : ℚ)) * ((m.factorial : ℚ) * (((j:ℚ) + 1) * j.factorial))
        = ((m:ℚ) + j + 2) * (m + j + 1).factorial := by exact_mod_cast e3
    have qa : (N : ℚ) = (((j:ℚ) + 1) * (Nat.choose (m + (j + 1)) (j + 1) : ℚ)) * a := by exact_mod_cast ha
    have qb : (N : ℚ) = (((j:ℚ) + 1) * (Nat.choose (m + 1 + (j + 1)) (j + 1) : ℚ)) * b := by exact_mod_cast hb
    have hM : (m.factorial : ℚ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero m
    have hJ : (j.factorial : ℚ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero j
    have hP : ((m + j + 1).factorial : ℚ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero _
    have hQ : ((m : ℚ) + j + 2) ≠ 0 := by positivity
    have hj : ((j : ℚ) + 1) ≠ 0 := by positivity
    generalize (m.factorial : ℚ) = M at *
    generalize (j.factorial : ℚ) = J at *
    generalize ((m + j + 1).factorial : ℚ) = P at *
    generalize (Nat.choose (m + (j + 1)) (j + 1) : ℚ) = c1 at *
    generalize (Nat.choose (m + 1 + (j + 1)) (j + 1) : ℚ) = c2 at *
    generalize (Nat.choose (m + (j + 1 + 1)) (j + 1 + 1) : ℚ) = c3 at *
    have ha' : (a : ℚ) = N * (M * J) / P := by
      rw [eq_div_iff hP]
      linear_combination (-(a : ℚ)) * q1 - (M * J) * qa
    have hb' : (b : ℚ) = N * ((m + 1) * M * J) / (((m : ℚ) + j + 2) * P) := by
      rw [eq_div_iff (mul_ne_zero hQ hP)]
      linear_combination (-(b : ℚ)) * q2 - ((m + 1) * M * J) * qb
    have hc : ((j : ℚ) + 1 + 1) * c3 = ((m : ℚ) + j + 2) * P / (M * ((j + 1) * J)) := by
      rw [eq_div_iff (mul_ne_zero hM (mul_ne_zero hj hJ))]
      linear_combination q3
    rw [hc, ha', hb']
    field_simp
    ring

lemma farhi_lcm_dvd (m k : ℕ) (hk : 1 ≤ k) : k * Nat.choose (m + k) k ∣ Finset.lcmInterval m k := by
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  apply farhi_aux j m
  intro i hi1 hi2
  exact Finset.dvd_lcm (f := id) (Finset.mem_Ioc.2 ⟨hi1, hi2⟩)

lemma lcmInterval_pos (m k : ℕ) : 0 < Finset.lcmInterval m k := by
  unfold Finset.lcmInterval
  apply Nat.pos_of_ne_zero
  rw [Ne, Finset.lcm_eq_zero_iff]
  simp only [Finset.mem_Ioc, id, not_exists, not_and]
  intro x hx _
  omega

lemma window_of_eq (m n k : ℕ) (hk : 1 ≤ k)
    (h : Finset.lcmInterval m k = Finset.lcmInterval n k) :
    (m + 1) ^ k ≤ (k - 1).factorial * (n + k) ^ k := by
  have h1 : k * Nat.choose (m + k) k ≤ Finset.lcmInterval m k :=
    Nat.le_of_dvd (lcmInterval_pos m k) (farhi_lcm_dvd m k hk)
  have h2 := lcm_le_pow n k
  have h3 := pow_le_choose m k hk
  calc (m + 1) ^ k ≤ (k - 1).factorial * (k * Nat.choose (m + k) k) := h3
    _ ≤ (k - 1).factorial * (n + k) ^ k :=
        Nat.mul_le_mul_left _ (h1.trans (h ▸ h2))

/-- Smooth case inside the Farhi window, with a prime in `(n, n + k]`. -/
def H1 : Prop := ∀ m n k : ℕ, 5 ≤ k → n + k ≤ m →
    (m + 1) ^ k ≤ (k - 1).factorial * (n + k) ^ k →
    (∃ p : ℕ, p.Prime ∧ n < p ∧ p ≤ n + k) →
    (∀ p : ℕ, p.Prime → p ∣ Finset.lcmInterval m k → p ≤ n + k) →
    Finset.lcmInterval m k ≠ Finset.lcmInterval n k

/-- Smooth case inside the Farhi window, with no prime in `(n, n + k]`. -/
def H2 : Prop := ∀ m n k : ℕ, 5 ≤ k → n + k ≤ m →
    (m + 1) ^ k ≤ (k - 1).factorial * (n + k) ^ k →
    (∀ p : ℕ, p.Prime → n < p → n + k < p) →
    (∀ p : ℕ, p.Prime → p ∣ Finset.lcmInterval m k → p ≤ n + k) →
    Finset.lcmInterval m k ≠ Finset.lcmInterval n k

theorem main : H1 → H2 → OMA.R_Erdos677_erdos_677_R2_H2_R2.H2 := by
  intro h1 h2
  unfold OMA.R_Erdos677_erdos_677_R2_H2_R2.H2
  intro m n k hk hm hs heq
  have hw := window_of_eq m n k (by omega) heq
  by_cases hp : ∃ p : ℕ, p.Prime ∧ n < p ∧ p ≤ n + k
  · exact h1 m n k hk hm hw hp hs heq
  · push_neg at hp
    exact h2 m n k hk hm hw (fun p pp hnp => hp p pp hnp) hs heq

end OMA.R_Erdos677_erdos_677_R2_H2_R2_H2_R1
