import OMAReductions.R_oeis_a303434_R1

namespace OMA.P_oeis_a303434_R1_H1

theorem pick (a b p q : ℤ) (hn : p ^ 2 + q ^ 2 = 625)
    (hu : (p * a - q * b) % 3 = 2) (hv : (p * b + q * a) % 3 = 0)
    (hl : -(p * a - q * b) ≤ p * b + q * a) (hr : p * b + q * a ≤ p * a - q * b) :
    ∃ u v : ℤ, 625 * (a ^ 2 + b ^ 2) = u ^ 2 + v ^ 2 ∧ u % 3 = 2 ∧ v % 3 = 0 ∧ -u ≤ v ∧ v ≤ u :=
  ⟨p * a - q * b, p * b + q * a, by rw [← hn]; ring, hu, hv, hl, hr⟩

theorem classes (a b : ℤ) (h : (a ^ 2 + b ^ 2) % 3 = 1) :
    (a % 3 = 1 ∧ b % 3 = 0) ∨ (a % 3 = 2 ∧ b % 3 = 0) ∨ (a % 3 = 0 ∧ b % 3 = 1) ∨ (a % 3 = 0 ∧ b % 3 = 2) := by
  have key : (a ^ 2 + b ^ 2) % 3 = ((a % 3) ^ 2 + (b % 3) ^ 2) % 3 := by
    simp [pow_two, Int.add_emod, Int.mul_emod]
  have ha : a % 3 = 0 ∨ a % 3 = 1 ∨ a % 3 = 2 := by omega
  have hb : b % 3 = 0 ∨ b % 3 = 1 ∨ b % 3 = 2 := by omega
  rcases ha with ha | ha | ha <;> rcases hb with hb | hb | hb <;> rw [ha, hb] at key <;> norm_num at key <;> omega

end OMA.P_oeis_a303434_R1_H1

open OMA.P_oeis_a303434_R1_H1 in
theorem OMA.solution : OMA.R_oeis_a303434_R1.H1 := by
  intro a b h
  rcases classes a b h with ⟨ha, hb⟩ | ⟨ha, hb⟩ | ⟨ha, hb⟩ | ⟨ha, hb⟩
  · by_cases s0 : -(-25 * a - 0 * b) ≤ -25 * b + 0 * a ∧ -25 * b + 0 * a ≤ -25 * a - 0 * b
    · exact pick a b (-25) (0) (by norm_num) (by omega) (by omega) s0.1 s0.2
    by_cases s1 : -(-7 * a - -24 * b) ≤ -7 * b + -24 * a ∧ -7 * b + -24 * a ≤ -7 * a - -24 * b
    · exact pick a b (-7) (-24) (by norm_num) (by omega) (by omega) s1.1 s1.2
    by_cases s2 : -(-7 * a - 24 * b) ≤ -7 * b + 24 * a ∧ -7 * b + 24 * a ≤ -7 * a - 24 * b
    · exact pick a b (-7) (24) (by norm_num) (by omega) (by omega) s2.1 s2.2
    by_cases s3 : -(20 * a - -15 * b) ≤ 20 * b + -15 * a ∧ 20 * b + -15 * a ≤ 20 * a - -15 * b
    · exact pick a b (20) (-15) (by norm_num) (by omega) (by omega) s3.1 s3.2
    by_cases s4 : -(20 * a - 15 * b) ≤ 20 * b + 15 * a ∧ 20 * b + 15 * a ≤ 20 * a - 15 * b
    · exact pick a b (20) (15) (by norm_num) (by omega) (by omega) s4.1 s4.2
    exfalso
    omega
  · by_cases s0 : -(-20 * a - -15 * b) ≤ -20 * b + -15 * a ∧ -20 * b + -15 * a ≤ -20 * a - -15 * b
    · exact pick a b (-20) (-15) (by norm_num) (by omega) (by omega) s0.1 s0.2
    by_cases s1 : -(-20 * a - 15 * b) ≤ -20 * b + 15 * a ∧ -20 * b + 15 * a ≤ -20 * a - 15 * b
    · exact pick a b (-20) (15) (by norm_num) (by omega) (by omega) s1.1 s1.2
    by_cases s2 : -(7 * a - -24 * b) ≤ 7 * b + -24 * a ∧ 7 * b + -24 * a ≤ 7 * a - -24 * b
    · exact pick a b (7) (-24) (by norm_num) (by omega) (by omega) s2.1 s2.2
    by_cases s3 : -(7 * a - 24 * b) ≤ 7 * b + 24 * a ∧ 7 * b + 24 * a ≤ 7 * a - 24 * b
    · exact pick a b (7) (24) (by norm_num) (by omega) (by omega) s3.1 s3.2
    by_cases s4 : -(25 * a - 0 * b) ≤ 25 * b + 0 * a ∧ 25 * b + 0 * a ≤ 25 * a - 0 * b
    · exact pick a b (25) (0) (by norm_num) (by omega) (by omega) s4.1 s4.2
    exfalso
    omega
  · by_cases s0 : -(-24 * a - 7 * b) ≤ -24 * b + 7 * a ∧ -24 * b + 7 * a ≤ -24 * a - 7 * b
    · exact pick a b (-24) (7) (by norm_num) (by omega) (by omega) s0.1 s0.2
    by_cases s1 : -(-15 * a - -20 * b) ≤ -15 * b + -20 * a ∧ -15 * b + -20 * a ≤ -15 * a - -20 * b
    · exact pick a b (-15) (-20) (by norm_num) (by omega) (by omega) s1.1 s1.2
    by_cases s2 : -(0 * a - 25 * b) ≤ 0 * b + 25 * a ∧ 0 * b + 25 * a ≤ 0 * a - 25 * b
    · exact pick a b (0) (25) (by norm_num) (by omega) (by omega) s2.1 s2.2
    by_cases s3 : -(15 * a - -20 * b) ≤ 15 * b + -20 * a ∧ 15 * b + -20 * a ≤ 15 * a - -20 * b
    · exact pick a b (15) (-20) (by norm_num) (by omega) (by omega) s3.1 s3.2
    by_cases s4 : -(24 * a - 7 * b) ≤ 24 * b + 7 * a ∧ 24 * b + 7 * a ≤ 24 * a - 7 * b
    · exact pick a b (24) (7) (by norm_num) (by omega) (by omega) s4.1 s4.2
    exfalso
    omega
  · by_cases s0 : -(-24 * a - -7 * b) ≤ -24 * b + -7 * a ∧ -24 * b + -7 * a ≤ -24 * a - -7 * b
    · exact pick a b (-24) (-7) (by norm_num) (by omega) (by omega) s0.1 s0.2
    by_cases s1 : -(-15 * a - 20 * b) ≤ -15 * b + 20 * a ∧ -15 * b + 20 * a ≤ -15 * a - 20 * b
    · exact pick a b (-15) (20) (by norm_num) (by omega) (by omega) s1.1 s1.2
    by_cases s2 : -(0 * a - -25 * b) ≤ 0 * b + -25 * a ∧ 0 * b + -25 * a ≤ 0 * a - -25 * b
    · exact pick a b (0) (-25) (by norm_num) (by omega) (by omega) s2.1 s2.2
    by_cases s3 : -(15 * a - 20 * b) ≤ 15 * b + 20 * a ∧ 15 * b + 20 * a ≤ 15 * a - 20 * b
    · exact pick a b (15) (20) (by norm_num) (by omega) (by omega) s3.1 s3.2
    by_cases s4 : -(24 * a - -7 * b) ≤ 24 * b + -7 * a ∧ 24 * b + -7 * a ≤ 24 * a - -7 * b
    · exact pick a b (24) (-7) (by norm_num) (by omega) (by omega) s4.1 s4.2
    exfalso
    omega
