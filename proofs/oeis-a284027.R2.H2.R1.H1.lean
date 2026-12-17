import OMAReductions.R_oeis_a284027_R2_H2_R1
import Mathlib

namespace OMA.CA_oeis_a284027_rule782

open OMA.S_oeis_a284027

/-- Window half-width, columns per row (with one zero pad column), rows. -/
def W : ℕ := 33
def S : ℕ := 2 * W + 2
def ROWS : ℕ := 2 * W + 1

def rowMask : ℕ := 2 ^ (2 * W + 1) - 1
def MASK : ℕ := (List.range ROWS).foldl (fun acc r => acc ||| (rowMask <<< (r * S))) 0

def idx (i j : ℤ) : ℕ := ((i + W) * S + (j + W)).toNat

def init : ℕ := 1 <<< idx 0 0

def step (code B : ℕ) : ℕ :=
  let n1 := (B <<< 1) &&& MASK
  let n2 := B >>> 1
  let n3 := (B <<< S) &&& MASK
  let n4 := B >>> S
  let p0 := MASK ^^^ (n1 ||| n2); let p1 := n1 ^^^ n2; let p2 := n1 &&& n2
  let q0 := MASK ^^^ (n3 ||| n4); let q1 := n3 ^^^ n4; let q2 := n3 &&& n4
  let e0 := p0 &&& q0
  let e1 := (p0 &&& q1) ||| (p1 &&& q0)
  let e2 := (p0 &&& q2) ||| (p1 &&& q1) ||| (p2 &&& q0)
  let e3 := (p1 &&& q2) ||| (p2 &&& q1)
  let e4 := p2 &&& q2
  let off := MASK ^^^ B
  let sel (k e : ℕ) : ℕ :=
    e &&& ((if code.testBit (2 * k + 1) then B else 0) ||| (if code.testBit (2 * k) then off else 0))
  MASK &&& (sel 0 e0 ||| sel 1 e1 ||| sel 2 e2 ||| sel 3 e3 ||| sel 4 e4)

def board (code : ℕ) : ℕ → ℕ
  | 0 => init
  | t + 1 => step code (board code t)



theorem mask_spec (k : ℕ) : MASK.testBit k = decide (k < ROWS * S ∧ k % S < 2 * W + 1) := by
  by_cases hk : k < ROWS * S
  · have key : ∀ r < ROWS, ∀ c < S, MASK.testBit (r * S + c) = decide (c < 2 * W + 1) := by decide +kernel
    have e : k = (k / S) * S + k % S := (Nat.div_add_mod' k S).symm
    have := key (k / S) (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)) (k % S) (Nat.mod_lt _ (by unfold S W; omega))
    rw [← e] at this
    rw [this]; simp [hk]
  · have h1 : MASK < 2 ^ (ROWS * S) := by decide +kernel
    have h2 : 2 ^ (ROWS * S) ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) (by omega)
    rw [Nat.testBit_eq_false_of_lt (by omega)]
    simp [hk]

theorem cell_support (code : ℕ) (h0 : code.testBit 0 = false) :
    ∀ (t : ℕ) (i j : ℤ), ((t:ℤ) < i ∨ (t:ℤ) < -i ∨ (t:ℤ) < j ∨ (t:ℤ) < -j) → cell code t i j = false := by
  intro t
  induction t with
  | zero =>
    intro i j h
    simp only [cell]
    have : ¬ (i = 0 ∧ j = 0) := by push_cast at h; omega
    simp [this]
  | succ t ih =>
    intro i j h
    push_cast at h
    have a1 : cell code t i j = false := ih i j (by omega)
    have a2 : cell code t (i+1) j = false := ih _ _ (by omega)
    have a3 : cell code t (i-1) j = false := ih _ _ (by omega)
    have a4 : cell code t i (j+1) = false := ih _ _ (by omega)
    have a5 : cell code t i (j-1) = false := ih _ _ (by omega)
    simp only [cell, a1, a2, a3, a4, a5]
    simpa using h0

theorem step_bit_off (code B k : ℕ) (hk : MASK.testBit k = false) : (step code B).testBit k = false := by
  simp [step, Nat.testBit_land, hk]

theorem step_bit_on (code B k : ℕ) (hk : MASK.testBit k = true) :
    (step code B).testBit k = code.testBit ((B.testBit k).toNat + 2 * ((B.testBit (S+k)).toNat +
      (decide (k ≥ S) && B.testBit (k - S)).toNat + (B.testBit (1+k)).toNat +
      (decide (k ≥ 1) && B.testBit (k-1)).toNat)) := by
  have hite : ∀ (c : Bool) (X : ℕ), (if c = true then X else 0).testBit k = (c && X.testBit k) := by
    intro c X; cases c <;> simp
  simp only [step, Nat.testBit_land, Nat.testBit_lor, Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_shiftRight, hk, hite]
  generalize B.testBit k = b
  generalize B.testBit (1+k) = x2
  generalize B.testBit (S+k) = x4
  generalize (decide (k ≥ 1) && B.testBit (k-1)) = x1
  generalize (decide (k ≥ S) && B.testBit (k-S)) = x3
  cases b <;> cases x1 <;> cases x2 <;> cases x3 <;> cases x4 <;> simp

theorem mask_idx (i j : ℤ) (h1 : -33 ≤ i) (h2 : i ≤ 33) (h3 : -33 ≤ j) (h4 : j ≤ 33) :
    MASK.testBit (idx i j) = true := by
  rw [mask_spec]
  exact decide_eq_true (by simp only [idx, ROWS, S, W]; omega)

theorem sub_false (B : ℕ) (hB : ∀ k, B.testBit k = true → MASK.testBit k = true) (k : ℕ)
    (h : ¬ (k < ROWS * S ∧ k % S < 2 * W + 1)) : B.testBit k = false := by
  by_contra h'
  have := hB k (by simpa using h')
  rw [mask_spec] at this
  exact h (of_decide_eq_true this)

theorem nbr (code : ℕ) (h0 : code.testBit 0 = false) (t : ℕ) (B : ℕ) (ht : t < 33)
    (hB : ∀ k, B.testBit k = true → MASK.testBit k = true)
    (hC : ∀ i j : ℤ, -33 ≤ i → i ≤ 33 → -33 ≤ j → j ≤ 33 → B.testBit (idx i j) = cell code t i j)
    (i j : ℤ) (h1 : -33 ≤ i) (h2 : i ≤ 33) (h3 : -33 ≤ j) (h4 : j ≤ 33) :
    B.testBit (idx i j) = cell code t i j ∧
    (decide (idx i j ≥ 1) && B.testBit (idx i j - 1)) = cell code t i (j-1) ∧
    B.testBit (1 + idx i j) = cell code t i (j+1) ∧
    (decide (idx i j ≥ S) && B.testBit (idx i j - S)) = cell code t (i-1) j ∧
    B.testBit (S + idx i j) = cell code t (i+1) j := by
  refine ⟨hC i j h1 h2 h3 h4, ?_, ?_, ?_, ?_⟩
  · by_cases hj : -33 ≤ j - 1
    · have e : idx i j - 1 = idx i (j-1) := by simp only [idx, S, W]; omega
      have d : decide (idx i j ≥ 1) = true := decide_eq_true (by simp only [idx, S, W]; omega)
      rw [d, e, hC i (j-1) h1 h2 hj (by omega)]; simp
    · rw [cell_support code h0 t i (j-1) (by omega)]
      by_cases hi : i = -33
      · have d : decide (idx i j ≥ 1) = false := decide_eq_false (by simp only [idx, S, W]; omega)
        rw [d]; simp
      · rw [sub_false B hB _ (by simp only [idx, S, W, ROWS]; omega)]; simp
  · by_cases hj : j + 1 ≤ 33
    · have e : 1 + idx i j = idx i (j+1) := by simp only [idx, S, W]; omega
      rw [e, hC i (j+1) h1 h2 (by omega) hj]
    · rw [cell_support code h0 t i (j+1) (by omega)]
      exact sub_false B hB _ (by simp only [idx, S, W, ROWS]; omega)
  · by_cases hi : -33 ≤ i - 1
    · have e : idx i j - S = idx (i-1) j := by simp only [idx, S, W]; omega
      have d : decide (idx i j ≥ S) = true := decide_eq_true (by simp only [idx, S, W]; omega)
      rw [d, e, hC (i-1) j hi (by omega) h3 h4]; simp
    · rw [cell_support code h0 t (i-1) j (by omega)]
      have d : decide (idx i j ≥ S) = false := decide_eq_false (by simp only [idx, S, W]; omega)
      rw [d]; simp
  · by_cases hi : i + 1 ≤ 33
    · have e : S + idx i j = idx (i+1) j := by simp only [idx, S, W]; omega
      rw [e, hC (i+1) j (by omega) hi h3 h4]
    · rw [cell_support code h0 t (i+1) j (by omega)]
      exact sub_false B hB _ (by simp only [idx, S, W, ROWS]; omega)

theorem inv_step (code : ℕ) (h0 : code.testBit 0 = false) (t : ℕ) (B : ℕ) (ht : t < 33)
    (hB : ∀ k, B.testBit k = true → MASK.testBit k = true)
    (hC : ∀ i j : ℤ, -33 ≤ i → i ≤ 33 → -33 ≤ j → j ≤ 33 → B.testBit (idx i j) = cell code t i j) :
    (∀ k, (step code B).testBit k = true → MASK.testBit k = true) ∧
    (∀ i j : ℤ, -33 ≤ i → i ≤ 33 → -33 ≤ j → j ≤ 33 →
      (step code B).testBit (idx i j) = cell code (t+1) i j) := by
  refine ⟨?_, ?_⟩
  · intro k hk
    by_contra h
    have := step_bit_off code B k (Bool.eq_false_iff.mpr h)
    rw [this] at hk
    exact absurd hk (by simp)
  · intro i j h1 h2 h3 h4
    rw [step_bit_on code B _ (mask_idx i j h1 h2 h3 h4)]
    obtain ⟨n1, n2, n3, n4, n5⟩ := nbr code h0 t B ht hB hC i j h1 h2 h3 h4
    rw [n2, n3, n4, n5, n1]
    simp only [cell]

theorem init_bit (k : ℕ) : init.testBit k = decide (k = idx 0 0) := by
  rw [init, Nat.one_shiftLeft, Nat.testBit_two_pow]
  simp [eq_comm]

theorem board_inv (code : ℕ) (h0 : code.testBit 0 = false) : ∀ t : ℕ, t ≤ 33 →
    (∀ k, (board code t).testBit k = true → MASK.testBit k = true) ∧
    (∀ i j : ℤ, -33 ≤ i → i ≤ 33 → -33 ≤ j → j ≤ 33 →
      (board code t).testBit (idx i j) = cell code t i j) := by
  intro t
  induction t with
  | zero =>
    intro _
    refine ⟨?_, ?_⟩
    · intro k hk
      simp only [board, init_bit, decide_eq_true_eq] at hk
      subst hk
      exact mask_idx 0 0 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    · intro i j h1 h2 h3 h4
      simp only [board, init_bit, cell, decide_eq_decide]
      simp only [idx, S, W]
      omega
  | succ t ih =>
    intro ht
    obtain ⟨a, b⟩ := ih (by omega)
    exact inv_step code h0 t _ (by omega) a b

/-- The fast evaluator agrees with `cell` on the window, for codes with bit 0 off
(an OFF cell with no ON neighbour stays OFF). -/
theorem board_eq_cell (code : ℕ) (h0 : code.testBit 0 = false) (t : ℕ) (ht : t + 1 < W)
    (i j : ℤ) (hi : |i| ≤ W) (hj : |j| ≤ W) :
    (board code t).testBit (idx i j) = cell code t i j := by
  have hW : ((W : ℕ) : ℤ) = 33 := by norm_num [W]
  rw [hW] at hi hj
  obtain ⟨a, b⟩ := abs_le.mp hi
  obtain ⟨c, d⟩ := abs_le.mp hj
  have ht' : t ≤ 33 := by unfold W at ht; omega
  exact (board_inv code h0 t ht').2 i j a b c d

/-- `cell 782` read off the bitboard. -/
theorem ev (t : ℕ) (i j : ℤ) (ht : t + 1 < W) (hi : |i| ≤ W) (hj : |j| ≤ W) :
    cell 782 t i j = (board 782 t).testBit (idx i j) :=
  (board_eq_cell 782 (by decide) t ht i j hi hj).symm

end OMA.CA_oeis_a284027_rule782

theorem OMA.solution : OMA.R_oeis_a284027_R2_H2_R1.H1 := by
  refine ⟨(by rw [OMA.CA_oeis_a284027_rule782.ev 25 3 1 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), ?_, (by rw [OMA.CA_oeis_a284027_rule782.ev 29 2 0 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), (by rw [OMA.CA_oeis_a284027_rule782.ev 29 2 1 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), (by rw [OMA.CA_oeis_a284027_rule782.ev 29 2 2 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), (by rw [OMA.CA_oeis_a284027_rule782.ev 29 3 1 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel),
    (by rw [OMA.CA_oeis_a284027_rule782.ev 29 3 2 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), (by rw [OMA.CA_oeis_a284027_rule782.ev 29 3 3 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), (by rw [OMA.CA_oeis_a284027_rule782.ev 29 4 1 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel), (by rw [OMA.CA_oeis_a284027_rule782.ev 29 4 2 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]; decide +kernel)⟩
  intro x h1 h2
  have hx : x ≤ 13 := by omega
  rw [OMA.CA_oeis_a284027_rule782.ev 29 (x : ℤ) 0 (by norm_num [OMA.CA_oeis_a284027_rule782.W]) (by simp [OMA.CA_oeis_a284027_rule782.W]; omega) (by norm_num [OMA.CA_oeis_a284027_rule782.W])]
  interval_cases x <;> decide +kernel
