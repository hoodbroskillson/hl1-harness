-- Auto-generated HL1 Harness Lean 4 Certificate (sieve_threshold)
-- k = 109257179, I_k = 1/1, J_k = 3200000111/200000000
-- Exact ratio M_k = J_k / I_k = 3200000111/200000000 (~ 16.00000055) > 16/1

namespace HL1

def p_I : Int := 1
def q_I : Int := 1
def p_J : Int := 3200000111
def q_J : Int := 200000000
def threshold_num : Int := 16
def threshold_den : Int := 1

theorem gap_m5_bv_k109257179_gt_16 :
    p_I > 0 ∧ q_I > 0 ∧ q_J > 0 ∧ threshold_den > 0 ∧
    p_J * q_I * threshold_den > threshold_num * p_I * q_J := by
  decide

end HL1
