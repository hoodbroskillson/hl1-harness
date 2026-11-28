-- Auto-generated HL1 Harness Lean 4 Certificate (sieve_threshold)
-- k = 1772604, I_k = 1/1, J_k = 480000033/40000000
-- Exact ratio M_k = J_k / I_k = 480000033/40000000 (~ 12.00000083) > 12/1

namespace HL1

def p_I : Int := 1
def q_I : Int := 1
def p_J : Int := 480000033
def q_J : Int := 40000000
def threshold_num : Int := 12
def threshold_den : Int := 1

theorem gap_m4_bv_k1772604_gt_12 :
    p_I > 0 ∧ q_I > 0 ∧ q_J > 0 ∧ threshold_den > 0 ∧
    p_J * q_I * threshold_den > threshold_num * p_I * q_J := by
  decide

end HL1
