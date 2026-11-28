-- Auto-generated HL1 Harness Lean 4 Certificate (sieve_threshold)
-- k = 29158, I_k = 1/1, J_k = 8000016149/1000000000
-- Exact ratio M_k = J_k / I_k = 8000016149/1000000000 (~ 8.00001615) > 8/1

namespace HL1

def p_I : Int := 1
def q_I : Int := 1
def p_J : Int := 8000016149
def q_J : Int := 1000000000
def threshold_num : Int := 8
def threshold_den : Int := 1

theorem gap_m5_eh_k29158_gt_8 :
    p_I > 0 ∧ q_I > 0 ∧ q_J > 0 ∧ threshold_den > 0 ∧
    p_J * q_I * threshold_den > threshold_num * p_I * q_J := by
  decide

end HL1
