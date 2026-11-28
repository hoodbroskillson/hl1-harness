-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)
-- Tuple H = [0, 4, 6, 10, 16, 18, 24, 28, 30, 34, 36] (k = 11, diameter = 36)
-- Avoided residue witnesses (p, r_p) for primes p <= 11: [(2, 1), (3, 2), (5, 2), (7, 5), (11, 9)]

namespace HL1

def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=
  decide (1 < p) && decide (0 <= r) && decide (r < p) &&
    H.all (fun h => Int.emod h p != r)

def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=
  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)

def H_tuple : List Int := [0, 4, 6, 10, 16, 18, 24, 28, 30, 34, 36]

def avoided_witnesses : List (Int × Int) := [(2, 1), (3, 2), (5, 2), (7, 5), (11, 9)]

theorem admissible_tuple_k11_d36 :
    allAvoidedOk H_tuple avoided_witnesses = true := by
  decide

end HL1
