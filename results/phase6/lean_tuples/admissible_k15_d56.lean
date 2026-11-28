-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)
-- Tuple H = [0, 2, 6, 12, 14, 20, 24, 26, 30, 36, 42, 44, 50, 54, 56] (k = 15, diameter = 56)
-- Avoided residue witnesses (p, r_p) for primes p <= 15: [(2, 1), (3, 1), (5, 3), (7, 4), (11, 5), (13, 8)]

namespace HL1

def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=
  decide (1 < p) && decide (0 <= r) && decide (r < p) &&
    H.all (fun h => Int.emod h p != r)

def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=
  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)

def H_tuple : List Int := [0, 2, 6, 12, 14, 20, 24, 26, 30, 36, 42, 44, 50, 54, 56]

def avoided_witnesses : List (Int × Int) := [(2, 1), (3, 1), (5, 3), (7, 4), (11, 5), (13, 8)]

theorem admissible_tuple_k15_d56 :
    allAvoidedOk H_tuple avoided_witnesses = true := by
  decide

end HL1
