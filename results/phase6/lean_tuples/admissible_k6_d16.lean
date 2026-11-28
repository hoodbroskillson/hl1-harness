-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)
-- Tuple H = [0, 4, 6, 10, 12, 16] (k = 6, diameter = 16)
-- Avoided residue witnesses (p, r_p) for primes p <= 6: [(2, 1), (3, 2), (5, 3)]

namespace HL1

def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=
  decide (1 < p) && decide (0 <= r) && decide (r < p) &&
    H.all (fun h => Int.emod h p != r)

def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=
  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)

def H_tuple : List Int := [0, 4, 6, 10, 12, 16]

def avoided_witnesses : List (Int × Int) := [(2, 1), (3, 2), (5, 3)]

theorem admissible_tuple_k6_d16 :
    allAvoidedOk H_tuple avoided_witnesses = true := by
  decide

end HL1
