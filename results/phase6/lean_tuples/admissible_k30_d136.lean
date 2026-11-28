-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)
-- Tuple H = [0, 6, 10, 16, 18, 22, 28, 30, 36, 42, 48, 52, 58, 60, 66, 70, 72, 76, 78, 88, 100, 102, 106, 108, 118, 120, 126, 130, 132, 136] (k = 30, diameter = 136)
-- Avoided residue witnesses (p, r_p) for primes p <= 30: [(2, 1), (3, 2), (5, 4), (7, 5), (11, 2), (13, 12), (17, 12), (19, 8), (23, 4), (29, 3)]

namespace HL1

def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=
  decide (1 < p) && decide (0 <= r) && decide (r < p) &&
    H.all (fun h => Int.emod h p != r)

def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=
  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)

def H_tuple : List Int := [0, 6, 10, 16, 18, 22, 28, 30, 36, 42, 48, 52, 58, 60, 66, 70, 72, 76, 78, 88, 100, 102, 106, 108, 118, 120, 126, 130, 132, 136]

def avoided_witnesses : List (Int × Int) := [(2, 1), (3, 2), (5, 4), (7, 5), (11, 2), (13, 12), (17, 12), (19, 8), (23, 4), (29, 3)]

theorem admissible_tuple_k30_d136 :
    allAvoidedOk H_tuple avoided_witnesses = true := by
  decide

end HL1
