-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)
-- Tuple H = [0, 2, 8, 12, 14, 18, 24, 30, 32, 38, 42, 44, 50, 54, 60, 68, 72, 74, 78, 80, 84, 98, 102, 108, 110] (k = 25, diameter = 110)
-- Avoided residue witnesses (p, r_p) for primes p <= 25: [(2, 1), (3, 1), (5, 1), (7, 6), (11, 4), (13, 10), (17, 5), (19, 1), (23, 13)]

namespace HL1

def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=
  decide (1 < p) && decide (0 <= r) && decide (r < p) &&
    H.all (fun h => Int.emod h p != r)

def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=
  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)

def H_tuple : List Int := [0, 2, 8, 12, 14, 18, 24, 30, 32, 38, 42, 44, 50, 54, 60, 68, 72, 74, 78, 80, 84, 98, 102, 108, 110]

def avoided_witnesses : List (Int × Int) := [(2, 1), (3, 1), (5, 1), (7, 6), (11, 4), (13, 10), (17, 5), (19, 1), (23, 13)]

theorem admissible_tuple_k25_d110 :
    allAvoidedOk H_tuple avoided_witnesses = true := by
  decide

end HL1
