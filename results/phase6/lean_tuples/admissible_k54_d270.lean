-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)
-- Tuple H = [0, 2, 6, 8, 12, 18, 20, 26, 30, 32, 36, 42, 48, 50, 56, 62, 68, 72, 78, 86, 90, 96, 98, 102, 110, 116, 120, 128, 132, 138, 140, 146, 152, 156, 158, 162, 168, 176, 182, 186, 188, 198, 200, 210, 212, 216, 230, 240, 242, 246, 252, 260, 266, 270] (k = 54, diameter = 270)
-- Avoided residue witnesses (p, r_p) for primes p <= 54: [(2, 1), (3, 1), (5, 4), (7, 3), (11, 5), (13, 1), (17, 7), (19, 9), (23, 11), (29, 25), (31, 15), (37, 23), (41, 3), (43, 21), (47, 13), (53, 7)]

namespace HL1

def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=
  decide (1 < p) && decide (0 <= r) && decide (r < p) &&
    H.all (fun h => Int.emod h p != r)

def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=
  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)

def H_tuple : List Int := [0, 2, 6, 8, 12, 18, 20, 26, 30, 32, 36, 42, 48, 50, 56, 62, 68, 72, 78, 86, 90, 96, 98, 102, 110, 116, 120, 128, 132, 138, 140, 146, 152, 156, 158, 162, 168, 176, 182, 186, 188, 198, 200, 210, 212, 216, 230, 240, 242, 246, 252, 260, 266, 270]

def avoided_witnesses : List (Int × Int) := [(2, 1), (3, 1), (5, 4), (7, 3), (11, 5), (13, 1), (17, 7), (19, 9), (23, 11), (29, 25), (31, 15), (37, 23), (41, 3), (43, 21), (47, 13), (53, 7)]

theorem admissible_tuple_k54_d270 :
    allAvoidedOk H_tuple avoided_witnesses = true := by
  decide

end HL1
