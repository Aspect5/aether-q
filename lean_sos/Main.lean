import CarSos.Check
open CarSos

/-! Reads a problem file and a certificate file and prints `lowerBound`.

Problem: `n N den terms`, then one term per line: `coef op op ...`. The Hamiltonian is the sum over
`den`. Operator `2i+1` creates and `2i` removes a particle in mode `i`.
Certificate: `d e squares mult`, then each square as `weight terms` followed by its terms, then the
terms of the multiplier. Nothing in either file is trusted beyond meaning what it says. -/

def parseInt (s : String) : IO Int :=
  match s.toInt? with
  | some z => pure z
  | none => throw (IO.userError s!"not an integer: {s}")
def parseNat (s : String) : IO Nat :=
  match s.toNat? with
  | some z => pure z
  | none => throw (IO.userError s!"not a natural number: {s}")

def parseOp (n : Nat) (s : String) : IO (Op n) := do
  let k ← parseNat s
  if h : k / 2 < n then return (k % 2 == 1, ⟨k / 2, h⟩) else throw (IO.userError s!"mode out of range: {s}")

def fields (s : String) : List String := (s.splitOn " ").filter (· ≠ "")

def parseTerm (n : Nat) (s : String) : IO (Int × Word n) := do
  match fields s with
  | [] => throw (IO.userError "empty term")
  | c :: w => return (← parseInt c, ← w.mapM (parseOp n))

def parseTerms (n : Nat) (a : Array String) (i k : Nat) : IO (Poly n) := do
  if i + k > a.size then throw (IO.userError "file too short")
  let mut out := #[]
  for j in [i:i+k] do out := out.push (← parseTerm n a[j]!)
  return out.toList

def main (args : List String) : IO UInt32 := do
  let [pf, cf] := args | do IO.eprintln "usage: carsos PROBLEM CERTIFICATE"; return 2
  let p := (← IO.FS.lines pf)
  let c := (← IO.FS.lines cf)
  let [n, N, den, k] ← (fields (p.getD 0 "")).mapM parseNat | throw (IO.userError "bad problem header")
  if den = 0 then throw (IO.userError "zero denominator")
  let H ← parseTerms n p 1 k
  if p.size ≠ k + 1 then throw (IO.userError "problem file has extra lines")
  let [d, e, s, m] := fields (c.getD 0 "") | throw (IO.userError "bad certificate header")
  let mut i := 1
  let mut sq := #[]
  for _ in [0:← parseNat s] do
    let [w, t] ← (fields (c.getD i "")).mapM parseNat | throw (IO.userError s!"bad square at line {i + 1}")
    sq := sq.push (w, ← parseTerms n c (i + 1) t)
    i := i + 1 + t
  let m ← parseNat m
  let X ← parseTerms n c i m
  if c.size ≠ i + m then throw (IO.userError "certificate file has extra lines")
  let C : Cert n := ⟨← parseNat d, ← parseInt e, sq.toList, X⟩
  let b := lowerBound H N C / den
  let scaled := (b * 10 ^ 12).floor
  IO.println s!"modes {n}  particles {N}  hamiltonian_terms {k}  squares {sq.size}"
  IO.println s!"claimed_before_remainder {((C.e : Rat) / (C.d + 1) / den * 10 ^ 12).floor}e-12"
  IO.println s!"lower_bound_exact {b}"
  IO.println s!"lower_bound {scaled}e-12"
  return 0
