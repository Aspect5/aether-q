import Lean.Data.Json

open Lean

namespace VerifySdpCert

/-- Exact rational number represented as `num / den` with `den > 0` and `gcd(|num|, den) = 1`.
    All arithmetic is arbitrary-precision Lean `Int`/`Nat` — zero floating point. -/
structure ExactRat where
  num : Int
  den : Nat
  deriving Repr

instance : Inhabited ExactRat where
  default := { num := 0, den := 1 }

def ExactRat.normalize (n : Int) (d : Nat) : Except String ExactRat := do
  if d == 0 then
    throw "ExactRat: zero denominator"
  if n == 0 then
    return { num := 0, den := 1 }
  let g : Nat := Nat.gcd n.natAbs d
  let gInt : Int := Int.ofNat g
  return { num := n / gInt, den := d / g }

def ExactRat.ofInt (n : Int) : ExactRat :=
  { num := n, den := 1 }

def ExactRat.add (a b : ExactRat) : ExactRat :=
  let g := Nat.gcd a.den b.den
  let bScale := b.den / g
  let aScale := a.den / g
  let num := a.num * Int.ofNat bScale + b.num * Int.ofNat aScale
  let den := aScale * b.den
  if num == 0 then
    { num := 0, den := 1 }
  else
    let g2 := Nat.gcd num.natAbs den
    { num := num / Int.ofNat g2, den := den / g2 }

def ExactRat.sub (a b : ExactRat) : ExactRat :=
  ExactRat.add a { num := -b.num, den := b.den }

def ExactRat.mul (a b : ExactRat) : ExactRat :=
  if a.num == 0 || b.num == 0 then
    { num := 0, den := 1 }
  else
    let g1 := Nat.gcd a.num.natAbs b.den
    let g2 := Nat.gcd b.num.natAbs a.den
    let num := (a.num / Int.ofNat g1) * (b.num / Int.ofNat g2)
    let den := (a.den / g2) * (b.den / g1)
    { num := num, den := den }

def ExactRat.eq (a b : ExactRat) : Bool :=
  a.num * Int.ofNat b.den == b.num * Int.ofNat a.den

def ExactRat.isPos (a : ExactRat) : Bool :=
  a.num > 0 && a.den > 0

def ExactRat.toString (a : ExactRat) : String :=
  s!"{a.num} / {a.den}"

/-- Exact fixed-point decimal formatting using pure arbitrary-precision integer division.
    Produces `digits` digits after the decimal point (truncated toward zero, no Float). -/
def ExactRat.toDecimalTrunc (a : ExactRat) (digits : Nat := 12) : String :=
  let neg := a.num < 0
  let absNum := a.num.natAbs
  let intPart := absNum / a.den
  let rem0 := absNum % a.den
  let rec fracDigits (rem : Nat) (k : Nat) (acc : String) : String :=
    match k with
    | 0 => acc
    | k' + 1 =>
      let r10 := rem * 10
      let d := r10 / a.den
      let rem' := r10 % a.den
      fracDigits rem' k' (acc.push (Char.ofNat (48 + d)))
  let signStr := if neg && (intPart != 0 || rem0 != 0) then "-" else ""
  let frac := fracDigits rem0 digits ""
  s!"{signStr}{intPart}.{frac}"

def parseIntStr (s : String) (ctx : String) : Except String Int :=
  match s.toInt? with
  | some v => .ok v
  | none => .error s!"{ctx}: invalid decimal integer string '{s}'"

def getObjField (j : Json) (k : String) (ctx : String) : Except String Json :=
  match j.getObjVal? k with
  | .ok v => .ok v
  | .error e => .error s!"{ctx}: missing field '{k}' ({e})"

def getStrField (j : Json) (k : String) (ctx : String) : Except String String := do
  let v ← getObjField j k ctx
  match v.getStr? with
  | .ok s => .ok s
  | .error e => .error s!"{ctx}.{k}: expected string ({e})"

def getIntFromStrField (j : Json) (k : String) (ctx : String) : Except String Int := do
  let s ← getStrField j k ctx
  parseIntStr s s!"{ctx}.{k}"

def getNatField (j : Json) (k : String) (ctx : String) : Except String Nat := do
  let v ← getObjField j k ctx
  match v.getNat? with
  | .ok n => .ok n
  | .error e => .error s!"{ctx}.{k}: expected natural number ({e})"

def getBoolField (j : Json) (k : String) (ctx : String) : Except String Bool := do
  let v ← getObjField j k ctx
  match v.getBool? with
  | .ok b => .ok b
  | .error e => .error s!"{ctx}.{k}: expected bool ({e})"

def getArrField (j : Json) (k : String) (ctx : String) : Except String (Array Json) := do
  let v ← getObjField j k ctx
  match v.getArr? with
  | .ok a => .ok a
  | .error e => .error s!"{ctx}.{k}: expected array ({e})"

def parseRatPair (j : Json) (ctx : String) : Except String ExactRat := do
  let arr ← match j.getArr? with
    | .ok a => .ok a
    | .error e => .error s!"{ctx}: expected [num_str, den_str] array ({e})"
  if arr.size != 2 then
    throw s!"{ctx}: expected length 2 rational pair, got {arr.size}"
  let numStr ← match arr[0]!.getStr? with
    | .ok s => .ok s
    | .error e => .error s!"{ctx}[0]: expected numerator string ({e})"
  let denStr ← match arr[1]!.getStr? with
    | .ok s => .ok s
    | .error e => .error s!"{ctx}[1]: expected denominator string ({e})"
  let num ← parseIntStr numStr s!"{ctx}[0]"
  let denInt ← parseIntStr denStr s!"{ctx}[1]"
  if denInt <= 0 then
    throw s!"{ctx}: denominator must be strictly positive, got {denInt}"
  ExactRat.normalize num denInt.toNat

def parseRatField (j : Json) (k : String) (ctx : String) : Except String ExactRat := do
  let v ← getObjField j k ctx
  parseRatPair v s!"{ctx}.{k}"

def parseIntStrArray (arr : Array Json) (ctx : String) : Except String (Array Int) := do
  let mut out : Array Int := Array.mkEmpty arr.size
  for i in [0:arr.size] do
    let s ← match arr[i]!.getStr? with
      | .ok s => .ok s
      | .error e => .error s!"{ctx}[{i}]: expected integer string ({e})"
    let v ← parseIntStr s s!"{ctx}[{i}]"
    out := out.push v
  return out

def parseStrArray (arr : Array Json) (ctx : String) : Except String (Array String) := do
  let mut out : Array String := Array.mkEmpty arr.size
  for i in [0:arr.size] do
    let s ← match arr[i]!.getStr? with
      | .ok s => .ok s
      | .error e => .error s!"{ctx}[{i}]: expected string ({e})"
    out := out.push s
  return out

def parseNatArray (arr : Array Json) (ctx : String) : Except String (Array Nat) := do
  let mut out : Array Nat := Array.mkEmpty arr.size
  for i in [0:arr.size] do
    let n ← match arr[i]!.getNat? with
      | .ok n => .ok n
      | .error e => .error s!"{ctx}[{i}]: expected natural number ({e})"
    out := out.push n
  return out

def parseIntMatrix (j : Json) (expectedDim : Nat) (ctx : String) : Except String (Array (Array Int)) := do
  let rows ← match j.getArr? with
    | .ok a => .ok a
    | .error e => .error s!"{ctx}: expected 2D array ({e})"
  if rows.size != expectedDim then
    throw s!"{ctx}: expected {expectedDim} rows, got {rows.size}"
  let mut out : Array (Array Int) := Array.mkEmpty expectedDim
  for i in [0:expectedDim] do
    let rowArr ← match rows[i]!.getArr? with
      | .ok a => .ok a
      | .error e => .error s!"{ctx}[{i}]: expected row array ({e})"
    if rowArr.size != expectedDim then
      throw s!"{ctx}[{i}]: expected {expectedDim} cols, got {rowArr.size}"
    let parsed ← parseIntStrArray rowArr s!"{ctx}[{i}]"
    out := out.push parsed
  return out

def checkNatIndex (v : Int) (bound : Nat) (ctx : String) : Except String Nat := do
  if v < 0 then
    throw s!"{ctx}: negative index {v}"
  let n := v.toNat
  if n >= bound then
    throw s!"{ctx}: index {n} out of bounds [0, {bound})"
  return n

def intAbs (x : Int) : Int :=
  if x < 0 then -x else x

structure BlockVerifyResult where
  name : String
  dim : Nat
  method : String
  shiftInt : Int
  gershMinMargin : Int
  gershMinUnshifted : Int
  strictlyDD : Bool
  ldltChecked : Bool
  ldltMinD : Option ExactRat

/-- Verify symmetry of `Z2`, construct shifted matrix `M = Z2 + shift * I`, and verify
    the exact integer PSD witness (`cholesky_gershgorin_int` or `gershgorin_shift_int`)
    plus the exact rational `ldlt_exact_rat` witness when present. -/
def verifyBlockPsd
    (name : String)
    (dim : Nat)
    (z2 : Array (Array Int))
    (witness : Json)
    (checkLdlt : Bool) : Except String BlockVerifyResult := do
  let ctx := s!"block[{name}]"
  -- 1. Verify exact integer symmetry of Z2_int[k]
  for i in [0:dim] do
    for j in [i+1:dim] do
      let a := z2[i]![j]!
      let b := z2[j]![i]!
      if a != b then
        throw s!"{ctx}: Z2_int is not symmetric at ({i},{j}): {a} != {b}"

  let method ← getStrField witness "method" s!"{ctx}.witness"
  let wDim ← getNatField witness "dim" s!"{ctx}.witness"
  if wDim != dim then
    throw s!"{ctx}.witness.dim={wDim} != block_dim={dim}"
  let shiftInt ← getIntFromStrField witness "shift_int" s!"{ctx}.witness"
  if shiftInt < 0 then
    throw s!"{ctx}.witness.shift_int must be >= 0, got {shiftInt}"
  let claimedMargin ← getIntFromStrField witness "gershgorin_min_margin_int" s!"{ctx}.witness"
  let claimedUnshifted ← getIntFromStrField witness "gershgorin_min_unshifted_int" s!"{ctx}.witness"
  let claimedStrictDD ← getBoolField witness "verified_strictly_dd" s!"{ctx}.witness"

  -- Compute Gershgorin minimum of unshifted Z2
  let mut unshiftedMin : Int := 0
  let mut firstRow := true
  for i in [0:dim] do
    let diag := z2[i]![i]!
    let mut offSum : Int := 0
    for j in [0:dim] do
      if j != i then
        offSum := offSum + intAbs z2[i]![j]!
    let margin := diag - offSum
    if firstRow || margin < unshiftedMin then
      unshiftedMin := margin
      firstRow := false
  if unshiftedMin != claimedUnshifted then
    throw s!"{ctx}: computed unshifted Gershgorin min {unshiftedMin} != claimed {claimedUnshifted}"

  -- Shifted matrix M[i][j] = Z2[i][j] + shift * delta_{ij}
  let getM (i j : Nat) : Int :=
    z2[i]![j]! + (if i == j then shiftInt else 0)

  -- 2. Verify primary integer PSD witness (Cholesky + Gershgorin OR direct Gershgorin)
  let mut minMargin : Int := 0
  if method == "cholesky_gershgorin_int" then
    let lScale ← getIntFromStrField witness "L_scale" s!"{ctx}.witness"
    if lScale <= 0 then
      throw s!"{ctx}.witness.L_scale must be > 0, got {lScale}"
    let lJson ← getObjField witness "L_int" s!"{ctx}.witness"
    let lMat ← parseIntMatrix lJson dim s!"{ctx}.witness.L_int"
    -- Verify L_int is strictly lower-triangular
    for i in [0:dim] do
      for j in [i+1:dim] do
        if lMat[i]![j]! != 0 then
          throw s!"{ctx}.witness.L_int[{i}][{j}] = {lMat[i]![j]!} != 0 (not lower-triangular)"
    let s2 : Int := lScale * lScale
    let mut firstM := true
    for i in [0:dim] do
      let mut diag : Int := getM i i * s2
      for k in [0:i+1] do
        let lik := lMat[i]![k]!
        diag := diag - lik * lik
      let mut offSum : Int := 0
      for j in [0:dim] do
        if j != i then
          let mk := if i < j then i else j
          let mut rij : Int := getM i j * s2
          for k in [0:mk+1] do
            rij := rij - lMat[i]![k]! * lMat[j]![k]!
          offSum := offSum + intAbs rij
      let mRow := diag - offSum
      if firstM || mRow < minMargin then
        minMargin := mRow
        firstM := false
  else if method == "gershgorin_shift_int" then
    minMargin := unshiftedMin + shiftInt
  else
    throw s!"{ctx}: unsupported PSD witness method '{method}'"

  if minMargin != claimedMargin then
    throw s!"{ctx}: computed Gershgorin min margin {minMargin} != claimed {claimedMargin}"
  if minMargin < 0 then
    throw s!"{ctx}: PSD witness FAILED — negative Gershgorin min margin {minMargin}"
  if claimedStrictDD && minMargin <= 0 then
    throw s!"{ctx}: claimed verified_strictly_dd=true but min margin {minMargin} <= 0"

  -- 3. Verify optional exact rational LDL^T witness (M == L * diag(D) * L^T, D > 0)
  let mut ldltChecked := false
  let mut ldltMinD : Option ExactRat := none
  if checkLdlt then
    match witness.getObjVal? "ldlt_exact_rat" with
    | .error _ => pure ()
    | .ok ldltJson =>
      let claimedAllPos ← getBoolField ldltJson "all_D_positive" s!"{ctx}.ldlt"
      let dArr ← getArrField ldltJson "D" s!"{ctx}.ldlt"
      let lLowerArr ← getArrField ldltJson "L_lower" s!"{ctx}.ldlt"
      if dArr.size != dim then
        throw s!"{ctx}.ldlt.D length {dArr.size} != dim {dim}"
      if lLowerArr.size != dim then
        throw s!"{ctx}.ldlt.L_lower length {lLowerArr.size} != dim {dim}"
      let mut dVals : Array ExactRat := Array.mkEmpty dim
      let mut minD : Option ExactRat := none
      for i in [0:dim] do
        let di ← parseRatPair dArr[i]! s!"{ctx}.ldlt.D[{i}]"
        if !di.isPos then
          throw s!"{ctx}.ldlt.D[{i}] = {di.toString} is NOT strictly positive"
        dVals := dVals.push di
        match minD with
        | none => minD := some di
        | some cur =>
          if di.num * Int.ofNat cur.den < cur.num * Int.ofNat di.den then
            minD := some di
      if !claimedAllPos then
        throw s!"{ctx}.ldlt.all_D_positive is false"

      let mut lRows : Array (Array ExactRat) := Array.mkEmpty dim
      for i in [0:dim] do
        let rowJson ← match lLowerArr[i]!.getArr? with
          | .ok a => .ok a
          | .error e => .error s!"{ctx}.ldlt.L_lower[{i}]: expected array ({e})"
        if rowJson.size != i then
          throw s!"{ctx}.ldlt.L_lower[{i}] length {rowJson.size} != {i}"
        let mut row : Array ExactRat := Array.mkEmpty i
        for j in [0:i] do
          let lij ← parseRatPair rowJson[j]! s!"{ctx}.ldlt.L_lower[{i}][{j}]"
          row := row.push lij
        lRows := lRows.push row

      let getL (i j : Nat) : ExactRat :=
        if i == j then ExactRat.ofInt 1
        else lRows[i]![j]!

      for i in [0:dim] do
        for j in [i:dim] do
          let mut acc : ExactRat := ExactRat.ofInt 0
          for k in [0:i+1] do
            let lik := getL i k
            let ljk := getL j k
            let term := ExactRat.mul (ExactRat.mul lik dVals[k]!) ljk
            acc := ExactRat.add acc term
          let target := ExactRat.ofInt (getM i j)
          if !ExactRat.eq acc target then
            throw s!"{ctx}.ldlt reconstruction mismatch at ({i},{j}): got {acc.toString}, expected {target.toString}"
      ldltChecked := true
      ldltMinD := minD

  return {
    name := name
    dim := dim
    method := method
    shiftInt := shiftInt
    gershMinMargin := minMargin
    gershMinUnshifted := unshiftedMin
    strictlyDD := minMargin > 0
    ldltChecked := ldltChecked
    ldltMinD := ldltMinD
  }

/-! ### Physics binding

Everything below rebuilds the electronic problem from `n_orb`, `n_alpha`, `n_beta`, `spin_s` and the
Hamiltonian integrals in the file, using Jordan-Wigner operators on bitmask basis states, and checks
that `c`, `A`, `b`, every `F` block and every trace bound in the certificate describe that problem.
Mode `p` (alpha) is bit `p`; mode `p` (beta) is bit `m + p`. All arithmetic is exact `Int`. -/

/-- A ladder operator: `(isCreation, mode)`. A product lists its operators left to right. -/
abbrev Ops := List (Bool × Nat)

/-- Sparse integer combination of basis states. -/
abbrev SVec := Array (Nat × Int)

def popcount (s n : Nat) : Nat :=
  (List.range n).foldl (fun acc i => if s.testBit i then acc + 1 else acc) 0

/-- Apply a product of ladder operators to a basis state (rightmost operator first). -/
def applyOps (ops : Ops) (s0 : Nat) : Option (Nat × Int) :=
  ops.foldr (fun op acc =>
    match acc with
    | none => none
    | some (s, sg) =>
      let (cre, p) := op
      if s.testBit p == cre then none
      else
        let sg' := if popcount s p % 2 == 0 then sg else -sg
        some (s ^^^ (1 <<< p), sg')) (some (s0, 1))

structure Sector where
  m : Nat
  states : Array Nat
  /-- position of each basis state in `states`, or `states.size` when outside the sector -/
  pos : Array Nat

def Sector.build (m na nb : Nat) : Sector := Id.run do
  let full := 1 <<< (2 * m)
  let mut states : Array Nat := #[]
  for s in [0:full] do
    if popcount s m == na && popcount (s >>> m) m == nb then
      states := states.push s
  let mut pos := Array.replicate full states.size
  for i in [0:states.size] do
    pos := pos.set! states[i]! i
  return { m := m, states := states, pos := pos }

/-- Add `w * (O + O^T)`, restricted to the sector, to a dense row-major matrix. -/
def addSymOp (S : Sector) (M0 : Array Int) (w : Int) (ops : Ops) : Array Int := Id.run do
  let d := S.states.size
  let mut M := M0
  for j in [0:d] do
    match applyOps ops S.states[j]! with
    | none => pure ()
    | some (t, sg) =>
      let i := S.pos[t]!
      if i < d then
        M := M.modify (i * d + j) (· + w * sg)
        M := M.modify (j * d + i) (· + w * sg)
  return M

def pairsLt (m : Nat) : Array (Nat × Nat) := Id.run do
  let mut out := #[]
  for i in [0:m] do
    for j in [i+1:m] do
      out := out.push (i, j)
  return out

def pairsAll (m : Nat) : Array (Nat × Nat) := Id.run do
  let mut out := #[]
  for i in [0:m] do
    for j in [0:m] do
      out := out.push (i, j)
  return out

def packUpper (gens : Array Ops) (bra : Ops → Ops) : Array Ops := Id.run do
  let mut out := #[]
  for j in [0:gens.size] do
    for i in [0:j+1] do
      out := out.push (bra gens[i]! ++ gens[j]!)
  return out

def dagger (o : Ops) : Ops := (o.map (fun (c, p) => (!c, p))).reverse

/-- RDM coordinates in file order: d1a, d1b, d2aa, d2bb, d2ab, each packed upper column-major. -/
def coordinateOps (m : Nat) : Array Ops :=
  let d1 (o : Nat) := (Array.range m).map (fun k => [(false, o + k)])
  let d2 (o : Nat) := (pairsLt m).map (fun (k, l) => [(false, o + l), (false, o + k)])
  let ab := (pairsAll m).map (fun (k, l) => [(false, m + l), (false, k)])
  #[d1 0, d1 m, d2 0, d2 m, ab].foldl (fun acc g => acc ++ packUpper g dagger) #[]

/-- Block definitions. Block entry `(r,q)` is the sum over parts of `<O_r^dag O_q>`, so every block is
    PSD for every state by construction. -/
def blockGenerators (m : Nat) (name : String) : Option (Array (Array Ops)) :=
  let a := 0
  let b := m
  let single (cre : Bool) (o : Nat) := (Array.range m).map (fun k => [(cre, o + k)])
  let same (cre : Bool) (o : Nat) := (pairsLt m).map (fun (k, l) => [(cre, o + l), (cre, o + k)])
  let mixed (cre : Bool) := (pairsAll m).map (fun (k, l) => [(cre, m + l), (cre, k)])
  let ph (o1 o2 : Nat) := (pairsAll m).map (fun (k, l) => [(true, o2 + l), (false, o1 + k)])
  let anti (g : Array Ops) := some #[g, g.map dagger]
  let pairK (o1 o2 : Nat) : Array Ops := (pairsLt m).foldl (fun acc (i, j) =>
    acc ++ (Array.range m).map (fun k => [(true, o1 + i), (true, o1 + j), (false, o2 + k)])) #[]
  let ijk (o1 o2 : Nat) : Array Ops := (pairsAll m).foldl (fun acc (i, j) =>
    acc ++ (Array.range m).map (fun k => [(true, o1 + i), (true, o2 + j), (false, o2 + k)])) #[]
  match name with
  | "d1a" => some #[single false a]
  | "d1b" => some #[single false b]
  | "q1a" => some #[single true a]
  | "q1b" => some #[single true b]
  | "d2aa" => some #[same false a]
  | "d2bb" => some #[same false b]
  | "d2ab" => some #[mixed false]
  | "q2aa" => some #[same true a]
  | "q2bb" => some #[same true b]
  | "q2ab" => some #[mixed true]
  | "g2_ab" => some #[ph a b]
  | "g2_ba" => some #[ph b a]
  | "g2_spin" => some #[ph a a ++ ph b b]
  | "t2_aa_b" => anti (pairK a b)
  | "t2_bb_a" => anti (pairK b a)
  | "t2_spin_p" => anti (pairK a a ++ ijk a b)
  | "t2_spin_m" => anti (pairK b b ++ ijk b a)
  | _ => none

/-- Images `O_r |s>` for every generator `r` (outer) and sector state `s` (inner). -/
def images (S : Sector) (gens : Array Ops) : Array (Array SVec) :=
  gens.map (fun o => S.states.map (fun s => match applyOps o s with
    | none => #[]
    | some t => #[t]))

/-- Images of the combined generators `C_b = sum_r V[r][b] O_r`. -/
def combine (S : Sector) (img : Array (Array SVec)) (V : Array (Array Int)) (nc : Nat) :
    Array (Array SVec) :=
  (Array.range nc).map (fun b => (Array.range S.states.size).map (fun s => Id.run do
    let mut acc : SVec := #[]
    for r in [0:img.size] do
      let w : Int := V[r]![b]!
      if w != 0 then
        for (t, c) in img[r]![s]! do
          match acc.findIdx? (fun e => e.1 == t) with
          | some k => acc := acc.set! k (t, acc[k]!.2 + w * c)
          | none => acc := acc.push (t, w * c)
    return acc))

/-- For one generator, list `(sector index, coefficient)` under each target basis state. -/
def invert (m : Nat) (im : Array SVec) : Array SVec := Id.run do
  let mut out : Array SVec := Array.replicate (1 <<< (2 * m)) #[]
  for s in [0:im.size] do
    for (t, c) in im[s]! do
      out := out.modify t (·.push (s, c))
  return out

/-- Add `w * (G + G^T)` with `G[s',s] = <O_r s' | O_q s>` (`inv` describes `O_r`, `im` describes `O_q`). -/
def addGram (d : Nat) (M0 : Array Int) (w : Int) (inv : Array SVec) (im : Array SVec) : Array Int := Id.run do
  let mut M := M0
  for s in [0:d] do
    for (t, c) in im[s]! do
      for (s', c') in inv[t]! do
        M := M.modify (s' * d + s) (· + w * c * c')
        M := M.modify (s * d + s') (· + w * c * c')
  return M

/-- Largest Gershgorin row sum `M_ii + sum_j |M_ij|` of a dense row-major symmetric matrix. -/
def gershUpper (d : Nat) (M : Array Int) : Int := Id.run do
  let mut best : Int := 0
  for i in [0:d] do
    let mut row := M[i * d + i]!
    for j in [0:d] do
      if j != i then row := row + intAbs M[i * d + j]!
    if i == 0 || row > best then best := row
  return best

def isZeroMat (M : Array Int) : Bool := M.all (· == 0)

/-- `M` is a scalar multiple of `K`. -/
def isMultipleOf (M K : Array Int) : Bool :=
  match K.findIdx? (· != 0) with
  | none => isZeroMat M
  | some k => (Array.range M.size).all (fun i => M[i]! * K[k]! == K[i]! * M[k]!)

/-- Twice the total spin, read exactly from the JSON number `spin_s` (`null` means unrestricted). -/
def parseTwoS (root : Json) : Except String (Option Nat) := do
  let v ← getObjField root "spin_s" "root"
  match v with
  | .null => return none
  | .num n =>
    let den : Int := Int.ofNat (10 ^ n.exponent)
    let t := 2 * n.mantissa
    if t < 0 || t % den != 0 then throw "spin_s must be a non-negative half-integer"
    return some (t / den).toNat
  | _ => throw "spin_s must be a number or null"

def parseTuple (j : Json) (len : Nat) (ctx : String) : Except String (Array Int) := do
  match j.getArr? with
  | .ok a =>
    if a.size != len then throw s!"{ctx}: expected length {len}, got {a.size}"
    parseIntStrArray a ctx
  | .error e => throw s!"{ctx}: {e}"

/-- Check the certificate's problem data against first-principles operators. Returns a rational lower
    bound on the smallest eigenvalue of `H_stated - H_certificate` in the sector: the certificate's `c`
    may be a rounded version of the stated integrals, and this is the rigorous cost of that rounding. -/
def verifyPhysics (root : Json) (nRdm mHom : Nat) (probDen bDen tDen : Int)
    (blockNames : Array String) (blockDims : Array Nat) (traceBounds cInt bInt : Array Int) :
    Except String (ExactRat × String) := do
  let m ← getNatField root "n_orb" "root"
  let na ← getNatField root "n_alpha" "root"
  let nb ← getNatField root "n_beta" "root"
  if m == 0 || m > 6 then throw s!"physics: n_orb={m} outside the supported range 1..6"
  if na > m || nb > m then throw s!"physics: electron counts ({na},{nb}) exceed n_orb={m}"
  let twoS ← parseTwoS root
  let absSz := if na ≥ nb then na - nb else nb - na
  if let some ts := twoS then
    let top := Nat.min (na + nb) (2 * m - na - nb)
    if ts < absSz || ts > top || (ts + absSz) % 2 != 0 then
      throw s!"physics: spin sector 2S={ts} is empty for n_orb={m}, n_alpha={na}, n_beta={nb}"
  let S := Sector.build m na nb
  let d := S.states.size
  let zero : Array Int := Array.replicate (d * d) 0
  let coords := coordinateOps m
  if coords.size != nRdm then
    throw s!"physics: n_rdm_vars={nRdm}, expected {coords.size} for n_orb={m}"
  -- Every coordinate operator as a sparse list of (index, value) for X + X^T; the last one is 2*I.
  let sparse (M : Array Int) : SVec := Id.run do
    let mut out := #[]
    for i in [0:M.size] do
      if M[i]! != 0 then out := out.push (i, M[i]!)
    return out
  let X := (coords.map (fun o => sparse (addSymOp S zero 1 o))).push (sparse (addSymOp S zero 1 []))
  let addX (M0 : Array Int) (w : Int) (x : Nat) : Array Int :=
    X[x]!.foldl (fun M (i, v) => M.modify i (· + w * v)) M0

  -- 1. Objective: compare sum_x c_x X_x with the Hamiltonian built from the stated integrals.
  let ham ← getObjField root "hamiltonian" "root"
  let hDen ← getIntFromStrField ham "denominator" "hamiltonian"
  if hDen <= 0 then throw "hamiltonian.denominator must be > 0"
  let h1 ← parseIntStrArray (← getArrField ham "h1e_int" "hamiltonian") "hamiltonian.h1e_int"
  let g2 ← parseIntStrArray (← getArrField ham "g2e_chem_int" "hamiltonian") "hamiltonian.g2e_chem_int"
  if h1.size != m * m then throw s!"hamiltonian.h1e_int: expected {m * m} entries, got {h1.size}"
  if g2.size != m * m * m * m then throw s!"hamiltonian.g2e_chem_int: expected {m ^ 4} entries, got {g2.size}"
  let mut H := zero  -- accumulates 2 * hDen * (H + H^T)
  for p in [0:m] do
    for q in [0:m] do
      let v := h1[p * m + q]!
      if v != 0 then
        for o in [0, m] do
          H := addSymOp S H (2 * v) [(true, o + p), (false, o + q)]
      for r in [0:m] do
        for s in [0:m] do
          let w := g2[((p * m + q) * m + r) * m + s]!
          if w != 0 then
            for o1 in [0, m] do
              for o2 in [0, m] do
                H := addSymOp S H w [(true, o1 + p), (true, o2 + r), (false, o2 + s), (false, o1 + q)]
  let mut C := zero  -- accumulates probDen * (Hc + Hc^T)
  for x in [0:nRdm] do
    if cInt[x]! != 0 then C := addX C cInt[x]! x
  let mut diffMin : Int := 0
  for i in [0:d] do
    let mut row : Int := 0
    for j in [0:d] do
      let v := probDen * H[i * d + j]! - 2 * hDen * C[i * d + j]!
      row := if i == j then row + v else row - intAbs v
    if i == 0 || row < diffMin then diffMin := row
  let rounding ← ExactRat.normalize diffMin (4 * hDen * probDen).toNat
  if diffMin * 10000 < -(4 * hDen * probDen) then
    throw s!"physics: c_int is not a rounding of the stated Hamiltonian (difference {rounding.toDecimalTrunc 6} Ha)"

  -- 2. Linear constraints: each row must be an operator identity on the sector, or a multiple of
  --    S^2 - s(s+1), which vanishes on states of the stated spin.
  let mut K := zero  -- 4 * (S^2 - s(s+1)), doubled by symmetrisation
  if let some ts := twoS then
    for p in [0:m] do
      for q in [0:m] do
        K := addSymOp S K 4 [(true, m + p), (false, p), (true, q), (false, m + q)]
    let sz : Int := Int.ofNat na - Int.ofNat nb
    K := addSymOp S K (sz * (sz + 2) - Int.ofNat (ts * (ts + 2))) []
  let mut rows : Array (Array Int) := (Array.range mHom).map (fun r =>
    addSymOp S zero (-(probDen * bInt[r]!)) [])
  let aArr ← getArrField root "A_hom_triplets" "root"
  for i in [0:aArr.size] do
    let t ← parseTuple aArr[i]! 3 s!"A[{i}]"
    let r ← checkNatIndex t[0]! mHom s!"A[{i}][0]"
    let x ← checkNatIndex t[1]! (nRdm + 1) s!"A[{i}][1]"
    rows := rows.modify r (fun M => addX M (bDen * t[2]!) x)
  let mut spinRows : Nat := 0
  for r in [0:mHom] do
    if !isZeroMat rows[r]! then
      if twoS.isSome && isMultipleOf rows[r]! K then spinRows := spinRows + 1
      else throw s!"physics: constraint row {r} does not hold for the stated electron counts and spin"

  -- 3. Blocks: F(x) must equal the Gram matrix of the named generators, and its trace bound must hold.
  let fObj ← getObjField root "F_hom_unscaled_triplets" "root"
  for bi in [0:blockNames.size] do
    let name := blockNames[bi]!
    let dim := blockDims[bi]!
    let (parts, factor) ← (do
      match blockGenerators m name with
      | some gens => return (gens.map (images S), (1 : Int))
      | none =>
        let cut ← match (root.getObjVal? "cut_bases").bind (·.getObjVal? name) with
          | .ok j => .ok j
          | .error _ => .error s!"physics: block '{name}' is neither a known block nor listed in cut_bases"
        let src ← getStrField cut "source_block" s!"cut_bases.{name}"
        let gens ← match blockGenerators m src with
          | some g => .ok g
          | none => .error s!"physics: cut '{name}' has unknown source block '{src}'"
        let vRows ← getArrField cut "V_int" s!"cut_bases.{name}"
        let n := gens[0]!.size
        if vRows.size != n then throw s!"physics: cut '{name}' has {vRows.size} rows, expected {n}"
        let mut V : Array (Array Int) := #[]
        for i in [0:n] do
          V := V.push (← parseTuple vRows[i]! dim s!"cut_bases.{name}[{i}]")
        -- Tr(V^T T V) <= lambda_max(V^T V) * Tr(T), so the bound below uses the source block's trace.
        let mut gram : Array Int := Array.replicate (dim * dim) 0
        for i in [0:dim] do
          for j in [0:dim] do
            let mut v : Int := 0
            for r in [0:n] do v := v + V[r]![i]! * V[r]![j]!
            gram := gram.set! (i * dim + j) v
        let srcImg := gens.map (images S)
        let mut tr := zero
        for p in srcImg do
          for im in p do tr := addGram d tr 1 (invert m im) im
        let limit := gershUpper dim gram * gershUpper d tr
        if limit * tDen > 2 * traceBounds[bi]! then
          throw s!"physics: trace bound of cut '{name}' is too small"
        return (srcImg.map (fun p => combine S p V dim), 0) : Except String (Array (Array (Array SVec)) × Int))
    for p in parts do
      if p.size != dim then throw s!"physics: block '{name}' has dim {dim}, expected {p.size}"
    let inv := parts.map (fun p => p.map (invert m))
    if factor == 1 then
      let mut tr := zero  -- symmetrised, hence twice the trace operator
      for k in [0:parts.size] do
        for r in [0:dim] do tr := addGram d tr 1 inv[k]![r]! parts[k]![r]!
      if gershUpper d tr * tDen > 2 * traceBounds[bi]! then
        throw s!"physics: trace bound {traceBounds[bi]!}/{tDen} of block '{name}' is too small"
    let mut entries : Array (Array (Nat × Int)) := Array.replicate (dim * dim) #[]
    let fArr ← getArrField fObj name "F_hom_unscaled_triplets"
    for i in [0:fArr.size] do
      let t ← parseTuple fArr[i]! 4 s!"F[{name}][{i}]"
      let r ← checkNatIndex t[0]! dim s!"F[{name}][{i}][0]"
      let q ← checkNatIndex t[1]! dim s!"F[{name}][{i}][1]"
      let x ← checkNatIndex t[2]! (nRdm + 1) s!"F[{name}][{i}][2]"
      entries := entries.modify (r * dim + q) (·.push (x, t[3]!))
    for r in [0:dim] do
      for q in [r:dim] do
        let mut M := zero
        for k in [0:parts.size] do M := addGram d M (-1) inv[k]![r]! parts[k]![q]!
        for (x, v) in entries[r * dim + q]! do M := addX M v x
        if !isZeroMat M then
          throw s!"physics: block '{name}' entry ({r},{q}) is not the operator it claims to be"

  let spinTxt := match twoS with | some ts => s!"2S={ts}" | none => "any spin"
  return (rounding, s!"n_orb={m}, n_alpha={na}, n_beta={nb}, {spinTxt}, sector_dim={d}, spin_rows={spinRows}")

def verifyCertificateJson (root : Json) (checkLdlt : Bool := true) : Except String String := do
  -- 0. Schema & scalar dimensions
  let schemaVer ← getStrField root "schema_version" "root"
  if schemaVer != "aether_q.lean4_dual_cert.v2" then
    throw s!"Unsupported schema_version '{schemaVer}' (expected 'aether_q.lean4_dual_cert.v2')"

  let nRdmVars ← getNatField root "n_rdm_vars" "root"
  let nHomVars ← getNatField root "n_hom_vars" "root"
  let mHomEq ← getNatField root "m_hom_eq" "root"
  if nHomVars != nRdmVars + 1 then
    throw s!"Expected n_hom_vars ({nHomVars}) == n_rdm_vars + 1 ({nRdmVars + 1})"
  if mHomEq == 0 then
    throw "m_hom_eq must be >= 1 (to enforce homogeneous t = 1)"

  let scaling ← getObjField root "scaling" "root"
  let effScale ← getIntFromStrField scaling "effective_scale" "scaling"
  let probDen ← getIntFromStrField scaling "problem_denominator" "scaling"
  let bDen ← getIntFromStrField scaling "b_denominator" "scaling"
  let tDen ← getIntFromStrField scaling "trace_bound_denominator" "scaling"
  let totalZScale ← getIntFromStrField scaling "Z2_total_scale" "scaling"
  if effScale <= 0 then throw s!"scaling.effective_scale must be > 0, got {effScale}"
  if probDen <= 0 then throw s!"scaling.problem_denominator must be > 0, got {probDen}"
  if bDen <= 0 then throw s!"scaling.b_denominator must be > 0, got {bDen}"
  if tDen <= 0 then throw s!"scaling.trace_bound_denominator must be > 0, got {tDen}"
  if totalZScale != 2 * effScale * probDen then
    throw s!"scaling.Z2_total_scale ({totalZScale}) != 2 * effective_scale * problem_denominator ({2 * effScale * probDen})"

  let blockNames ← parseStrArray (← getArrField root "block_names" "root") "block_names"
  let blockDims ← parseNatArray (← getArrField root "block_dims" "root") "block_dims"
  let traceBounds ← parseIntStrArray (← getArrField root "trace_upper_bounds_int" "root") "trace_upper_bounds_int"
  if blockNames.size != blockDims.size || blockNames.size != traceBounds.size then
    throw s!"Block metadata length mismatch: names={blockNames.size}, dims={blockDims.size}, trace_bounds={traceBounds.size}"
  for i in [0:traceBounds.size] do
    if traceBounds[i]! < 0 then
      throw s!"trace_upper_bounds_int[{i}] ({blockNames[i]!}) must be >= 0, got {traceBounds[i]!}"

  let cInt ← parseIntStrArray (← getArrField root "c_int" "root") "c_int"
  let bInt ← parseIntStrArray (← getArrField root "b_int" "root") "b_int"
  let yInt ← parseIntStrArray (← getArrField root "y_int" "root") "y_int"
  if cInt.size != nHomVars then throw s!"c_int length {cInt.size} != n_hom_vars {nHomVars}"
  if bInt.size != mHomEq then throw s!"b_int length {bInt.size} != m_hom_eq {mHomEq}"
  if yInt.size != mHomEq then throw s!"y_int length {yInt.size} != m_hom_eq {mHomEq}"

  -- Homogeneous convention check: c[t] = 0 and b[t_row] = 1 * b_den
  if cInt[nRdmVars]! != 0 then
    throw s!"Homogeneous t-objective c_int[{nRdmVars}] = {cInt[nRdmVars]!} != 0"
  if bInt[mHomEq - 1]! != bDen then
    throw s!"Homogeneous t=1 RHS b_int[{mHomEq - 1}] = {bInt[mHomEq - 1]!} != b_denominator {bDen}"

  let aTripletsJson ← getArrField root "A_hom_triplets" "root"
  let fTripletsObj ← getObjField root "F_hom_unscaled_triplets" "root"
  let z2Obj ← getObjField root "Z2_int" "root"
  let witnessesObj ← getObjField root "psd_witnesses" "root"

  -- 1. Exact integer dual stationarity check:
  --    res = 2 * eff_scale * c_int - 2 * A_hom^T y_int - sum_k F_k_unscaled^*(Z2_int[k]) == 0
  let mut res : Array Int := Array.mkEmpty nHomVars
  for j in [0:nHomVars] do
    res := res.push (2 * effScale * cInt[j]!)

  let mut tRowCount : Nat := 0
  let mut tColCount : Nat := 0
  let mut tDiagVal : Int := 0
  for i in [0:aTripletsJson.size] do
    let tri ← match aTripletsJson[i]!.getArr? with
      | .ok a => .ok a
      | .error e => .error s!"A_hom_triplets[{i}]: expected triplet array ({e})"
    if tri.size != 3 then
      throw s!"A_hom_triplets[{i}]: expected length 3, got {tri.size}"
    let rStr ← match tri[0]!.getStr? with | .ok s => .ok s | .error e => .error s!"A[{i}][0]: {e}"
    let cStr ← match tri[1]!.getStr? with | .ok s => .ok s | .error e => .error s!"A[{i}][1]: {e}"
    let vStr ← match tri[2]!.getStr? with | .ok s => .ok s | .error e => .error s!"A[{i}][2]: {e}"
    let r ← checkNatIndex (← parseIntStr rStr s!"A[{i}][0]") mHomEq s!"A[{i}][0]"
    let c ← checkNatIndex (← parseIntStr cStr s!"A[{i}][1]") nHomVars s!"A[{i}][1]"
    let v ← parseIntStr vStr s!"A[{i}][2]"
    if r == mHomEq - 1 then tRowCount := tRowCount + 1
    if c == nRdmVars then tColCount := tColCount + 1
    if r == mHomEq - 1 && c == nRdmVars then tDiagVal := tDiagVal + v
    let cur := res[c]!
    res := res.set! c (cur - 2 * v * yInt[r]!)

  if tRowCount != 1 || tColCount != 1 || tDiagVal != probDen then
    throw s!"Homogeneous t=1 row/col malformed: tRowCount={tRowCount}, tColCount={tColCount}, tDiagVal={tDiagVal}, expected probDen={probDen}"

  -- Subtract sum_k F_k_unscaled^*(Z2_int[k]) and verify PSD witnesses for every block
  let mut totalShiftPenNum : Int := 0
  let mut blockResults : Array BlockVerifyResult := Array.mkEmpty blockNames.size
  let mut maxShiftInt : Int := 0

  for bi in [0:blockNames.size] do
    let bname := blockNames[bi]!
    let bdim := blockDims[bi]!
    let tBound := traceBounds[bi]!
    let z2Json ← getObjField z2Obj bname "Z2_int"
    let z2Mat ← parseIntMatrix z2Json bdim s!"Z2_int.{bname}"

    let fArr ← getArrField fTripletsObj bname "F_hom_unscaled_triplets"
    for ti in [0:fArr.size] do
      let tri ← match fArr[ti]!.getArr? with
        | .ok a => .ok a
        | .error e => .error s!"F[{bname}][{ti}]: expected 4-tuple array ({e})"
      if tri.size != 4 then
        throw s!"F[{bname}][{ti}]: expected length 4, got {tri.size}"
      let rStr ← match tri[0]!.getStr? with | .ok s => .ok s | .error e => .error s!"F[{bname}][{ti}][0]: {e}"
      let cStr ← match tri[1]!.getStr? with | .ok s => .ok s | .error e => .error s!"F[{bname}][{ti}][1]: {e}"
      let xStr ← match tri[2]!.getStr? with | .ok s => .ok s | .error e => .error s!"F[{bname}][{ti}][2]: {e}"
      let vStr ← match tri[3]!.getStr? with | .ok s => .ok s | .error e => .error s!"F[{bname}][{ti}][3]: {e}"
      let r ← checkNatIndex (← parseIntStr rStr s!"F[{bname}][{ti}][0]") bdim s!"F[{bname}][{ti}][0]"
      let c ← checkNatIndex (← parseIntStr cStr s!"F[{bname}][{ti}][1]") bdim s!"F[{bname}][{ti}][1]"
      if r > c then
        throw s!"F[{bname}][{ti}]: expected upper-triangular r <= c, got ({r},{c})"
      let xc ← checkNatIndex (← parseIntStr xStr s!"F[{bname}][{ti}][2]") nHomVars s!"F[{bname}][{ti}][2]"
      let v ← parseIntStr vStr s!"F[{bname}][{ti}][3]"
      let mult : Int := if r == c then 1 else 2
      let cur := res[xc]!
      res := res.set! xc (cur - mult * v * z2Mat[r]![c]!)

    let wJson ← getObjField witnessesObj bname "psd_witnesses"
    let bRes ← verifyBlockPsd bname bdim z2Mat wJson checkLdlt
    if bRes.shiftInt > maxShiftInt then
      maxShiftInt := bRes.shiftInt
    if bRes.shiftInt > 0 then
      totalShiftPenNum := totalShiftPenNum + bRes.shiftInt * tBound
    blockResults := blockResults.push bRes

  -- Check every single coordinate of res is EXACTLY 0 (including t coordinate nRdmVars)
  let mut maxRdmRes : Int := 0
  let mut nonzeroCoords : Nat := 0
  let mut firstBadMsg : String := ""
  for j in [0:nRdmVars] do
    let aj := intAbs res[j]!
    if aj > maxRdmRes then maxRdmRes := aj
    if aj != 0 then
      if nonzeroCoords == 0 then
        firstBadMsg := s!"res[{j}] = {res[j]!}"
      nonzeroCoords := nonzeroCoords + 1
  let tCoordRes := res[nRdmVars]!
  let maxAllRes := if intAbs tCoordRes > maxRdmRes then intAbs tCoordRes else maxRdmRes
  if maxAllRes != 0 then
    if tCoordRes != 0 && nonzeroCoords == 0 then
      throw s!"STATIONARITY FAILED on homogeneous t coordinate: res[{nRdmVars}] = {tCoordRes} != 0"
    else
      throw s!"STATIONARITY FAILED: {nonzeroCoords} nonzero RDM coords (first: {firstBadMsg}), t_coord res[{nRdmVars}] = {tCoordRes}, max|res| = {maxAllRes}"

  let claimedMaxRes ← getIntFromStrField root "max_int_stationarity_residual" "root"
  if claimedMaxRes != 0 then
    throw s!"JSON claims nonzero max_int_stationarity_residual = {claimedMaxRes}"

  -- 2. Exact rational lower bound check
  let eCoreRat ← parseRatField root "E_core_rat" "root"
  let eDualClaimed ← parseRatField root "E_dual_rat" "root"
  let shiftPenClaimed ← parseRatField root "shift_penalty_rat" "root"
  let eCertClaimed ← parseRatField root "E_certified_rat" "root"

  let mut bDotY : Int := 0
  for i in [0:mHomEq] do
    bDotY := bDotY + bInt[i]! * yInt[i]!

  let dualDen : Int := bDen * effScale
  let eDualTerm ← ExactRat.normalize bDotY dualDen.toNat
  let eDualComp := ExactRat.add eCoreRat eDualTerm

  let penDen : Int := totalZScale * tDen
  let shiftPenComp ← ExactRat.normalize totalShiftPenNum penDen.toNat
  let eCertComp := ExactRat.sub eDualComp shiftPenComp

  if !ExactRat.eq eDualComp eDualClaimed then
    throw s!"E_dual_rat MISMATCH: computed {eDualComp.toString} ({eDualComp.toDecimalTrunc 12}) != claimed {eDualClaimed.toString}"
  if !ExactRat.eq shiftPenComp shiftPenClaimed then
    throw s!"shift_penalty_rat MISMATCH: computed {shiftPenComp.toString} != claimed {shiftPenClaimed.toString}"
  if !ExactRat.eq eCertComp eCertClaimed then
    throw s!"E_certified_rat MISMATCH: computed {eCertComp.toString} ({eCertComp.toDecimalTrunc 12}) != claimed {eCertClaimed.toString}"

  -- 3. Bind the problem data to the stated Hamiltonian and electron sector
  let (rounding, sectorTxt) ← verifyPhysics root nRdmVars mHomEq probDen bDen tDen
    blockNames blockDims traceBounds cInt bInt
  let eStated := ExactRat.add eCertComp rounding

  let allStrictlyPsd := blockResults.all (fun b => b.shiftInt == 0 && b.strictlyDD)
  let claimedAllPsd ← getBoolField root "all_blocks_strictly_psd" "root"
  if claimedAllPsd && !allStrictlyPsd then
    throw "JSON claims all_blocks_strictly_psd=true, but verifier found shifted or non-strictly-DD block"

  let ldltCount := blockResults.foldl (fun acc b => if b.ldltChecked then acc + 1 else acc) 0
  let claimedAllLdlt ← getBoolField root "all_ldlt_verified" "root"
  if checkLdlt && claimedAllLdlt && ldltCount != blockResults.size then
    throw s!"JSON claims all_ldlt_verified=true, but only {ldltCount}/{blockResults.size} blocks had exact LDL^T witnesses"

  let mut lines : Array String := #[
    "=== Aether-Q Lean 4.37.1 Exact Integer SDP Dual Certificate Verifier ===",
    s!"schema_version:            {schemaVer}",
    s!"dims:                      n_rdm={nRdmVars}, n_hom={nHomVars}, m_hom={mHomEq}, n_blocks={blockNames.size}",
    s!"effective_scale:           {effScale}",
    s!"Z2_total_scale:            {totalZScale}",
    s!"max_rdm_stationarity_res:  {maxRdmRes}",
    s!"t_coord_stationarity_res:  {tCoordRes}",
    s!"max_all_stationarity_res:  {maxAllRes}",
    "stationarity_exact_zero:   true",
    s!"all_blocks_strictly_psd:   {allStrictlyPsd}",
    s!"max_shift_int:             {maxShiftInt}",
    s!"blocks_verified:           {blockResults.size}/{blockResults.size}",
    s!"ldlt_exact_rat_verified:   {ldltCount}/{blockResults.size}"
  ]
  for b in blockResults do
    let ldltTag := if b.ldltChecked then "ldlt=OK" else "ldlt=SKIP"
    lines := lines.push s!"  block {b.name} (d={b.dim}): method={b.method}, shift={b.shiftInt}, gersh_min_margin={b.gershMinMargin}, unshifted_min={b.gershMinUnshifted}, {ldltTag}"
  lines := lines.push s!"E_core_rat:                {eCoreRat.toString}"
  lines := lines.push s!"b_dot_y_int:               {bDotY}"
  lines := lines.push s!"E_dual_rat:                {eDualComp.toString}"
  lines := lines.push s!"shift_penalty_rat:         {shiftPenComp.toString}"
  lines := lines.push s!"E_certified_rat:           {eCertComp.toString}"
  lines := lines.push s!"E_certified_dec_12_trunc:  {eCertComp.toDecimalTrunc 12}"
  lines := lines.push s!"E_certified_dec_15_trunc:  {eCertComp.toDecimalTrunc 15}"
  lines := lines.push s!"physics_binding:           {sectorTxt}"
  lines := lines.push s!"rounding_correction:       {rounding.toDecimalTrunc 15}"
  lines := lines.push s!"E_bound_stated_H_rat:      {eStated.toString}"
  lines := lines.push s!"E_bound_stated_H_dec_12:   {eStated.toDecimalTrunc 12} (lower bound for the integrals in this file)"
  lines := lines.push "STATUS: VERIFIED (PASS)"
  return String.intercalate "\n" lines.toList

end VerifySdpCert

def main (args : List String) : IO UInt32 := do
  let (skipLdlt, posArgs) := args.foldl (fun (acc : Bool × List String) (a : String) =>
    let (sk, ps) := acc
    if a == "--skip-ldlt" then (true, ps) else (sk, ps ++ [a])) (false, ([] : List String))
  match posArgs with
  | [certPath] =>
    let raw ← IO.FS.readFile certPath
    match Lean.Json.parse raw with
    | .error err =>
      IO.eprintln s!"FAIL: JSON parse error in '{certPath}': {err}"
      return 1
    | .ok json =>
      match VerifySdpCert.verifyCertificateJson json (!skipLdlt) with
      | .ok report =>
        IO.println report
        return 0
      | .error err =>
        IO.eprintln s!"FAIL: Certificate verification rejected '{certPath}': {err}"
        return 1
  | _ =>
    IO.eprintln "Usage: lean --run VerifySdpCert.lean [--skip-ldlt] <lean_cert.json>"
    return 2
