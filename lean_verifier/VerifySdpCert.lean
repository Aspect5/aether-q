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

def verifyCertificateJson (root : Json) (checkLdlt : Bool := true) : Except String String := do
  -- 0. Schema & scalar dimensions
  let schemaVer ← getStrField root "schema_version" "root"
  if schemaVer != "aether_q.lean4_dual_cert.v1" then
    throw s!"Unsupported schema_version '{schemaVer}' (expected 'aether_q.lean4_dual_cert.v1')"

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
