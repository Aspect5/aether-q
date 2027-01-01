/-!
The checker. It uses core Lean only, so it compiles quickly. Its correctness is proved in
`CarSos.Algebra`, `CarSos.Bound` and `CarSos.Fock`.
-/

namespace CarSos

/-- `(true, i)` creates a particle in mode `i`; `(false, i)` removes one. -/
abbrev Op (n : Nat) := Bool × Fin n

/-- The adjoint of a single operator. -/
def dag {n : Nat} (x : Op n) : Op n := (!x.1, x.2)

abbrev Word (n : Nat) := List (Op n)
/-- A polynomial: integer coefficients times products of operators. -/
abbrev Poly (n : Nat) := List (Int × Word n)

/-! ### Computation -/

def key {n : Nat} (x : Op n) : Nat := if x.1 then x.2.val else n + x.2.val

def neg {n : Nat} (p : Poly n) : Poly n := p.map fun t => (-t.1, t.2)
def smul {n : Nat} (c : Int) (p : Poly n) : Poly n := p.map fun t => (c * t.1, t.2)

/-- Multiply a word by `x` from the left, moving `x` to its place. -/
def ins {n : Nat} (x : Op n) : Word n → Poly n
  | [] => [(1, [x])]
  | y :: w =>
    if key x < key y then [(1, x :: y :: w)]
    else if x = y then []
    else ((ins x w).map fun t => (-t.1, y :: t.2)) ++ (if y = dag x then [(1, w)] else [])

def insPoly {n : Nat} (x : Op n) (p : Poly n) : Poly n :=
  p.flatMap fun t => smul t.1 (ins x t.2)

/-- Normal order a word. -/
def normal {n : Nat} : Word n → Poly n
  | [] => [(1, [])]
  | x :: w => insPoly x (normal w)

def leWord {n : Nat} : Word n → Word n → Bool
  | [], _ => true
  | _ :: _, [] => false
  | x :: v, y :: w => if key x < key y then true else if key y < key x then false else leWord v w

/-- Add neighbouring terms with equal words and drop zeros. -/
def merge {n : Nat} (acc : Poly n) : Int → Word n → Poly n → Poly n
  | c, w, [] => if c = 0 then acc else (c, w) :: acc
  | c, w, (d, v) :: p =>
    if w = v then merge acc (c + d) w p
    else merge (if c = 0 then acc else (c, w) :: acc) d v p

def compact {n : Nat} (p : Poly n) : Poly n :=
  match p.mergeSort fun s t => leWord s.2 t.2 with
  | [] => []
  | (c, w) :: q => merge [] c w q

def mul {n : Nat} (p q : Poly n) : Poly n :=
  p.flatMap fun s => q.flatMap fun t => smul (s.1 * t.1) (normal (s.2 ++ t.2))

def dagP {n : Nat} (p : Poly n) : Poly n := p.map fun t => (t.1, (t.2.map dag).reverse)

/-- Sum of `f a` over a list, by halves so that equal terms merge early. -/
def sumMap {α : Type} {n : Nat} (f : α → Poly n) : Nat → List α → Poly n
  | 0, l => l.flatMap f
  | _ + 1, [] => []
  | _ + 1, [a] => compact (f a)
  | k + 1, a :: b :: l =>
    let h := (l.length + 2) / 2
    compact (sumMap f k ((a :: b :: l).take h) ++ sumMap f k ((a :: b :: l).drop h))

def norm1 {n : Nat} (p : Poly n) : Nat := p.foldl (fun s t => s + t.1.natAbs) 0

/-- Untrusted data: `(d + 1) H ≈ e + ∑ w O†O + (N̂ - N) X`. -/
structure Cert (n : Nat) where
  d : Nat
  e : Int
  squares : List (Nat × Poly n)
  mult : Poly n

/-- The particle-number operator. -/
def number (n : Nat) : Poly n := (List.finRange n).map fun i => (1, [(true, i), (false, i)])

def square {n : Nat} (s : Nat × Poly n) : Poly n := smul s.1 (compact (mul (dagP s.2) s.2))

/-- What the certificate fails to explain. -/
def remainder {n : Nat} (H : Poly n) (N : Nat) (C : Cert n) : Poly n :=
  compact (smul (C.d + 1) (sumMap (fun t => smul t.1 (normal t.2)) 64 H)
    ++ [(-C.e, [])]
    ++ neg (sumMap square 64 C.squares)
    ++ neg (mul (number n ++ [(-(N : Int), [])]) C.mult))

def lowerBound {n : Nat} (H : Poly n) (N : Nat) (C : Cert n) : Rat :=
  (C.e - norm1 (remainder H N C)) / (C.d + 1)

end CarSos
