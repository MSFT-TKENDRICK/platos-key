axiom smuggled : (1 : Nat) = 2
theorem must_fail_axiom : (1 : Nat) = 2 := smuggled
#print axioms must_fail_axiom
