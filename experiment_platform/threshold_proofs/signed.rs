use vstd::prelude::*;

verus! {
pub open spec fn affine(weights: Seq<int>, inputs: Seq<bool>, bias: int) -> int
    decreases weights.len(),
{
    if weights.len() == 0 { bias } else {
        affine(weights.drop_last(), inputs.drop_last(), bias)
            + if inputs.last() { weights.last() } else { 0int }
    }
}

pub open spec fn relu(x: int) -> int { if x > 0 { x } else { 0 } }

pub proof fn signed_row(weights: Seq<int>, inputs: Seq<bool>, bias: int)
    requires weights.len() == inputs.len(),
    ensures
        (relu(affine(weights, inputs, bias)) == 0 || relu(affine(weights, inputs, bias)) == 1)
            <==> affine(weights, inputs, bias) <= 1,
        affine(weights, inputs, bias) <= 1 ==> relu(affine(weights, inputs, bias))
            == (if affine(weights, inputs, bias) >= 1 { 1int } else { 0int }),
{}
}
fn main() {}
