use vstd::prelude::*;
verus! {
pub proof fn unconditional_binarity(x: int)
    ensures (if x > 0 { x } else { 0 }) <= 1,
{}
}
fn main() {}
