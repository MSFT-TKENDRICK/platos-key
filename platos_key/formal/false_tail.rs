use vstd::prelude::*;
verus! {
// The optimal squared tail for diag(3,1) is 1, not 2.
proof fn false_tail()
    ensures 9*0*0 + 1*1 >= 2*1*1,
{}
}
