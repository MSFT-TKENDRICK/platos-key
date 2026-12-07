use vstd::prelude::*;
verus! {
// A rank-one line spanned by (p/q,r/q), for diag(3,1).
// Orthogonal residual squared, multiplied by q^2, is 9*r^2 + p^2.
proof fn rank_one_tail(p: int, r: int, q: int)
    requires q > 0, p*p + r*r == q*q,
    ensures 9*(r*r) + p*p >= q*q,
            r == 0 ==> 9*(r*r) + p*p == q*q,
{
    assert(r*r >= 0) by(nonlinear_arith);
}
}
