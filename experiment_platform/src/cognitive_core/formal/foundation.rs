use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

pub open spec fn relu(x: int) -> int { if x > 0 { x } else { 0 } }

pub open spec fn ones(xs: Seq<bool>) -> int
    decreases xs.len(),
{
    if xs.len() == 0 { 0 } else {
        ones(xs.drop_last()) + if xs.last() { 1int } else { 0int }
    }
}

pub proof fn ones_bound(xs: Seq<bool>)
    ensures
        0 <= ones(xs) <= xs.len(),
        (ones(xs) == xs.len()) <==> (forall|i: int| 0 <= i < xs.len() ==> xs[i]),
        (ones(xs) == 0) <==> (forall|i: int| 0 <= i < xs.len() ==> !xs[i]),
    decreases xs.len(),
{
    if xs.len() > 0 {
        ones_bound(xs.drop_last());
        assert forall|i: int| 0 <= i < xs.len() implies
            xs[i] == if i == xs.len() - 1 { xs.last() } else { xs.drop_last()[i] } by {}
    }
}

pub proof fn lowered_gates(n: int, sum: int)
    requires 1 <= n <= 128, 0 <= sum <= n,
    ensures
        relu(sum + 1 - n) == if sum == n { 1int } else { 0int },
        relu(1 - relu(1 - sum)) == if sum > 0 { 1int } else { 0int },
        -255 <= sum + 1 - n <= 255,
        -255 <= 1 - sum <= 255,
{
}

pub proof fn indistinguishable<A, B>(
    encode: spec_fn(A) -> B, decode: spec_fn(B) -> A, x: A, y: A,
)
    requires x != y, encode(x) == encode(y),
    ensures decode(encode(x)) != x || decode(encode(y)) != y,
{
}

// Only messages recovered exactly are injective. No average-case or task claim is assumed.
pub proof fn recovery_count<A, B>(
    messages: Set<A>, codes: Set<B>, encode: spec_fn(A) -> B, decode: spec_fn(B) -> A,
)
    requires
        forall|x: A| messages.contains(x) ==> codes.contains(encode(x)),
    ensures
        messages.filter(|x: A| decode(encode(x)) == x).len() <= codes.len(),
{
    broadcast use group_set_properties;
    broadcast use Set::lemma_map_contains;
    let good = messages.filter(|x: A| decode(encode(x)) == x);
    assert(good.injective_on(encode)) by {
        assert forall|x: A, y: A| good.contains(x) && good.contains(y)
            && encode(x) == encode(y) implies x == y by {}
    }
    let image = good.map(encode);
    lemma_map_size(good, image, encode);
    assert(image.subset_of(codes)) by {
        assert forall|c: B| image.contains(c) implies codes.contains(c) by {
            let x = choose|x: A| good.contains(x) && encode(x) == c;
        }
    }
    lemma_len_subset(image, codes);
}

pub open spec fn power(x: int, t: nat) -> int
    decreases t,
{
    if t == 0 { 1 } else { x * power(x, (t - 1) as nat) }
}

pub proof fn power_positive(x: int, t: nat)
    requires x >= 1,
    ensures power(x, t) >= 1,
    decreases t,
{
    if t > 0 {
        power_positive(x, (t - 1) as nat);
        assert(x * power(x, (t - 1) as nat) >= 1) by(nonlinear_arith)
            requires x >= 1, power(x, (t - 1) as nat) >= 1;
    }
}

pub proof fn bits_strict(m: nat, n: nat)
    requires m < n,
    ensures power(2, m) < power(2, n),
    decreases n,
{
    let k = (n - 1) as nat;
    power_positive(2, k);
    if m < k { bits_strict(m, k); }
}

pub proof fn lossless_bits<A, B>(
    messages: Set<A>, codes: Set<B>, encode: spec_fn(A) -> B, decode: spec_fn(B) -> A,
    bits: nat, width: nat, bypass: nat, message_bits: nat,
)
    requires
        messages.len() == power(2, message_bits),
        codes.len() <= power(2, bits * width + bypass),
        forall|x: A| messages.contains(x) ==> codes.contains(encode(x)) && decode(encode(x)) == x,
    ensures message_bits <= bits * width + bypass,
{
    recovery_count(messages, codes, encode, decode);
    assert(messages.filter(|x: A| decode(encode(x)) == x) =~= messages);
    if message_bits > bits * width + bypass {
        bits_strict(bits * width + bypass, message_bits);
    }
}

// Errors are nonnegative integer units, L = p/d. d^t clears denominators exactly.
pub open spec fn envelope(p: int, d: int, delta: int, initial: int, t: nat) -> int
    decreases t,
{
    if t == 0 { initial } else {
        p * envelope(p, d, delta, initial, (t - 1) as nat) + delta * power(d, t)
    }
}

pub proof fn finite_horizon(e: Seq<int>, p: int, d: int, delta: int, t: nat)
    requires
        p >= 0, d >= 1, delta >= 0,
        t < e.len(),
        forall|i: int| 0 <= i < e.len() ==> e[i] >= 0,
        forall|i: int| 0 <= i < t ==> d * e[i + 1] <= p * #[trigger] e[i] + d * delta,
    ensures power(d, t) * e[t as int] <= envelope(p, d, delta, e[0], t),
    decreases t,
{
    if t > 0 {
        let k = (t - 1) as nat;
        finite_horizon(e, p, d, delta, k);
        power_positive(d, k);
        assert(power(d, t) * e[t as int] <= envelope(p, d, delta, e[0], t))
            by(nonlinear_arith)
            requires
                power(d, k) >= 1, p >= 0,
                power(d, k) * e[k as int] <= envelope(p, d, delta, e[0], k),
                d * e[t as int] <= p * e[k as int] + d * delta,
                power(d, t) == d * power(d, k),
                envelope(p, d, delta, e[0], t)
                    == p * envelope(p, d, delta, e[0], k) + delta * power(d, t);
    }
}

pub proof fn decision_margin(winner: int, rival: int, actual_winner: int, actual_rival: int, beta: int)
    requires
        beta >= 0, winner - rival > 2 * beta,
        winner - beta <= actual_winner <= winner + beta,
        rival - beta <= actual_rival <= rival + beta,
    ensures actual_winner > actual_rival,
{
}

// Orthogonal signed permutation in 2D, with a nonzero rational spread scale p/q.
// These are cleared-denominator pairings, not a finite nonlinear intervention theorem.
pub proof fn reorder(a: int, b: int, c: int, d: int)
    ensures (a * b) * (c * d) == (a * c) * (b * d),
{
    use vstd::arithmetic::mul::*;
    lemma_mul_is_associative(a, b, c * d);
    lemma_mul_is_associative(b, c, d);
    lemma_mul_is_commutative(b, c);
    lemma_mul_is_associative(c, b, d);
    lemma_mul_is_associative(a, c, b * d);
}

pub proof fn two_negatives(a: int, b: int)
    ensures (-a) * (-b) == a * b,
{
    assert((-a) * (-b) == a * b) by(nonlinear_arith);
}

pub proof fn dual_scale(h0: int, h1: int, v0: int, v1: int, p: int, q: int)
    requires p > 0, q > 0,
    ensures
        (-p * h1) * (-q * v1) + (p * h0) * (q * v0)
            == p * q * (h0 * v0 + h1 * v1),
{
    reorder(p, h0, q, v0);
    reorder(p, h1, q, v1);
    two_negatives(p * h1, q * v1);
    assert(-p * h1 == -(p * h1)) by(nonlinear_arith);
    assert(-q * v1 == -(q * v1)) by(nonlinear_arith);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(p * q, h0 * v0, h1 * v1);
}

}
fn main() {}
