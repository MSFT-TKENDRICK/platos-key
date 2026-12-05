use vstd::prelude::*;
use vstd::set_lib::*;
mod foundation;

verus! {

pub type Edge = (int, int);
pub type Graph = Set<Edge>;
pub type Update = (bool, Edge);

pub open spec fn grid(a: Set<int>, b: Set<int>) -> Graph
    decreases a.len(),
{
    if a.is_empty() { Set::empty() } else {
        let x = a.choose();
        grid(a.remove(x), b).union(b.map(|y: int| (x, y)))
    }
}

pub proof fn grid_facts(a: Set<int>, b: Set<int>)
    ensures
        forall|e: Edge| #[trigger] grid(a, b).contains(e) <==> a.contains(e.0) && b.contains(e.1),
        grid(a, b).len() == a.len() * b.len(),
    decreases a.len(),
{
    broadcast use group_set_properties;
    broadcast use Set::lemma_map_contains;
    if !a.is_empty() {
        let x = a.choose();
        let rest = grid(a.remove(x), b);
        let row = b.map(|y: int| (x, y));
        grid_facts(a.remove(x), b);
        assert(b.injective_on(|y: int| (x, y)));
        lemma_map_size(b, row, |y: int| (x, y));
        assert forall|e: Edge| row.contains(e) <==> e.0 == x && b.contains(e.1) by {
            if row.contains(e) {
                let y = choose|y: int| b.contains(y) && (x, y) == e;
            }
        }
        assert(rest.disjoint(row));
        lemma_set_disjoint_lens(rest, row);
        assert(a.len() == a.remove(x).len() + 1);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
            b.len() as int, a.remove(x).len() as int, 1);
    }
}

pub open spec fn subsets(u: Graph) -> Set<Graph>
    decreases u.len(),
{
    if u.is_empty() { set![Set::empty()] } else {
        let e = u.choose();
        let smaller = subsets(u.remove(e));
        smaller.union(smaller.map(|g: Graph| g.insert(e)))
    }
}

pub proof fn subsets_facts(u: Graph)
    ensures
        forall|g: Graph| #[trigger] subsets(u).contains(g) <==> g.subset_of(u),
        subsets(u).len() == foundation::power(2, u.len()),
    decreases u.len(),
{
    broadcast use group_set_properties;
    broadcast use Set::lemma_map_contains;
    if u.is_empty() {
        assert forall|g: Graph| g.subset_of(u) implies g =~= Set::empty() by {}
    } else {
        let e = u.choose();
        let smaller = subsets(u.remove(e));
        let added = smaller.map(|g: Graph| g.insert(e));
        subsets_facts(u.remove(e));
        assert(smaller.injective_on(|g: Graph| g.insert(e))) by {
            assert forall|g: Graph, h: Graph| smaller.contains(g) && smaller.contains(h)
                && g.insert(e) == h.insert(e) implies g == h by {
                assert(g =~= g.insert(e).remove(e));
                assert(h =~= h.insert(e).remove(e));
            }
        }
        lemma_map_size(smaller, added, |g: Graph| g.insert(e));
        assert forall|g: Graph| added.contains(g) <==> g.subset_of(u) && g.contains(e) by {
            if added.contains(g) {
                let h = choose|h: Graph| smaller.contains(h) && h.insert(e) == g;
            } else if g.subset_of(u) && g.contains(e) {
                assert(g.remove(e).subset_of(u.remove(e)));
                assert(g.remove(e).insert(e) =~= g);
                assert(smaller.contains(g.remove(e)));
            }
        }
        assert(smaller.disjoint(added));
        lemma_set_disjoint_lens(smaller, added);
        assert(u.remove(e).len() == u.len() - 1);
    }
}

pub open spec fn updates(edges: Graph, add: bool) -> Seq<Update>
    decreases edges.len(),
{
    if edges.is_empty() { seq![] } else {
        let e = edges.choose();
        updates(edges.remove(e), add).push((add, e))
    }
}

pub open spec fn apply(g: Graph, es: Seq<Update>) -> Graph
    decreases es.len(),
{
    if es.len() == 0 { g } else {
        let previous = apply(g, es.drop_last());
        if es.last().0 { previous.insert(es.last().1) } else { previous.remove(es.last().1) }
    }
}

pub open spec fn valid_updates(u: Graph, es: Seq<Update>) -> bool {
    forall|i: int| 0 <= i < es.len() ==> u.contains((#[trigger] es[i]).1)
}

pub proof fn apply_push(g: Graph, es: Seq<Update>, step: Update)
    ensures apply(g, es.push(step)) ==
        if step.0 { apply(g, es).insert(step.1) } else { apply(g, es).remove(step.1) },
{
    assert(es.push(step).drop_last() =~= es);
}

pub proof fn update_effect(g: Graph, edges: Graph, u: Graph, add: bool)
    requires edges.subset_of(u),
    ensures
        apply(g, updates(edges, add)) == if add { g.union(edges) } else { g.difference(edges) },
        valid_updates(u, updates(edges, add)),
    decreases edges.len(),
{
    broadcast use group_set_properties;
    if !edges.is_empty() {
        let e = edges.choose();
        update_effect(g, edges.remove(e), u, add);
        apply_push(g, updates(edges.remove(e), add), (add, e));
        assert(edges.remove(e).insert(e) =~= edges);
        assert(valid_updates(u, updates(edges, add)));
        if add {
            assert(g.union(edges.remove(e)).insert(e) =~= g.union(edges));
        } else {
            assert(g.difference(edges.remove(e)).remove(e) =~= g.difference(edges));
        }
    } else {
        assert(g.union(edges) =~= g);
        assert(g.difference(edges) =~= g);
    }
}

pub open spec fn two_hop(g: Graph, q: Edge) -> bool {
    exists|m: int| g.contains((q.0, m)) && g.contains((m, q.1))
}

// The complete continuation depends on the differing edge, never on its presence.
pub open spec fn probe(v: Set<int>, e: Edge) -> (Seq<Update>, Edge) {
    let clear = updates(grid(v, v).remove(e), false);
    if e.0 != e.1 {
        (clear.push((true, (e.1, e.0))), (e.0, e.0))
    } else if !v.remove(e.0).is_empty() {
        let t = v.remove(e.0).choose();
        (clear.push((true, (e.0, t))), (e.0, t))
    } else {
        (clear, e)
    }
}

pub proof fn probe_reveals(v: Set<int>, g: Graph, e: Edge)
    requires g.subset_of(grid(v, v)), grid(v, v).contains(e),
    ensures
        valid_updates(grid(v, v), probe(v, e).0),
        grid(v, v).contains(probe(v, e).1),
        two_hop(apply(g, probe(v, e).0), probe(v, e).1) == g.contains(e),
{
    broadcast use group_set_properties;
    grid_facts(v, v);
    let u = grid(v, v);
    let clear = updates(u.remove(e), false);
    update_effect(g, u.remove(e), u, false);
    let selected = if g.contains(e) { set![e] } else { Set::empty() };
    assert(g.difference(u.remove(e)) =~= selected);
    let after = apply(g, probe(v, e).0);
    let q = probe(v, e).1;
    if e.0 != e.1 {
        apply_push(g, clear, (true, (e.1, e.0)));
        assert(after =~= selected.insert((e.1, e.0)));
        if g.contains(e) {
            assert(after.contains((q.0, e.1)) && after.contains((e.1, q.1)));
        }
    } else if !v.remove(e.0).is_empty() {
        let t = v.remove(e.0).choose();
        apply_push(g, clear, (true, (e.0, t)));
        assert(t != e.0);
        assert(after =~= selected.insert((e.0, t)));
        if g.contains(e) {
            assert(after.contains((q.0, e.0)) && after.contains((e.0, q.1)));
        }
    } else {
        assert(after =~= selected);
        if g.contains(e) {
            assert(after.contains((q.0, e.0)) && after.contains((e.0, q.1)));
        }
    }
    assert forall|m: int| after.contains((q.0, m)) && after.contains((m, q.1))
        implies g.contains(e) by {}
}

pub proof fn every_relation_reachable(v: Set<int>, g: Graph)
    requires g.subset_of(grid(v, v)),
    ensures
        valid_updates(grid(v, v), updates(g, true)),
        apply(Set::empty(), updates(g, true)) == g,
{
    update_effect(Set::empty(), g, grid(v, v), true);
    assert(Set::<Edge>::empty().union(g) =~= g);
}

pub open spec fn exact<S>(
    v: Set<int>, encode: spec_fn(Graph) -> S, observe: spec_fn(S, Seq<Update>, Edge) -> bool,
) -> bool {
    forall|g: Graph, es: Seq<Update>, q: Edge|
        g.subset_of(grid(v, v)) && valid_updates(grid(v, v), es) && grid(v, v).contains(q)
        ==> #[trigger] observe(encode(g), es, q) == two_hop(apply(g, es), q)
}

pub proof fn distinguishable_states<S>(
    v: Set<int>, encode: spec_fn(Graph) -> S, observe: spec_fn(S, Seq<Update>, Edge) -> bool,
)
    requires exact(v, encode, observe),
    ensures subsets(grid(v, v)).injective_on(encode),
{
    broadcast use group_set_properties;
    subsets_facts(grid(v, v));
    assert forall|g: Graph, h: Graph|
        subsets(grid(v, v)).contains(g) && subsets(grid(v, v)).contains(h)
        && encode(g) == encode(h) implies g == h by {
        if g != h {
            assert(g.subset_of(grid(v, v)));
            assert(h.subset_of(grid(v, v)));
            assert(exists|e: Edge| g.contains(e) != h.contains(e)) by {
                if forall|e: Edge| g.contains(e) == h.contains(e) {
                    assert(g =~= h);
                }
            }
            let e = choose|e: Edge| g.contains(e) != h.contains(e);
            assert(grid(v, v).contains(e));
            probe_reveals(v, g, e);
            probe_reveals(v, h, e);
            let es = probe(v, e).0;
            let q = probe(v, e).1;
            assert(observe(encode(g), es, q) == two_hop(apply(g, es), q));
            assert(observe(encode(h), es, q) == two_hop(apply(h, es), q));
        }
    }
}

pub proof fn relation_state_bits<S>(
    v: Set<int>, states: Set<S>, encode: spec_fn(Graph) -> S,
    observe: spec_fn(S, Seq<Update>, Edge) -> bool, bits: nat,
)
    requires
        exact(v, encode, observe),
        forall|g: Graph| g.subset_of(grid(v, v)) ==> states.contains(encode(g)),
        states.len() <= foundation::power(2, bits),
    ensures
        states.len() >= foundation::power(2, v.len() * v.len()),
        bits >= v.len() * v.len(),
{
    grid_facts(v, v);
    subsets_facts(grid(v, v));
    distinguishable_states(v, encode, observe);
    let graphs = subsets(grid(v, v));
    let image = graphs.map(encode);
    lemma_map_size(graphs, image, encode);
    broadcast use Set::lemma_map_contains;
    assert(image.subset_of(states)) by {
        assert forall|s: S| image.contains(s) implies states.contains(s) by {
            let g = choose|g: Graph| graphs.contains(g) && encode(g) == s;
        }
    }
    lemma_len_subset(image, states);
    if bits < v.len() * v.len() {
        foundation::bits_strict(bits, v.len() * v.len());
    }
}

pub open spec fn execute<S>(s: S, step: spec_fn(S, Update) -> S, es: Seq<Update>) -> S
    decreases es.len(),
{
    if es.len() == 0 { s } else { step(execute(s, step, es.drop_last()), es.last()) }
}

pub proof fn append_runs<S>(
    g: Graph, s: S, step: spec_fn(S, Update) -> S, a: Seq<Update>, b: Seq<Update>,
)
    ensures
        apply(g, a + b) == apply(apply(g, a), b),
        execute(s, step, a + b) == execute(execute(s, step, a), step, b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        append_runs(g, s, step, a, b.drop_last());
    }
}

// Exactness is the complete stream contract from reset, not a bit-recovery premise.
// S includes every mutable information path; step/read are fixed deterministic functions.
pub proof fn exact_stream_state_bits<S>(
    v: Set<int>, states: Set<S>, initial: S, step: spec_fn(S, Update) -> S,
    read: spec_fn(S, Edge) -> bool, bits: nat,
)
    requires
        states.len() <= foundation::power(2, bits),
        forall|es: Seq<Update>| valid_updates(grid(v, v), es)
            ==> states.contains(#[trigger] execute(initial, step, es)),
        forall|es: Seq<Update>, q: Edge| valid_updates(grid(v, v), es) && grid(v, v).contains(q)
            ==> #[trigger] read(execute(initial, step, es), q) == two_hop(apply(Set::empty(), es), q),
    ensures bits >= v.len() * v.len(),
{
    let encode = |g: Graph| execute(initial, step, updates(g, true));
    let observe = |s: S, es: Seq<Update>, q: Edge| read(execute(s, step, es), q);
    assert forall|g: Graph| g.subset_of(grid(v, v)) implies states.contains(encode(g)) by {
        every_relation_reachable(v, g);
    }
    assert(exact(v, encode, observe)) by {
        assert forall|g: Graph, es: Seq<Update>, q: Edge|
            g.subset_of(grid(v, v)) && valid_updates(grid(v, v), es) && grid(v, v).contains(q)
            implies observe(encode(g), es, q) == two_hop(apply(g, es), q) by {
            every_relation_reachable(v, g);
            let prefix = updates(g, true);
            assert(valid_updates(grid(v, v), prefix + es));
            append_runs(Set::empty(), initial, step, prefix, es);
            assert(read(execute(initial, step, prefix + es), q)
                == two_hop(apply(Set::empty(), prefix + es), q));
        }
    }
    relation_state_bits(v, states, encode, observe, bits);
}

}
fn main() {}
