"""Knowledge layer: machine-checked theorems, measured geometry and hypotheses as one queryable hypergraph.

* ``manifold``  - rotation-invariant geometry of representation charts (numeric side).
* ``geometry``  - reproducible snapshot of the measured drift geometry, with extrapolation error bars.
* ``lean_axioms`` - audit of the Lean proofs (axioms, coverage, source pins).
* ``corpus``    - theorems as Horn hyperedges, propositions, hypotheses and measurements.
* ``logic``     - forward closure with proof trees; INCONSISTENT / DEAD / REFUTED / SUPPORTED / POSSIBLE / ARGUED /
  KILLABLE_BY / OPEN verdicts (informal steps argue but never prune).
* ``graph_build`` - the hypergraph (logic layer + manifold layer) and its ExperimentStore ingest / round-trip.
* ``export``    - HIF JSON, N-Triples and a JSONL registry for GraphRAG / kgRAG and MSP pipelines.
* ``retrieve``  - BM25 seeding plus role-aware hyperedge expansion into a cited context pack.
* ``cli``       - ``cognitive-core-knowledge``: build, verdicts, query, check, preflight, suggest, export, verify,
  snapshot, audit-lean.
"""
