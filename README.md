# platos-key

## Cognitive-core experiment platform

[`experiment_platform/`](experiment_platform/README.md) is a separate Python package holding the durable control
plane of the cognitive-core experiment platform: strict canonical serialization, a content-addressed artifact
store, an append-only SQLite command ledger, a typed temporal hypergraph projection, engineering requirement
amendments, immutable scientific epochs, and the `cognitive-core` CLI. It is layer 1 of a stacked set of changes.

It supports exactly one trust profile: a single trusted local process with containment `none`. It is not a
sandbox. See [`experiment_platform/docs/l1-design.md`](experiment_platform/docs/l1-design.md) for formats,
invariants, interfaces and limitations.