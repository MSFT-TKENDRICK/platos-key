"""Thin CLI bindings; do not load NumPy for unrelated control-plane commands."""


def add_commands(top, ref_arg, json_arg):
    group = top.group("core", "compile, load and evaluate saved numeric circuits")

    def compile_core(args, store):
        from .ir import binding_ir
        from .package import build
        from .schema import CONFIG
        return build(store, binding_ir(), CONFIG, key=args.key)

    group.leaf("compile", compile_core, "compile the known eight-entity program to a durable package", write=True)

    def stream(args, store):
        from ..errors import InvalidPayload
        from .package import open_core
        episode = open_core(store, args.package, args.engine)
        if type(args.events) is not list or not all(type(row) is dict for row in args.events):
            raise InvalidPayload("expected an array of named event records (one episode)")
        return [episode.step(row) for row in args.events]

    p = group.leaf("stream", stream, "load certified weights, start empty and scan one episode")
    p.add_argument("--package", required=True, type=ref_arg)
    p.add_argument("--events", required=True, type=json_arg, metavar="JSON|@FILE")
    p.add_argument("--engine", choices=("scalar", "vector"), default="vector")

    def evaluate(args, store):
        from .package import measure
        ref = measure(store, args.package, partition=args.partition, key=args.key)
        doc = store.artifacts.read_json(ref)
        return {"receipt": ref.to_dict(), **{k: doc[k] for k in ("pass", "correct", "total", "cost", "run_id")}}

    p = group.leaf("evaluate", evaluate, "score the actual package; confirmation spends the single L2 look", write=True)
    p.add_argument("--package", required=True, type=ref_arg)
    p.add_argument("partition", choices=("development", "confirmation"))
