"""Real multi-process races on the guarded lifecycle transition (Windows ``spawn`` compatible).

Each child opens its own ``ExperimentStore`` (its own SQLite connection). Coordination uses events and a
barrier, not sleeps, so the interesting interleavings are forced rather than hoped for.
"""

import multiprocessing
import queue

import pytest

import _race_workers as workers
from cognitive_core.store import ExperimentStore

COMPONENTS = ("spec", "oracle", "evaluator", "generator", "decision_rule")
STARTUP = 180


@pytest.fixture()
def allocated(tmp_path):
    """A store on disk with one run at version 2 (allocated), ready for its first attempt."""
    root = tmp_path / "store"
    with ExperimentStore.init(root) as store:
        comps = {name: store.artifacts.put_json({"component": name}, schema=f"demo.{name}/1") for name in COMPONENTS}
        epoch = store.plane.open_epoch("race", comps, authorized_by="tester", idempotency_key="e").subject.subject_id
        spec = store.artifacts.put_json({"candidate": 1}, schema="demo.candidate/1")
        run_id = store.plane.propose_run(spec, epoch, idempotency_key="p").run_id
        store.plane.allocate_run(run_id, expected_version=1, allocation={"slot": "local-0"}, idempotency_key="a")
    return str(root), run_id


@pytest.fixture()
def ctx():
    return multiprocessing.get_context("spawn")


def collect(results, count):
    return {name: (status, detail) for name, status, detail in (results.get(timeout=STARTUP) for _ in range(count))}


def finish(processes):
    for process in processes:
        process.join(timeout=STARTUP)
        if process.is_alive():
            process.terminate()
            process.join()
    assert all(p.exitcode == 0 for p in processes), [p.exitcode for p in processes]


def attempt_events(root, run_id):
    with ExperimentStore.open(root) as store:
        events = [e for e in store.ledger.stream_events(f"run/{run_id}") if e.kind == "AttemptStarted"]
        return events, store.plane.run(run_id), store.verify()


def test_second_process_blocks_on_the_writer_lock_then_loses_the_cas(allocated, ctx):
    root, run_id = allocated
    holding, release, ready, results = ctx.Event(), ctx.Event(), ctx.Event(), ctx.Queue()
    holder = ctx.Process(target=workers.hold_write_lock_then_commit, args=(root, "holder", run_id, 2, "holder-key", holding, release, results))
    contender = ctx.Process(target=workers.start_attempt, args=(root, "contender", run_id, 2, "contender-key", ready, results))
    holder.start()
    try:
        assert holding.wait(STARTUP), "holder never took the write lock"
        contender.start()
        assert ready.wait(STARTUP), "contender never opened the store"
        # The holder has appended but not committed. The contender's BEGIN IMMEDIATE must be waiting on the
        # lock, so nothing can have been reported yet by either process.
        with pytest.raises(queue.Empty):
            results.get(timeout=2.0)
        release.set()
        outcome = collect(results, 2)
    finally:
        release.set()
        finish([holder, contender])
    assert outcome["holder"][0] == "accepted"
    assert outcome["contender"][0] == "VersionConflict", outcome["contender"]
    events, run, report = attempt_events(root, run_id)
    assert len(events) == 1 and events[0].command_key == "holder-key"
    assert run.state == "running" and run.version == 3
    assert report.ok, report.to_dict()


@pytest.mark.parametrize("contenders", [4])
def test_simultaneous_processes_get_exactly_one_accepted_transition(allocated, ctx, contenders):
    root, run_id = allocated
    barrier, ready, results = ctx.Barrier(contenders), ctx.Event(), ctx.Queue()
    processes = [
        ctx.Process(target=workers.start_attempt, args=(root, f"p{i}", run_id, 2, f"key-{i}", ready, results, barrier))
        for i in range(contenders)
    ]
    for process in processes:
        process.start()
    try:
        outcome = collect(results, contenders)
    finally:
        finish(processes)
    accepted = [name for name, (status, _) in outcome.items() if status == "accepted"]
    rejected = {status for status, _ in outcome.values() if status != "accepted"}
    assert len(accepted) == 1, outcome
    assert rejected == {"VersionConflict"}, outcome
    events, run, report = attempt_events(root, run_id)
    assert len(events) == 1 and events[0].command_key == f"key-{accepted[0][1:]}"
    assert run.version == 3 and report.ok, report.to_dict()


def test_processes_retrying_with_the_same_idempotency_key_share_one_event(allocated, ctx):
    root, run_id = allocated
    contenders = 3
    barrier, ready, results = ctx.Barrier(contenders), ctx.Event(), ctx.Queue()
    processes = [ctx.Process(target=workers.start_attempt, args=(root, f"p{i}", run_id, 2, "same-key", ready, results, barrier)) for i in range(contenders)]
    for process in processes:
        process.start()
    try:
        outcome = collect(results, contenders)
    finally:
        finish(processes)
    assert {status for status, _ in outcome.values()} == {"accepted"}, outcome
    assert len({detail["event_id"] for _, detail in outcome.values()}) == 1
    assert sorted(detail["replayed"] for _, detail in outcome.values()) == [False, True, True]
    events, run, report = attempt_events(root, run_id)
    assert len(events) == 1 and run.version == 3 and report.ok


def test_a_writer_killed_mid_transaction_leaves_no_trace_and_does_not_wedge_the_store(allocated, ctx):
    root, run_id = allocated
    with ExperimentStore.open(root) as store:
        head = store.ledger.head()
    holding = ctx.Event()
    victim = ctx.Process(target=workers.hold_write_lock_until_killed, args=(root, run_id, 2, "doomed", holding))
    victim.start()
    try:
        assert holding.wait(STARTUP)
        victim.kill()
        victim.join(STARTUP)
    finally:
        if victim.is_alive():
            victim.kill()
            victim.join()
    with ExperimentStore.open(root) as store:
        assert store.ledger.head() == head
        assert store.plane.run(run_id).state == "allocated"
        assert store.verify().ok
        result = store.plane.start_attempt(run_id, expected_version=2, idempotency_key="after-crash")
        assert not result.replayed and store.plane.run(run_id).state == "running"
        assert store.verify().ok
