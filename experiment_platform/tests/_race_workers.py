"""Child-process entry points for the multi-process race tests.

Kept in an importable module (not a test file) so ``multiprocessing`` can use the ``spawn`` start
method, which is the only one available on Windows and the default on macOS.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from cognitive_core.store import ExperimentStore


def _report(results: Any, name: str, status: str, detail: Any) -> None:
    results.put((name, status, detail))


def hold_write_lock_then_commit(root: str, name: str, run_id: str, expected_version: int, key: str, holding: Any, release: Any, results: Any) -> None:
    """Take the single writer lock with a real transaction, apply a guarded transition, then wait.

    ``holding`` is set once the transition is appended but NOT committed; the transaction commits only
    after ``release`` is set, so the parent decides exactly when a contender may proceed.
    """
    with ExperimentStore.open(root) as store:
        try:
            with store.ledger.transact() as txn:
                txn.append("AttemptStarted", {"run_id": run_id, "expected_version": expected_version, "retry_reason": None}, command_key=key)
                holding.set()
                if not release.wait(120):
                    raise TimeoutError("release was never signalled")
            _report(results, name, "accepted", os.getpid())
        except Exception as exc:  # noqa: BLE001 - reported to the parent verbatim
            _report(results, name, type(exc).__name__, str(exc))


def hold_write_lock_until_killed(root: str, run_id: str, expected_version: int, key: str, holding: Any) -> None:
    with ExperimentStore.open(root) as store:
        with store.ledger.transact() as txn:
            txn.append("AttemptStarted", {"run_id": run_id, "expected_version": expected_version, "retry_reason": None}, command_key=key)
            holding.set()
            threading.Event().wait()


def start_attempt(root: str, name: str, run_id: str, expected_version: int, key: str, ready: Any, results: Any, barrier: Any = None) -> None:
    """Open the store, announce readiness, optionally meet at a barrier, then issue the guarded command."""
    with ExperimentStore.open(root) as store:
        ready.set()
        if barrier is not None:
            barrier.wait(120)
        try:
            result = store.plane.start_attempt(run_id, expected_version=expected_version, idempotency_key=key)
            _report(results, name, "accepted", {"event_id": result.event.event_id, "seq": result.event.seq, "replayed": result.replayed})
        except Exception as exc:  # noqa: BLE001 - reported to the parent verbatim
            _report(results, name, type(exc).__name__, str(exc))
