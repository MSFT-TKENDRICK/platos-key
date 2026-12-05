"""External psutil supervision. Reservations are not measurements."""

import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .. import canonical


def environment():
    return {"os": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
            "python": platform.python_version(), "psutil": psutil.__version__,
            "executable_sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            "rss": "sampled process working set; not total machine memory",
            "cpu": "external psutil observed process-tree user+system, microseconds; includes Windows venv launcher child"}


def process_identity(pid=None):
    process = psutil.Process(pid or os.getpid())
    return {"pid": process.pid, "created_us": int(process.create_time()*1_000_000)}


def alive(identity):
    if identity is None:
        return False
    if any(alive(child) for child in identity.get("descendants", [])):
        return True
    if identity.get("ready_driver") is not None and alive(identity["ready_driver"]):
        return True
    try:
        process = psutil.Process(identity["pid"])
        return (int(process.create_time()*1_000_000) == identity["created_us"]
                and process.is_running() and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def supervise(request, directory, *, cpu_limit_us, wall_limit_us, on_spawn=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    request_path, result_path = directory / "request.json", directory / "result.json"
    request_path.write_bytes(canonical.encode(request))
    command = [sys.executable, "-m", "cognitive_core.campaign.worker", str(request_path), str(result_path)]
    started = time.monotonic_ns()
    env = {k: v for k, v in os.environ.items() if k != "COGNITIVE_CORE_STORE"}
    cpu, rss, final_sample, result, outcome = None, None, False, None, "failed"
    seen, vanished = {}, False
    with (directory / "stdout.txt").open("wb") as stdout, (directory / "stderr.txt").open("wb") as stderr:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env)
        try:
            observed = psutil.Process(process.pid)
            identity = process_identity(process.pid)
            previous_tree = None

            def sample():
                nonlocal cpu, rss, vanished, identity, previous_tree
                live_rss, current = 0, set()
                processes = [observed, *observed.children(recursive=True)]
                for child in processes:
                    info = process_identity(child.pid)
                    key = (info["pid"], info["created_us"])
                    current.add(key)
                    times = child.cpu_times()
                    seen[key] = max(seen.get(key, 0), int((times.user + times.system)*1_000_000))
                    live_rss += child.memory_info().rss
                vanished |= bool(set(seen) - current)
                cpu = sum(seen.values())
                rss = max(rss or 0, live_rss)
                descendants = [{"pid": pid, "created_us": created} for pid, created in sorted(seen) if pid != process.pid]
                identity = {**identity, "descendants": descendants}
                ready = request_path.with_suffix(".ready.json")
                if ready.exists():
                    try:
                        driver = canonical.decode_canonical(ready.read_bytes())
                    except PermissionError:
                        driver = None
                    if driver is not None and driver["pid"] in {pid for pid, _ in current}:
                        identity["ready_driver"] = process_identity(driver["pid"])
                if on_spawn and identity != previous_tree:
                    on_spawn(identity)
                    previous_tree = identity

            def kill_tree():
                # Windows venv executables are launchers. Killing only that PID misses real work.
                for child in reversed(observed.children(recursive=True)):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                if process.poll() is None:
                    process.kill()

            while True:
                running = process.poll() is None
                try:
                    sample()
                except psutil.NoSuchProcess:
                    running = False
                elapsed = (time.monotonic_ns()-started)//1000
                if elapsed >= wall_limit_us or (cpu is not None and cpu >= cpu_limit_us):
                    outcome = "timeout"
                    if process.poll() is None:
                        kill_tree()
                    break
                if result_path.exists() and running:
                    # The trusted driver waits for our ACK, so final CPU is sampled before exit.
                    try:
                        result = canonical.decode_canonical(result_path.read_bytes())
                    except PermissionError:
                        # Windows may briefly retain a scanner/rename handle. The watchdog still runs.
                        time.sleep(0.01)
                        continue
                    sample()
                    final_sample = not vanished
                    outcome = "completed" if result["ok"] else "failed"
                    process.stdin.write(b"\n")
                    process.stdin.flush()
                    break
                if not running:
                    outcome = "failed"
                    break
                time.sleep(0.01)
            process.wait(timeout=10)
        finally:
            if process.poll() is None:
                for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                process.kill()
                process.wait(timeout=10)
            process.stdin.close()
    return {"outcome": outcome, "result": result, "returncode": process.returncode, "worker": identity,
            "cost": {"cpu_us": cpu if final_sample else None, "cpu_complete": final_sample,
                     "observed_cpu_lower_us": cpu, "wall_us": (time.monotonic_ns()-started)//1000,
                     "rss_sampled_peak_bytes": rss, "observed_processes": len(seen)},
            "limits": {"cpu_us": cpu_limit_us, "wall_us": wall_limit_us},
            "diagnostic": (directory / "stderr.txt").read_text(encoding="utf-8", errors="replace")}
