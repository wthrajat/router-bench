"""Test only: a yappi CPU profile of every server thread, from the first request to exit.

Startup (model load, warmup) is excluded: the stats are cleared when the first request
reaches prepare. At exit the profile is saved as pstats (`<path>.pstat`) and as JSON
(`<path>.json`: CPU seconds per thread and the top functions by own and total time).
"""

import atexit
import json
import signal
import threading


def install(service, path):
    import yappi

    yappi.set_clock_type("cpu")
    yappi.start(profile_threads=True)
    cleared = threading.Event()
    original_prepare = service.Engine.prepare

    def prepare(self, data):
        if not cleared.is_set():
            cleared.set()
            yappi.clear_stats()
        return original_prepare(self, data)

    service.Engine.prepare = prepare
    saved = threading.Event()

    def save_once():
        if not saved.is_set():
            saved.set()
            _save(path)

    def save_and_exit(signum, frame):
        save_once()
        raise SystemExit(0)

    # uvicorn restores the handler it found and re-raises SIGTERM after a graceful shutdown;
    # with the default handler the process would end without running atexit.
    signal.signal(signal.SIGTERM, save_and_exit)
    atexit.register(save_once)


def _save(path):
    import yappi

    yappi.stop()
    functions = yappi.get_func_stats()
    functions.save(f"{path}.pstat", type="pstat")
    threads = [{"name": t.name, "tid": t.tid, "cpu_s": round(t.ttot, 4)} for t in yappi.get_thread_stats()]

    def top(key):
        functions.sort(key, "desc")
        return [{"function": f"{f.module}:{f.lineno} {f.name}", "calls": f.ncall,
                 "own_s": round(f.tsub, 4), "total_s": round(f.ttot, 4)} for f in list(functions)[:40]]

    report = {"threads": threads, "by_own_time": top("tsub"), "by_total_time": top("ttot")}
    with open(f"{path}.json", "w") as handle:
        json.dump(report, handle, indent=1)
