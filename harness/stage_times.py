"""Test only: stamp each request's stages and return them in its answer, under "bench".

Every stamp is time.perf_counter(), which is the system-wide monotonic clock on Linux and
macOS, so the load generator can compare it with its own send and receive times.

- prepare_start, prepare_end: validate, head lookup, render and tokenize (a render thread)
- submitted: queued for the shared backbone (event loop)
- batch_start, batch_size: the GPU thread took this request's batch (shared by the whole
  batch, so for a request in a batch's second pass it includes the first pass)
- result_set: the request's head output was set (GPU thread)
- finish_start: the event loop picked the result up and builds the answer

The thread ids (native) let the load generator split the server's CPU time by thread.
Wrapping adds a few perf_counter calls per request, the same for every arm.
"""

import threading
import time


def install(service):
    stamps = {}  # id(prepared) -> stamps; a Prepared lives from prepare until finish
    engine, batcher = service.Engine, service.Batcher
    original_prepare, original_submit = engine.prepare, engine.submit
    original_finish, original_run_batch = engine.finish, batcher.run_batch

    def prepare(self, data):
        start = time.perf_counter()
        prepared = original_prepare(self, data)
        stamps[id(prepared)] = {"prepare_start": start, "prepare_end": time.perf_counter(),
                                "render_tid": threading.get_native_id()}
        return prepared

    def submit(self, prepared, admitted=False):
        submitted = time.perf_counter()
        future = original_submit(self, prepared, admitted)
        stamp = stamps.get(id(prepared))
        if stamp is not None:
            stamp["submitted"] = submitted
            stamp["future"] = future
            # Registered before the app wraps the future for the event loop, so this stamp is
            # taken in the GPU thread before the loop is woken.
            future.add_done_callback(_mark_result_set)
        return future

    def run_batch(self, batch):
        start = time.perf_counter()
        for job in batch:
            job.future.bench_batch = (start, len(batch), threading.get_native_id())
        return original_run_batch(self, batch)

    def finish(prepared, logits, started):
        finish_start = time.perf_counter()
        result = original_finish(prepared, logits, started)
        stamp = stamps.pop(id(prepared), None)
        if stamp is not None:
            result["bench"] = _bench(stamp, finish_start)
        return result

    engine.prepare, engine.submit = prepare, submit
    engine.finish = staticmethod(finish)
    batcher.run_batch = run_batch


def _mark_result_set(future):
    future.bench_result_set = time.perf_counter()  # runs in the thread that set the result


def _bench(stamp, finish_start):
    future = stamp.pop("future", None)
    batch_start, batch_size, gpu_tid = getattr(future, "bench_batch", (None, None, None))
    return {**stamp, "batch_start": batch_start, "batch_size": batch_size, "gpu_tid": gpu_tid,
            "result_set": getattr(future, "bench_result_set", None), "finish_start": finish_start,
            "loop_tid": threading.get_native_id()}
