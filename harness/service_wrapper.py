"""Installed as service.py next to the runtime's own file (renamed service_orig.py).

Loads the runtime unchanged, swaps load_backbone for the variant chosen by
ROUTER_VARIANT, and re-exports everything, so the runtime's bench scripts and
parity test run against the variant without edits.
"""

import importlib.util
import os
from pathlib import Path
import sys

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))

_spec = importlib.util.spec_from_file_location("router_service_orig", _here / "service_orig.py")
_original = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _original
_spec.loader.exec_module(_original)

import variants  # noqa: E402

_original.load_backbone = variants.wrap_load_backbone(_original.load_backbone)
if os.environ.get("ROUTER_QUEUE_TIMEOUT_SECONDS"):  # test-only: slower hosts miss the 2 s queue timeout
    # Batcher binds the default at definition time, so set the keyword default itself.
    _original.Batcher.__init__.__kwdefaults__["queue_timeout"] = float(os.environ["ROUTER_QUEUE_TIMEOUT_SECONDS"])
if os.environ.get("ROUTER_STAGE_TIMES"):  # test-only: per-request stage stamps in each answer
    import stage_times

    stage_times.install(_original)
if os.environ.get("ROUTER_SCHEDULER"):  # test-only: "age_tie" or "sfq" queueing rule (fair_queue.py)
    import fair_queue

    fair_queue.install(_original, os.environ["ROUTER_SCHEDULER"])
if os.environ.get("ROUTER_PROFILE"):  # test-only: yappi CPU profile of every thread, saved at exit
    import frontend_profile

    frontend_profile.install(_original, os.environ["ROUTER_PROFILE"])
if "graphs" in variants.parse_flags(os.environ.get("ROUTER_VARIANT")):
    _original.warmup_shapes = variants.graph_warmup_shapes(_original)
globals().update({name: value for name, value in vars(_original).items() if not name.startswith("__")})

if __name__ == "__main__":
    _original.main()
