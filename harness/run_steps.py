"""Run a phase's steps inside one container, saving each result as soon as it exists.

Each step is a subprocess with its own environment (so the variant and kernel
backends are chosen fresh per process). stdout/stderr, exit code and seconds are
kept per step; a failed step is recorded and the phase moves on.
"""

import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

HARNESS = Path(__file__).resolve().parent


def environment_report(runtime: Path) -> dict:
    sys.path.insert(0, str(HARNESS))
    import nvml_energy

    def command(args):
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"unavailable: {error}"

    versions = command([sys.executable, "-c", (
        "import torch, transformers, triton, fla; "
        "print(torch.__version__, torch.version.cuda, transformers.__version__, triton.__version__, fla.__version__)")])
    cpu_model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), None) or next(
        (line.split(":", 1)[1].strip() for line in command(["lscpu"]).splitlines()
         if line.startswith("Model name")), "unknown")
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "torch_cuda_transformers_triton_fla": versions,
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "nvml": nvml_energy.probe(),
        "nvidia_smi": command(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.max.sm,power.limit",
                               "--format=csv"]),
        "layout": json.loads((runtime.parents[3] / "layout.json").read_text()),
    }


def run_step(name, args, env_overrides, out_dir: Path, timeout_s: int, cwd: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **env_overrides)
    started = time.time()
    with open(out_dir / f"{name}.log", "w") as log:
        process = subprocess.Popen(args, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            code = "timeout"
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    seconds = round(time.time() - started, 1)
    tail = (out_dir / f"{name}.log").read_text(errors="replace")[-3000:]
    return {"step": name, "exit": code, "seconds": seconds, "env": env_overrides, "log_tail": tail}
