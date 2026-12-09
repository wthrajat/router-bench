"""router-1 as close to Gradiated's live setup as Modal allows: their image, bundle, settings and scripts.

    modal run harness/live_check.py --gpu l4 --count 1 --plan dry      # cheap check of every step
    modal run --detach harness/live_check.py --gpu b300 --count 3 --plan full

Three versions of their code, each built into a bundle by its own Dockerfile steps:
- main: their main at 67e8ce3c, unchanged;
- tiebreak: main plus the one-line queue fix (fork branch batcher-tie-break);
- fast: tiebreak plus the faster forward (fork branch router-1-faster).

What is theirs, and what is not:
- Image: their gpu-base FROM (nvidia/cuda 13.0.3 devel, pinned digest) and its package RUN line.
  Not copied: the host agent, tailscale and users' services, which never touch the runtime.
- Bundle: their `dependencies` stage (uv 0.12.0, Python 3.12.13, hash-pinned requirements) and
  `package` stage COPY lines, then their vendor.py and verify-build.py (live_bundle.py).
- Settings: every variable their bundles/router-1/entrypoint exports, with a fresh compile cache
  per version (each version is its own allocation).
- Allocation: their rollout doc's router-1 allocation, 8 CPUs and 48 GiB, as a hard limit.
- Measurements: their bench/forward_bench.py, bench/shape_check.py, bench/http_bench.py and
  test_gpu_parity.py, unchanged, as their bench README runs them. The one addition is
  live_tiebreak.py, which reuses http_bench.py's own code with one traffic pattern.
- Added to the bundle's Python for the bench client only: httpx and httpcore (--no-deps; the
  server never imports them). Modal runs containers as root, not their `runtime` user.
"""

import csv
import json
import os
from pathlib import Path
import subprocess
import time

import modal

PROJECT = Path(__file__).resolve().parents[1]
LIVE = PROJECT / "build/live"  # git archive of each version's product/inference
ARMS = ("main", "tiebreak", "fast")
GPU_BASE = "nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266"
# images/gpu-base/Dockerfile, first RUN, verbatim.
GPU_BASE_RUN = (
    "sed -i 's|http://|https://|g' /etc/apt/sources.list.d/ubuntu.sources && apt-get update "
    "&& printf 'Package: *\\nPin: origin developer.download.nvidia.com\\nPin-Priority: 1\\n' > /etc/apt/preferences.d/99-gpu-base-keep-cuda "
    "&& apt-get upgrade -y -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold "
    "&& rm /etc/apt/preferences.d/99-gpu-base-keep-cuda "
    "&& apt-get install -y --no-install-recommends "
    "ca-certificates curl python3 openssl libcurl4t64 nginx tini util-linux libarchive-tools libnuma1 libgomp1 libibverbs1 librdmacm1 "
    "libopenmpi3t64 libssl3t64 libgfortran5 "
    "libexpat1 libffi8 libbz2-1.0 liblzma5 libsqlite3-0 libreadline8t64 libuuid1 "
    "&& rm -rf /var/lib/apt/lists/* "
    "&& useradd --uid 10001 --create-home --shell /usr/sbin/nologin runtime"
)
DEPS = "/deps/python"
REQUIREMENTS = LIVE / "main/product/inference/bundles/router-1/requirements.txt"

app = modal.App("router-bench-live")
volume = modal.Volume.from_name("router-bench", create_if_missing=True)  # weights already at /cache/hf

image = (
    modal.Image.from_registry(GPU_BASE, add_python="3.12")
    .env({"DEBIAN_FRONTEND": "noninteractive"})
    .run_commands(GPU_BASE_RUN)
    .pip_install("uv==0.12.0")
    .env({"UV_PYTHON_INSTALL_DIR": "/opt/python", "UV_LINK_MODE": "copy", "UV_NO_CACHE": "1"})
    .add_local_file(REQUIREMENTS, "/tmp/requirements.txt", copy=True)
    .run_commands(
        # bundles/router-1/Dockerfile, `dependencies` stage (Python at /deps/python, not /bundle/python).
        f'uv python install 3.12.13 && mkdir -p /deps && mv "$(uv python dir)"/cpython-3.12.13-linux-x86_64-gnu {DEPS}',
        f"uv pip install --python {DEPS}/bin/python3 --break-system-packages --no-deps --require-hashes "
        f"-r /tmp/requirements.txt && uv pip check --python {DEPS}/bin/python3",
        # The bench client (http_bench.py imports httpx); no dependency of the server changes.
        f"uv pip install --python {DEPS}/bin/python3 --break-system-packages --no-deps httpx==0.28.1 httpcore==1.0.9 "
        f"&& ({DEPS}/bin/python3 -c 'import certifi' || uv pip install --python {DEPS}/bin/python3 "
        f"--break-system-packages --no-deps certifi) && uv pip check --python {DEPS}/bin/python3",
    )
    .add_local_dir(LIVE, "/src", copy=True)
    .add_local_file(PROJECT / "harness/live_bundle.py", "/tools/live_bundle.py", copy=True)
    .run_commands(f"python3 /tools/live_bundle.py /src {DEPS} /opt/rt " + " ".join(ARMS))
    .add_local_file(PROJECT / "harness/live_tiebreak.py", "/tools/live_tiebreak.py")
    .add_local_file(PROJECT / "harness/live_load.py", "/tools/live_load.py")
)


def forward_bench(arm, out, label, flags=None):
    env = {} if flags is None else {"ROUTER_FAST_FORWARD": flags}
    return (f"forward_{label}", arm, ["bench/forward_bench.py", f"/opt/rt/{arm}", "12", f"{out}/forward_{label}.json"],
            env, 900)


def parity(arm, label=""):
    return (f"parity_{arm}{label}", arm, ["-m", "unittest", "-v", "test_gpu_parity"], {"ROUTER_GPU_PARITY": "1"}, 900)


def shape_check(arm):
    return (f"shape_{arm}", arm, ["bench/shape_check.py", f"/opt/rt/{arm}"], {}, 1200)


def http_bench(arm, out, number):
    return (f"http_{arm}_{number}", arm, ["bench/http_bench.py", f"/opt/rt/{arm}", f"{out}/http_{arm}_{number}"],
            {}, 1800)


def tiebreak(arm, out, passes=2):
    return (f"tiebreak_{arm}", arm, ["/tools/live_tiebreak.py", "bench/http_bench.py", f"/opt/rt/{arm}",
                                     f"{out}/tiebreak_{arm}", str(passes)], {}, 1200)


def load(arm, out, scale="1"):
    return (f"load_{arm}", arm, ["/tools/live_load.py", "bench/http_bench.py", f"/opt/rt/{arm}", f"{out}/load_{arm}",
                                 scale], {}, 2400)


def plan_steps(plan, out):
    if plan == "load":  # server pinned to 8 CPUs, 4 client processes on the other 4
        return [load("main", out), load("tiebreak", out), load("fast", out)]
    if plan == "load_dry":
        return [load("main", out, "0.05"), load("fast", out, "0.05")]
    if plan == "parity":  # their test twice per version: the first run compiles, the second finds a warm cache
        return [parity("main"), parity("main", "_again"), parity("fast"), parity("fast", "_again")]
    if plan == "dry":
        return [forward_bench("main", out, "main"), forward_bench("fast", out, "fast"), parity("main"),
                parity("fast"), shape_check("fast"), tiebreak("main", out, 1), tiebreak("tiebreak", out, 1)]
    return [
        forward_bench("main", out, "main"),
        forward_bench("fast", out, "fast"),
        forward_bench("fast", out, "fast_off", "off"),
        forward_bench("fast", out, "fast_nomask_lastlayer", "nomask,lastlayer"),
        forward_bench("fast", out, "fast_plus_kernel", "nomask,lastlayer,fusedconv"),
        forward_bench("fast", out, "fast_plus_graphs", "nomask,lastlayer,graphs"),
        forward_bench("main", out, "main_again"),
        parity("main"), parity("fast"),
        shape_check("main"), shape_check("fast"),
        http_bench("main", out, 1), http_bench("tiebreak", out, 1), http_bench("fast", out, 1),
        http_bench("fast", out, 2), http_bench("tiebreak", out, 2), http_bench("main", out, 2),
        tiebreak("main", out), tiebreak("tiebreak", out), tiebreak("fast", out),
    ]


def gpu_uuid():
    return subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True,
                          text=True, check=True).stdout.strip().splitlines()[0]


def entrypoint_env(arm, uuid):
    """bundles/router-1/entrypoint's exports, for this version's bundle as GRADIATED_RUNTIME_ROOT."""
    root = f"/opt/rt/{arm}"
    cache = f"/root/cache-{arm}/router-1"  # entrypoint: ${XDG_CACHE_HOME:-$HOME/.cache}/router-1, per allocation
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD")}
    env.update({
        "GRADIATED_RUNTIME_ROOT": root,
        "NVIDIA_VISIBLE_DEVICES": uuid,
        "CUDA_VISIBLE_DEVICES": uuid,
        "PATH": f"{root}/python/bin:{env.get('PATH', '')}",
        "CPATH": f"{root}/python/include/python3.12",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "TRITON_CACHE_DIR": f"{cache}/triton",
        "TORCH_EXTENSIONS_DIR": f"{cache}/torch-extensions",
        "CUDA_CACHE_PATH": f"{cache}/cuda",
        "HF_HOME": "/root/hf",  # their bench scripts and README use HF_HOME / ~/hf for the weights
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    for key in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def environment(uuid):
    def run(args):
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=120).stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"unavailable: {error}"

    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit", "--format=csv"]),
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                           if line.startswith("model name")), "hidden"),
        "cpus_usable": len(os.sched_getaffinity(0)),
        "cgroup_cpu_max": cpu_max.read_text().strip() if cpu_max.exists() else "unavailable",
        "bundle_python": run([f"/opt/rt/main/python/bin/python3", "-c",
                              "import sys, torch, transformers, triton, fla; print(sys.version.split()[0], "
                              "torch.__version__, torch.version.cuda, transformers.__version__, triton.__version__, "
                              "fla.__version__)"]),
        "gpu_uuid": uuid,
    }


def run_step(name, arm, args, extra_env, timeout_s, out, uuid):
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = entrypoint_env(arm, uuid)
    env.update(extra_env)
    cwd = f"/src/{arm}/product/inference/runtimes/router"
    started = time.time()
    with open(logs / f"{name}.log", "w") as log:
        process = subprocess.Popen([f"/opt/rt/{arm}/python/bin/python3", *args], env=env, cwd=cwd, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            code = "timeout"
        finally:
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            process.wait()
    tail = (logs / f"{name}.log").read_text(errors="replace")[-4000:]
    return {"step": name, "arm": arm, "exit": code, "seconds": round(time.time() - started, 1),
            "env": extra_env, "log_tail": tail}


def run_container(run_id, plan, timeout_s):
    hf = Path("/root/hf")
    if not hf.exists():
        hf.symlink_to("/cache/hf")
    out = Path("/cache/results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    uuid = gpu_uuid()
    volume.reload()
    if summary_path.exists():  # restarted after preemption: resume, keep the first deadline
        summary = json.loads(summary_path.read_text())
    else:
        summary = {"run_id": run_id, "plan": plan, "first_started": time.time(), "env": environment(uuid), "steps": []}
    deadline = summary["first_started"] + timeout_s - 120
    done = {step["step"] for step in summary["steps"]}
    for name, arm, args, extra_env, step_timeout in plan_steps(plan, str(out)):
        if name in done:
            continue
        left = deadline - time.time()
        if left < 120:
            summary["stopped"] = f"deadline before {name}"
            break
        result = run_step(name, arm, args, extra_env, int(min(step_timeout, left)), out, uuid)
        summary["steps"].append(result)
        print(json.dumps({key: result[key] for key in ("step", "exit", "seconds")}), flush=True)
        summary_path.write_text(json.dumps(summary, indent=1))
        volume.commit()
    summary_path.write_text(json.dumps(summary, indent=1))
    volume.commit()
    return summary


TIMEOUT_S = 4 * 3600
ALLOCATION = {"cpu": (8.0, 8.0), "memory": (48 * 1024, 48 * 1024)}  # ROUTER_ROLLOUT.md: 8 CPUs, 48 GiB


def _function(gpu):
    return app.function(image=image, gpu=gpu, timeout=TIMEOUT_S, scaledown_window=2, volumes={"/cache": volume},
                        **ALLOCATION)


@_function("L4")
def live_l4(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


@_function("H100!")
def live_h100(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


@_function("B300")
def live_b300(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


# Load tests: 12 CPUs, the server pinned to 8 of them (production's allocation), clients on 4.
LOAD = {"cpu": (12.0, 12.0), "memory": (64 * 1024, 64 * 1024)}


@app.function(image=image, gpu="L4", timeout=TIMEOUT_S, scaledown_window=2, volumes={"/cache": volume}, **LOAD)
def load_l4(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


@app.function(image=image, gpu="H100!", timeout=TIMEOUT_S, scaledown_window=2, volumes={"/cache": volume}, **LOAD)
def load_h100(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


@app.function(image=image, gpu="B300", timeout=TIMEOUT_S, scaledown_window=2, volumes={"/cache": volume}, **LOAD)
def load_b300(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


# Control for the parity timeout: the same image and steps without the production CPU cap.
@app.function(image=image, gpu="B300", timeout=TIMEOUT_S, scaledown_window=2, volumes={"/cache": volume},
              cpu=16.0, memory=48 * 1024)
def live_b300_uncapped(run_id: str, plan: str) -> dict:
    return run_container(run_id, plan, TIMEOUT_S)


def log_run(run_id, gpu, seconds, note):
    path = PROJECT / "runs.csv"
    is_new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["utc_start", "phase", "run_id", "gpu", "wall_seconds", "cpu_cores", "mem_gib", "notes"])
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds))
        writer.writerow([started, "live", run_id, gpu, round(seconds, 1), 8, 48, note])


@app.local_entrypoint()
def main(gpu: str = "l4", count: int = 1, plan: str = "dry"):
    function = {"l4": live_l4, "h100": live_h100, "b300": live_b300, "b300_uncapped": live_b300_uncapped,
                "load_l4": load_l4, "load_h100": load_h100, "load_b300": load_b300}[gpu]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_ids = [f"{stamp}-live_{plan}_{gpu}-r{index}" for index in range(count)]
    started = time.time()
    summaries = list(function.map(run_ids, [plan] * count, return_exceptions=True))
    seconds = time.time() - started
    for run_id, summary in zip(run_ids, summaries):
        local = PROJECT / "results" / run_id
        local.mkdir(parents=True, exist_ok=True)
        if isinstance(summary, dict):
            (local / "summary.json").write_text(json.dumps(summary, indent=1))
            note = "ok" if not summary.get("stopped") else summary["stopped"]
        else:
            note = f"failed: {summary}"[:200]
        log_run(run_id, gpu, seconds, note)
        print(json.dumps({"run_id": run_id, "note": note,
                          "steps": [(s["step"], s["exit"], s["seconds"]) for s in summary["steps"]]
                          if isinstance(summary, dict) else None}))


@app.function(image=modal.Image.debian_slim(python_version="3.12"), volumes={"/cache": volume}, timeout=900)
def pack(run_ids: list) -> bytes:
    """The small result files of each run (summaries, logs, JSON results; not the synthetic head bundles)."""
    import io
    import tarfile

    volume.reload()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for run_id in run_ids:
            root = Path("/cache/results") / run_id
            for path in root.rglob("*"):
                if path.is_file() and "bundles" not in path.parts:
                    archive.add(path, arcname=str(path.relative_to("/cache/results")))
    return buffer.getvalue()


@app.local_entrypoint()
def fetch(run_ids: str):
    import io
    import tarfile

    data = pack.remote(run_ids.split(","))
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        archive.extractall(PROJECT / "results", filter="data")
    print(f"fetched {len(data)} bytes for {run_ids}")
