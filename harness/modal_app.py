"""Modal runs for the router-1 study. Every GPU phase runs in ONE container, with a hard timeout.

    modal run harness/modal_app.py::download                            # CPU: weights into the Volume
    modal run --detach harness/modal_app.py::main --phase smoke         # L4 dry run of every step
    modal run --detach harness/modal_app.py::main --phase baseline      # H100 (pinned, no H200 upgrade)

Run safety: one deadline per phase kept on the Volume (a preempted, restarted container resumes
and never extends it), function timeouts, no retries, scaledown_window=2, results saved after
every step, and a local log row per run (`runs.csv`).
"""

import csv
import json
import os
from pathlib import Path
import time

import modal

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME_LOCAL = PROJECT / "build/runtime"
REQUIREMENTS = RUNTIME_LOCAL / "product/inference/bundles/router-1/requirements.txt"
ROUTER = "/runtime/product/inference/runtimes/router"
BACKBONE = {"repository": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc"}

app = modal.App("router-bench")
volume = modal.Volume.from_name("router-bench", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "git")
    .pip_install("uv==0.12.0")
    .add_local_file(REQUIREMENTS, "/tmp/requirements.txt", copy=True)
    .run_commands(
        "uv pip install --system --no-deps --require-hashes -r /tmp/requirements.txt",
        "uv pip check --system || true",
    )
    # Bench client only (their http_bench.py); the server never imports it.
    .pip_install("httpx==0.28.1")
    .env({"TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(RUNTIME_LOCAL, "/runtime", ignore=["**/__pycache__"])
    .add_local_dir(PROJECT / "harness", "/harness", ignore=["**/__pycache__", "modal_app.py"])
)

PHASES = {
    "smoke": {"gpu": "L4", "cpu": 4, "memory_gib": 16, "timeout_s": 2400},
    "smoke2": {"gpu": "L4", "cpu": 4, "memory_gib": 16, "timeout_s": 900},
    "baseline": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 2700},
    "phase3": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 1500},
    "kernel_l4": {"gpu": "L4", "cpu": 4, "memory_gib": 16, "timeout_s": 900},
    "phase4": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 1500},
    "b300": {"gpu": "B300", "cpu": 8, "memory_gib": 24, "timeout_s": 1200},
    "v2_h100": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 600},
    "v2_b300": {"gpu": "B300", "cpu": 8, "memory_gib": 24, "timeout_s": 600},
    "v3_h100": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 600},
    "v3_b300": {"gpu": "B300", "cpu": 8, "memory_gib": 24, "timeout_s": 600},
    "kernelonly_h100": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 400},
    "repeat_h100": {"gpu": "H100!", "cpu": 8, "memory_gib": 24, "timeout_s": 1200},
    "newscripts_l4": {"gpu": "L4", "cpu": 4, "memory_gib": 16, "timeout_s": 900},
    "repeat_b300": {"gpu": "B300", "cpu": 8, "memory_gib": 24, "timeout_s": 1200},
    # Round 2: three servers (baseline, full, stub) side by side. 10 CPUs: production's 8 plus the client.
    "sweep_l4": {"gpu": "L4", "cpu": 10, "memory_gib": 48, "timeout_s": 1800},
    "sweep_h100": {"gpu": "H100!", "cpu": 10, "memory_gib": 64, "timeout_s": 3000},
    "sweep_b300": {"gpu": "B300", "cpu": 10, "memory_gib": 64, "timeout_s": 3000},
    # Round 2b: queueing rules on production hardware, three servers side by side.
    "sched_b300": {"gpu": "B300", "cpu": 10, "memory_gib": 64, "timeout_s": 1800},
}
# Levels include every one the locked predictions name (1,4,8,12,16,24,32,64), plus 48 and 96.
SWEEP = ["--arms", "baseline,full,stub", "--passes", "2", "--seconds", "15", "--ramp", "2",
         "--c1k", "1,4,8,12,16,24,32,48,64,96", "--c4k", "1,16", "--httpx-check", "32",
         "--budget-seconds", "1300"]
SWEEP_SCHED = ["--arms", "baseline,baseline_age,baseline_sfq", "--passes", "2", "--seconds", "15", "--ramp", "2",
               "--c1k", "12,16,24", "--c4k", "16", "--c1k-pinned", "16,24", "--httpx-check", "0",
               "--budget-seconds", "900"]
# Dry run: no baseline (an L4 cannot hold three servers' memory), tiny points.
SWEEP_DRY = ["--arms", "stub,full", "--passes", "1", "--seconds", "3", "--c1k", "1,8", "--c4k", "1",
             "--httpx-check", "8", "--budget-seconds", "600"]

ALL_VARIANTS = "baseline,nomask,lastlayer,nomask+lastlayer"
FULL = "nomask,lastlayer,fusedconv,graphs"
FINAL_VARIANTS = ("baseline,nomask+lastlayer,nomask+lastlayer+fusedconv,nomask+lastlayer+graphs,"
                  "nomask+lastlayer+fusedconv+graphs")
FINAL_SHAPES = "1x120,1x1000,1x4000,1x8000,8x1000,16x4000"
GRAPH_VARIANTS = "nomask,nomask+graphs,nomask+lastlayer+graphs"
# Rows of mixed lengths, right-padded like traffic; 1x1024 is the unpadded control.
PADDED_SHAPES = "1x120,1x1000,1x1024,1x4000,1x8000,8x1000,16x4000,64x1000"


def steps_for(phase: str, out: str) -> list:
    python = "python"
    parity = lambda variant: (f"parity_{variant.replace(',', '+') or 'baseline'}",
                              [python, "-m", "unittest", "-v", "test_gpu_parity"],
                              {"ROUTER_GPU_PARITY": "1", "HF_HOME": "/root/hf", "ROUTER_VARIANT": variant}, 600)
    # Same test, queue timeout raised to 30 s for the batched check (Modal's host is slower).
    parity30 = lambda variant: (f"parity30_{variant.replace(',', '+') or 'baseline'}",
                                [python, "-m", "unittest", "-v", "test_gpu_parity"],
                                {"ROUTER_GPU_PARITY": "1", "HF_HOME": "/root/hf", "ROUTER_VARIANT": variant,
                                 "ROUTER_QUEUE_TIMEOUT_SECONDS": "30"}, 600)
    http = lambda variant, label: (f"http_{label}", [python, "bench/http_bench.py", ROUTER, f"{out}/http_{label}"],
                                   {"ROUTER_VARIANT": variant}, 1200)
    common = [
        ("verify_build", [python, "verify-build.py"], {}, 300),
        parity(""),
        parity("nomask,lastlayer"),
    ]
    if phase == "smoke":
        return common + [
            ("profile", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile", ALL_VARIANTS,
                         "1x120,1x1000,1x1024,4x1000", "1x1000", "5"], {}, 900),
            parity("nomask,lastlayer,graphs"),
            ("profile_graphs", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_graphs",
                                GRAPH_VARIANTS, "1x120,1x1000,4x1000", "1x1000", "5"], {}, 900),
            ("forward_bench", [python, "bench/forward_bench.py", ROUTER, "12", f"{out}/forward_bench.json"], {}, 900),
            http("", "baseline"),
        ]
    if phase == "smoke2":  # the fixed harness, short: no HTTP or batched parity (L4 is too slow for them)
        return [
            ("profile", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile", ALL_VARIANTS,
                         "1x120,1x1000,1x1024", "1x1000", "5"], {}, 400),
            ("profile_graphs", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_graphs",
                                GRAPH_VARIANTS, "1x120,1x1000", "1x120", "5"], {}, 300),
        ]
    if phase == "kernel_l4":  # correctness of the fused conv kernel on the L4
        return [
            ("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 600),
            ("profile_fused", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_fused",
                               "nomask,nomask+fusedconv,nomask+graphs,nomask+fusedconv+graphs",
                               "1x120,1x1000,4x1000", "1x1000", "5"], {}, 300),
        ]
    if phase == "phase4":  # the fused kernel on H100, the full combination, same-container HTTP A/B
        return [
            ("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 300),
            parity30(""),
            parity30(FULL),
            ("profile_final", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_final",
                               FINAL_VARIANTS, FINAL_SHAPES, "1x1000,16x4000", "20"], {}, 600),
            http(FULL, "full"),
            http("", "baseline_c"),
        ]
    if phase == "b300":  # production hardware: does the B300 change the picture?
        return [
            ("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 300),
            parity30(FULL),
            ("profile_final", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_final",
                               "baseline,nomask+lastlayer,nomask+lastlayer+fusedconv+graphs", FINAL_SHAPES,
                               "1x1000", "20"], {}, 600),
        ]
    if phase == "newscripts_l4":  # dry run of the scripts the repeat phase adds
        return [
            ("profile_flaconv", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_flaconv",
                                 "nomask+lastlayer,nomask+lastlayer+flaconv,nomask+lastlayer+flaconv+graphs",
                                 "1x120,1x1000", "none", "3"], {}, 300),
            ("parity_margins", [python, "/harness/parity_margins.py", ROUTER, f"{out}/parity_margins.json",
                                "baseline,nomask+lastlayer+flaconv,nomask+lastlayer+fusedconv+graphs"], {}, 400),
            ("graph_cost", [python, "/harness/graph_cost.py", ROUTER, f"{out}/graph_cost.json"], {}, 400),
        ]
    if phase in ("repeat_h100", "repeat_b300"):  # one fresh container per call; the "-r0" one also runs extras
        steps = [
            ("forward_bench", [python, "bench/forward_bench.py", ROUTER, "12", f"{out}/forward_bench.json"], {}, 300),
            ("profile_repeat", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_repeat",
                                "baseline,nomask+lastlayer+fusedconv+graphs,nomask+lastlayer+flaconv+graphs",
                                "1x120,1x1000,1x4000,8x1000,16x4000", "none", "20"], {}, 420),
        ]
        if out.endswith("-r0"):
            margins = ("baseline,nomask,nomask+lastlayer,nomask+lastlayer+fusedconv,nomask+lastlayer+flaconv,"
                       "nomask+lastlayer+fusedconv+graphs")
            steps += [
                ("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 300),
                ("parity_margins", [python, "/harness/parity_margins.py", ROUTER, f"{out}/parity_margins.json",
                                    margins], {}, 400),
                ("graph_cost", [python, "/harness/graph_cost.py", ROUTER, f"{out}/graph_cost.json"], {}, 400),
                # their stock test (2 s queue timeout), alternating arms to remove the order confound
                (lambda step: (step[0] + "_1", *step[1:]))(parity("")),
                (lambda step: (step[0] + "_1", *step[1:]))(parity(FULL)),
                (lambda step: (step[0] + "_2", *step[1:]))(parity("")),
                (lambda step: (step[0] + "_2", *step[1:]))(parity(FULL)),
            ]
        return steps
    if phase == "sched_b300":
        return [("http_sweep", [python, "/harness/http_sweep.py", ROUTER, f"{out}/sweep", *SWEEP_SCHED],
                 {"HF_HOME": "/root/hf"}, 1500)]
    if phase in ("sweep_l4", "sweep_h100", "sweep_b300"):
        sweep_args = SWEEP_DRY if phase == "sweep_l4" else SWEEP
        return [
            ("forward_bench", [python, "bench/forward_bench.py", ROUTER, "12", f"{out}/forward_bench.json"], {}, 300),
            ("http_sweep", [python, "/harness/http_sweep.py", ROUTER, f"{out}/sweep", *sweep_args],
             {"HF_HOME": "/root/hf"}, 2400),
            ("tokenize_cost", [python, "/harness/tokenize_cost.py", ROUTER, f"{out}/sweep/bundles",
                               f"{out}/tokenize_cost.json"], {"HF_HOME": "/root/hf"}, 300),
        ]
    if phase == "kernelonly_h100":
        return [("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 300)]
    if phase in ("v3_h100", "v3_b300"):  # all kernel versions, then the full combination with v3
        return [
            ("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 300),
            ("profile_v3", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_v3",
                            "nomask+lastlayer+fusedconv+graphs", FINAL_SHAPES, "none", "20"],
             {"GDN_CONV_KERNEL": "v3"}, 300),
            (lambda step: (step[0] + "_v3", step[1], {**step[2], "GDN_CONV_KERNEL": "v3"}, step[3]))(parity30(FULL)),
        ]
    if phase in ("v2_h100", "v2_b300"):  # kernel v1 vs v2, then the full combination with v2
        steps = [
            ("test_gdn_conv", [python, "/harness/test_gdn_conv.py", ROUTER, f"{out}/test_gdn_conv.json"], {}, 300),
            ("profile_v2", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_v2",
                            "nomask+lastlayer+graphs,nomask+lastlayer+fusedconv+graphs", FINAL_SHAPES, "none", "20"],
             {"GDN_CONV_KERNEL": "v2"}, 300),
        ]
        if phase == "v2_h100":
            steps.append(("turn_cache_probe", [python, "/harness/turn_cache_probe.py", ROUTER,
                                               f"{out}/turn_cache.json"], {}, 300))
        return steps
    if phase == "phase3":  # warm-cache parity reruns, more graph shapes, one HTTP arm with graphs
        return [
            parity(""),
            parity("nomask,lastlayer"),
            ("profile_graphs", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_graphs",
                                GRAPH_VARIANTS, "1x2000,1x8000,2x1000,4x1000", "none", "20"], {}, 600),
            http("nomask,lastlayer,graphs", "graphs"),
        ]
    if phase == "baseline":
        return common + [
            parity("nomask"),
            parity("lastlayer"),
            ("forward_bench", [python, "bench/forward_bench.py", ROUTER, "12", f"{out}/forward_bench.json"], {}, 600),
            ("profile", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile", ALL_VARIANTS,
                         PADDED_SHAPES, "1x1000,1x4000,16x4000", "20"], {}, 1200),
            parity("nomask,graphs"),
            parity("nomask,lastlayer,graphs"),
            ("profile_graphs", [python, "/harness/profile_forward.py", ROUTER, f"{out}/profile_graphs",
                                GRAPH_VARIANTS, "1x120,1x1000,1x4000,8x1000", "1x1000,1x4000", "20"], {}, 900),
            http("", "baseline_a"),
            http("nomask,lastlayer", "nomask_lastlayer"),
            http("", "baseline_b"),
        ]
    raise ValueError(phase)


def _prepare_container(gpu: str):
    import sysconfig

    hf = Path("/root/hf")
    if not hf.exists():
        hf.symlink_to("/cache/hf")
    gpu_name = gpu.replace("!", "")
    cache = Path("/cache/compile") / gpu_name
    os.environ.update({
        "HF_HUB_OFFLINE": "1",
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch-extensions"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "CPATH": sysconfig.get_paths()["include"],
    })
    for key in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


def _run_phase(phase: str, run_id: str) -> dict:
    import sys

    sys.path.insert(0, "/harness")
    import run_steps

    _prepare_container(PHASES[phase]["gpu"])
    out = Path("/cache/results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.json"
    volume.reload()
    if path.exists():  # a preempted container restarted on the same input: resume, same deadline
        summary = json.loads(path.read_text())
        summary.setdefault("restarts", []).append(time.time())
    else:
        summary = {"phase": phase, "run_id": run_id, "first_started": time.time(),
                   "env": run_steps.environment_report(Path(ROUTER)), "steps": []}
    deadline = summary["first_started"] + PHASES[phase]["timeout_s"] - 90
    path.write_text(json.dumps(summary, indent=1))
    volume.commit()
    done = {step["step"] for step in summary["steps"]}
    for name, args, env, timeout_s in steps_for(phase, str(out)):
        if name in done:
            continue
        left = deadline - time.time()
        if left < 60:
            summary["stopped"] = f"deadline reached before {name}"
            break
        result = run_steps.run_step(name, args, env, out / "logs", int(min(timeout_s, left)), Path(ROUTER))
        summary["steps"].append(result)
        print(json.dumps({k: result[k] for k in ("step", "exit", "seconds")}), flush=True)
        path.write_text(json.dumps(summary, indent=1))
        volume.commit()
    path.write_text(json.dumps(summary, indent=1))
    volume.commit()
    return summary


def _gpu_function(gpu: str, cpu: int, memory_gib: int, timeout_s: int):
    return app.function(image=image, gpu=gpu, cpu=cpu, memory=memory_gib * 1024, timeout=timeout_s,
                        scaledown_window=2, volumes={"/cache": volume})


@_gpu_function(**PHASES["smoke"])
def run_smoke(run_id: str) -> dict:
    return _run_phase("smoke", run_id)


@_gpu_function(**PHASES["smoke2"])
def run_smoke2(run_id: str) -> dict:
    return _run_phase("smoke2", run_id)


@_gpu_function(**PHASES["phase3"])
def run_phase3(run_id: str) -> dict:
    return _run_phase("phase3", run_id)


@_gpu_function(**PHASES["kernel_l4"])
def run_kernel_l4(run_id: str) -> dict:
    return _run_phase("kernel_l4", run_id)


@_gpu_function(**PHASES["phase4"])
def run_phase4(run_id: str) -> dict:
    return _run_phase("phase4", run_id)


@_gpu_function(**PHASES["b300"])
def run_b300(run_id: str) -> dict:
    return _run_phase("b300", run_id)


@_gpu_function(**PHASES["v2_h100"])
def run_v2_h100(run_id: str) -> dict:
    return _run_phase("v2_h100", run_id)


@_gpu_function(**PHASES["v2_b300"])
def run_v2_b300(run_id: str) -> dict:
    return _run_phase("v2_b300", run_id)


@_gpu_function(**PHASES["v3_h100"])
def run_v3_h100(run_id: str) -> dict:
    return _run_phase("v3_h100", run_id)


@_gpu_function(**PHASES["v3_b300"])
def run_v3_b300(run_id: str) -> dict:
    return _run_phase("v3_b300", run_id)


@_gpu_function(**PHASES["kernelonly_h100"])
def run_kernelonly_h100(run_id: str) -> dict:
    return _run_phase("kernelonly_h100", run_id)


@_gpu_function(**PHASES["newscripts_l4"])
def run_newscripts_l4(run_id: str) -> dict:
    return _run_phase("newscripts_l4", run_id)


@_gpu_function(**PHASES["repeat_h100"])
def run_repeat_h100(run_id: str) -> dict:
    return _run_phase("repeat_h100", run_id)


@_gpu_function(**PHASES["repeat_b300"])
def run_repeat_b300(run_id: str) -> dict:
    return _run_phase("repeat_b300", run_id)


@_gpu_function(**PHASES["sweep_l4"])
def run_sweep_l4(run_id: str) -> dict:
    return _run_phase("sweep_l4", run_id)


@_gpu_function(**PHASES["sweep_h100"])
def run_sweep_h100(run_id: str) -> dict:
    return _run_phase("sweep_h100", run_id)


@_gpu_function(**PHASES["sweep_b300"])
def run_sweep_b300(run_id: str) -> dict:
    return _run_phase("sweep_b300", run_id)


@_gpu_function(**PHASES["sched_b300"])
def run_sched_b300(run_id: str) -> dict:
    return _run_phase("sched_b300", run_id)


@_gpu_function(**PHASES["baseline"])
def run_baseline(run_id: str) -> dict:
    return _run_phase("baseline", run_id)


@app.function(image=image, cpu=2, memory=4096, timeout=1800, scaledown_window=2, volumes={"/cache": volume})
def download_weights() -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(BACKBONE["repository"], revision=BACKBONE["revision"], cache_dir="/cache/hf",
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "merges.txt"])
    volume.commit()
    return path


def _log_run(phase, run_id, gpu, cpu, memory_gib, seconds, note):
    log = PROJECT / "runs.csv"
    is_new = not log.exists()
    with log.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["utc_start", "phase", "run_id", "gpu", "wall_seconds", "cpu_cores", "mem_gib", "notes"])
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds))
        writer.writerow([started, phase, run_id, gpu or "cpu", round(seconds, 1), cpu, memory_gib, note])


@app.local_entrypoint()
def main(phase: str = "smoke"):
    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{phase}"
    spec = PHASES[phase]
    function = {"smoke": run_smoke, "smoke2": run_smoke2, "baseline": run_baseline, "phase3": run_phase3,
                "kernel_l4": run_kernel_l4, "phase4": run_phase4, "b300": run_b300,
                "v2_h100": run_v2_h100, "v2_b300": run_v2_b300, "v3_h100": run_v3_h100,
                "v3_b300": run_v3_b300, "kernelonly_h100": run_kernelonly_h100,
                "newscripts_l4": run_newscripts_l4, "sweep_l4": run_sweep_l4, "sched_b300": run_sched_b300}[phase]
    started = time.time()
    note = "ok"
    try:
        summary = function.remote(run_id)
    except Exception as error:  # still record the run
        note = f"failed: {type(error).__name__}: {error}"[:200]
        summary = None
    seconds = time.time() - started
    _log_run(phase, run_id, spec["gpu"], spec["cpu"], spec["memory_gib"], seconds, note)
    local = PROJECT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    if summary:
        (local / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"run_id": run_id, "seconds": round(seconds), "note": note}))


@app.local_entrypoint()
def repeat(gpu: str = "h100", count: int = 5, kind: str = "repeat"):
    """The same phase in `count` fresh containers at once, to measure host-to-host spread.
    `kind` is "repeat" (forward study) or "sweep" (round 2 HTTP sweep)."""
    phase = f"{kind}_{gpu}"
    spec = PHASES[phase]
    function = {"repeat_h100": run_repeat_h100, "repeat_b300": run_repeat_b300,
                "sweep_h100": run_sweep_h100, "sweep_b300": run_sweep_b300}[phase]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_ids = [f"{stamp}-{phase}-r{i}" for i in range(count)]
    started = time.time()
    summaries = list(function.map(run_ids, return_exceptions=True))
    wall = time.time() - started
    for run_id, summary in zip(run_ids, summaries):
        local = PROJECT / "results" / run_id
        local.mkdir(parents=True, exist_ok=True)
        if isinstance(summary, dict):
            (local / "summary.json").write_text(json.dumps(summary, indent=1))
            seconds = sum(step["seconds"] for step in summary["steps"]) + 90  # + startup and env report
            note = "ok"
        else:
            seconds, note = wall, f"failed: {summary}"[:200]
        _log_run(phase, run_id, spec["gpu"], spec["cpu"], spec["memory_gib"], seconds, note)
        print(json.dumps({"run_id": run_id, "seconds": round(seconds), "note": note}))


@app.local_entrypoint()
def download():
    started = time.time()
    path = download_weights.remote()
    seconds = time.time() - started
    _log_run("download", "weights", None, 2, 4, seconds, path)
    print(json.dumps({"path": path, "seconds": round(seconds)}))
