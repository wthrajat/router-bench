"""Lay out router-1's runtime from a local checkout of Gradiated/gradiated.

The result serves both their bench scripts (bundle layout: service.py, vendor/,
backbone.json, kev_http.py and lora/ in one directory) and their GPU parity test
(repository layout: ../kev/adapter.py and ../../bundles/router-1/backbone.json).

Their service.py is kept byte-for-byte as service_orig.py; our wrapper becomes
service.py and loads it.

    python layout.py THEIR_REPO OUT_DIR
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HARNESS = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(repo: Path, out: Path) -> dict:
    inference = repo / "product/inference"
    target = out / "product/inference"
    if out.exists():
        shutil.rmtree(out)
    router = target / "runtimes/router"
    shutil.copytree(inference / "runtimes/router", router)
    shutil.copytree(inference / "runtimes/kev", target / "runtimes/kev")
    shutil.copytree(inference / "lora", target / "lora")
    shutil.copytree(inference / "bundles/router-1", target / "bundles/router-1")

    shutil.copy2(inference / "runtimes/kev/adapter.py", router / "kev_http.py")
    shutil.copy2(inference / "bundles/router-1/backbone.json", router / "backbone.json")
    shutil.copy2(inference / "bundles/router-1/verify-build.py", router / "verify-build.py")
    (router / "lora").mkdir()
    for name in ("artifacts.py", "grants.py", "head_bundles.py"):
        shutil.copy2(inference / "lora" / name, router / "lora" / name)

    (router / "service.py").rename(router / "service_orig.py")
    shutil.copy2(HARNESS / "service_wrapper.py", router / "service.py")
    shutil.copy2(HARNESS / "variants.py", router / "variants.py")
    for name in ("gdn_conv.py", "stage_times.py", "frontend_profile.py", "fair_queue.py", "scheduler_sim.py"):
        shutil.copy2(HARNESS / name, router / name)

    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    manifest = {
        "their_commit": commit,
        "service_orig_sha256": sha256(router / "service_orig.py"),
        "variants_sha256": sha256(router / "variants.py"),
        "wrapper_sha256": sha256(router / "service.py"),
        "requirements_sha256": sha256(target / "bundles/router-1/requirements.txt"),
    }
    (out / "layout.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()), indent=1))
