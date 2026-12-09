"""Lay out each router-1 bundle the way its own Dockerfile does, then run its own build checks.

    python live_bundle.py SRC DEPS_PYTHON DEST ARM [ARM ...]

SRC/<arm>/product/inference is that version's repository tree. For each arm this follows the
COPY lines of the `package` stage in SRC/<arm>/product/inference/bundles/router-1/Dockerfile
(context product/inference, /bundle/ mapped to DEST/<arm>/), puts the `dependencies` stage's
Python at DEST/<arm>/python (hard links to DEPS_PYTHON), then runs the Dockerfile's own checks:
`vendor.py` (vendored files match source.json) and `verify-build.py` (the verify stage).
The release tarball step (package.sh) only archives this directory, so it is skipped.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys


def package_copies(dockerfile: Path) -> list[tuple[list[str], str]]:
    copies, stage = [], None
    for line in dockerfile.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "FROM":
            stage = words[-1] if "AS" in words else None
        elif words[0] == "COPY" and stage == "package":
            paths = [word for word in words[1:] if not word.startswith("--")]
            copies.append((paths[:-1], paths[-1]))
    return copies


def copy_into(context: Path, sources: list[str], target: str, bundle: Path) -> None:
    if not target.startswith("/bundle"):
        return  # /package.sh: the tarball step
    destination = bundle / target.removeprefix("/bundle").lstrip("/")
    for source in sources:
        origin = context / source
        if target.endswith("/"):
            destination.mkdir(parents=True, exist_ok=True)
            final = destination / origin.name
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            final = destination
        if origin.is_dir():
            shutil.copytree(origin, final, dirs_exist_ok=True)
        else:
            shutil.copy2(origin, final)
            if target.endswith("entrypoint"):
                final.chmod(0o755)


def build(src: Path, deps_python: Path, dest: Path, arm: str) -> None:
    context = src / arm / "product/inference"
    bundle = dest / arm
    bundle.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-al", str(deps_python), str(bundle / "python")], check=True)
    for sources, target in package_copies(context / "bundles/router-1/Dockerfile"):
        copy_into(context, sources, target, bundle)
    python = str(bundle / "python/bin/python3")
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME")}
    subprocess.run([python, str(bundle / "vendor.py")], check=True, cwd=bundle, env=env)
    subprocess.run([python, "verify-build.py"], check=True, cwd=bundle, env=env)
    print(f"{arm}: {sorted(path.name for path in bundle.iterdir())}", flush=True)


if __name__ == "__main__":
    source_root, deps, destination = (Path(arg) for arg in sys.argv[1:4])
    for name in sys.argv[4:]:
        build(source_root, deps, destination, name)
