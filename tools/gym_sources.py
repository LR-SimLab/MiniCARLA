"""Obtain the pinned public source subsets for the local Gym build."""
import argparse
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryDirectory

import rebuild_assets as assets


SOURCES = {
    "carla": ("carla-simulator/carla", "d7b45c1e159e6d13296f7a3a4e8b13e6c2d62c18",
              ("LibCarla/source", "PythonAPI/carla/agents", "Util/BuildTools",
               "Unreal/CarlaUE4/Plugins/Carla/Source/Carla")),
    "Bench2Drive": ("Thinklab-SJTU/Bench2Drive", "55831bf43c8097404157753afb21990a192c7a6d",
                    ("scenario_runner/srunner/**/*.py", "leaderboard/leaderboard/**/*.py",
                     "tools/merge_route_json.py")),
}


def checkout(root, name, spec):
    repo, rev, paths = spec
    target = root / name
    if target.exists():
        if (target / ".git").exists():
            head = subprocess.check_output(["git", "-C", target, "rev-parse", "HEAD"], text=True).strip()
            if head != rev:
                raise ValueError(f"Existing {target} is at {head}, expected {rev}. No changes made.")
        print("Keeping local", name, flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="source-", dir=root) as folder:
        stage = Path(folder) / "tree"
        stage.mkdir()

        def git(*args):
            subprocess.run(["git", "-c", "pack.threads=1", "-c", "http.lowSpeedLimit=128",
                            "-c", "http.lowSpeedTime=30", *args], cwd=stage, check=True)

        git("init", "-q")
        # The pinned CARLA/B2D file checks were recorded on a Windows checkout.
        git("config", "--local", "core.autocrlf", "true")
        git("remote", "add", "origin", f"https://github.com/{repo}.git")
        if name == "Bench2Drive":
            git("sparse-checkout", "set", "--no-cone", *("/" + p for p in paths))
        else:
            git("sparse-checkout", "set", "--cone", *paths)
        # Both fetch and checkout can download objects from a partial clone.
        for attempt in range(3):
            try:
                git("fetch", "--filter=blob:none", "--depth=1", "--no-tags", "origin", rev)
                git("checkout", "--detach", rev)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    for name, spec in SOURCES.items():
        print(name, spec[1], flush=True)
        if not args.dry_run:
            checkout(assets.SRC, name, spec)
    if not args.dry_run:
        assets.ensure_xml(fetch=True)


if __name__ == "__main__":
    main()
