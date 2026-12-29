"""Prepare one real, headless Gymnasium world. No live server and no replay fallback."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

if __package__:
    from . import rebuild_assets, route_inputs
else:
    import rebuild_assets
    import route_inputs

ROOT = Path(__file__).resolve().parents[1]


def environment(root, win_packages=None):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               CARLA_LITE_DECISION_TM="1", CARLA_LITE_DECISION_PHYSX="1")
    # Never import the old installation's adapters via the caller's search path.
    env["PYTHONPATH"] = os.pathsep.join(str(root / p) for p in ("python", "tools"))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    if win_packages is not None:
        if sys.platform != "linux" or not all(env.get(k) for k in ("WINELOADER", "CARLA_LITE_WINE_PYTHON")):
            raise ValueError("Expected a configured Linux Wine loader and CARLA_LITE_WINE_PYTHON")
        win = Path(env["CARLA_LITE_WINE_PYTHON"]).resolve()
        if not win.is_file() or not win_packages.is_dir():
            raise ValueError("Missing Wine Python executable or Windows packages")
        paths = (root, root / "python", root / "tools", win_packages.resolve(), win.parent)
        if any(";" in str(p) for p in paths):
            raise ValueError("Wine paths cannot contain semicolons")
        env["CARLA_LITE_WINE_PYTHONPATH"] = ";".join("Z:" + p.as_posix() for p in paths)
    else:
        env.pop("CARLA_LITE_WINE_PYTHON", None)
        env.pop("CARLA_LITE_WINE_PYTHONPATH", None)
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=["24721"], default="24721")
    parser.add_argument("--prepared-root", type=Path, help="trusted local installation with Win64 libraries and measured assets")
    parser.add_argument("--wine-packages", type=Path, help="Windows Python dependencies for a configured Linux/Wine worker")
    parser.add_argument("--map-python", type=Path, help="Python 3.10 with the CARLA 0.9.15 client")
    parser.add_argument("--maps", type=Path, help="CARLA's Content/Carla/Maps directory for a fresh Town01 build")
    parser.add_argument("--carla-zip", type=Path,
                        help="extract local inputs from an authorized CARLA 0.9.15 Win64 ZIP")
    parser.add_argument("--maps-only", action="store_true",
                        help="build an offline road and scenario dataset without any prior Mini installation")
    parser.add_argument("--dry-run", action="store_true", help="inspect dependencies without building, copying or driving")
    parser.add_argument("--checkout", action="store_true", help="allow initial CARLA, Bench2Drive and authorized UE checkouts")
    parser.add_argument("--fetch", action="store_true", help="allow UE import libraries and Boost downloads")
    parser.add_argument("--install", action="store_true", help="create a private venv and install Python dependencies")
    parser.add_argument("--install-map-env", action="store_true", help="prepare a separate Python 3.10 CARLA map client on Windows")
    args = parser.parse_args(argv)
    if sys.version_info < (3, 11):
        parser.error("Python 3.11+ required")
    if args.prepared_root and args.fetch:
        parser.error("--fetch is only used by the UE build")
    if args.maps and args.carla_zip:
        parser.error("Use either --maps or --carla-zip")
    from_archive = bool(args.carla_zip and (args.maps_only or args.prepared_root))
    if args.maps_only and (not (args.maps or args.carla_zip) or args.prepared_root or args.wine_packages
                           or args.fetch or args.install_map_env):
        parser.error("--maps-only needs map inputs and --map-python, without prepared physics inputs")
    if (bool(args.maps) or from_archive) != bool(args.map_python) or (
            args.maps and not (args.prepared_root or args.maps_only)):
        parser.error("Use --maps or --carla-zip with --map-python and --prepared-root or --maps-only")
    if args.prepared_root and args.install_map_env:
        parser.error("Use --map-python and --maps for a prepared installation")
    if args.prepared_root and sys.platform != "win32" and not (args.wine_packages or args.dry_run):
        parser.error("Prepared Win64 modules require Windows or --wine-packages on Linux")
    catalog = ROOT / "data/decision-maps/catalog/index.json"
    if not args.dry_run and catalog.exists():
        parser.error("Preserving the current map catalog. Use a fresh checkout.")
    if args.install and not args.dry_run:
        folder = ROOT / ".venv-gym"
        python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            subprocess.run([sys.executable, "-m", "venv", str(folder)], check=True)
        subprocess.run([python, "-m", "pip", "install", "-r", ROOT / "requirements-gym.txt"], check=True)
        rest = [a for a in (sys.argv[1:] if argv is None else argv) if a != "--install"]
        return subprocess.run([python, "-B", Path(__file__).resolve(), *rest]).returncode

    env = environment(ROOT, args.wine_packages)
    mode = "maps-only" if args.maps_only else ("prepared" if args.prepared_root else "source")
    report = {"input": mode, "route": args.route,
              "completed": [], "validated": False}
    log = ROOT / "logs/gym-bootstrap/report.json"

    def save():
        if not args.dry_run:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(*cmd, inspect=False, python=sys.executable):
        print("==>", *cmd, flush=True)
        if args.dry_run and not inspect:
            return
        # Win64 CPython under Wine cannot always inherit a redirected Linux
        # regular file as stderr. Use a pipe even when the caller logs to disk.
        capture = bool(args.wine_packages and cmd[0] == "-m")
        result = subprocess.run([python, "-B", *cmd], cwd=ROOT, env=env,
                                stderr=subprocess.PIPE if capture else None)
        if result.stderr:
            print(result.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        result.check_returncode()
        report["completed"].append(list(cmd))
        save()

    save()
    flags = ["--dry-run"] if args.dry_run else []
    if args.carla_zip:
        if not from_archive and sys.platform != "win32" and not args.dry_run:
            parser.error("The Win64 build requires Windows. Use --maps-only for offline extraction.")
        archive_maps = rebuild_assets.unpack_distribution(
            args.carla_zip, maps_only=from_archive, dry_run=args.dry_run)
        if from_archive:
            args.maps = archive_maps
        report["archive_index_sha256"] = rebuild_assets.ZIP_INDEX_SHA
        save()
    if args.checkout:
        run("tools/gym_sources.py", *flags, inspect=True)
    if args.prepared_root:
        source = args.prepared_root.resolve(strict=True)
        if source == ROOT:
            parser.error("Use a separate destination checkout")
        names = route_inputs.paths(source, rebuild_town=bool(args.maps),
                                   import_sources=not args.checkout)
        manifest = route_inputs.transfer(source, ROOT, names, dry_run=args.dry_run)
        report["local_inputs"] = manifest
        print("Local inputs:", len(manifest), "files. No prebuilt encoder or BEV cache imported.")
    if args.maps:
        maps = args.maps.resolve(strict=not (args.dry_run and from_archive))
        run("tools/rebuild_assets.py", "--metadata-only", *flags, inspect=True)
        run("tools/rebuild_town01.py", "--sources",
            "--xodr", str(maps / "OpenDrive/Town01.xodr"),
            "--tm-bin", str(maps / "TM/Town01.bin"),
            *(["--opendrive-only"] if args.maps_only else []),
            python=args.map_python.absolute())
        if args.maps_only:
            if not args.dry_run:
                report["maps_verified"] = True
                save()
                print("Offline map only. No measured signals, physics validation or Gym episode.")
            return 0
    if args.prepared_root:
        run("tools/decision_build_encoder.py")
        run("tools/decision_maps.py", "--ids", args.route)
    else:
        opts = (["--checkout"] if args.checkout else []) + (["--fetch"] if args.fetch else [])
        run("tools/rebuild_native.py", *opts, *flags, inspect=True)
        map_flags = ["--install-map-env"] if args.install_map_env else []
        run("tools/rebuild_assets.py", "--route", args.route, *map_flags, *flags, inspect=True)

    run("-m", "examples.gym_bev", "--route", args.route)
    if not args.dry_run:
        report["validated"] = True
        save()
        print("Real Gymnasium episode verified. See logs/gym-bootstrap/report.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"Gym setup incomplete: {exc}")
