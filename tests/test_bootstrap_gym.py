"""Verify staging constraints without copying or executing licensed inputs."""
import json
import os
import pytest

import bootstrap_gym as boot
import route_inputs as inputs


def test_no_fallback_or_old_adapter_search_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/older/world")
    monkeypatch.delenv("CARLA_LITE_WINE_PYTHON", raising=False)
    assert boot.environment(tmp_path)["PYTHONPATH"].split(os.pathsep) == [
        str(tmp_path / "python"), str(tmp_path / "tools")]
    monkeypatch.setenv("CARLA_LITE_WINE_PYTHON", "python.exe")
    monkeypatch.setenv("CARLA_LITE_WINE_PYTHONPATH", "stale")
    clean = boot.environment(tmp_path)
    assert "CARLA_LITE_WINE_PYTHON" not in clean and "CARLA_LITE_WINE_PYTHONPATH" not in clean


def test_map_rebuild_excludes_existing_maps_and_replay(tmp_path):
    for layer in ("overlays", "road_extensions"):
        p = tmp_path / inputs.ASSETS / layer / "24721.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"shapes": [{"sha256": "d" * 64}]}))
    for rel in ("data/maps/Town01/points.npy", "data/decision-maps/catalog/index.json",
                "data/b2d-map-assets/towns/Town01/tm_graph.npy", "logs/session/frames.jsonl",
                "data/fleet-vehicles/unrelated.py", "python/carla_lite/decision.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    plan = inputs.paths(tmp_path, rebuild_town=True)
    assert not any("tm_graph." in f or "decision-maps" in f or "points.npy" in f
                   or "frames.jsonl" in f or f.endswith(".py") for f in plan)
    assert "build-cooked/cooked.exe" in plan
    assert "data/fleet-vehicles/runtime.json" in plan
    assert any(f.endswith("InMemoryMap.cpp") for f in plan)
    fresh = inputs.paths(tmp_path, rebuild_town=True, import_sources=False)
    assert inputs.XML not in fresh and not any(f.startswith(".sources/") for f in fresh)
    assert "data/maps/Town01/points.npy" in inputs.paths(tmp_path)


def test_copy_preflights_conflicts_and_never_replaces(tmp_path):
    source, target = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    (source / "a").write_bytes(b"first")
    (source / "b").write_bytes(b"second")
    expected = inputs.transfer(source, target, ["a", "b"], dry_run=True)
    assert not target.exists()
    target.mkdir()
    (target / "b").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        inputs.transfer(source, target, ["a", "b"])
    assert not (target / "a").exists()
    assert (target / "b").read_bytes() == b"keep"
    with pytest.raises(ValueError, match="Unsafe"):
        inputs.transfer(source, target, ["../outside"])
    fresh = tmp_path / "new"
    for _ in range(2):
        assert inputs.transfer(source, fresh, ["a", "b"]) == expected
        assert inputs.digest(fresh / "a") == expected["a"]


def test_gym_failure_is_not_reported_as_validated(tmp_path, monkeypatch):
    from subprocess import CompletedProcess, CalledProcessError
    monkeypatch.setattr(boot, "ROOT", tmp_path)
    monkeypatch.delenv("CARLA_LITE_WINE_PYTHON", raising=False)
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return CompletedProcess(cmd, 1 if "examples.gym_bev" in cmd else 0)

    monkeypatch.setattr(boot.subprocess, "run", run)
    with pytest.raises(CalledProcessError):
        boot.main([])
    report = json.loads((tmp_path / "logs/gym-bootstrap/report.json").read_text())
    assert not report["validated"]
    assert len(calls) == 3
    assert calls[-1][-3:] == ["examples.gym_bev", "--route", "24721"]


def test_map_only_never_certifies_a_gym_episode(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    monkeypatch.setattr(boot, "ROOT", tmp_path)
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return CompletedProcess(cmd, 0)

    monkeypatch.setattr(boot.subprocess, "run", run)
    with pytest.raises(SystemExit):
        boot.main(["--maps-only"])
    assert boot.main(["--maps-only", "--maps", str(tmp_path),
                      "--map-python", "map310"]) == 0
    report = json.loads((tmp_path / "logs/gym-bootstrap/report.json").read_text())
    assert report["maps_verified"] and not report["validated"]
    assert [cmd[2] for cmd in calls] == ["tools/rebuild_assets.py", "tools/rebuild_town01.py"]
    assert "--opendrive-only" in calls[-1]
