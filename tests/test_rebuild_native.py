"""Plan checks only. No MSVC, original sources, or network required."""
from types import SimpleNamespace

import pytest

from tools import rebuild_native as native


def test_offline_ue_dependencies_in_sparse_checkout():
    # Spawn extraction disables lazy Git fetches by design.
    paths = native.ue.ROOT / "tools/ue_physics.paths"
    names = set(paths.read_text(encoding="utf8").splitlines())
    assert "/Engine/Source/Runtime/Engine/Private/LevelActor.cpp" in names
    assert "/Engine/Source/Runtime/Engine/Private/Collision/PhysicsFiltering.cpp" in names


def options(**overrides):
    return SimpleNamespace(**dict(dict(check=False, checkout=False, fetch=False,
                                       skip_encoder=False), **overrides))


def test_clean_order_and_existing_ue(tmp_path, monkeypatch):
    monkeypatch.setattr(native.ue, "REPO", tmp_path / "ue")
    monkeypatch.setattr(native, "BOOST", tmp_path / "boost_1_80_0")
    args = options(checkout=True, fetch=True)
    steps = list(native.plan(args))
    assert steps[0] == ("ue_physics.py", "--checkout", "--fetch")
    assert steps[1] == ("fleet_boost.py",)
    assert steps.index(("cooked.exe",)) < steps.index(
        ("decision_walkers.py", "--compact", "--out", "data/decision-walkers.json")
    ) < steps.index(("build_stock_core.py", "--target", "decision"))
    assert ("build_mini_signals.py",) in steps
    assert ("hybrid_source.py",) in steps
    assert ("decision_road_sdk.py",) in steps
    assert steps[-2:] == [("decision_build_encoder.py",), ("verify",)]
    native.ue.REPO.mkdir()
    assert next(native.plan(args)) == ("ue_physics.py", "--fetch")
    assert next(native.plan(options())) == ("ue_physics.py",)
    assert list(native.plan(options(check=True))) == [("verify",)]


def test_dry_run_never_executes(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("A dry run must not start a subprocess")

    monkeypatch.setattr(native.subprocess, "run", unexpected)
    native.main(["--dry-run", "--skip-encoder"])
    plan = capsys.readouterr().out
    assert "PLAN build_stock_core.py --target decision" in plan
    assert "decision_build_encoder.py" not in plan
    with pytest.raises(SystemExit) as error:
        native.main(["--check", "--fetch"])
    assert error.value.code == 2
