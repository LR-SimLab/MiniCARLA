"""Offline extraction safeguards. No native dependencies or CARLA process."""
import hashlib
import json
import sys
import shutil
import zipfile

import pytest

import rebuild_assets as assets


def test_metadata_plan_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    monkeypatch.setattr(assets, "SRC", tmp_path / ".sources")
    monkeypatch.setattr(sys, "argv", ["rebuild_assets.py", "--route", "24721",
                                      "--metadata-only", "--dry-run"])
    monkeypatch.setattr(assets, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    assets.main()
    assert "Missing source:" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_zip_index_requires_pinned_bytes(tmp_path, monkeypatch):
    source, dest = tmp_path / "source.zip", tmp_path / "dist.json"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("Town01.xodr", b"test")
        member = archive.infolist()[0]
    monkeypatch.setattr(assets, "ARCHIVE", source)
    monkeypatch.setattr(assets, "DIST", dest)
    with pytest.raises(ValueError, match="revision"):
        assets.install_index()
    assert not dest.exists()
    expected = json.dumps([["Town01.xodr", 0, 4, 4, 0, member.CRC]]).encode()
    monkeypatch.setattr(assets, "ZIP_INDEX_SHA", hashlib.sha256(expected).hexdigest())
    assets.install_index()
    assert dest.read_bytes() == expected
    with pytest.raises(FileExistsError):
        assets.put(dest, b"conflict")
    assert dest.read_bytes() == expected


def test_stage_detects_incomplete_and_silent_failures(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    commands = []
    monkeypatch.setattr(assets, "run", lambda *cmd, **kw: commands.append(cmd))
    with pytest.raises(FileNotFoundError):
        assets.job([a, b], "test.py")
    assets.put(a, b"first")
    with pytest.raises(FileExistsError):
        assets.job([a, b], "test.py")
    assets.put(b, b"second")
    assets.job([a, b], "test.py")
    assert commands == [("test.py",)]


def test_town01_selective_unpack(tmp_path, monkeypatch):
    source = tmp_path / "carla.zip"
    src = tmp_path / ".sources"
    monkeypatch.setattr(assets, "SRC", src)
    monkeypatch.setattr(assets, "DIST", src / "dist.json")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type("Disk", (), {"free": 8 * 2**30}))
    prefix = "WindowsNoEditor/CarlaUE4/Content/Carla/Maps/"
    with zipfile.ZipFile(source, "w") as archive:
        for name in ("OpenDrive/Town01.xodr", "TM/Town01.bin", "Town01.umap", "Town02.umap"):
            archive.writestr(prefix + name, name)
        archive.writestr("WindowsNoEditor/CarlaUE4.exe", "excluded")
        archive.writestr("WindowsNoEditor/Engine/Config/BaseEngine.ini", "config")
        rows = [[f.filename, f.header_offset, f.compress_size, f.file_size, f.compress_type, f.CRC]
                for f in archive.infolist()]
    with pytest.raises(ValueError, match="revision"):
        assets.unpack_distribution(source, maps_only=False)
    monkeypatch.setattr(assets, "ZIP_INDEX_SHA", hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    assets.unpack_distribution(source, maps_only=True, dry_run=True)
    assert not src.exists()
    path = assets.unpack_distribution(source, maps_only=True)
    assert (path / "TM/Town01.bin").read_text() == "TM/Town01.bin"
    assert not (path / "Town01.umap").exists()
    with pytest.raises(FileExistsError):
        assets.unpack_distribution(source, maps_only=True)
    path = assets.unpack_distribution(source, maps_only=False)
    assert (path / "Town01.umap").is_file() and not (path / "Town02.umap").exists()
    assert not list(src.rglob("*.exe"))
    assert (src / "server/WindowsNoEditor/Engine/Config/BaseEngine.ini").is_file()
    with pytest.raises(ValueError, match="Unsafe"):
        assets.selected_member(prefix + "../Other", False)
